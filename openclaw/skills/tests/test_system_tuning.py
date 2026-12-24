import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import system_tuning as tuning


@unittest.skipUnless(sys.platform == 'linux', 'Linux controls')
class Controls(unittest.TestCase):
    def test_real_child_applies_and_verifies_available_controls(self):
        before = tuning.parent_state()
        base, choices = tuning.control_space()
        selected = {k: v[-1] for k, v in choices.items()}
        code = ("import json,sys;sys.path.insert(0,sys.argv[1]);import system_tuning as t;t.guard_parent();"
                "print(json.dumps(t.apply_controls(json.loads(sys.argv[2]))))")
        p = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(SCRIPTS), json.dumps(selected)],
                           capture_output=True, text=True, timeout=10,
                           env={**os.environ, 'DEVICE_LAB_PARENT': str(os.getpid())})
        self.assertEqual(p.returncode, 0, p.stderr)
        observed = json.loads(p.stdout)
        self.assertEqual({k: observed[k] for k in selected}, selected)
        self.assertEqual(observed['affinity_cpus'], before['affinity_cpus'][:1] if selected['affinity'] == 'single' else before['affinity_cpus'])
        self.assertEqual(tuning.parent_state(), before)
        self.assertEqual(base, {'affinity': 'inherit', 'scheduler': 'inherit', 'nice_delta': 0, 'address_mib': 0})

    def test_rejects_invalid_without_changing_process(self):
        base, _ = tuning.control_space()
        before = tuning.parent_state()
        with self.assertRaises(RuntimeError):
            tuning.apply_controls(base)
        with patch.object(tuning, '_guarded_pid', os.getpid()):
            for config in ({**base, 'nice_delta': True}, {**base, 'affinity': 'all'}, {**base, 'extra': 1}):
                with self.assertRaises(ValueError):
                    tuning.apply_controls(config)
        self.assertEqual(before, tuning.parent_state())

    def test_parent_guard_rejects_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                tuning.guard_parent()

    def invoke_fake(self, code, timeout=3, payload=None):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / 'worker.py').write_text(code)
            with patch.object(tuning, '__file__', str(path / 'system_tuning.py')):
                return tuning.run_worker(payload or {}, timeout)

    def test_worker_uses_private_environment_and_reaps(self):
        code = '''import json, os, sys
payload=json.load(sys.stdin)
print(json.dumps({'received':len(payload['v']), 'private':os.getcwd()==os.environ['HOME'], 'secret':os.environ.get('SECRET_MARKER'), 'parent':int(os.environ['DEVICE_LAB_PARENT'])==os.getppid()}))
'''
        before = tuning.parent_state()
        with patch.dict(os.environ, {'SECRET_MARKER': 'secret'}):
            r = self.invoke_fake(code, payload={'v': 'x' * 524288})
        self.assertTrue(r['restored'], r)
        self.assertEqual((r['received'], r['private'], r['secret'], r['parent']), (524288, True, None, True))
        self.assertGreater(r['elapsed_ns'], 0)
        self.assertEqual(tuning.parent_state(), before)

    def test_timeout_and_malformed_output(self):
        r = self.invoke_fake('import time; time.sleep(10)', timeout=0.15)
        self.assertTrue(r['restored'], r)
        self.assertEqual(r['error'], 'timeout')
        r = self.invoke_fake("print('not json')")
        self.assertTrue(r['restored'], r)
        self.assertEqual(r['error'], 'invalid_response')
        r = self.invoke_fake("import sys; sys.stderr.write('private'); print('{}')")
        self.assertTrue(r['restored'], r)
        self.assertEqual(r['error'], 'unexpected_stderr')
        self.assertNotIn('private', str(r))

    def test_parent_state_mismatch_is_not_restored(self):
        original = tuning.parent_state()
        changed = {**original, 'nice': original['nice'] + 1}
        with patch.object(tuning, 'parent_state', side_effect=[original, changed]):
            r = self.invoke_fake("print('{}')")
        self.assertFalse(r['restored'])
        self.assertEqual(r['error'], 'cleanup_unverified')

    def test_interrupt_reaps_worker(self):
        selector_type = tuning.selectors.DefaultSelector
        created = []
        real_popen = subprocess.Popen
        class InterruptSelector(selector_type):
            def select(self, timeout=None):
                raise KeyboardInterrupt
        def spawn(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            created.append(proc)
            return proc
        with patch.object(tuning.selectors, 'DefaultSelector', InterruptSelector), \
             patch.object(tuning.subprocess, 'Popen', side_effect=spawn):
            with self.assertRaises(KeyboardInterrupt):
                self.invoke_fake('import time; time.sleep(10)')
        self.assertEqual(len(created), 1)
        self.assertIsNotNone(created[0].returncode)
        with self.assertRaises(ProcessLookupError):
            os.killpg(created[0].pid, 0)

    def test_visibility_masks_and_relative_selection(self):
        c = tuning._visibility
        self.assertEqual(c({'backend': 'cpu'}, {'CUDA_VISIBLE_DEVICES': 'bad'}), {
            'CUDA_VISIBLE_DEVICES': '-1', 'HIP_VISIBLE_DEVICES': '-1',
            'ROCR_VISIBLE_DEVICES': '', 'GPU_DEVICE_ORDINAL': ''})
        self.assertEqual(c({'backend': 'cuda', 'device_index': 1},
                           {'CUDA_VISIBLE_DEVICES': '7,3'})['CUDA_VISIBLE_DEVICES'], '3')
        self.assertEqual(c({'backend': 'cuda'},
                           {'CUDA_VISIBLE_DEVICES': ''})['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(c({'backend': 'cuda', 'device_index': 2}, {})['CUDA_VISIBLE_DEVICES'], '2')
        result = c({'backend': 'rocm', 'device_index': 0},
                   {'ROCR_VISIBLE_DEVICES': '4,7', 'HIP_VISIBLE_DEVICES': '1,0'})
        self.assertEqual(result['ROCR_VISIBLE_DEVICES'], '4,7')
        self.assertEqual(result['HIP_VISIBLE_DEVICES'], '1')
        self.assertEqual(c({'backend': 'rocm', 'device_index': 1},
                           {'GPU_DEVICE_ORDINAL': '9,5'})['GPU_DEVICE_ORDINAL'], '5')
        self.assertEqual(c({'backend': 'rocm', 'device_index': 4}, {})['ROCR_VISIBLE_DEVICES'], '4')
        self.assertNotIn('CUDA_VISIBLE_DEVICES', c({'backend': 'rocm'}, {}))
        result = c({'backend': 'rocm'}, {'CUDA_VISIBLE_DEVICES': '7,5', 'HIP_VISIBLE_DEVICES': '1,0'})
        self.assertEqual(result['CUDA_VISIBLE_DEVICES'], '7,5')
        self.assertEqual(result['HIP_VISIBLE_DEVICES'], '1,0')

    def test_visibility_refuses_ambiguous_or_invalid_before_spawn(self):
        bad = [({'backend': 'cuda', 'device_index': 2}, {'CUDA_VISIBLE_DEVICES': '7,3'}),
               ({'backend': 'cuda'}, {'CUDA_VISIBLE_DEVICES': '0,0'}),
               ({'backend': 'cuda'}, {'CUDA_VISIBLE_DEVICES': '0, 1'}),
               ({'backend': 'cuda'}, {'CUDA_VISIBLE_DEVICES': 'MIG-something'}),
               ({'backend': 'cuda', 'device_index': True}, {}),
               ({'backend': 'cpu', 'device_index': 0}, {}),
               ({'backend': 'unknown'}, {}),
               ({'backend': 'rocm'}, {'CUDA_VISIBLE_DEVICES': '1,0'}),
               ({'backend': 'rocm'}, {'CUDA_VISIBLE_DEVICES': '-1', 'ROCR_VISIBLE_DEVICES': '0'}),
               ({'backend': 'rocm'}, {'HIP_VISIBLE_DEVICES': '0', 'GPU_DEVICE_ORDINAL': '0'}),
               ({'backend': 'rocm'}, {'ROCR_VISIBLE_DEVICES': '0', 'GPU_DEVICE_ORDINAL': '0'}),
               ({'backend': 'rocm'}, {'ROCR_VISIBLE_DEVICES': '2', 'HIP_VISIBLE_DEVICES': '1'}),
               ({'backend': 'rocm'}, {'HIP_VISIBLE_DEVICES': '0,0'}),
               ({'backend': 'rocm', 'device_index': 0}, {'ROCR_VISIBLE_DEVICES': ''})]
        for payload, source in bad:
            with self.subTest(payload=payload, source=source):
                with patch.dict(os.environ, source, clear=True), \
                     patch.object(tuning.subprocess, 'Popen', side_effect=AssertionError('spawned')):
                    result = tuning.run_worker(payload, 1)
                self.assertEqual(result['error'], 'unsupported_visibility')
                self.assertIsNone(result['restored'])
                self.assertFalse(result['started'])

    def test_visibility_digest_binds_presence_and_order_without_plaintext(self):
        with patch.dict(os.environ, {}, clear=True):
            absent = tuning.visibility_digest()
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}, clear=True):
            empty = tuning.visibility_digest()
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '4,7'}, clear=True):
            a = tuning.visibility_digest()
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '7,4'}, clear=True):
            b = tuning.visibility_digest()
        self.assertEqual(len({absent, empty, a, b}), 4)
        self.assertEqual(len(a), 64)
        self.assertNotIn('4,7', a)

    def test_worker_receives_narrowed_masks(self):
        code = "import os,json;print(json.dumps({n:os.environ.get(n) for n in ('CUDA_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}))"
        with patch.dict(os.environ, {'ROCR_VISIBLE_DEVICES':'4,7', 'HIP_VISIBLE_DEVICES':'1,0'}, clear=True):
            r = self.invoke_fake(code, payload={'backend': 'rocm', 'device_index': 1})
        self.assertTrue(r['restored'], r)
        self.assertEqual((r['CUDA_VISIBLE_DEVICES'], r['ROCR_VISIBLE_DEVICES'], r['HIP_VISIBLE_DEVICES']), (None, '4,7', '0'))
        self.assertIsNone(r['GPU_DEVICE_ORDINAL'])

    def test_output_cap(self):
        r = self.invoke_fake("print('x' * 2000000)")
        self.assertTrue(r['restored'], r)
        self.assertEqual(r['error'], 'output_limit')


if __name__ == '__main__':
    unittest.main()
