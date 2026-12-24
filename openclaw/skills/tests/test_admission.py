"""An installed copy with a deterministic fake accelerator and no vendor imports."""
import json
from hashlib import sha256
import copy
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'
sys.path.insert(0, str(SKILL / 'scripts'))
import admission


def rechain(events):
    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    prior = '0' * 64
    for event in events:
        event.pop('sha256')
        event['prior'] = prior
        prior = event['sha256'] = sha256(encode(event)).hexdigest()
    return b''.join(encode(e) + b'\n' for e in events)

# Exercise the entire launcher, router, measurement, selection and replay. Fake
# accelerator math runs on CPU. Never import or call a device library here.
FAKE = """
import os
class KernelError(ValueError):
    pass
def probe(name):
    if name != 'cuda':
        raise KernelError('backend_unavailable')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '7':
        raise KernelError('invalid_mask')
    return dict(backend=name, device_key='a'*64, free_bytes=2**30,
                total_bytes=2**31, reserve_bytes=768*1024**2)
def score(weights, inputs, variant):
    matrix = [[sum(a*b for a,b in zip(w,x)) for w in weights] for x in inputs]
    return matrix, dict(backend='cuda', variant=variant, synchronized=True,
                        block_size=int(variant.split('-')[1]), parity_verified=True,
                        dispatches=1, elapsed_ns=1, free_bytes_before=2**30,
                        total_bytes=2**31, workspace_bytes=4096,
                        reserve_bytes=768*1024**2)
"""


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        dest = self.root / 'installed skill'
        shutil.copytree(SKILL, dest)
        self.script = dest / 'scripts' / 'tune.py'
        self.kernels = self.script.with_name('kernels.py')
        self.kernels.write_text(FAKE)

    def invoke(self, *args, raw=b'', code=0):
        p = subprocess.run([sys.executable, '-IB', str(self.script), *args], input=raw,
                           capture_output=True, timeout=30, cwd=self.root,
                           env={'HOME': str(self.root), 'PATH': '/usr/bin:/bin',
                                'CUDA_VISIBLE_DEVICES': '4,7'})
        self.assertEqual(p.returncode, code, p.stderr or p.stdout[-512:])
        self.assertNotIn(b'4,7', p.stdout + p.stderr)
        return p.stdout

    def test_detect_and_plan_never_initialize_gpu(self):
        self.kernels.write_text("raise AssertionError('imported during a passive plan')")
        detected = json.loads(self.invoke('detect'))
        self.assertEqual(detected['hardware']['gpu']['backend_status'], 'not_checked')
        plan = json.loads(self.invoke('plan', '--backend', 'auto'))
        self.assertTrue(plan['route']['selection']['provisional'])
        self.assertEqual(plan['route']['probes'], {})
        self.assertEqual(plan['plan']['base']['engine'], 'dense')
        self.assertIn('rocm-64', plan['plan']['space']['engine'])
        self.assertEqual(self.invoke('plan', '--backend', 'cpu', '--device-index', '1',
                                     code=2), b'')

    def test_strict_pin_narrows_mask_and_replays_dispatch(self):
        trace = self.invoke('baseline', '--backend', 'cuda', '--device-index', '1')
        events = [json.loads(line) for line in trace.splitlines()]
        self.assertEqual([e['kind'] for e in events[:3]], ['probe_begin', 'probe_end', 'plan'])
        base = events[-1]['data']['baseline']
        self.assertEqual(base['effective']['engine'], 'cuda-64')
        self.assertTrue(base['details']['kernel_parity_verified'])
        self.assertEqual(json.loads(self.invoke('verify', raw=trace))['selected_backend'], 'cuda')
        # Even with a recomputed record chain a forged runtime key contradicts the proof.
        original = copy.deepcopy(events)
        events[1]['data']['observation']['device_key'] = 'b' * 64
        self.invoke('verify', raw=rechain(events), code=2)
        events = copy.deepcopy(original)
        events[0]['data']['device_index'] = True
        self.invoke('verify', raw=rechain(events), code=2)
        for index in (-1, 64, True):
            with self.subTest(index=index):
                events = copy.deepcopy(original)
                events[0]['data']['device_index'] = index
                events[2]['data']['route']['device_index'] = index
                self.invoke('verify', raw=rechain(events), code=2)
        events = copy.deepcopy(original)
        events[1]['data']['started'] = False
        self.invoke('verify', raw=rechain(events), code=2)
        events = copy.deepcopy(original)
        after = next(e['data'] for e in events if e['kind'] == 'event'
                     and e['data']['kind'] == 'after' and e['data']['status'] == 'ok')
        after['result']['details']['kernel_dispatches'] = True
        events[-1]['data']['baseline']['details']['kernel_dispatches'] = True
        self.invoke('verify', raw=rechain(events), code=2)

    def test_onnx_dispatch_binds_counts_and_instrumentation(self):
        config = {'engine': 'onnxruntime-cuda'}
        details = {'cases': 2, 'dispatch': {'dispatch_verified': True,
                   'instrumented': True, 'backend': 'CUDAExecutionProvider',
                   'inference_runs': 2, 'cuda_node_events': 2}}
        admission.validate_dispatch(config, details, 2)
        for field, value in [('cases', True), ('inference_runs', True),
                             ('cuda_node_events', True), ('instrumented', False),
                             ('cases', 3), ('inference_runs', 0), ('cuda_node_events', 1)]:
            with self.subTest(field=field, value=value):
                bad = copy.deepcopy(details)
                (bad if field == 'cases' else bad['dispatch'])[field] = value
                with self.assertRaises(ValueError):
                    admission.validate_dispatch(config, bad, 2)
        for total in (True, None, 0, 3):
            with self.subTest(total=total), self.assertRaises(ValueError):
                admission.validate_dispatch(config, details, total)

    def test_auto_fallback_and_explicit_refusals(self):
        trace = self.invoke('run', '--backend', 'auto', '--device-index', '9',
                            '--trials', '0')
        replay = json.loads(self.invoke('verify', raw=trace))
        self.assertEqual(replay['selected_backend'], 'cpu')
        self.assertEqual(replay['selection']['reasons']['cuda'], 'unsupported_visibility')
        denied = self.invoke('run', '--backend', 'cuda', '--device-index', '9', code=3)
        self.assertNotIn(b'"kind":"before"', denied)
        self.assertIsNone(json.loads(self.invoke('verify', raw=denied, code=3))['recommendation'])

    def test_cpu_only_skips_accelerators(self):
        self.kernels.write_text(FAKE.replace('if name !=', "raise AssertionError()\n    if name !="))
        trace = self.invoke('baseline')
        self.assertNotIn(b'probe_begin', trace)
        self.assertEqual(json.loads(self.invoke('verify', raw=trace))['selected_backend'], 'cpu')


if __name__ == '__main__':
    unittest.main()
