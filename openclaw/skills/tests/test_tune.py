"""Run the installed OpenClaw skill from a clean, unrelated directory."""
import json
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'


class InstalledTuning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.skill = cls.root / 'private skill'
        shutil.copytree(SKILL, cls.skill)
        cls.script = cls.skill / 'scripts' / 'tune.py'

    def invoke(self, *args, data=b'', code=0):
        result = subprocess.run([sys.executable, '-IB', str(self.script), *args],
                                input=data, cwd=self.root, capture_output=True, timeout=30,
                                env={'HOME': str(self.root), 'PATH': '/usr/bin:/bin'})
        self.assertEqual(result.returncode, code, result.stderr or result.stdout[-1200:])
        return result.stdout

    def test_plan_and_baseline_are_separate(self):
        plan = json.loads(self.invoke('plan', '--axes', 'engine'))
        self.assertEqual(plan['plan']['space']['engine'], ['dense', 'sparse'])
        self.assertEqual(plan['plan']['space']['precision'], ['i16'])
        self.assertNotIn(b'cuda-64', json.dumps(plan).encode())
        self.assertIn(b'cuda-64', self.invoke('plan', '--cuda'))
        raw = self.invoke('baseline')
        events = list(map(json.loads, raw.splitlines()))
        self.assertEqual([e['kind'] for e in events], ['plan', 'event', 'event', 'event', 'outcome'])
        self.assertEqual(events[2]['data']['status'], 'ok')
        self.assertTrue(events[2]['data']['result']['restored'])
        self.assertFalse(json.loads(self.invoke('verify', data=raw))['trials'])

    def test_bounded_real_cpu_search_and_evidence(self):
        raw = self.invoke('run', '--trials', '1', '--axes', 'engine')
        lines = raw.splitlines(keepends=True)
        outcome = json.loads(lines[-1])
        replay = json.loads(self.invoke('verify', '--tip', outcome['sha256'], data=raw))
        self.assertEqual(replay['trials'][0]['change'], {'engine': 'sparse'})
        self.assertIn(replay['trials'][0]['decision'], ['reject', 'promote'])
        first = replay['trials'][0]['pairs'][0]
        self.assertEqual(first['saved_basis_points'],
                         (first['control_ns'] - first['candidate_ns']) * 10000 // first['control_ns'])
        self.assertGreater(first['candidate_peak_bytes'], 0)
        self.assertTrue(replay['matches_install'])
        self.assertFalse(replay['deployed'])
        for sample in outcome['data']['trials'][0]['samples']:
            self.assertEqual(sample['status'], 'ok')
            self.assertTrue(sample['result']['restored'])
        self.invoke('verify', '--tip', 'f' * 64, data=raw, code=2)
        self.invoke('verify', data=raw.replace(b'"sparse"', b'"changed"', 1), code=2)
        self.invoke('verify', data=raw + lines[-1], code=2)
        partial = json.loads(self.invoke('verify', data=b''.join(lines[:2]), code=3))
        self.assertEqual(partial['status'], 'incomplete_hold')
        self.assertIsNone(partial['recommendation'])

    def test_replay_rejects_rechained_contradictions(self):
        raw = self.invoke('baseline')
        records = list(map(json.loads, raw.splitlines()))

        def rechained(mutate):
            lines = json.loads(json.dumps(records))
            mutate(lines)
            tip = '0' * 64
            output = []
            for line in lines:
                body = {k: line[k] for k in ('seq', 'prior', 'kind', 'data')}
                body['prior'] = tip
                canonical = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'),
                                                  ensure_ascii=False).encode()
                tip = sha256(canonical(body)).hexdigest()
                output.append(canonical({**body, 'sha256': tip}) + b'\n')
            return b''.join(output), tip

        mutations = [
            lambda r: r[0]['data'].__setitem__('workload', 'device-lab/gguf/1'),
            lambda r: r[0]['data'].__setitem__('workload', 'device-lab/linear/1'),
            lambda r: r[0]['data'].__setitem__('workload', 'device-lab/onnx-classifier/1'),
            lambda r: r[0]['data'].__setitem__('binding', 'f' * 64),
            lambda r: r[0]['data'].__setitem__('manifest_sha256', 'f' * 64),
            lambda r: r[0]['data'].__setitem__('runtimes', []),
            lambda r: r[-1]['data'].__setitem__('events', []),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                evidence, tip = rechained(mutate)
                self.invoke('verify', '--tip', tip, data=evidence, code=2)
        # Even if the build digest matches, a plan without a cohort policy
        # may only be replayed for history. Unknown policies fail closed.
        def without_policy(lines):
            for line in (lines[0], lines[-1]):
                self.assertEqual(line['data']['plan'].pop('cohort_policy'), 'run/1')
        evidence, tip = rechained(without_policy)
        archived = json.loads(self.invoke('verify', '--tip', tip, data=evidence, code=3))
        self.assertEqual(archived['status'], 'installation_hold')
        self.assertIsNone(archived['recommendation'])
        self.assertIsNone(archived['selected_backend'])
        def unknown_policy(lines):
            for line in (lines[0], lines[-1]):
                line['data']['plan']['cohort_policy'] = 'unknown'
        evidence, tip = rechained(unknown_policy)
        self.invoke('verify', '--tip', tip, data=evidence, code=2)
        self.invoke('verify', data=raw)

    def test_refusal_and_resource_hold(self):
        for args in (('run', '--trials', '129'), ('baseline', '--cuda'),
                     ('run', '--axes', 'engine,unknown'), ('run', '--seconds', '0')):
            self.assertEqual(self.invoke(*args, code=2), b'')
        raw = self.invoke('run', '--peak-mib', '1', code=3)
        replay = json.loads(self.invoke('verify', data=raw, code=3))
        self.assertEqual(replay['stop'], 'peak_limit')
        self.assertIsNone(replay['recommendation'])
        self.assertFalse(replay['trials'])

    def test_installation_change_withholds_recommendation(self):
        raw = self.invoke('baseline')
        implementation = self.script.with_name('model.py')
        original = implementation.read_bytes()
        try:
            implementation.write_bytes(original + b'\n# updated\n')
            replay = json.loads(self.invoke('verify', data=raw, code=3))
            self.assertFalse(replay['matches_install'])
            self.assertIsNone(replay['recommendation'])
        finally:
            implementation.write_bytes(original)

    def test_change_during_last_arm_prevents_outcome(self):
        # Inject drift in a disposable installed copy, never in the source tree.
        implementation = self.script.with_name('system_tuning.py')
        original = implementation.read_bytes()
        try:
            implementation.write_bytes(original + b"""
_real_runner = run_worker
def run_worker(*args):
    result = _real_runner(*args)
    with Path(__file__).open('a') as out:
        out.write('# drift')
    return result
""")
            raw = self.invoke('baseline', code=3)
            self.assertEqual(json.loads(raw.splitlines()[-1])['data']['kind'], 'drift_hold')
            self.assertIsNone(json.loads(self.invoke('verify', data=raw, code=3))['recommendation'])
        finally:
            implementation.write_bytes(original)

    def test_incomplete_install_refused_before_trial(self):
        worker = self.script.with_name('worker.py')
        hidden = self.root / 'worker.py'
        worker.rename(hidden)
        try:
            self.assertEqual(self.invoke('run', code=2), b'')
        finally:
            hidden.rename(worker)


if __name__ == '__main__':
    unittest.main()
