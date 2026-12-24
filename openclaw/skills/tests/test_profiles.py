"""Installed manifest admission, real CPU evaluation and private input handling."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'
sys.path.insert(0, str(SKILL / 'scripts'))
import tune


def wire(data):
    return json.dumps(data, separators=(',', ':')).encode()


def supplied_model():
    weights = [[int(r == i) for i in range(1024)] for r in range(4)]
    cases = {split: [{'tokens': [label, extra], 'label': label} for label in range(4)]
             for extra, split in enumerate(['baseline', 'dev', 'confirm-1'], 8)}
    return {'schema': 'device-lab/linear/1', 'weights': weights, 'cases': cases}


def supplied_gguf(path):
    return {
        'schema': 'device-lab/gguf/1',
        'model': {'family': 'example', 'revision': 'v1', 'tokenizer': 'test',
                  'variants': [{'id': 'control', 'path': str(path),
                                'sha256': '0' * 64, 'file_type': 1}]},
        'base': {'variant': 'control', 'n_ctx': 2048, 'n_batch': 32,
                 'n_threads': 1, 'use_mmap': True},
        'space': {'use_mmap': [False]},
        'cases': {split: [{'prompt': 'private-example-' + split, 'expected_token': 2}]
                  for split in ('baseline', 'dev', 'confirm-1')}}


class InstalledProfiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        dest = cls.root / 'installed lab'
        shutil.copytree(SKILL, dest)
        cls.script = str(dest / 'scripts' / 'tune.py')

    def invoke(self, action, payload, *opts, code=0, sign=True):
        args = [sys.executable, '-IB', self.script, action, *opts]
        if sign:
            args.extend(['--manifest-sha256', sha256(payload).hexdigest()])
        p = subprocess.run(args, input=payload, cwd=self.root, timeout=20,
                           env={'HOME': str(self.root), 'PATH': '/usr/bin:/bin'},
                           capture_output=True)
        self.assertEqual(p.returncode, code, p.stderr or p.stdout[-512:])
        self.assertNotIn(b'private-example-', p.stdout + p.stderr)
        self.assertNotIn(str(self.root).encode(), p.stdout + p.stderr)
        self.assertNotIn(b'"weights"', p.stdout + p.stderr)
        return p.stdout

    def test_operator_weight_matrix_and_confirmations(self):
        raw = wire(supplied_model())
        plan = json.loads(self.invoke('plan', raw, '--trials', '2'))
        self.assertEqual(plan['missing_confirmations'], [2])
        self.assertEqual(plan['workload'], 'device-lab/linear/1')
        self.assertFalse(self.invoke('run', raw, '--trials', '2', code=2))
        log = self.invoke('run', raw, '--trials', '1', '--axes', 'engine')
        self.assertEqual(json.loads(log.splitlines()[-1])['data']['baseline']['correct'], 4)
        result = json.loads(self.invoke('verify', log, sign=False))
        self.assertEqual(result['workload'], plan['workload'])
        self.assertEqual(result['trials'][0]['change'], {'engine': 'sparse'})

    def test_missing_pin_duplicate_key_bad_digest_and_unapproved_model(self):
        raw = wire(supplied_model())
        self.assertFalse(self.invoke('plan', raw, sign=False, code=2))
        self.assertFalse(self.invoke('plan', raw, '--manifest-sha256', '0' * 64, sign=False, code=2))
        self.assertFalse(self.invoke('plan', b'{"schema":"ignore",' + raw[1:], code=2))
        self.assertFalse(self.invoke('plan', b'{"schema":"external-command"}', code=2))

    def test_gguf_plan_is_read_only_and_worker_refuses_changed_artifact(self):
        path = self.root / 'private-example-artifact.gguf'
        raw = wire(supplied_gguf(path))
        plan = json.loads(self.invoke('plan', raw, '--trials', '1'))
        self.assertEqual(plan['plan']['space']['use_mmap'], [True, False])
        self.assertFalse(self.invoke('plan', raw, '--cuda', code=2))
        path.write_bytes(b'changed')
        log = self.invoke('baseline', raw, code=3)
        self.assertEqual(json.loads(log.splitlines()[-1])['data']['baseline']['error'],
                         'sha256_mismatch')
        replay = json.loads(self.invoke('verify', log, sign=False, code=3))
        self.assertEqual(replay['workload'], 'device-lab/gguf/1')
        self.assertIsNone(replay['recommendation'])

    def test_onnx_plan_and_missing_graph_refusal(self):
        base = dict(engine='onnxruntime', model='fp32', context=16,
                    padding='context', memory='default')
        raw = wire({'schema': 'device-lab/onnx-classifier/1', 'pad_id': 0,
                    'models': {'fp32': {'path': str(self.root / 'private-example-absent.onnx'),
                                         'sha256': '0' * 64, 'precision': 'fp32', 'family': 'example'}},
                    'baseline': base, 'space': {k: [v] for k, v in base.items()},
                    'cases': {'baseline': [{'input_ids': [1], 'expected': 0}],
                              'dev': [{'input_ids': [2], 'expected': 0}]}})
        self.assertEqual(json.loads(self.invoke('plan', raw))['plan']['base']['model'], 'fp32')
        log = self.invoke('baseline', raw, code=3)
        self.assertEqual(json.loads(log.splitlines()[-1])['data']['baseline']['error'],
                         'artifact_unavailable')
        replay = json.loads(self.invoke('verify', log, sign=False, code=3))
        self.assertEqual(replay['workload'], 'device-lab/onnx-classifier/1')
        self.assertIsNone(replay['recommendation'])

        # A strict GPU pin removes CPU choices from the routed plan. The
        # original choices and their packages must still match the profile.
        model = json.loads(raw)
        model['space']['engine'].append('onnxruntime-cuda')
        header = json.loads(self.invoke('plan', wire(model), '--backend', 'cuda', '--trials', '0'))
        self.assertEqual(header['plan']['space']['engine'], ['onnxruntime-cuda'])
        tune.validate_workload(header)
        for engine in ('dense', 'openvino'):
            route = dict(header['route'], initial_engine=engine,
                         engine_options=[engine, 'onnxruntime-cuda'])
            with self.subTest(engine=engine), self.assertRaises(ValueError):
                tune.validate_workload(dict(header, route=route))


if __name__ == '__main__':
    unittest.main()
