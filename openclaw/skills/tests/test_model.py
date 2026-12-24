import importlib.util
import copy
from pathlib import Path
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts' / 'model.py'
spec = importlib.util.spec_from_file_location('device_lab_model', PATH)
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


class ModelTests(unittest.TestCase):
    def test_engines_and_quantization_agree(self):
        base, axes = model.plan()
        self.assertEqual(axes['engine'], ['dense', 'sparse'])
        self.assertEqual(model.plan(cuda=True)[1]['engine'][-2:], ['cuda-64', 'cuda-128'])
        self.assertEqual(model.plan(rocm=True)[1]['engine'],
                         ['dense', 'sparse', 'rocm-64', 'rocm-128'])
        self.assertEqual(model.plan(cuda=True, rocm=True)[1]['engine'][-4:],
                         ['cuda-64', 'cuda-128', 'rocm-64', 'rocm-128'])
        reference = model.measure(base, 'dev', 17)
        for engine in axes['engine']:
            for precision in axes['precision']:
                with self.subTest(engine=engine, precision=precision):
                    config = {**base, 'engine': engine, 'precision': precision}
                    result = model.measure(config, 'dev', 17)
                    self.assertEqual(result['correct'], result['total'])
                    self.assertEqual(result['case_digest'], reference['case_digest'])
                    self.assertEqual(result['effective'], config)
                    self.assertTrue(result['details']['quantization_verified'])
        weights = model._train()
        for precision, size in [('i16', 8192), ('int8', 4096), ('int4', 2048)]:
            packed = model._pack(weights, precision)
            self.assertEqual(len(packed), size)
            self.assertEqual(model._unpack(packed, precision), weights)

    def test_context_memory_and_split(self):
        base, _ = model.plan()
        results = []
        for context in (16, 32, 64):
            result = model.measure({**base, 'engine': 'sparse', 'context': context,
                                    'memory': 'cached', 'batch': 1}, 'baseline', 29)
            self.assertEqual(result['correct'], result['total'])
            self.assertGreater(result['details']['cache_hits'], 0)
            results.append(result['case_digest'])
        self.assertEqual(len(set(results)), 1)
        cases = [model._cases(split, 29) for split in ('baseline', 'dev', 'confirm-1', 'confirm-2')]
        self.assertEqual(len({case['text'] for batch in cases for case in batch}), 4 * model.CASES)
        self.assertEqual(len({model.measure({**base, 'engine': 'sparse'}, split, 29)['case_digest']
                              for split in ('baseline', 'dev', 'confirm-1', 'confirm-2')}), 4)
        self.assertNotEqual(model._features(cases[0][0]['text'], 16),
                            model._features(cases[0][0]['text'], 64))
        with self.assertRaises(ValueError):
            model._features('t1 t2 t3 t4', 3)

    def test_fake_cuda_batches(self):
        calls = []
        def score(weights, rows, variant):
            calls.append(len(rows))
            result = [[sum(a * b for a, b in zip(row, weight)) for weight in weights]
                      for row in rows]
            return result, {'backend': 'cuda', 'variant': variant, 'dispatches': 1,
                            'synchronized': True, 'block_size': 64, 'elapsed_ns': len(calls),
                            'free_bytes_before': 1024 * 1024 * 1024 - len(calls),
                            'total_bytes': 2 * 1024 * 1024 * 1024,
                            'workspace_bytes': len(rows), 'reserve_bytes': 768 * 1024 * 1024,
                            'parity_verified': True}
        base, _ = model.plan()
        config = {**base, 'engine': 'cuda-64', 'batch': 32}
        with patch.dict(sys.modules, {'kernels': SimpleNamespace(score=score)}):
            result = model.measure(config, 'confirm-1', 101)
        self.assertEqual(result['correct'], result['total'])
        self.assertEqual(result['details']['kernel_dispatches'], 8)
        self.assertEqual(result['details']['kernel_elapsed_ns'], sum(range(1, 9)))
        self.assertEqual(result['details']['kernel_free_bytes_before'], 1024 * 1024 * 1024 - 8)
        self.assertEqual(result['details']['kernel_workspace_bytes'], 32)

    def test_fake_rocm_and_mismatched_proof(self):
        calls = []
        corrupt = {}
        def score(weights, rows, variant):
            calls.append(variant)
            result = [[sum(a * b for a, b in zip(row, weight)) for weight in weights]
                      for row in rows]
            backend, block = variant.split('-')
            proof = {'backend': backend, 'variant': variant, 'dispatches': 1,
                     'synchronized': True, 'block_size': int(block), 'elapsed_ns': 2,
                     'free_bytes_before': 1024 * 1024 * 1024,
                     'total_bytes': 2 * 1024 * 1024 * 1024,
                     'workspace_bytes': len(rows), 'reserve_bytes': 768 * 1024 * 1024,
                     'parity_verified': True}
            if len(calls) == 2:
                proof.update(corrupt)
            return result, proof
        base, _ = model.plan()
        with patch.dict(sys.modules, {'kernels': SimpleNamespace(score=score)}):
            for engine in ('rocm-64', 'rocm-128'):
                calls.clear()
                result = model.measure({**base, 'engine': engine}, 'dev', 17)
                self.assertEqual(result['correct'], result['total'])
                self.assertEqual(calls, [engine] * 8)
                self.assertEqual(result['details']['kernel_backend'], 'rocm')
                self.assertEqual(result['details']['kernel_dispatches'], 8)
                self.assertEqual(result['details']['kernel_elapsed_ns'], 16)
            for engine, bad in [('rocm-64', {'backend': 'cuda'}),
                                ('cuda-64', {'backend': 'rocm'}),
                                ('rocm-64', {'variant': 'cuda-64'}),
                                ('rocm-128', {'block_size': 64}),
                                ('rocm-64', {'parity_verified': False}),
                                ('rocm-64', {'dispatches': 0}),
                                ('rocm-64', {'reserve_bytes': 0}),
                                ('rocm-64', {'free_bytes_before': 768 * 1024 * 1024})]:
                calls.clear()
                corrupt.clear()
                corrupt.update(bad)
                with self.subTest(engine=engine, bad=bad), self.assertRaises(ValueError):
                    model.measure({**base, 'engine': engine}, 'dev', 17)
                self.assertEqual(len(calls), 2)

    def test_operator_model(self):
        weights = [[0] * model.FEATURES for _ in range(4)]
        for i, row in enumerate(weights):
            row[i] = 7
            row[50 + i] = -7
        manifest = {'schema': 'device-lab/linear/1', 'weights': weights,
                    'cases': {'baseline': [{'tokens': [0], 'label': 0},
                                           {'tokens': [1, 1], 'label': 1}],
                              'dev': [{'tokens': [2] * 63 + [3], 'label': 2}],
                              'confirm-1': [{'tokens': [3], 'label': 3}]}}
        base, space = model.private_plan(manifest)
        self.assertEqual(base['context'], 64)
        self.assertEqual(space['context'], [64])
        self.assertEqual(space['memory'], ['stream'])
        self.assertNotIn('cuda-64', space['engine'])
        self.assertIn('cuda-64', model.private_plan(manifest, cuda=True)[1]['engine'])
        self.assertIn('rocm-64', model.private_plan(manifest, rocm=True)[1]['engine'])
        reference = model.private_measure(manifest, base, 'baseline', 17)
        self.assertEqual(reference['correct'], 2)
        for engine in ('dense', 'sparse'):
            for precision in ('i16', 'int8', 'int4'):
                result = model.private_measure(manifest, {**base, 'engine': engine,
                                                          'precision': precision}, 'baseline', 29)
                self.assertEqual(result['correct'], 2)
                self.assertEqual(result['case_digest'], reference['case_digest'])
        self.assertEqual(model.private_measure(manifest, base, 'dev', 17)['correct'], 1)
        self.assertEqual(model.private_measure(manifest, base, 'confirm-1', 101)['correct'], 1)
        for changes in ({'context': 32}, {'memory': 'cached'}):
            with self.assertRaises(ValueError):
                model.private_measure(manifest, {**base, **changes}, 'baseline', 17)
        with self.assertRaises(ValueError):
            model.private_measure(manifest, base, 'confirm-2', 101)

    def test_operator_manifest_rejections(self):
        weights = [[0] * model.FEATURES for _ in range(4)]
        for i in range(4):
            weights[i][i] = 1
        valid = {'schema': 'device-lab/linear/1', 'weights': weights,
                 'cases': {'baseline': [{'tokens': [0], 'label': 0}],
                           'dev': [{'tokens': [1], 'label': 1}]}}
        invalid = []
        bad = copy.deepcopy(valid); bad['extra'] = True; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['weights'][0][0] = 8; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['weights'][0][0] = True; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['weights'][1] = bad['weights'][0]; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['dev'][0]['tokens'] = [0]; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['baseline'][0]['tokens'] = [0, 1]; bad['cases']['dev'][0]['tokens'] = [1, 0]; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['dev'][0]['tokens'] = [1] * 65; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['dev'][0]['tokens'] = [True]; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['dev'][0]['label'] = True; invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases'][' dev'] = bad['cases'].pop('dev'); invalid.append(bad)
        bad = copy.deepcopy(valid); bad['cases']['confirm-01'] = [{'tokens': [2], 'label': 2}]; invalid.append(bad)
        for manifest in invalid:
            with self.subTest(manifest=invalid.index(manifest)), self.assertRaises(ValueError):
                model.private_plan(manifest)

    def test_invalid_values(self):
        base, _ = model.plan()
        for config in ({**base, 'batch': True}, {**base, 'context': 3},
                       {**base, 'extra': 1}, {**base, 'engine': 'bogus'}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                model.measure(config, 'dev', 17)
        for split, seed in [('confirm-0', 17), ('confirm-01', 17), ('dev', True), ('dev', 18)]:
            with self.subTest(split=split, seed=seed), self.assertRaises(ValueError):
                model.measure(base, split, seed)
        with self.assertRaises(ValueError):
            model.plan(cuda=1)
        with self.assertRaises(ValueError):
            model.plan(rocm=1)


if __name__ == '__main__':
    unittest.main()
