import importlib.util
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
                            'free_bytes_before': 10000 - len(calls), 'total_bytes': 20000,
                            'workspace_bytes': len(rows), 'reserve_bytes': 1000,
                            'parity_verified': True}
        base, _ = model.plan()
        config = {**base, 'engine': 'cuda-64', 'batch': 32}
        with patch.dict(sys.modules, {'kernels': SimpleNamespace(score=score)}):
            result = model.measure(config, 'confirm-1', 101)
        self.assertEqual(result['correct'], result['total'])
        self.assertEqual(result['details']['kernel_dispatches'], 8)
        self.assertEqual(result['details']['kernel_elapsed_ns'], sum(range(1, 9)))
        self.assertEqual(result['details']['kernel_free_bytes_before'], 9992)
        self.assertEqual(result['details']['kernel_workspace_bytes'], 32)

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


if __name__ == '__main__':
    unittest.main()
