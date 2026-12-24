"""Offline routing tests; no device discovery or runtime initialization."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import routing


R = 768 * 1024 * 1024


def probe(name, free=2 * R):
    return {'backend': name, 'device_key': 'a' * 64, 'free_bytes': free,
            'total_bytes': 4 * R, 'reserve_bytes': R}


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.base = {'engine': 'dense', 'batch': 1}
        self.space = {'engine': ['dense', 'sparse', 'cuda-64', 'cuda-128',
                                 'rocm-64', 'rocm-128'], 'batch': [1, 32]}

    def test_exact_engine_mapping(self):
        for engine in ('dense', 'sparse', 'onnxruntime', 'openvino', 'gguf'):
            self.assertEqual(routing.backend(engine), 'cpu')
        for engine in ('cuda-64', 'cuda-128', 'onnxruntime-cuda'):
            self.assertEqual(routing.backend(engine), 'cuda')
        for engine in ('rocm-64', 'rocm-128'):
            self.assertEqual(routing.backend(engine), 'rocm')
        for engine in ('CUDA', '', None, 1):
            with self.assertRaisesRegex(routing.RoutingError, '^unsupported_engine$'):
                routing.backend(engine)

    def test_cpu_plan_does_not_mention_gpu_and_does_not_mutate(self):
        before = copy.deepcopy((self.base, self.space))
        base, space, selection = routing.choose(self.base, self.space)
        self.assertEqual(space['engine'], ['dense', 'sparse'])
        self.assertEqual(selection, {'mode': 'cpu', 'provisional': False,
                                    'selected_baseline_backend': 'cpu',
                                    'permitted_backends': ['cpu'], 'reasons': {},
                                    'probe_backends': []})
        self.assertEqual((self.base, self.space), before)
        base['batch'] = 32
        self.assertEqual(self.base['batch'], 1)

    def test_plan_is_provisional_and_gpu_candidates_first(self):
        base, space, selection = routing.choose(self.base, self.space, 'auto')
        self.assertEqual(base['engine'], 'dense')
        self.assertEqual(space['engine'], ['dense', 'cuda-64', 'cuda-128',
                                           'rocm-64', 'rocm-128', 'sparse'])
        self.assertEqual(selection['probe_backends'], ['cuda', 'rocm'])
        self.assertEqual(selection['reasons'], {'cuda': 'planned', 'rocm': 'planned'})
        self.assertTrue(selection['provisional'])
        _, space, sel = routing.choose(self.base, self.space, 'auto-cuda')
        self.assertEqual(sel['probe_backends'], ['cuda'])
        self.assertNotIn('rocm-64', space['engine'])

    def test_runtime_filters_unavailable_without_promotion(self):
        base, space, sel = routing.choose(self.base, self.space, 'auto',
                                         {'cuda': probe('cuda'), 'rocm': {'error': 'device_busy'}})
        self.assertEqual(base['engine'], 'dense')
        self.assertEqual(space['engine'], ['dense', 'cuda-64', 'cuda-128', 'sparse'])
        self.assertEqual(sel['reasons'], {'cuda': 'eligible', 'rocm': 'device_busy'})
        self.assertEqual(sel['permitted_backends'], ['cpu', 'cuda'])
        self.assertFalse(sel['provisional'])
        _, space, sel = routing.choose(self.base, self.space, 'auto-cuda', {'cuda': probe('cuda', R-1)})
        self.assertEqual(space['engine'], ['dense', 'sparse'])
        self.assertEqual(sel['reasons']['cuda'], 'insufficient_memory')

    def test_error_is_never_admission(self):
        for code in ('eligible', 'planned'):
            with self.assertRaisesRegex(routing.RoutingError, '^invalid_probe$'):
                routing.choose(self.base, self.space, 'cuda', {'cuda': {'error': code}})

    def test_pinned_baseline_and_failure(self):
        base, space, sel = routing.choose(self.base, self.space, 'rocm', {'rocm': probe('rocm')})
        self.assertEqual(base['engine'], 'rocm-64')
        self.assertEqual(space['engine'], ['rocm-64', 'rocm-128'])
        self.assertEqual(sel['selected_baseline_backend'], 'rocm')
        with self.assertRaisesRegex(routing.RoutingError, '^device_busy$'):
            routing.choose(self.base, self.space, 'cuda', {'cuda': {'error': 'device_busy'}})
        with self.assertRaisesRegex(routing.RoutingError, '^backend_unsupported$'):
            routing.choose({'variant': 'q'}, {'variant': ['q']}, 'cuda')

    def test_engine_less_cpu_profile(self):
        base, space = {'variant': 'q'}, {'variant': ['q']}
        result = routing.choose(base, space, 'auto', {})
        self.assertEqual(result[:2], (base, space))
        self.assertEqual(result[2]['probe_backends'], [])
        self.assertEqual(result[2]['selected_baseline_backend'], 'cpu')

    def test_partial_and_malformed_probes_fail_closed(self):
        invalids = [None, {}, {'cuda': probe('cuda')},
                    {'cuda': probe('cuda'), 'rocm': {'error': 'bad details'}},
                    {'cuda': probe('cuda'), 'rocm': {'error': 'device_busy', 'extra': 1}},
                    {'cuda': probe('rocm'), 'rocm': probe('rocm')},
                    {'cuda': {**probe('cuda'), 'device_key': 'A' * 64}, 'rocm': probe('rocm')},
                    {'cuda': {**probe('cuda'), 'free_bytes': True}, 'rocm': probe('rocm')},
                    {'cuda': {**probe('cuda'), 'reserve_bytes': R - 1}, 'rocm': probe('rocm')},
                    {'cuda': {**probe('cuda'), 'free_bytes': 5 * R}, 'rocm': probe('rocm')}]
        for value in invalids[1:]:
            with self.subTest(value=value), self.assertRaises(routing.RoutingError):
                routing.choose(self.base, self.space, 'auto', value)

    def test_bad_plans_and_modes(self):
        with self.assertRaisesRegex(routing.RoutingError, '^invalid_mode$'):
            routing.choose(self.base, self.space, 'gpu')
        with self.assertRaises(routing.RoutingError):
            routing.choose({'engine': 'dense'}, {'engine': ['dense', 'other']})
        with self.assertRaisesRegex(routing.RoutingError, '^invalid_baseline$'):
            routing.choose({'engine': 'cuda-64'}, {'engine': ['cuda-64']}, 'cuda')


if __name__ == '__main__':
    unittest.main()
