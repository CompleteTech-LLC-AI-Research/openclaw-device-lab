"""Deterministic offline kernel admission and dispatch tests; never open a GPU."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import kernels


class Fake:
    verified = True
    visible_devices = 1
    name = 'cuda'

    def __init__(self, free=2 * kernels.RESERVE_BYTES):
        self.free = free
        self.calls = []

    def memory_info(self):
        return self.free, 2 * kernels.RESERVE_BYTES

    def execute(self, weights, inputs, block_size, workspace):
        self.calls.append((weights, inputs, block_size, workspace))
        result = [[sum(a * b for a, b in zip(row, weight)) for weight in weights] for row in inputs]
        return result, {'dispatches': 1, 'synchronized': True, 'block_size': block_size}


class KernelTests(unittest.TestCase):
    def test_variants_dispatch_and_exact_results(self):
        weights = [[2, -1, 0], [0, 0, 0], [-1, 1, 2]]
        inputs = [[3, 5, -2], [-7, 8, 3]]
        for variant, block in [('cuda-64', 64), ('cuda-128', 128)]:
            backend = Fake()
            result, details = kernels.score(weights, inputs, variant, backend=backend)
            self.assertEqual(result, [[1, 0, -2], [-22, 0, 21]])
            self.assertEqual(len(backend.calls), 1)
            self.assertEqual((backend.calls[0][2], details['block_size']), (block, block))
            self.assertEqual(details['dispatches'], 1)
            self.assertIs(details['synchronized'], True)
            self.assertIs(details['parity_verified'], True)
            json.dumps(details, allow_nan=False)

    def test_odd_shapes_and_signed_boundary(self):
        for weights, inputs, expected in [([[1]], [[-2147483648]], [[-2147483648]]),
                                          ([[1], [-1], [0]], [[3], [-4]], [[3, -3, 0], [-4, 4, 0]])]:
            self.assertEqual(kernels.score(weights, inputs, 'cuda-64', backend=Fake())[0], expected)

    def test_bad_input_denied_without_backend_work(self):
        for weights, inputs, variant in [([], [[1]], 'cuda-64'), ([[1]], [], 'cuda-64'),
                                         ([[1], [1, 2]], [[1]], 'cuda-64'),
                                         ([[1]], [[1, 2]], 'cuda-64'),
                                         ([[True]], [[1]], 'cuda-64'),
                                         ([[2**31]], [[1]], 'cuda-64'),
                                         ([[2**30]], [[2]], 'cuda-64'),
                                         ([[1]], [[1]], 'other')]:
            backend = Fake()
            with self.subTest(weights=weights, inputs=inputs, variant=variant):
                with self.assertRaises(kernels.KernelError):
                    kernels.score(weights, inputs, variant, backend=backend)
                self.assertEqual(backend.calls, [])

    def test_admission_and_headroom_boundary(self):
        workspace = 12
        for free, allowed in [(kernels.RESERVE_BYTES + workspace - 1, False),
                              (kernels.RESERVE_BYTES + workspace, True)]:
            b = Fake(free)
            if allowed:
                kernels.score([[1]], [[1]], 'cuda-64', backend=b)
            else:
                with self.assertRaisesRegex(kernels.KernelError, '^insufficient_memory$'):
                    kernels.score([[1]], [[1]], 'cuda-64', backend=b)
            self.assertEqual(len(b.calls), int(allowed))
        for field, value in [('verified', False), ('visible_devices', 0), ('visible_devices', 2),
                             ('visible_devices', True), ('name', 'cpu')]:
            b = Fake(); setattr(b, field, value)
            with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                kernels.score([[1]], [[1]], 'cuda-64', backend=b)
            self.assertEqual(b.calls, [])
        for memory in [(True, 10), (-1, 10), (11, 10), (1, 0)]:
            b = Fake(); b.memory_info = lambda: memory
            with self.assertRaisesRegex(kernels.KernelError, '^invalid_memory_info$'):
                kernels.score([[1]], [[1]], 'cuda-64', backend=b)
            self.assertEqual(b.calls, [])

    def test_failure_and_false_proof_never_produce_results(self):
        class Broken(Fake):
            def execute(self, *args):
                raise RuntimeError('private data')
        with self.assertRaisesRegex(kernels.KernelError, '^cuda_execution_failed$'):
            kernels.score([[1]], [[1]], 'cuda-64', backend=Broken())
        for output in [([[2]], {'dispatches': 1, 'synchronized': True, 'block_size': 64}),
                       ([[1]], {'dispatches': 0, 'synchronized': True, 'block_size': 64}),
                       ([[1]], {'dispatches': 1, 'synchronized': False, 'block_size': 64}),
                       ([[True]], {'dispatches': 1, 'synchronized': True, 'block_size': 64})]:
            b = Fake(); b.execute = lambda *args: output
            with self.assertRaises(kernels.KernelError):
                kernels.score([[1]], [[1]], 'cuda-64', backend=b)


if __name__ == '__main__':
    unittest.main()
