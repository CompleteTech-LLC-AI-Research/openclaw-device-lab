"""Deterministic offline kernel admission and dispatch tests; never open a GPU."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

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


class FakeCuPy:
    """A CuPy-shaped recorder; never imports CuPy or communicates with a device."""
    class Int32(int):
        pass

    class Array:
        def __init__(self, data, events):
            self.data, self.events = data, events

        def get(self):
            self.events.append('get')
            return self

        def tolist(self):
            return self.data

    def __init__(self, *, low_after_sync=False, fail_at=None, hip=False, arch=b'gfx90a:sramecc+:xnack-'):
        self.events = []
        self.launch = None
        self.low_after_sync = low_after_sync
        self.fail_at = fail_at
        self.synced = False
        self.int32 = self.Int32
        runtime = SimpleNamespace(is_hip=hip, getDeviceCount=lambda: 1, getDevice=lambda: 0,
                                  getDeviceProperties=lambda device: {'major': 8, 'minor': 0,
                                                                         'name': b'Fake GPU', 'gcnArchName': arch},
                                  runtimeGetVersion=lambda: 12000, memGetInfo=self.memory_info)
        self.cuda = SimpleNamespace(runtime=runtime, MemoryPool=self.pool,
                                    using_allocator=self.using_allocator,
                                    get_current_stream=lambda: SimpleNamespace(synchronize=self.synchronize))

    def event(self, name):
        self.events.append(name)
        if self.fail_at == name:
            raise RuntimeError('fake failure')

    def memory_info(self):
        self.event('memory')
        free = kernels.RESERVE_BYTES - 1 if self.low_after_sync and self.synced else 2 * kernels.RESERVE_BYTES
        return free, 2 * kernels.RESERVE_BYTES

    def pool(self):
        self.event('pool')
        return SimpleNamespace(malloc=lambda *args: None,
                               free_all_blocks=lambda: self.event('free_pool'))

    @contextmanager
    def using_allocator(self, allocator):
        self.event('enter_allocator')
        try:
            yield
        finally:
            self.event('exit_allocator')

    def asarray(self, data, dtype):
        self.event('asarray')
        if dtype is not self.int32:
            raise AssertionError('wrong dtype')
        return self.Array(data, self.events)

    def empty(self, shape, dtype):
        self.event('empty')
        if dtype is not self.int32:
            raise AssertionError('wrong dtype')
        return self.Array([[None] * shape[1] for _ in range(shape[0])], self.events)

    def RawKernel(self, source, name):
        self.event('compile')
        if source != kernels._SOURCE or name != 'exact_scores':
            raise AssertionError('unexpected kernel')
        def launch(grid, block, args):
            self.event('launch')
            self.launch = (grid, block, args)
            weights, inputs, out, rows, classes, features = args
            if not all(type(x) is self.Int32 for x in (rows, classes, features)):
                raise AssertionError('kernel scalar ABI mismatch')
            out.data = [[sum(a*b for a, b in zip(row, weight)) for weight in weights.data]
                        for row in inputs.data]
        return launch

    def synchronize(self):
        self.event('sync')
        self.synced = True


class CuPyAdapterTests(unittest.TestCase):
    def test_default_adapter_launches_with_int32_scalars_and_synchronizes(self):
        for variant, block in [('cuda-64', 64), ('cuda-128', 128)]:
            fake = FakeCuPy()
            with self.subTest(variant=variant), patch.dict(sys.modules, {'cupy': fake}):
                result, details = kernels.score([[1, 2], [-1, 3]], [[4, 5], [2, -1]], variant)
            self.assertEqual(result, [[14, 11], [0, -5]])
            grid, actual_block, args = fake.launch
            self.assertEqual((grid, actual_block), ((1,), (block,)))
            self.assertEqual(tuple(args[3:]), (2, 2, 2))
            self.assertTrue(all(type(n) is fake.Int32 for n in args[3:]))
            self.assertEqual(details['dispatches'], 1)
            self.assertTrue(details['synchronized'])
            self.assertEqual(fake.events, ['memory', 'pool', 'enter_allocator', 'memory', 'asarray',
                                           'memory', 'asarray', 'memory', 'empty', 'compile',
                                           'memory', 'launch', 'sync', 'memory', 'get',
                                           'exit_allocator', 'free_pool'])

    def test_memory_loss_after_sync_refuses_result_and_releases_pool(self):
        fake = FakeCuPy(low_after_sync=True)
        with patch.dict(sys.modules, {'cupy': fake}), self.assertRaisesRegex(kernels.KernelError, '^insufficient_memory$'):
            kernels.score([[1]], [[1]], 'cuda-64')
        self.assertEqual(fake.events[-4:], ['sync', 'memory', 'exit_allocator', 'free_pool'])
        self.assertNotIn('get', fake.events)
        self.assertIsNotNone(fake.launch)

    def test_failure_releases_pool_and_never_returns_result(self):
        for stage in ('asarray', 'empty', 'compile', 'launch', 'sync', 'get'):
            fake = FakeCuPy(fail_at=stage)
            # Array.get records directly, so replace it for the readback failure case.
            if stage == 'get':
                def failing_get(array):
                    fake.event('get')
                get_patch = patch.object(FakeCuPy.Array, 'get', failing_get)
            else:
                get_patch = patch.object(FakeCuPy.Array, 'get', FakeCuPy.Array.get)
            with self.subTest(stage=stage), get_patch, patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^cuda_execution_failed$'):
                    kernels.score([[1]], [[1]], 'cuda-64')
            self.assertEqual(fake.events[-2:], ['exit_allocator', 'free_pool'])


class BackendProbeTests(unittest.TestCase):
    def test_probe_is_stable_and_never_dispatches(self):
        for name, hip in [('cuda', False), ('rocm', True)]:
            fake = FakeCuPy(hip=hip)
            with self.subTest(backend=name), patch.dict(sys.modules, {'cupy': fake}):
                a = kernels.probe(name, 16)
                b = kernels.probe(name, 16)
            self.assertEqual(a, b)
            self.assertEqual(set(a), {'backend', 'device_key', 'free_bytes', 'total_bytes', 'reserve_bytes'})
            self.assertEqual(a['backend'], name)
            self.assertRegex(a['device_key'], '^[0-9a-f]{64}$')
            self.assertEqual(fake.events, ['memory', 'memory'])
            json.dumps(a, allow_nan=False)

    def test_rocm_launch_and_backend_confusion_denied(self):
        for variant, block in [('rocm-64', 64), ('rocm-128', 128)]:
            fake = FakeCuPy(hip=True)
            with self.subTest(variant=variant), patch.dict(sys.modules, {'cupy': fake}):
                result, info = kernels.score([[1, -1]], [[3, 2]], variant)
            self.assertEqual(result, [[1]])
            self.assertEqual((info['backend'], info['block_size']), ('rocm', block))
            self.assertEqual(fake.launch[1], (block,))
            self.assertLess(fake.events.index('launch'), fake.events.index('sync'))
        for requested, hip in [('cuda', True), ('rocm', False)]:
            fake = FakeCuPy(hip=hip)
            with self.subTest(requested=requested), patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.probe(requested)
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.score([[1]], [[1]], requested + '-64')
            self.assertEqual(fake.events, [])
        b = Fake()
        with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
            kernels.score([[1]], [[1]], 'rocm-64', backend=b)
        self.assertEqual(b.calls, [])
        b.name = 'rocm'
        self.assertEqual(kernels.score([[1]], [[1]], 'rocm-64', backend=b)[1]['backend'], 'rocm')

    def test_arch_device_runtime_and_memory_refusals(self):
        for arch in (b'gfx', b'gfx90z', b'notgfx90a', b'', b'gfx90a' + b'x' * 130):
            fake = FakeCuPy(hip=True, arch=arch)
            with self.subTest(arch=arch), patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.probe('rocm')
                self.assertEqual(fake.events, [])
        for update in ({'getDeviceCount': lambda: 2}, {'getDevice': lambda: 1},
                       {'is_hip': 0}, {'runtimeGetVersion': lambda: 0}):
            fake = FakeCuPy()
            for key, value in update.items(): setattr(fake.cuda.runtime, key, value)
            with self.subTest(update=update), patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.probe('cuda')
                self.assertEqual(fake.events, [])
        fake = FakeCuPy()
        fake.cuda.runtime.memGetInfo = lambda: (kernels.RESERVE_BYTES + 11, 2 * kernels.RESERVE_BYTES)
        with patch.dict(sys.modules, {'cupy': fake}):
            self.assertEqual(kernels.probe('cuda', 11)['free_bytes'], kernels.RESERVE_BYTES + 11)
            with self.assertRaisesRegex(kernels.KernelError, '^insufficient_memory$'):
                kernels.probe('cuda', 12)
        for workspace in (-1, True, 2**63, '1'):
            with self.assertRaisesRegex(kernels.KernelError, '^invalid_workspace$'):
                kernels.probe('cuda', workspace)
        with self.assertRaisesRegex(kernels.KernelError, '^unsupported_backend$'):
            kernels.probe('cpu')

    def test_recognized_architecture_names_and_future_cuda(self):
        for arch in (b'gfx90a', b'gfx942', b'gfx1030', b'gfx1100', b'gfx1200'):
            fake = FakeCuPy(hip=True, arch=arch)
            with self.subTest(arch=arch), patch.dict(sys.modules, {'cupy': fake}):
                self.assertEqual(kernels.probe('rocm')['backend'], 'rocm')
                self.assertEqual(kernels.score([[1]], [[2]], 'rocm-64')[0], [[2]])
        fake = FakeCuPy()
        fake.cuda.runtime.getDeviceProperties = lambda _: {'major': 20, 'minor': 0, 'name': b'Future GPU'}
        with patch.dict(sys.modules, {'cupy': fake}):
            self.assertEqual(kernels.probe('cuda')['backend'], 'cuda')

    def test_wrong_runtime_refused_before_device_enumeration(self):
        for requested, hip in [('cuda', True), ('rocm', False)]:
            fake = FakeCuPy(hip=hip)
            def forbidden():
                self.fail('incompatible runtime enumerated devices')
            fake.cuda.runtime.getDeviceCount = forbidden
            with self.subTest(requested=requested), patch.dict(sys.modules, {'cupy': fake}):
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.probe(requested)
                with self.assertRaisesRegex(kernels.KernelError, '^unverified_device$'):
                    kernels.score([[1]], [[1]], requested + '-64')

    def test_fingerprint_changes_for_backend_or_model_without_exposing_metadata(self):
        a, b = FakeCuPy(), FakeCuPy(hip=True)
        with patch.dict(sys.modules, {'cupy': a}): cuda = kernels.probe('cuda')
        with patch.dict(sys.modules, {'cupy': b}): rocm = kernels.probe('rocm')
        self.assertNotEqual(cuda['device_key'], rocm['device_key'])
        self.assertNotIn('Fake GPU', json.dumps(cuda))
        a.cuda.runtime.getDeviceProperties = lambda device: {'major': 8, 'minor': 0, 'name': b'Other GPU'}
        with patch.dict(sys.modules, {'cupy': a}): changed = kernels.probe('cuda')
        self.assertNotEqual(cuda['device_key'], changed['device_key'])


if __name__ == '__main__':
    unittest.main()
