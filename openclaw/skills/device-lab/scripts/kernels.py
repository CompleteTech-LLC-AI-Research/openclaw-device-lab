"""Opt-in exact integer matrix scoring on one CUDA device.

This module does not discover or initialize a GPU until score() is called
without an injected backend. An injected backend supports offline testing.
"""
import time

RESERVE_BYTES = 768 * 1024 * 1024
MAX_DIM = 4096
MAX_ELEMENTS = 1_048_576
MAX_MULTIPLIES = 2_000_000
INT32_MAX = 2**31 - 1


class KernelError(ValueError):
    """A safe, non-sensitive kernel admission or execution failure code."""


def _fail(code):
    raise KernelError(code)


def _matrix(value, *, allow_empty=False):
    if type(value) is not list or (not value and not allow_empty) or len(value) > MAX_DIM:
        _fail('invalid_shape')
    if not value:
        return 0
    if type(value[0]) is not list or not 0 < len(value[0]) <= MAX_DIM:
        _fail('invalid_shape')
    width = len(value[0])
    if len(value) * width > MAX_ELEMENTS:
        _fail('shape_limit')
    for row in value:
        if type(row) is not list or len(row) != width:
            _fail('invalid_shape')
        if any(type(x) is not int or x < -2**31 or x > INT32_MAX for x in row):
            _fail('invalid_value')
    return width


def _memory(backend, required):
    free, total = backend.memory_info()
    if (type(free) is not int or type(total) is not int or free < 0 or total <= 0
            or free > total):
        _fail('invalid_memory_info')
    if free < RESERVE_BYTES + required:
        _fail('insufficient_memory')
    return free, total


_SOURCE = r'''
extern "C" __global__ void exact_scores(const int *weights, const int *inputs,
                                           int *out, int rows, int classes, int features) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= rows * classes) return;
    int row = i / classes, cls = i % classes;
    long long sum = 0;
    for (int f = 0; f < features; ++f)
        sum += (long long)inputs[row * features + f] * weights[cls * features + f];
    out[i] = (int)sum;
}
'''


class _CuPyBackend:
    """Lazy, explicit CUDA adapter. No fallback and no device selection changes."""
    def __init__(self):
        try:
            import cupy as cp
            self.cp = cp
            self.visible_devices = cp.cuda.runtime.getDeviceCount()
            properties = cp.cuda.runtime.getDeviceProperties(0) if self.visible_devices == 1 else {}
            major = properties.get('major')
            self.verified = (self.visible_devices == 1 and cp.cuda.runtime.getDevice() == 0
                             and type(major) is int and major >= 3)
            self.name = 'cuda'
        except Exception:
            _fail('cuda_unavailable')

    def memory_info(self):
        return tuple(int(n) for n in self.cp.cuda.runtime.memGetInfo())

    def execute(self, weights, inputs, block_size, workspace):
        cp = self.cp
        n, classes, features = len(inputs), len(weights), len(weights[0])
        pool = cp.cuda.MemoryPool()
        w = x = out = None
        try:
            with cp.cuda.using_allocator(pool.malloc):
                # Recheck before each allocation and leave a conservative reserve.
                _memory(self, workspace)
                w = cp.asarray(weights, dtype=cp.int32)
                _memory(self, workspace - classes * features * 4)
                x = cp.asarray(inputs, dtype=cp.int32)
                _memory(self, n * classes * 4)
                out = cp.empty((n, classes), dtype=cp.int32)
                kernel = cp.RawKernel(_SOURCE, 'exact_scores')
                _memory(self, 0)
                kernel(((n * classes + block_size - 1) // block_size,), (block_size,),
                       (w, x, out, cp.int32(n), cp.int32(classes), cp.int32(features)))
                cp.cuda.get_current_stream().synchronize()
                _memory(self, 0)
                result = out.get().tolist()
            return result, {'dispatches': 1, 'synchronized': True, 'block_size': block_size}
        finally:
            del w, x, out
            pool.free_all_blocks()


def score(weights, inputs, variant, *, backend=None):
    """Return exact signed-int32 input × weight-transpose scores and JSON details.

    Only nonempty rectangular matrices are admitted. KernelError signals refusal
    or failure; no fallback, partial matrix, or timing claim is returned.
    """
    if variant not in ('cuda-64', 'cuda-128'):
        _fail('unsupported_variant')
    features = _matrix(weights)
    if _matrix(inputs) != features:
        _fail('shape_mismatch')
    rows, classes = len(inputs), len(weights)
    if rows * classes > MAX_ELEMENTS or rows * classes * features > MAX_MULTIPLIES:
        _fail('shape_limit')
    # Bound every int64 intermediate and ensure every output fits signed int32.
    # Compute the independent integer reference before device initialization.
    expected = []
    for row in inputs:
        result = []
        for weight in weights:
            products = [a * b for a, b in zip(row, weight)]
            value = sum(products)
            if sum(abs(p) for p in products) > 2**63 - 1 or not -2**31 <= value <= INT32_MAX:
                _fail('int32_overflow')
            result.append(value)
        expected.append(result)
    workspace = 4 * (rows * features + classes * features + rows * classes)
    block = 64 if variant == 'cuda-64' else 128
    try:
        adapter = backend if backend is not None else _CuPyBackend()
        if (getattr(adapter, 'verified', None) is not True
                or type(getattr(adapter, 'visible_devices', None)) is not int
                or adapter.visible_devices != 1 or getattr(adapter, 'name', None) != 'cuda'):
            _fail('unverified_device')
        free, total = _memory(adapter, workspace)
        start = time.monotonic_ns()
        actual, proof = adapter.execute(weights, inputs, block, workspace)
        elapsed = time.monotonic_ns() - start
        if (type(proof) is not dict or set(proof) != {'dispatches', 'synchronized', 'block_size'}
                or type(proof['dispatches']) is not int or proof['dispatches'] != 1
                or proof['synchronized'] is not True or type(proof['block_size']) is not int
                or proof['block_size'] != block):
            _fail('dispatch_unverified')
        if type(actual) is not list or len(actual) != rows:
            _fail('parity_failed')
        for got, wanted in zip(actual, expected):
            if (type(got) is not list or len(got) != classes
                    or any(type(v) is not int for v in got) or got != wanted):
                _fail('parity_failed')
        return actual, {'backend': 'cuda', 'variant': variant, 'dispatches': 1,
                        'synchronized': True, 'block_size': block, 'elapsed_ns': elapsed,
                        'free_bytes_before': free, 'total_bytes': total,
                        'workspace_bytes': workspace, 'reserve_bytes': RESERVE_BYTES,
                        'parity_verified': True}
    except KernelError:
        raise
    except Exception:
        _fail('cuda_execution_failed')
