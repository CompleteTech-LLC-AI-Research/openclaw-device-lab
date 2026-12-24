"""Pure, closed backend routing for an already validated workload plan.

A probe is evidence of admission, never a performance measurement or a promotion.
The caller is responsible for collecting probes in isolated workers and rechecking
admission during execution.
"""
import copy
import re


class RoutingError(ValueError):
    """A fixed, non-sensitive routing failure code."""


_ENGINES = {
    'dense': 'cpu', 'sparse': 'cpu', 'onnxruntime': 'cpu',
    'openvino': 'cpu', 'gguf': 'cpu', 'cuda-64': 'cuda',
    'cuda-128': 'cuda', 'rocm-64': 'rocm', 'rocm-128': 'rocm',
    'onnxruntime-cuda': 'cuda',
}
_RESERVE = 768 * 1024 * 1024
_MAX_INT = 2**63 - 1
_MODES = {'cpu', 'auto', 'auto-cuda', 'cuda', 'rocm'}


def backend(engine):
    if type(engine) is not str or engine not in _ENGINES:
        raise RoutingError('unsupported_engine')
    return _ENGINES[engine]


def _probe(name, result):
    if type(result) is not dict:
        raise RoutingError('invalid_probe')
    if set(result) == {'error'}:
        error = result['error']
        if (type(error) is not str or error in ('eligible', 'planned') or
                not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', error)):
            raise RoutingError('invalid_probe')
        return error
    if set(result) != {'backend', 'device_key', 'free_bytes', 'total_bytes', 'reserve_bytes'}:
        raise RoutingError('invalid_probe')
    if (result['backend'] != name or type(result['backend']) is not str or
            type(result['device_key']) is not str or
            re.fullmatch(r'[0-9a-f]{64}', result['device_key']) is None):
        raise RoutingError('invalid_probe')
    for key in ('free_bytes', 'total_bytes', 'reserve_bytes'):
        if type(result[key]) is not int or not 0 <= result[key] <= _MAX_INT:
            raise RoutingError('invalid_probe')
    if (result['total_bytes'] == 0 or result['free_bytes'] > result['total_bytes'] or
            result['reserve_bytes'] < _RESERVE):
        raise RoutingError('invalid_probe')
    if result['free_bytes'] < result['reserve_bytes']:
        return 'insufficient_memory'
    return 'eligible'


def choose(base, space, mode='cpu', probes=None):
    """Filter a plan using explicit policy and complete, worker-supplied probes.

    `probes=None` produces a provisional plan, not evidence of runtime support.
    When supplied, probes must cover exactly the required GPU backends. The
    returned selection is suitable for recording alongside the filtered plan.
    """
    if type(mode) is not str or mode not in _MODES:
        raise RoutingError('invalid_mode')
    if (type(base) is not dict or type(space) is not dict or
            set(base) != set(space)):
        raise RoutingError('invalid_plan')
    new_base, new_space = copy.deepcopy(base), copy.deepcopy(space)
    if 'engine' not in base:
        if mode in ('cuda', 'rocm'):
            raise RoutingError('backend_unsupported')
        candidates = []
        engines = None
    else:
        engines = space['engine']
        if (type(engines) is not list or not engines or
                any(type(x) is not str for x in engines) or
                len(set(engines)) != len(engines) or base['engine'] not in engines):
            raise RoutingError('invalid_plan')
        for engine in engines:
            backend(engine)
        if backend(base['engine']) != 'cpu':
            raise RoutingError('invalid_baseline')
        candidates = [b for b in ('cuda', 'rocm') if any(backend(x) == b for x in engines)]
    allowed_gpu = {'cpu': (), 'auto': ('cuda', 'rocm'), 'auto-cuda': ('cuda',),
                   'cuda': ('cuda',), 'rocm': ('rocm',)}[mode]
    required = [b for b in allowed_gpu if b in candidates]
    if mode in ('cuda', 'rocm') and mode not in required:
        raise RoutingError('backend_unsupported')
    reasons = {}
    if probes is not None:
        if type(probes) is not dict or set(probes) != set(required):
            raise RoutingError('invalid_probes')
        for b in required:
            reasons[b] = _probe(b, probes[b])
    else:
        reasons = {b: 'planned' for b in required}
    if mode in ('cuda', 'rocm') and reasons[mode] not in ('eligible', 'planned'):
        raise RoutingError(reasons[mode])
    admitted = [b for b in required if reasons[b] in ('eligible', 'planned')]
    permitted = admitted if mode in ('cuda', 'rocm') else ['cpu', *admitted]
    if engines is not None:
        # Baseline remains CPU for auto; prioritize GPU candidates in search.
        filtered = [x for x in engines if backend(x) in permitted]
        if mode in ('cuda', 'rocm'):
            new_base['engine'] = filtered[0]
            new_space['engine'] = filtered
        else:
            baseline = new_base['engine']
            new_space['engine'] = ([baseline] + [x for x in filtered if backend(x) != 'cpu'] +
                                   [x for x in filtered if backend(x) == 'cpu' and x != baseline])
    selected = backend(new_base['engine']) if engines is not None else 'cpu'
    return new_base, new_space, {
        'mode': mode, 'provisional': probes is None and bool(required),
        'selected_baseline_backend': selected, 'permitted_backends': permitted,
        'reasons': reasons, 'probe_backends': required,
    }
