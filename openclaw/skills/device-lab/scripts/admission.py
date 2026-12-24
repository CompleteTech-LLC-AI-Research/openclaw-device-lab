"""Record and verify the difference between inventory, admission and execution."""
import time
from core import require, canonical
import routing


def engine(config):
    return routing.backend(config.get('engine', 'gguf'))


def _validate_index(index, requested):
    require(index is None or (type(index) is int and 0 <= index < 64 and requested),
            'invalid_device_index')


def prepare(base, space, mode, index, *, run, emit, deadline, build, state):
    """Planning has no runtime side effects. Only an authorized run supplies run()."""
    _, _, preview = routing.choose(base, space, mode)
    requested = preview['probe_backends']
    _validate_index(index, requested)
    probes = {}
    if run is not None:
        for name in requested:
            emit('probe_begin', dict(backend=name, device_index=index))
            remaining = deadline - time.monotonic_ns()
            require(remaining > 0, 'probe_deadline')
            raw = run(dict(kind='probe', backend=name, device_index=index, build=build,
                           controls=state), min(15, remaining / 1_000_000_000))
            never_started = (raw.get('started') is False and
                             raw.get('error') == 'unsupported_visibility')
            require(never_started or raw.get('restored') is True, 'probe_quarantine')
            evidence = {'error': raw['error']} if 'error' in raw else raw['probe']
            probes[name] = evidence
            emit('probe_end', dict(backend=name, observation=evidence,
                                  elapsed_ns=raw['elapsed_ns'], started=not never_started))
    initial, filtered, decision = routing.choose(base, space, mode,
                                                 probes if run is not None else None)
    # Only engine alternatives are filtered. Preserve the original set for replay.
    return initial, filtered, dict(selection=decision, probes=probes, device_index=index,
                                   initial_engine=base.get('engine'),
                                   engine_options=space.get('engine'))


def validate_route(header, records, events):
    route, plan = header['route'], header['plan']
    base, space = dict(plan['base']), dict(plan['space'])
    if route['initial_engine'] is not None:
        base['engine'] = route['initial_engine']
        space['engine'] = route['engine_options']
    decision = route['selection']
    initial, allowed, check = routing.choose(base, space, decision['mode'], route['probes'])
    index = route['device_index']
    _validate_index(index, check['probe_backends'])
    require(canonical([initial, allowed, check]) ==
            canonical([plan['base'], plan['space'], decision]), 'routing_mismatch')
    require(len(records) == 2 * len(check['probe_backends']), 'missing_probe')
    for i, name in enumerate(check['probe_backends']):
        before, after = records[i * 2:i * 2 + 2]
        refused = route['probes'][name] == {'error': 'unsupported_visibility'}
        require(before[0] == 'probe_begin' and
                canonical(before[1]) == canonical(dict(backend=name, device_index=index))
                and after[0] == 'probe_end' and after[1]['backend'] == name
                and canonical(after[1]['observation']) == canonical(route['probes'][name])
                and type(after[1]['elapsed_ns']) is int and after[1]['elapsed_ns'] > 0
                and after[1]['started'] is (not refused), 'probe_mismatch')
    for event in events:
        if event['kind'] != 'after' or event['status'] != 'ok':
            continue
        target = engine(event['config'])
        require(target in check['permitted_backends'], 'unauthorized_backend')
        proof = event['result']['details']
        require(proof['executed_backend'] == target, 'backend_mismatch')
        if target != 'cpu':
            expected = route['probes'][target]['device_key']
            require(expected == proof['device_key'], 'device_mismatch')
            validate_dispatch(event['config'], proof, event['result']['total'])


def validate_dispatch(config, details, total):
    name = config['engine']
    if name == 'onnxruntime-cuda':
        dispatch = details['dispatch']
        require(type(total) is int and total > 0 and
                type(details['cases']) is int and details['cases'] == total and
                dispatch['dispatch_verified'] is True and dispatch['instrumented'] is True and
                dispatch['backend'] == 'CUDAExecutionProvider' and
                type(dispatch['inference_runs']) is int and
                dispatch['inference_runs'] == details['cases'] and
                type(dispatch['cuda_node_events']) is int and
                dispatch['cuda_node_events'] >= details['cases'], 'missing_dispatch')
    else:
        require(details['kernel_backend'] == engine(config) and
                details['kernel_variant'] == name and
                type(details['kernel_dispatches']) is int and details['kernel_dispatches'] > 0 and
                details['kernel_synchronized'] is True and
                details['kernel_parity_verified'] is True, 'missing_dispatch')
