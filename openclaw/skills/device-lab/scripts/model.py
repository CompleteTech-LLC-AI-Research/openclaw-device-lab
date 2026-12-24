"""Deterministic, generated-data integer text classification workload.

No external data, model downloads, hardware discovery, or persistent state are used.
"""
from collections import Counter
from hashlib import sha256
import json
import re
from random import Random

FEATURES = 1024
CLASSES = 4
CASES = 256
SEEDS = (17, 29, 43, 101)


def plan(*, cuda=False, rocm=False):
    if type(cuda) is not bool or type(rocm) is not bool:
        raise ValueError('cuda and rocm must be bools')
    engines = (['dense', 'sparse'] + (['cuda-64', 'cuda-128'] if cuda else [])
               + (['rocm-64', 'rocm-128'] if rocm else []))
    base = {'engine': 'dense', 'precision': 'i16', 'context': 32,
            'memory': 'stream', 'batch': 32}
    return base, {'engine': engines, 'precision': ['i16', 'int8', 'int4'],
                  'context': [16, 32, 64], 'memory': ['stream', 'cached'],
                  'batch': [1, 32]}


def _validate(config, split, seed):
    if type(config) is not dict:
        raise ValueError('config must be a dict')
    base, axes = plan(cuda=True, rocm=True)
    if set(config) != set(base):
        raise ValueError('config keys must match the plan')
    for key, choices in axes.items():
        if type(config[key]) is not type(base[key]) or config[key] not in choices:
            raise ValueError('invalid ' + key)
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError('invalid seed')
    if type(split) is not str or not (split in ('baseline', 'dev') or
                                      re.fullmatch(r'confirm-[1-9][0-9]*', split)):
        raise ValueError('invalid split')


def _train():
    """Count class-specific occurrences against other classes in balanced examples."""
    counts = [[0] * FEATURES for _ in range(CLASSES)]
    rng = Random(90125)
    # Noise is deliberately balanced across classes; signal distributions differ.
    for _ in range(64):
        noise = rng.sample(range(32, FEATURES), 12)
        for label in range(CLASSES):
            tokens = list(range(label * 8, label * 8 + 8)) + noise
            for token in tokens:
                counts[label][token] += 1
    return [[max(-7, min(7, 3 * counts[c][f] - sum(counts[k][f] for k in range(CLASSES) if k != c)))
             for f in range(FEATURES)] for c in range(CLASSES)]


def _pack(weights, precision):
    flat = [v for row in weights for v in row]
    if precision == 'i16':
        return b''.join(v.to_bytes(2, 'little', signed=True) for v in flat)
    if precision == 'int8':
        return bytes(v & 255 for v in flat)
    if precision == 'int4':
        return bytes((flat[i] & 15) | ((flat[i + 1] & 15) << 4)
                     for i in range(0, len(flat), 2))
    raise ValueError('invalid precision')


def _unpack(data, precision):
    if precision == 'i16':
        flat = [int.from_bytes(data[i:i + 2], 'little', signed=True)
                for i in range(0, len(data), 2)]
    elif precision == 'int8':
        flat = [v if v < 128 else v - 256 for v in data]
    elif precision == 'int4':
        flat = [n if n < 8 else n - 16 for v in data for n in (v & 15, v >> 4)]
    else:
        raise ValueError('invalid precision')
    if len(flat) != CLASSES * FEATURES:
        raise ValueError('invalid packed size')
    return [flat[i:i + FEATURES] for i in range(0, len(flat), FEATURES)]


def _cases(split, seed):
    # Split namespaces are independently seeded and the OOV IDs make cases disjoint.
    material = ('device-lab-model-v1:' + split + ':' + str(seed)).encode()
    rng = Random(int.from_bytes(sha256(material).digest(), 'big'))
    cases = []
    templates = []
    for i in range(32):
        label = i % CLASSES
        # The first four tokens are independent required facts, always inside a
        # supported window. The remaining context is generated distractor text.
        signals = rng.sample(range(label * 8, label * 8 + 8), 4)
        noise = [rng.randrange(32, FEATURES) for _ in range(60)]
        words = ['t' + str(n) for n in signals + noise]
        templates.append((words, label))
    for i in range(CASES):
        words, label = templates[i % len(templates)]
        identifier = 'case-' + split + '-' + str(seed) + '-' + str(i)
        cases.append({'text': ' '.join([*words, identifier]), 'label': label})
    return cases


def _features(text, context):
    words = text.split()
    if len(words) < 4 or context < 4:
        raise ValueError('context truncates required facts')
    counts = Counter()
    for word in words[:context]:
        if word.startswith('t') and word[1:].isdigit():
            index = int(word[1:])
            if 0 <= index < FEATURES:
                counts[index] += 1
    return counts


def _private_manifest(manifest):
    """Validate the complete operator model and every supplied cohort."""
    if type(manifest) is not dict or set(manifest) != {'schema', 'weights', 'cases'}:
        raise ValueError('invalid manifest keys')
    if manifest['schema'] != 'device-lab/linear/1':
        raise ValueError('invalid schema')
    weights = manifest['weights']
    if type(weights) is not list or len(weights) != CLASSES:
        raise ValueError('invalid weights')
    seen_rows = set()
    for row in weights:
        if (type(row) is not list or len(row) != FEATURES or
                any(type(v) is not int or not -7 <= v <= 7 for v in row) or not any(row)):
            raise ValueError('invalid weight row')
        key = tuple(row)
        if key in seen_rows:
            raise ValueError('aliased weight row')
        seen_rows.add(key)
    groups = manifest['cases']
    if type(groups) is not dict or not {'baseline', 'dev'} <= set(groups):
        raise ValueError('invalid cases')
    seen = set()
    for split, cases in groups.items():
        if type(split) is not str or not (split in ('baseline', 'dev') or
                                          re.fullmatch(r'confirm-[1-9][0-9]*', split)):
            raise ValueError('invalid case split')
        if type(cases) is not list or not cases:
            raise ValueError('invalid case group')
        for case in cases:
            if type(case) is not dict or set(case) != {'tokens', 'label'}:
                raise ValueError('invalid case')
            tokens, label = case['tokens'], case['label']
            if (type(tokens) is not list or not 1 <= len(tokens) <= 64 or
                    any(type(v) is not int or not 0 <= v < FEATURES for v in tokens) or
                    type(label) is not int or not 0 <= label < CLASSES):
                raise ValueError('invalid case values')
            key = tuple(sorted(tokens))
            if key in seen:
                raise ValueError('duplicate case sequence')
            seen.add(key)
    return weights, groups


def private_plan(manifest, *, cuda=False, rocm=False):
    _private_manifest(manifest)
    base, axes = plan(cuda=cuda, rocm=rocm)
    base['context'] = 64
    # Distinct supplied sequences make the feature cache incapable of a hit.
    axes['context'] = [64]
    axes['memory'] = ['stream']
    return base, axes


def measure(config, split, seed):
    _validate(config, split, seed)
    cases = _cases(split, seed)
    digest = sha256(json.dumps(cases, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return _run(_train(), cases, config, digest, private=False)


def private_measure(manifest, config, split, seed):
    weights, groups = _private_manifest(manifest)
    _validate(config, split, seed)
    if config['context'] != 64 or config['memory'] != 'stream':
        raise ValueError('invalid operator configuration')
    if split not in groups:
        raise ValueError('missing case split')
    cases = groups[split]
    digest = sha256(json.dumps(cases, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return _run(weights, cases, config, digest, private=True)


def _run(weights, cases, config, digest, *, private):
    packed = _pack(weights, config['precision'])
    decoded = _unpack(packed, config['precision'])
    if decoded != weights:
        raise ValueError('quantization changed the trained weights')
    cache = {}
    rows = []
    cache_hits = 0
    for case in cases:
        if private:
            # Every token is scored; context is an upper bound, not padding.
            if len(case['tokens']) > config['context']:
                raise ValueError('context truncates supplied tokens')
            key = tuple(case['tokens'])
        else:
            key = ' '.join(case['text'].split()[:config['context']])
        if config['memory'] == 'cached' and key in cache:
            features = cache[key]
            cache_hits += 1
        else:
            features = Counter(key) if private else _features(case['text'], config['context'])
            if config['memory'] == 'cached':
                cache[key] = features
        rows.append(features)
    scores = []
    kernel_details = {}
    for start in range(0, len(rows), config['batch']):
        batch = rows[start:start + config['batch']]
        if config['engine'] == 'sparse':
            scores.extend([[sum(weight[index] * value for index, value in row.items())
                            for weight in decoded] for row in batch])
        else:
            dense = [[row.get(i, 0) for i in range(FEATURES)] for row in batch]
            if config['engine'] == 'dense':
                scores.extend([[sum(a * b for a, b in zip(weight, row)) for weight in decoded]
                               for row in dense])
            else:
                import kernels
                result, details = kernels.score(decoded, dense, config['engine'])
                if type(result) is not list or len(result) != len(batch) or any(
                    type(row) is not list or len(row) != CLASSES or
                    any(type(v) is not int for v in row) for row in result):
                    raise ValueError('invalid kernel output')
                if type(details) is not dict or any(type(k) is not str or type(v) not in (str, int, bool)
                                                    for k, v in details.items()):
                    raise ValueError('invalid kernel details')
                backend, block = config['engine'].split('-')
                expected = {'backend': backend, 'variant': config['engine'],
                            'synchronized': True, 'block_size': int(block),
                            'parity_verified': True}
                if any(details.get(k) != v or type(details.get(k)) is not type(v)
                       for k, v in expected.items()):
                    raise ValueError('unverified kernel')
                required = ('dispatches', 'elapsed_ns', 'free_bytes_before',
                            'total_bytes', 'workspace_bytes', 'reserve_bytes')
                if any(type(details.get(k)) is not int or details[k] < 0 for k in required):
                    raise ValueError('invalid kernel accounting')
                if details['dispatches'] != 1:
                    raise ValueError('invalid kernel dispatches')
                if (details['reserve_bytes'] < 768 * 1024 * 1024 or
                        details['free_bytes_before'] < details['reserve_bytes'] + details['workspace_bytes'] or
                        details['total_bytes'] < details['free_bytes_before']):
                    raise ValueError('invalid kernel reserve')
                if not kernel_details:
                    kernel_details = dict(details)
                else:
                    stable = (*expected, 'total_bytes', 'reserve_bytes')
                    if any(kernel_details[k] != details[k] for k in stable):
                        raise ValueError('inconsistent kernel details')
                    kernel_details['dispatches'] += details['dispatches']
                    kernel_details['elapsed_ns'] += details['elapsed_ns']
                    kernel_details['free_bytes_before'] = min(kernel_details['free_bytes_before'], details['free_bytes_before'])
                    kernel_details['workspace_bytes'] = max(kernel_details['workspace_bytes'], details['workspace_bytes'])
                scores.extend(result)
    correct = sum(max(range(CLASSES), key=lambda c: row[c]) == case['label']
                  for row, case in zip(scores, cases))
    details = {'features': FEATURES, 'classes': CLASSES, 'packed_bytes': len(packed),
               'quantization_verified': True, 'memory': config['memory'],
               'cache_entries': len(cache), 'cache_hits': cache_hits,
               'batch': config['batch'], 'context': config['context'],
               'engine': config['engine']}
    details.update({'kernel_' + k: v for k, v in kernel_details.items()})
    return {'correct': correct, 'total': len(cases), 'effective': dict(config),
            'case_digest': digest, 'details': details}
