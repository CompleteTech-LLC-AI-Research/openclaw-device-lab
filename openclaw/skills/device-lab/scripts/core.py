"""Portable P15 wire, P18 useful rate and offline per-case grading primitives.

These comparisons are not independent confirmation, evidence pins or grants.
The private build receipt maps each verbatim definition to its signed input.
"""
from fractions import Fraction
from hashlib import sha256
import json


class Invalid(ValueError):
    """Not a valid event, transition, or canonical value."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def canonical(value):
    """Wire bytes: strict JSON values, integer numbers only, no final newline."""
    def check(v, depth):
        require(depth <= 24, 'too deeply nested')
        if type(v) is dict:
            for k, item in v.items():
                require(type(k) is str, 'non-string key')
                check(item, depth + 1)
        elif type(v) is list:
            for item in v:
                check(item, depth + 1)
        elif type(v) is int:
            # Wire fields remain 64-bit; an exact derived rate needs up to 100 bits.
            require(-(2**63) <= v < 2**128, 'out of range')
        else:
            require(v is None or type(v) in (str, bool), 'non-wire value')
    check(value, 0)
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def digest(value):
    return sha256(canonical(value)).hexdigest()


def _ratio(num, den):
    if not den:
        return None
    value = Fraction(num, den)
    return [value.numerator, value.denominator]


def vu_rate(verified, occupied_ns):
    return _ratio(60_000_000_000 * verified, occupied_ns)


def _latency(values):
    values = sorted(values)
    n = len(values)

    def rank(p):
        return values[(p * n + 99) // 100 - 1] if n else None

    return {'samples': n, 'p50_ns': rank(50), 'p95_ns': rank(95)}


def _grade(c, result):
    cases, samples = c['cases'], result['samples']
    if [r['input_sha256'] for r in samples] != [r['input_sha256'] for r in cases]:
        return None, ['input_manifest_mismatch']
    occupied, error = result['occupied_ns'], result['time_error_ns']
    latencies = [r['latency_ns'] for r in samples]
    if sum(latencies) > occupied or error >= occupied:
        return None, ['unreconciled_time']
    passed = [r['answer_sha256'] == case['expected_sha256'] for r, case in zip(samples, cases)]
    positive = sum(ok and case['positive'] for ok, case in zip(passed, cases))
    negative_failures = sum(not ok and not case['positive'] for ok, case in zip(passed, cases))
    issues = []
    if not all(passed):
        issues.append('quality_failed')
    if max(latencies) + error > c['max_latency_ns']:
        issues.append('latency_limit')
    if occupied + error > c['max_occupied_ns'] or result['peak_bytes'] > c['max_peak_bytes']:
        issues.append('resource_limit')
    return {'samples': len(cases), 'verified_positive': positive, 'negative_failures': negative_failures,
            'max_latency_ns': max(latencies), 'peak_bytes': result['peak_bytes'],
            'occupied_ns': occupied, 'time_error_ns': error, 'vu_per_min_ratio': vu_rate(positive, occupied),
            'rate_lower': vu_rate(positive, occupied + error), 'rate_upper': vu_rate(positive, occupied - error)}, issues


def decision(old, new):
    """One exploratory pair, never a persisted or confirmed selection."""
    if old['issues']:
        return {'choice': 'hold', 'reason': old['issues'][0]}
    if new['issues']:
        return {'choice': 'reject_candidate', 'reason': new['issues'][0]}
    if Fraction(*new['vu_per_min_ratio']) <= Fraction(*old['vu_per_min_ratio']):
        return {'choice': 'keep_scan', 'reason': 'no_useful_rate_gain'}
    if Fraction(*new['rate_lower']) <= Fraction(*old['rate_upper']):
        return {'choice': 'keep_scan', 'reason': 'gain_within_uncertainty'}
    return {'choice': 'exploratory_keep', 'reason': 'bounded_correct_work_gain'}
