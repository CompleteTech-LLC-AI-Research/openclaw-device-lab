"""Offline evidence comparison. No discovery, workload, journal write or grant.

verify(packet, *, pins=None) consumes a JSON value. Fixture comparisons are
simulations. Live comparison requires an independently provisioned, current
MeasurementPins snapshot; a hash or origin supplied in the packet is not trust.
See measurement/README.md for the wire contract and stock-interpreter CLI.
"""
from dataclasses import dataclass
from fractions import Fraction
import json
import re
import sys

from grading.metrics import vu_rate
from .schema import Invalid, ORIGINS, SHA, canonical, digest, require


PAIR = 'lab/inference-pair/1.0.0'
VERDICT = 'lab/inference-verdict/1.0.0'
LIMIT = 512 * 1024
# An understood adapter name is not evidence that the adapter works.
BACKENDS = frozenset(('cpu', 'cuda', 'rocm', 'metal', 'vulkan'))
MEASURED = ('measured_here', 'measured_elsewhere')
UNITS = {'time': 'ns', 'memory': 'byte', 'work': 'verified_positive'}


def _fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), 'invalid_fields')


def _sha(v):
    require(type(v) is str and re.fullmatch(SHA, v), 'invalid_sha256')


def _count(v, lo=1, hi=2**64-1):
    require(type(v) is int and lo <= v <= hi, 'invalid_counter')


def _backend(v):
    require(type(v) is str and re.fullmatch(r'[a-z][a-z0-9_-]{0,31}', v), 'invalid_backend')


def _list(v, lo, hi):
    require(type(v) is list and lo <= len(v) <= hi, 'invalid_list_size')


@dataclass(frozen=True, slots=True)
class MeasurementPins:
    """External host trust: authenticated origin, pre-candidate baseline and exact pair.

    Only supply these after independent verification of scope, freshness and
    captures. Never build trust from the input. No CLI option constructs pins.
    These are evidence pins, not restoration, confirmation or authority.
    """
    origin: str
    baseline_sha256: str
    pair_sha256: str

    def __post_init__(self):
        require(self.origin in MEASURED, 'invalid_pin_origin')
        _sha(self.baseline_sha256)
        _sha(self.pair_sha256)


def _contract(c):
    _fields(c, 'context_sha256 workload_sha256 model_sha256 rubric_sha256 seed units cases '
               'max_latency_ns max_occupied_ns max_peak_bytes max_batch')
    for key in ('context_sha256', 'workload_sha256', 'model_sha256', 'rubric_sha256'):
        _sha(c[key])
    _count(c['seed'], 0)
    require(c['units'] == UNITS, 'unsupported_units')
    for key in ('max_latency_ns', 'max_occupied_ns', 'max_peak_bytes'):
        _count(c[key])
    _count(c['max_batch'], 1, 64)
    cases = c['cases']
    _list(cases, 1, 256)
    for row in cases:
        _fields(row, 'input_sha256 expected_sha256 positive')
        _sha(row['input_sha256'])
        _sha(row['expected_sha256'])
        require(type(row['positive']) is bool, 'invalid_case_kind')
    require(cases[0]['positive'] and len({r['input_sha256'] for r in cases}) == len(cases),
            'invalid_case_manifest')


def _capability(cap):
    _fields(cap, 'machine_sha256 environment_sha256 contract_sha256 origin profiles')
    for key in ('machine_sha256', 'environment_sha256', 'contract_sha256'):
        _sha(cap[key])
    require(cap['origin'] in ORIGINS, 'invalid_origin')
    _list(cap['profiles'], 0, 64)
    by_setting = {}
    for p in cap['profiles']:
        _fields(p, 'backend batch target_sha256 runtime_sha256 probe_capture_sha256 probe_answer_sha256')
        _backend(p['backend'])
        _count(p['batch'], 1, 64)
        _sha(p['target_sha256'])
        _sha(p['runtime_sha256'])
        for key in ('probe_capture_sha256', 'probe_answer_sha256'):
            if p[key] is not None:
                _sha(p[key])
        setting = (p['backend'], p['batch'])
        require(setting not in by_setting, 'ambiguous_profile')
        by_setting[setting] = p
    return by_setting


def _run(run):
    _fields(run, 'origin outcome contract_sha256 capability_sha256 result')
    _sha(run['contract_sha256'])
    _sha(run['capability_sha256'])
    origin, outcome, result = (run[k] for k in ('origin', 'outcome', 'result'))
    require(origin in ORIGINS, 'invalid_origin')
    require(outcome in ('completed', 'reported', 'no_run', 'denied', 'failed', 'interrupted'),
            'invalid_outcome')
    if outcome in ('no_run', 'denied'):
        require(result is None and origin == 'unknown', 'fabricated_measurement')
    if result is None:
        return
    require(origin != 'unknown' and outcome in ('completed', 'reported'), 'unexpected_result')
    _fields(result, 'profile_sha256 capture_sha256 occupied_ns time_error_ns peak_bytes samples')
    _sha(result['profile_sha256'])
    _sha(result['capture_sha256'])
    _count(result['occupied_ns'])
    _count(result['time_error_ns'], 0)
    _count(result['peak_bytes'])
    _list(result['samples'], 0, 256)
    for sample in result['samples']:
        _fields(sample, 'input_sha256 answer_sha256 latency_ns')
        _sha(sample['input_sha256'])
        if sample['answer_sha256'] is not None:
            _sha(sample['answer_sha256'])
        _count(sample['latency_ns'])


def _probe(backend, batch, profiles, answer):
    if backend not in BACKENDS:
        return 'unsupported', 'unknown_backend', None
    profile = profiles.get((backend, batch))
    if profile is None:
        return 'insufficient_evidence', 'profile_missing', None
    if None in (profile['probe_answer_sha256'], profile['probe_capture_sha256']):
        return 'insufficient_evidence', 'probe_missing', None
    if profile['probe_answer_sha256'] != answer:
        return 'unsupported', 'incompatible_probe', None
    return 'supported', 'probe_match', profile


def _select(request, profiles, answer):
    backend, batch = request['backend'], request['batch']
    status, reason, profile = _probe(backend, batch, profiles, answer)
    reasons = ['requested_' + reason]
    if profile is None and backend != 'cpu':
        cpu_status, why, profile = _probe('cpu', batch, profiles, answer)
        reasons.append('cpu_' + why)
        if profile is not None:
            status = 'cpu_fallback'
        elif 'insufficient_evidence' in (status, cpu_status):
            status = 'insufficient_evidence'
    return {'status': status, 'backend': profile['backend'] if profile else None,
            'reasons': reasons}, profile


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


def verify(packet, *, pins=None):
    """Return a closed, read-only verdict; raise Invalid for malformed wire data.

    Quality is regraded from ordered answer commitments, not a reported pass.
    Even prefer_candidate is only a comparison of the supplied bounded pair.
    """
    require(pins is None or type(pins) is MeasurementPins, 'invalid_trust_input')
    # Interpret a private snapshot of the exact bytes we check, not mutable caller rows.
    wire = canonical(packet)
    require(len(wire) <= LIMIT, 'packet_too_large')
    p = json.loads(wire)
    _fields(p, 'schema realm contract capability baseline candidate')
    require(p['schema'] == PAIR and p['realm'] in ('fixture', 'live'), 'unsupported_schema_or_realm')
    c, cap, base, request = (p[k] for k in ('contract', 'capability', 'baseline', 'candidate'))
    _contract(c)
    profiles = _capability(cap)
    _fields(request, 'backend batch baseline_sha256 run')
    _backend(request['backend'])
    _count(request['batch'], 1, 64)
    _sha(request['baseline_sha256'])
    runs = {'baseline': base, 'candidate': request['run']}
    for run in runs.values():
        _run(run)
    origins = {'capability': cap['origin'], **{k: v['origin'] for k, v in runs.items()}}
    out = {'schema': VERDICT, 'origins': origins, 'benchmark_admissibility': 'inadmissible',
           'support': {'status': 'not_evaluated', 'backend': None, 'reasons': []}, 'metrics': None,
           'action': 'none', 'device_authority': 'none', 'restoration': 'not_verified',
           'confirmation': 'not_verified'}

    def finish(decision, *reasons):
        return {**out, 'decision': decision, 'reasons': list(reasons)}

    for lane, run in runs.items():
        if run['outcome'] not in ('completed', 'reported'):
            return finish('hold', lane + '_' + run['outcome'])
        if run['result'] is None:
            return finish('hold', lane + '_missing_result')
    origin = cap['origin']
    if any(o != origin for o in origins.values()):
        return finish('hold', 'mixed_origins')
    if origin not in (*MEASURED, 'dry_run'):
        return finish('hold', 'origin_not_benchmark')
    if (origin == 'dry_run') != (p['realm'] == 'fixture'):
        return finish('hold', 'realm_origin_mismatch')
    outcome = 'reported' if origin == 'measured_elsewhere' else 'completed'
    if any(r['outcome'] != outcome for r in runs.values()):
        return finish('hold', 'origin_outcome_mismatch')
    seal = digest(base)
    if request['baseline_sha256'] != seal:
        return finish('hold', 'baseline_seal_mismatch')
    if p['realm'] == 'live':
        if pins is None:
            return finish('hold', 'independent_pins_missing')
        if (pins.origin, pins.baseline_sha256, pins.pair_sha256) != (origin, seal, digest(p)):
            return finish('hold', 'independent_pins_mismatch')
    cd, hd = digest(c), digest(cap)
    if cap['contract_sha256'] != cd:
        return finish('hold', 'capability_contract_mismatch')
    for lane, run in runs.items():
        if run['contract_sha256'] != cd or run['capability_sha256'] != hd:
            return finish('hold', lane + '_context_mismatch')
    b, a = (v['result'] for v in runs.values())
    if b['capture_sha256'] == a['capture_sha256']:
        return finish('hold', 'reused_benchmark_capture')
    if request['batch'] > c['max_batch']:
        return finish('reject_candidate', 'candidate_batch_limit')
    answer = c['cases'][0]['expected_sha256']
    out['support'], selected = _select(request, profiles, answer)
    if selected is None:
        return finish('hold', 'no_qualified_candidate_profile')
    if a['profile_sha256'] != digest(selected):
        return finish('hold', 'candidate_observed_profile_mismatch')
    incumbent = next((v for v in profiles.values() if digest(v) == b['profile_sha256']), None)
    if (incumbent is None or incumbent['batch'] > c['max_batch'] or
            _probe(incumbent['backend'], incumbent['batch'], profiles, answer)[2] is None):
        return finish('hold', 'baseline_profile_unqualified')
    metrics, issues = {}, {}
    for lane, run in runs.items():
        metrics[lane], issues[lane] = _grade(c, run['result'])
        if metrics[lane] is None:
            return finish('hold', lane + '_' + issues[lane][0])
    out['metrics'] = metrics
    out['benchmark_admissibility'] = 'fixture_only' if origin == 'dry_run' else 'independently_pinned_measurement'
    for lane, decision in [('baseline', 'hold'), ('candidate', 'reject_candidate')]:
        if issues[lane]:
            return finish(decision, *(lane + '_' + issue for issue in issues[lane]))
    old, new = metrics['baseline'], metrics['candidate']
    if Fraction(*new['vu_per_min_ratio']) <= Fraction(*old['vu_per_min_ratio']):
        return finish('keep_incumbent', 'no_useful_rate_gain')
    if Fraction(*new['rate_lower']) <= Fraction(*old['rate_upper']):
        return finish('keep_incumbent', 'gain_within_uncertainty')
    return finish('prefer_candidate', 'bounded_correct_work_gain')


def _pairs(items):
    values = dict(items)
    require(len(items) == len(values), 'duplicate_key')
    return values


def main():
    """One bounded JSON document on stdin, one JSON verdict/error on stdout."""
    try:
        require(not sys.argv[1:], 'usage_read_json_from_stdin')
        raw = sys.stdin.buffer.read(LIMIT + 1)
        require(len(raw) <= LIMIT, 'packet_too_large')
        result = verify(json.loads(raw.decode('utf-8'), object_pairs_hook=_pairs))
    except (ValueError, RecursionError, OSError) as exc:
        code = str(exc) if type(exc) is Invalid else 'invalid_json_or_input'
        print(canonical({'schema': VERDICT, 'error': code}).decode('ascii'))
        return 2
    print(canonical(result).decode('ascii'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
