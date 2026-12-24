"""Closed wire protocol for one stateless, exploratory local CPU experiment."""
from datetime import datetime
from hashlib import sha256
import math
from pathlib import Path
import re
import sys
import time
from typing import NamedTuple

from core import Invalid, _grade, _latency, canonical, digest, require
from retrieval import CASES, DOCUMENTS, K, PLANS, SEED, generate, oracle

SCHEMA = 'device-lab/experiment/1'
RELEASE = '64e56a00ee7be681178f237451d0fb95a14000e7021cf95fa6af9747ddfe8b0b'
LIMITS = {'max_occupied_ns': 8_000_000_000, 'max_latency_ns': 750_000_000,
          'max_peak_bytes': 8 * 1024 * 1024, 'max_wire_bytes': 65536,
          'wall_seconds': 12, 'candidates_per_compare': 1, 'max_batch': 1}
PHASES = ('preparation', 'validation', 'control_entry', 'build', 'inference',
          'grading', 'restoration', 'bookkeeping')
MODEL = {'family': 'binary token overlap nearest neighbors', 'k': K,
         'rank': 'descending positive overlap then ascending document id',
         'label': 'plurality then ascending class; null for no match'}
RUBRIC = {'correct': 'exact ordered ids AND exact class on every case',
          'numerator': 'correct nonempty cases only', 'denominator': 'all occupied ns',
          'gate': 'no case failures, within limits, new lower rate above old upper rate'}
EVIDENCE = {'admissibility': 'exploratory_local_only', 'repetitions': 1,
            'time_error_origin': 'estimated', 'method': '5 percent sensitivity or two clock ticks',
            'run_to_run_variance': 'unknown', 'model_selection_ns': None,
            'independent_confirmation_ns': None, 'allocation': 'traced Python peak, not RSS'}
BASE_DECISION = {'choice': 'baseline_only', 'reason': 'no_candidate_run'}
PROBES = (0, 4, 5)  # ordinary, tie and no-match; not another benchmark pass


def exact(x, y):
    return canonical(x) == canonical(y)  # bool and int are distinct wire types


def fields(obj, names):
    require(type(obj) is dict and set(obj) == set(names.split()), 'invalid_fields')


def uint(x, low=0, high=2**64 - 1):
    require(type(x) is int and low <= x <= high, 'invalid_count')


def hash_field(x):
    require(type(x) is str and re.fullmatch('[0-9a-f]{64}', x), 'invalid_digest')


class Task(NamedTuple):
    docs: tuple
    queries: tuple
    context: dict
    nonzero: int


def prepare():
    docs, queries = generate()
    answers, nonzero = oracle(docs, queries)
    cases = [{'kind': kind, 'positive': kind != 'negative', 'input_sha256': digest(text),
              'expected_sha256': digest(a)} for (kind, text), a in zip(queries, answers)]
    require(len(cases) == CASES and len({r['input_sha256'] for r in cases}) == CASES and
            all(bool(a['ids']) == r['positive'] for a, r in zip(answers, cases)), 'generator_error')
    scripts = Path(__file__).resolve().parent
    build = digest({n: sha256((scripts / n).read_bytes()).hexdigest()
                    for n in ('bench.py', 'protocol.py', 'retrieval.py', 'core.py')})
    impl = {k: digest({'build_sha256': build, 'entry_class': v.__name__, 'plan': k})
            for k, v in PLANS.items()}
    clock = time.get_clock_info('monotonic')
    env = {'interpreter': sys.implementation.name, 'version': list(sys.version_info),
           'abi': sys.implementation.cache_tag, 'platform': sys.platform,
           'isolated': sys.flags.isolated, 'no_bytecode': sys.flags.dont_write_bytecode,
           'optimize': sys.flags.optimize, 'clock': clock.implementation,
           'tick_ns': max(1, math.ceil(clock.resolution * 1_000_000_000)),
           'allocation_frames': 1, 'workers': 1}
    context = {'schema': 'device-lab/contract/1', 'scope': 'portable-cpu/1',
               'release_sha256': RELEASE, 'plan': 'P15', 'lane': 'local_synthetic_cpu',
               'controller': 'user_selected_cli_plan', 'device_group': 'none',
               'build_sha256': build, 'implementations': impl,
               'environment': env, 'environment_sha256': digest(env),
               'model': MODEL, 'model_sha256': digest(MODEL), 'rubric_sha256': digest(RUBRIC),
               'seed': SEED, 'documents': DOCUMENTS, 'case_count': CASES, 'cases': cases,
               'workload_sha256': digest([[list(d) for d in docs], [list(q) for q in queries]]),
               'limits': LIMITS, 'units': {'time': 'ns', 'memory': 'byte', 'work': 'verified_positive'}}
    return Task(docs, queries, context, nonzero)


def binding(c, plan, baseline_sha):
    return {'treatment': plan, 'implementation_sha256': c['implementations'][plan],
            'contract_sha256': digest(c), 'baseline_sha256': baseline_sha,
            'limits_sha256': digest(c['limits'])}


def expected_control(c):
    return digest({'implementation_sha256': c['implementations']['scan'],
                   'answers': [c['cases'][i]['expected_sha256'] for i in PROBES]})


def error_ns(c, occupied):
    return max(2 * c['environment']['tick_ns'], (occupied + 19) // 20)


def grade(c, result):
    ref = {'cases': c['cases'], **c['limits']}
    metrics, issues = _grade(ref, result)
    require(metrics is not None, issues[0] if issues else 'ungradable')
    ok = [s['answer_sha256'] == r['expected_sha256'] for s, r in zip(result['samples'], c['cases'])]
    ties = [i for i, r in enumerate(c['cases']) if r['kind'] == 'tie']
    pos = sum(r['positive'] for r in c['cases'])
    return {**metrics, 'issues': issues, 'correct': sum(ok), 'positive': pos,
            'negative': len(ok) - pos, 'tie_cases': len(ties), 'tie_correct': sum(ok[i] for i in ties),
            'latency': _latency(s['latency_ns'] for s in result['samples'])}


def seal(record):
    wire = canonical({'schema': SCHEMA, 'record': record, 'record_sha256': digest(record)}) + b'\n'
    require(len(wire) <= LIMITS['max_wire_bytes'], 'record_too_large')
    return wire


def open_wire(raw):
    import json

    def unique(items):
        d = dict(items)
        require(len(d) == len(items), 'duplicate_member')
        return d

    require(0 < len(raw) <= LIMITS['max_wire_bytes'], 'missing_or_oversize_baseline')
    try:
        packet = json.loads(raw.decode('ascii'), object_pairs_hook=unique)
    except (ValueError, RecursionError) as e:
        raise Invalid('invalid_baseline_json') from e
    fields(packet, 'schema record record_sha256')
    require(packet['schema'] == SCHEMA and seal(packet['record']) == raw, 'baseline_seal_or_encoding')
    return packet['record']


def utc_field(s):
    require(type(s) is str and re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z', s), 'invalid_utc')
    try:
        datetime.fromisoformat(s)
    except ValueError as e:
        raise Invalid('invalid_utc') from e


def validate_baseline(b, task):
    """Recompute local commitments, all grade fields and control semantics before dispatch."""
    c = task.context
    fields(b, 'kind context before after grading decision action authority restoration confirmation '
              'next_decision evidence cleanup persistence confirmed_frontier baseline_grade')
    require(exact(b['context'], c), 'baseline_context_mismatch')
    expected = {'kind': 'baseline', 'decision': BASE_DECISION, 'action': 'local_scan',
                'authority': 'none', 'confirmation': 'not_verified', 'next_decision': 'stop_or_choose_one',
                'evidence': EVIDENCE, 'cleanup': 'released_no_persistence', 'persistence': 'none',
                'confirmed_frontier': [], 'baseline_grade': None}
    require(all(exact(b[k], v) for k, v in expected.items()), 'inadmissible_baseline')
    pre, post = b['before'], b['after']
    fields(pre, 'utc monotonic_ns bound_at_ns binding binding_sha256')
    fields(post, 'utc monotonic_ns origin outcome result')
    require(post['origin'] == 'measured_here' and post['outcome'] == 'completed', 'baseline_not_completed')
    for mark in (pre, post):
        uint(mark['monotonic_ns']); utc_field(mark['utc'])
    uint(pre['bound_at_ns'], pre['monotonic_ns'], post['monotonic_ns'])
    bound = binding(c, 'scan', None)
    require(exact(pre['binding'], bound) and pre['binding_sha256'] == digest(bound), 'baseline_binding_mismatch')
    control = expected_control(c)
    require(exact(b['restoration'], {'status': 'match', 'entry_sha256': control,
                                      'readback_sha256': control}), 'baseline_readback_mismatch')
    r = post['result']
    fields(r, 'samples occupied_ns time_error_ns peak_bytes phases_ns signal')
    ns = r['occupied_ns']; uint(ns, 1, LIMITS['max_occupied_ns']); uint(r['peak_bytes'], 1, LIMITS['max_peak_bytes'])
    uint(r['time_error_ns'], 0, ns - 1)
    require(ns == post['monotonic_ns'] - pre['monotonic_ns'] and r['time_error_ns'] == error_ns(c, ns), 'invalid_span')
    require(type(r['samples']) is list and len(r['samples']) == CASES, 'invalid_sample_count')
    for row in r['samples']:
        fields(row, 'input_sha256 answer_sha256 latency_ns')
        hash_field(row['input_sha256']); hash_field(row['answer_sha256']); uint(row['latency_ns'], 1, ns)
    p = r['phases_ns']; fields(p, ' '.join(PHASES))
    for k, v in p.items(): uint(v, 0 if k == 'bookkeeping' else 1, ns)
    require(sum(p.values()) == ns and sum(s['latency_ns'] for s in r['samples']) == p['inference'], 'unreconciled_phases')
    pairs = DOCUMENTS * CASES
    require(exact(r['signal'], {'document_splits': pairs, 'documents_examined': pairs,
                                'nonzero_matches': task.nonzero, 'possible_pairs': pairs}), 'invalid_scan_signal')
    checked = grade(c, r)
    require(not checked['issues'] and exact(b['grading'], checked), 'baseline_grade_or_limit_failed')
    return checked
