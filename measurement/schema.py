"""Closed, versioned wire grammar. No paths, grants or executable operations."""

from datetime import datetime
from hashlib import sha256
import json
import re


class Invalid(ValueError):
    """Not a valid event, transition, or canonical value."""


class IntegrityError(RuntimeError):
    """Cannot establish the integrity of the stored history."""


class Interrupted(IntegrityError):
    """Prepared append detected. Explicit local recovery is required."""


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


VERSION = 'lab/experiment/1.0.0'
ORIGINS = ['estimated', 'dry_run', 'source_verified', 'measured_here',
           'measured_elsewhere', 'unknown']
ID = r'[A-Za-z0-9][A-Za-z0-9_.:@+/-]{0,127}'
SHA = r'[0-9a-f]{64}'
PLAN = r'P[0-9]{2,4}[A-Z]?'
UTC = r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?Z'
MAX_EVENT = 65536


def optional(rule):
    return {'?': rule}


TREATMENT = {'profile': 'id', 'parameters': {'map': 'setting'}}
DECISION = {'choice': ['measure_once', 'abstain', 'report', 'hold', 'reject',
                       'stop', 'next_candidate', 'retain'],
            'reason': 'id', 'inputs': 'hash_list'}
RESOURCES = {'engine_ns': optional('uint'), 'occupied_ns': 'positive',
             'operator_ns': optional('uint'), 'peak_bytes': optional('uint'),
             'energy_uj': optional('uint'), 'energy_domain': optional('id'),
             'temperature_mc': optional('int'), 'tokens': optional('uint')}
RESULT = {'observed': optional(TREATMENT), 'readback': optional('sha'),
          'resources': RESOURCES}
GRADE = {'verdict': ['pass', 'fail', 'inconclusive'], 'rubric': 'sha',
         'verified_positive': optional('uint'), 'negative_failures': optional('uint'),
         'uncertainty': optional({'samples': 'positive', 'method': 'id',
                                  'relative_ppm': 'uint'}), 'proof': 'sha'}
PAYLOADS = {
    'before': {
        'request_id': 'id', 'session_id': 'id', 'transaction_id': 'id',
        'plan_id': 'plan', 'plan_digest': 'sha', 'registry_id': 'sha',
        'build_id': 'sha', 'release_id': optional('sha'), 'lane': 'id',
        'controller_id': 'id', 'controller_sha256': 'sha', 'device_group': 'id',
        'seeds': {'map': 'uint'}, 'inputs': {'map': 'sha'},
        'environment_sha256': 'sha', 'model': {'route': 'id', 'revision': 'sha'},
        'requested': TREATMENT,
        'budget': {'occupied_ns': 'positive', 'peak_bytes': 'positive'},
    },
    'decision': DECISION,
    'authority': {'status': ['granted', 'denied', 'missing'], 'proof': optional('sha')},
    'lease': {'lease_id': 'id', 'target_id': 'id', 'boot_id': 'id',
              'fence': 'positive', 'proof': 'sha'},
    'snapshot': {'entry': 'sha', 'armed': 'sha'},
    'action': {'job_id': 'id', 'binding': 'sha', 'resolved': TREATMENT},
    'after': {'outcome': ['completed', 'failed', 'interrupted', 'denied',
                          'no_run', 'reported'], 'origin': ORIGINS,
              'reason': optional('id'), 'basis': optional('sha'),
              'result': optional(RESULT)},
    'restoration': {'status': ['match', 'unchanged', 'mismatch', 'unknown'],
                    'readback': optional('sha'), 'proof': optional('sha')},
    'recovery': {'clearance': 'sha', 'readback': optional('sha'), 'proof': 'sha'},
    'grade': GRADE,
    'correction': {'supersedes': 'sha', 'reason': 'id', 'grade': GRADE},
    'confirmation': {'grade': 'sha', 'status': ['confirmed', 'unconfirmed'],
                     'long_run': optional('sha'), 'proof': optional('sha')},
    'next_decision': DECISION,
    'revoke': {'reason': 'id', 'proof': 'sha'},
}
COMMON = {'schema': [VERSION], 'event_id': 'id', 'measurement_id': 'id',
          'producer': 'id', 'cause': optional('sha'), 'utc': 'utc',
          'clock_id': 'id', 'monotonic_ns': 'uint', 'kind': list(PAYLOADS)}
SCHEMA_DIGEST = digest({'envelope': COMMON, 'data': PAYLOADS,
                        'patterns': [ID, SHA, PLAN, UTC], 'limit': MAX_EVENT})


def _check(v, rule):
    if type(rule) is dict:
        if '?' in rule:
            if v is not None:
                _check(v, rule['?'])
        elif 'map' in rule:
            require(type(v) is dict and 1 <= len(v) <= 128, 'invalid map')
            for key, item in v.items():
                _check(key, 'id')
                _check(item, rule['map'])
        else:
            require(type(v) is dict and v.keys() == rule.keys(), 'missing or extra fields')
            for key, subrule in rule.items():
                _check(v[key], subrule)
    elif type(rule) is list:
        require(type(v) is str and v in rule, 'unknown enumeration')
    elif rule in ('id', 'sha', 'plan', 'utc'):
        pattern = {'id': ID, 'sha': SHA, 'plan': PLAN, 'utc': UTC}[rule]
        require(type(v) is str and re.fullmatch(pattern, v), 'invalid ' + rule)
        if rule == 'utc':
            try:
                datetime.fromisoformat(v)
            except ValueError:
                raise Invalid('invalid UTC date') from None
    elif rule == 'hash_list':
        require(type(v) is list and len(v) <= 128, 'invalid digest list')
        for item in v:
            _check(item, 'sha')
    elif rule == 'setting':
        _check(v, 'int' if type(v) is int else 'id')
    elif rule in ('int', 'uint', 'positive'):
        lower = {'int': -(2**63), 'uint': 0, 'positive': 1}[rule]
        require(type(v) is int and lower <= v < 2**(63 if rule == 'int' else 64),
                'invalid integer')
    else:
        raise Invalid('unsupported rule')


def validate(event):
    require(type(event) is dict and 'data' in event, 'expected an event')
    require(len(canonical(event)) <= MAX_EVENT, 'oversize event')
    _check({k: v for k, v in event.items() if k != 'data'}, COMMON)
    kind, data = event['kind'], event['data']
    _check(data, PAYLOADS[kind])
    if kind == 'before':
        require(data['release_id'] != data['build_id'], 'release is not the build')
    if kind == 'authority':
        require((data['status'] == 'missing') == (data['proof'] is None),
                'authority status/proof mismatch')
    if kind == 'after' and data['result'] is not None:
        r = data['result']['resources']
        require((r['energy_uj'] is None) == (r['energy_domain'] is None),
                'energy requires domain')
        require(r['engine_ns'] is None or r['engine_ns'] <= r['occupied_ns'],
                'engine exceeds occupied time')
        result = data['result']
        require((result['readback'] is None) == (result['observed'] is None),
                'observed treatment requires readback')


def raw_refs(event):
    """Private object references, not external build/registry/input commitments."""
    data = event['data']
    if event['kind'] == 'correction':
        data = data['grade']
    refs = {data.get(key) for key in ('proof', 'entry', 'armed', 'binding', 'readback',
                                      'clearance', 'basis', 'long_run')}
    if data.get('result'):
        refs.add(data['result']['readback'])
    return refs - {None}
