"""Sole trusted host for a synthetic paired trial. P15 owns all durable state."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from measurement import IntegrityError, Journal, SCHEMA_DIGEST, VERSION, canonical, digest

from .metrics import Row, Span, comparison, summarize
from .oracles import (DEADLINE_NS, LANES, MAX_ACTION, MAX_ACTIONS, MAX_REPLY,
                      cases, check)


_SCHEMA = 'fd4c04e0fca6ba8440d6de6e731fa4ea6894d59a27281b6033078c93075509d0'
_CONTROLLER = 'synthetic-coordinator'
_TREATMENT = {'profile': 'memory-only', 'parameters': {'workers': 1}}


def _hash(blob):
    return sha256(blob).hexdigest()


def _bounded(blob, limit):
    if blob is None:
        return None
    if len(blob) > limit:
        return {'oversize_bytes': len(blob), 'sha256': _hash(blob)}
    return blob.hex()


def _rubric():
    files = ('__init__.py', 'fixture.py', 'metrics.py', 'oracles.py')
    return digest({'p15_schema': _SCHEMA, 'sources': {
        name: _hash(Path(__file__).with_name(name).read_bytes()) for name in files}})


class Fixture:
    """Single-writer, fail-closed host. Never hand this object to a candidate.

    A candidate sees only the bytes returned by prompt(). The observer supplies
    the complete mock-call trace, independent final bins, and clock partition.
    No candidate callbacks, file paths, real grants or executable tools.
    """

    def __init__(self, journal, split='development', *, run=1):
        if type(split) is not str or type(run) is not int or not 1 <= run < 2**31:
            raise ValueError('invalid fixture key')
        self._cases = cases(split)
        if type(journal) is not Journal or SCHEMA_DIGEST != _SCHEMA:
            raise ValueError('expected reviewed P15 journal')
        self._journal = journal
        self._tip = journal.verify()
        if json.loads(journal.project())['realm'] != 'fixture':
            raise PermissionError('fixtures only')
        self._split = split
        # Fixed across builds and run numbers. The first before record spends
        # the whole paired confirmation, even if the process subsequently dies.
        self._key = 'p18.confirmation' if split == 'confirmation' else f'p18.dev.{run}'
        if any(record['event']['measurement_id'].startswith(self._key + '.')
               for record in journal.records()):
            raise PermissionError('family reservation already spent')
        self._rubric = _rubric()
        self._summaries = []
        self._now = 0
        self._pending = None
        self._blocked = True
        self._start()
        self._blocked = False

    def _emit(self, kind, producer, data):
        self._tip = self._journal.append({
            'schema': VERSION, 'event_id': self._mid + '.' + kind, 'kind': kind,
            'measurement_id': self._mid, 'producer': producer, 'data': data,
            'cause': None if kind == 'before' else self._tip,
            'utc': '2000-01-01T00:00:00Z', 'clock_id': self._key + '.simulated',
            'monotonic_ns': self._now,
        })
        return self._tip

    def _proof(self, label, **data):
        return self._journal.put_raw(canonical({'synthetic': label, 'lane': self._mid, **data}))

    def _start(self):
        self._journal.verify(expected_tip=self._tip)
        self._lane = LANES[len(self._summaries)]
        self._mid = self._key + '.' + self._lane
        self._lane_start = self._now
        self._budget_ns = len(self._cases) * DEADLINE_NS
        self._rows = []
        self._captures = []
        prompts = digest([_hash(case.prompt(self._lane)) for case in self._cases])
        self._intent = self._emit('before', _CONTROLLER, {
            'request_id': self._mid, 'session_id': self._mid, 'transaction_id': self._mid,
            'plan_id': 'P18', 'plan_digest': digest('synthetic-protocol-v1'),
            'registry_id': digest('synthetic-mock-only'), 'release_id': None,
            'build_id': digest({'fixture': self._rubric}), 'lane': self._lane,
            'controller_id': _CONTROLLER, 'controller_sha256': self._rubric,
            'device_group': 'no-device', 'seeds': {'suite': 1},
            'inputs': {'prompts': prompts, 'rubric': self._rubric},
            'environment_sha256': digest('offline-simulation'),
            'model': {'route': 'scripted-only', 'revision': digest('no-model')},
            'requested': _TREATMENT,
            'budget': {'occupied_ns': self._budget_ns, 'peak_bytes': 2**32},
        })
        self._emit('decision', _CONTROLLER, {'choice': 'measure_once', 'reason': 'fixture',
                                             'inputs': [prompts, self._rubric]})
        # Synthetic P15 lifecycle only. No consumer interprets a receipt as a grant.
        self._emit('authority', 'fixture-policy', {'status': 'granted',
                                                  'proof': self._proof('mock-only')})
        self._emit('lease', 'fixture-lock', {'target_id': self._mid, 'boot_id': 'fixture',
                                            'lease_id': self._mid, 'fence': 1,
                                            'proof': self._proof('isolated-bins')})
        self._entry = self._proof('empty-workspace')
        self._emit('snapshot', 'fixture-setup', {'entry': self._entry,
                                                 'armed': self._proof('discard-on-exit')})
        self._emit('action', 'fixture-transport', {'job_id': self._mid,
                                                  'binding': self._proof('scripted', inputs=prompts),
                                                  'resolved': _TREATMENT})

    def prompt(self):
        """One immutable packet per slot, in fixed order. None means complete."""
        if self._blocked or self._pending is not None:
            raise RuntimeError('blocked or pending observation')
        if len(self._summaries) == len(LANES):
            return None
        self._journal.verify(expected_tip=self._tip)
        self._pending = self._cases[len(self._rows)].prompt(self._lane)
        return self._pending

    def record(self, reply, *, actions, readback, span):
        """Consume one observation without feedback, including no reply or expiry."""
        if self._blocked or self._pending is None:
            raise RuntimeError('no open slot')
        self._blocked = True  # malformed trusted metadata or failed I/O seals this run
        if (type(span) is not Span or span.start_ns != self._now
                or (reply is not None and type(reply) is not bytes)
                or type(actions) is not tuple or len(actions) > MAX_ACTIONS
                or any(type(raw) is not bytes for raw in actions)
                or (not span.calls and (actions or reply is not None))
                or (readback is not None and not (
                    type(readback) is tuple and len(readback) == 3
                    and all(type(n) is int and -(2**63) <= n < 2**63 for n in readback)))):
            raise ValueError('invalid observer evidence')
        case = self._cases[len(self._rows)]
        verdict = check(case, reply, actions, readback)
        self._rows.append(Row(case.skill, case.variant, case.positive, verdict, span, len(actions)))
        self._captures.append({
            'ordinal': len(self._rows), 'prompt_sha256': _hash(self._pending),
            'reply': _bounded(reply, MAX_REPLY),
            'actions': [_bounded(raw, MAX_ACTION) for raw in actions],
            'readback': None if readback is None else list(readback),
            'clock': asdict(span), 'oracle': asdict(verdict), 'expired': span.expired,
        })
        self._now = span.end_ns
        self._pending = None
        if len(self._rows) == len(self._cases) or self._now - self._lane_start >= self._budget_ns:
            self._close()
            if len(self._summaries) < len(LANES):
                self._start()
        self._blocked = False

    def _close(self):
        self._journal.verify(expected_tip=self._tip)
        # Durations arrive after the slot. Never clip an overrun to the budget,
        # grade a partial lane, or issue another packet after exhaustion.
        occupied = self._now - self._lane_start
        exhausted = occupied > self._budget_ns or len(self._rows) != len(self._cases)
        evidence = self._proof('observations', intent=self._intent, captures=self._captures)
        resources = {'occupied_ns': occupied, 'engine_ns': None, 'operator_ns': None,
                     'peak_bytes': None, 'energy_uj': None, 'energy_domain': None,
                     'temperature_mc': None, 'tokens': None}
        after = self._emit('after', 'fixture-observer', {
            'outcome': 'failed' if exhausted else 'completed', 'origin': 'dry_run',
            'reason': 'lane_budget' if exhausted else None, 'basis': evidence,
            'result': {'observed': _TREATMENT, 'readback': evidence, 'resources': resources}})
        restored = self._emit('restoration', 'fixture-reset', {
            'status': 'match', 'readback': self._entry, 'proof': self._proof('discarded-bins')})
        if exhausted:
            self._emit('next_decision', _CONTROLLER, {'choice': 'hold', 'reason': 'lane_budget',
                                                      'inputs': [restored]})
            self._journal.verify(expected_tip=self._tip)
            raise RuntimeError('lane budget exhausted')  # record() stays blocked
        result = summarize(self._rows)
        proof = self._proof('aggregate', intent=self._intent, observations=evidence, after=after,
                            restoration=restored, rubric=self._rubric, result=result)
        grade = self._emit('grade', 'fixture-grader', {
            'verdict': result['verdict'], 'verified_positive': result['verified_positive'],
            'negative_failures': result['negative_failures'], 'uncertainty': None,
            'rubric': self._rubric, 'proof': proof})
        self._emit('next_decision', _CONTROLLER, {'choice': 'hold', 'reason': 'synthetic',
                                                  'inputs': [grade]})
        self._journal.verify(expected_tip=self._tip)
        self._summaries.append(result)
        self._captures.clear()
        self._rows.clear()

    def _check_pair(self, projection, records):
        # P15 projects in first-intent order, without private IDs. Bind this
        # pair to those ordinals even if the journal holds earlier runs.
        intents = [r for r in records if r['event']['kind'] == 'before']
        rows = projection['history']
        offset = len(intents) - len(LANES)
        if (projection['realm'] != 'fixture' or projection['confirmed_frontier'] != []
                or type(rows) is not list or len(rows) != len(intents) or offset < 0):
            raise IntegrityError('unexpected fixture projection')
        for i, (lane, result) in enumerate(zip(LANES, self._summaries, strict=True), offset):
            mid = self._key + '.' + lane
            before = intents[i]['event']
            expected = {
                'ordinal': i + 1, 'stage': 'closed', 'origin': 'dry_run', 'outcome': 'completed',
                'next_decision': 'hold', 'restoration': 'match', 'missing_raw': False,
                'eligible': False, 'revoked': False, 'corrections': 0, 'grade': result['verdict'],
                'attempt_ns': result['occupied_ns'], 'occupied_ns': result['occupied_ns'],
                'verified_positive': result['verified_positive'],
                'negative_failures': result['negative_failures'], 'vu_per_min_ratio': result['vu_per_min_ratio'],
            }
            if (before['measurement_id'] != mid or before['data']['lane'] != lane
                    or canonical({k: rows[i][k] for k in expected}) != canonical(expected)):
                raise IntegrityError('fixture projection mismatch')
            # Also bind fields P15 does not export (e.g. false actions and TTFT)
            # to the verified raw aggregate, without opening private files here.
            events = {r['event']['kind']: r for r in records if r['event']['measurement_id'] == mid}
            after = events['after']
            proof = digest({'synthetic': 'aggregate', 'lane': mid, 'intent': intents[i]['digest'],
                            'observations': after['event']['data']['basis'], 'after': after['digest'],
                            'restoration': events['restoration']['digest'], 'rubric': self._rubric,
                            'result': result})
            if proof != events['grade']['event']['data']['proof']:
                raise IntegrityError('fixture aggregate mismatch')

    def report(self):
        """Host-only allowlist projection. Never return a partial cohort."""
        if self._blocked or len(self._summaries) != len(LANES):
            raise RuntimeError('incomplete evidence')
        try:
            self._check_pair(json.loads(self._journal.project()), self._journal.records())
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise IntegrityError('invalid fixture projection') from exc
        self._journal.verify(expected_tip=self._tip)
        return canonical(comparison(self._split, *self._summaries)) + b'\n'
