"""Sole trusted host for a synthetic paired trial. P15 owns all durable state."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re

import measurement
from measurement import IntegrityError, Invalid, Journal, SCHEMA_DIGEST, VERSION, canonical, digest

from .metrics import Row, Span, budget_history, comparison, encode_report, summarize, vu_rate
from .oracles import (DEADLINE_NS, LANES, MAX_ACTION, MAX_ACTIONS, MAX_REPLY,
                      cases, check)


_SCHEMA = 'fd4c04e0fca6ba8440d6de6e731fa4ea6894d59a27281b6033078c93075509d0'
_CONTROLLER = 'synthetic-coordinator'
_DEVICE_GROUP = 'no-device'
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
    # Bind the scripted candidate and the actual P15 package, not just its wire schema.
    # Package-relative names distinguish both initializers without pinning a checkout path.
    sources = {}
    for package, origin, files in (
            ('grading', __file__, ('__init__.py', 'demo.py', 'fixture.py', 'metrics.py', 'oracles.py')),
            ('measurement', measurement.__file__,
             ('__init__.py', 'journal.py', 'projection.py', 'replay.py', 'schema.py', 'inference.py'))):
        for name in files:
            sources[f'{package}/{name}'] = _hash(Path(origin).with_name(name).read_bytes())
    return digest({'p15_schema': _SCHEMA, 'sources': sources})


def _family(mid, context):
    # An ambiguous P18 intent must not silently fall out of the denominator.
    if context['plan_id'] != 'P18' and not mid.startswith('p18.'):
        return None
    key, _, lane = mid.rpartition('.')
    if (context['plan_id'] != 'P18' or lane not in LANES or context['lane'] != lane
            or any(context[k] != mid for k in ('request_id', 'session_id', 'transaction_id'))):
        raise IntegrityError('ambiguous fixture intent')
    if key == 'p18.confirmation':
        return 'confirmation'
    match = re.fullmatch(r'p18\.dev\.([1-9][0-9]{0,9})', key)
    if not match or int(match[1]) >= 2**31:
        raise IntegrityError('unknown fixture family')
    return 'development'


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
        # Preflight both targets before spending the pair. In P15 a lease on
        # the same target or group remains pending until next_decision, even
        # after restoration or recovery. _start rechecks the single writer's pin.
        targets = {self._key + '.' + lane for lane in LANES}
        contexts, leases = {}, {}
        dispositions, corrections = set(), set()
        for record in journal.records():
            event = record['event']
            mid = event['measurement_id']
            if mid.startswith(self._key + '.'):
                raise PermissionError('family reservation already spent')
            if event['kind'] == 'before':
                contexts[mid] = event['data']
            elif event['kind'] == 'lease':
                leases[mid] = event['data']['target_id']
            elif event['kind'] == 'next_decision':
                dispositions.add(mid)
            elif event['kind'] == 'correction':
                dispositions.discard(mid)
                corrections.add(mid)
        if any(mid not in dispositions and
               (contexts[mid]['device_group'] == _DEVICE_GROUP or target in targets)
               for mid, target in leases.items()):
            raise Invalid('unreconciled lease')
        # _check_attempt requires the original fixture grade for every lane in
        # this split. A new disposition clears the lease but cannot restore it.
        if any(_family(mid, contexts[mid]) == split for mid in corrections):
            raise IntegrityError('incompatible fixture history')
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

    def _context(self, mid, lane):
        prompts = digest([_hash(case.prompt(lane)) for case in self._cases])
        return {
            'request_id': mid, 'session_id': mid, 'transaction_id': mid,
            'plan_id': 'P18', 'plan_digest': digest('synthetic-protocol-v1'),
            'registry_id': digest('synthetic-mock-only'), 'release_id': None,
            'build_id': digest({'fixture': self._rubric}), 'lane': lane,
            'controller_id': _CONTROLLER, 'controller_sha256': self._rubric,
            'device_group': _DEVICE_GROUP, 'seeds': {'suite': 1},
            'inputs': {'prompts': prompts, 'rubric': self._rubric},
            'environment_sha256': digest('offline-simulation'),
            'model': {'route': 'scripted-only', 'revision': digest('no-model')},
            'requested': _TREATMENT,
            'budget': {'occupied_ns': self._budget_ns, 'peak_bytes': 2**32},
        }

    def _start(self):
        self._journal.verify(expected_tip=self._tip)
        if self._summaries and _rubric() != self._rubric:
            raise IntegrityError('fixture sources changed')
        self._lane = LANES[len(self._summaries)]
        self._mid = self._key + '.' + self._lane
        self._lane_start = self._now
        self._budget_ns = len(self._cases) * DEADLINE_NS
        self._rows = []
        self._captures = []
        context = self._context(self._mid, self._lane)
        prompts = context['inputs']['prompts']
        self._intent = self._emit('before', _CONTROLLER, context)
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

    def _check_attempt(self, events, row, ordinal, start, summary):
        """Reconcile one durable lane with its ordinal, not a run-number offset."""
        intent = events['before']
        before = intent['event']
        mid, lane = before['measurement_id'], before['data']['lane']
        after = events['after']
        data = after['event']['data']
        failed = data['outcome'] == 'failed'
        stages = ('before', 'decision', 'authority', 'lease', 'snapshot', 'action',
                  'after', 'restoration') + (() if failed else ('grade',)) + ('next_decision',)
        if tuple(events) != stages or canonical(before['data']) != canonical(self._context(mid, lane)):
            raise IntegrityError('incompatible fixture history')

        result = data['result']
        occupied = result['resources']['occupied_ns']
        reason = 'lane_budget' if failed else None
        last = events['restoration' if failed else 'grade']['digest']
        if (data['outcome'] not in ('failed', 'completed') or data['origin'] != 'dry_run'
                or data['reason'] != reason or result['readback'] != data['basis']
                or canonical(result['observed']) != canonical(_TREATMENT)
                or before['monotonic_ns'] != start or after['event']['monotonic_ns'] != start + occupied
                or before['clock_id'] != mid.rpartition('.')[0] + '.simulated'
                or events['next_decision']['event']['data'] != {
                    'choice': 'hold', 'reason': reason or 'synthetic', 'inputs': [last]}):
            raise IntegrityError('unreconciled fixture attempt')

        if failed:
            # Equality is possible when the cap was spent before the last slot.
            if occupied < self._budget_ns or summary is not None:
                raise IntegrityError('invalid budget failure')
            verdict = count = negatives = rate = None
        else:
            grade = events['grade']['event']['data']
            count, negatives = grade['verified_positive'], grade['negative_failures']
            positives = sum(case.positive for case in self._cases)
            if (occupied > self._budget_ns or grade['rubric'] != self._rubric
                    or type(count) is not int or not 0 <= count <= positives
                    or type(negatives) is not int or not 0 <= negatives <= len(self._cases) - positives):
                raise IntegrityError('incomplete fixture grade')
            verdict = 'pass' if count == positives and not negatives else 'fail'
            rate = vu_rate(count, occupied)
            if grade['verdict'] != verdict:
                raise IntegrityError('inconsistent fixture verdict')

        expected = {
            'ordinal': ordinal, 'stage': 'closed', 'origin': 'dry_run', 'outcome': data['outcome'],
            'decision': 'measure_once', 'authority': 'granted', 'action_recorded': True,
            'next_decision': 'hold', 'restoration': 'match', 'missing_raw': False,
            'eligible': False, 'revoked': False, 'corrections': 0, 'grade': verdict,
            'reported_confirmation': None, 'recovered_abort': False,
            'attempt_ns': occupied, 'occupied_ns': occupied, 'verified_positive': count,
            'negative_failures': negatives, 'vu_per_min_ratio': rate,
        }
        if canonical({k: row[k] for k in expected}) != canonical(expected):
            raise IntegrityError('fixture projection mismatch')
        if summary is not None:
            # The current full metrics (including fields absent from P15's
            # projection) must still match their private aggregate proof.
            proof = digest({'synthetic': 'aggregate', 'lane': mid, 'intent': intent['digest'],
                            'observations': data['basis'], 'after': after['digest'],
                            'restoration': events['restoration']['digest'], 'rubric': self._rubric,
                            'result': summary})
            fields = ('occupied_ns', 'verified_positive', 'negative_failures', 'vu_per_min_ratio')
            if (proof != grade['proof'] or summary['verdict'] != verdict or
                    canonical([summary[k] for k in fields]) != canonical([expected[k] for k in fields])):
                raise IntegrityError('fixture aggregate mismatch')
        return occupied, count

    def _check_pair(self, projection, records):
        # P15 projects in first-intent order. Rebuild from the pinned journal
        # on every call; run numbers need not be consecutive or increasing.
        attempts = {}
        tip = None
        for seq, record in enumerate(records, 1):
            if record['seq'] != seq or (tip is not None and record['previous'] != tip):
                raise IntegrityError('incomplete fixture history')
            tip = record['digest']
            event = record['event']
            attempts.setdefault(event['measurement_id'], {})[event['kind']] = record
        rows = projection['history']
        current = [self._key + '.' + lane for lane in LANES]
        if (tip != self._tip or projection['realm'] != 'fixture' or projection['confirmed_frontier'] != []
                or type(rows) is not list or len(rows) != len(attempts)
                or list(attempts)[-len(LANES):] != current):
            raise IntegrityError('unexpected fixture projection')

        history = []
        pending = None
        for i, ((mid, events), row) in enumerate(zip(attempts.items(), rows, strict=True), 1):
            if _family(mid, events['before']['event']['data']) != self._split:
                continue
            key, _, lane = mid.rpartition('.')
            # A failed direct lane ends that run. A completed direct lane must
            # have exactly one fresh partner, even if that partner failed.
            if pending is None:
                if lane != LANES[0]:
                    raise IntegrityError('unpaired fresh attempt')
                start = 0
            else:
                if (key, lane) != (pending[0], LANES[1]):
                    raise IntegrityError('unpaired direct attempt')
                start = pending[1]
            summary = self._summaries[LANES.index(lane)] if key == self._key else None
            occupied, count = self._check_attempt(events, row, i, start, summary)
            history.append((lane, occupied, count))
            pending = (key, occupied) if lane == LANES[0] and count is not None else None
        if pending is not None:
            raise IntegrityError('incomplete fixture pair')
        return budget_history(history)

    def report(self):
        """Current pair, plus same-family all-attempt rates after any budget stop."""
        if self._blocked or len(self._summaries) != len(LANES):
            raise RuntimeError('incomplete evidence')
        if _rubric() != self._rubric:
            raise IntegrityError('fixture sources changed')
        try:
            history = self._check_pair(json.loads(self._journal.project()), self._journal.records())
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise IntegrityError('invalid fixture projection') from exc
        self._journal.verify(expected_tip=self._tip)
        report = comparison(self._split, *self._summaries)
        if history is not None:
            report['comparison_history'] = history
        return encode_report(report) + b'\n'
