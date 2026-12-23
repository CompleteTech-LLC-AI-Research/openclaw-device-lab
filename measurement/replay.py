"""Deterministic reductions of evidence, never execution or authority issuance."""

from .schema import Invalid, raw_refs, require, validate


class Attempt:
    def __init__(self, event):
        self.start = event
        self.context = event['data']
        self.data = {}
        self.producers = {}
        self.times = {}
        self.raw = set()
        self.commitments = set()
        self.elapsed_ns = None
        self.grade_hash = None
        self.confirmation_hash = None
        self.corrections = 0
        self.stage = 'new'
        self.last = None
        self.reconciled = False

    def _after(self, event, realm):
        d = event['data']
        origin, outcome, result = d['origin'], d['outcome'], d['result']
        authority = self.data.get('authority', {}).get('status')
        choice = self.data.get('decision', {}).get('choice')
        dispatched = 'action' in self.data
        if outcome != 'completed' and outcome != 'reported':
            require(d['reason'] is not None, 'reason required')
        if authority == 'denied':
            require(outcome == 'denied', 'must preserve denial')
        if outcome == 'denied':
            require(authority == 'denied', 'missing denial')
        if outcome in ('denied', 'no_run'):
            require(not dispatched and choice is not None, 'not a pre-action exit')
        elif outcome == 'reported':
            require(choice == 'report' and not dispatched and origin in
                    ('estimated', 'source_verified', 'measured_elsewhere'),
                    'invalid report origin')
            require(origin == 'source_verified' or result is not None, 'empty report')
            if origin == 'estimated':
                require(result['observed'] is None, 'estimate cannot assert observation')
        elif outcome in ('completed', 'failed'):
            require(dispatched, 'missing action')
            if outcome == 'completed':
                require(result is not None, 'completed without result')
        if not dispatched and outcome != 'reported':
            require(result is None and origin == 'unknown', 'fabricated measurement')
        if origin == 'unknown':
            require(result is None and d['basis'] is None and d['reason'] is not None,
                    'unknown needs a reason, not numbers')
        else:
            require(d['basis'] is not None, 'missing provenance basis')
        if dispatched and origin != 'unknown':
            require(origin == ('dry_run' if realm == 'fixture' else 'measured_here'),
                    'root or origin mismatch')
            require(result is not None, 'missing local result')
        if event['clock_id'] == self.start['clock_id']:
            self.elapsed_ns = event['monotonic_ns'] - self.start['monotonic_ns']
        elif dispatched and result is not None:
            raise Invalid('cannot time across clock domains')
        if dispatched and result is not None:
            require(result['resources']['occupied_ns'] <= self.elapsed_ns,
                    'occupied exceeds attempt interval')
        self.stage = 'restore_due' if 'lease' in self.data else 'assess'

    def _restore(self, kind, d):
        entry = self.data.get('snapshot', {}).get('entry')
        if kind == 'recovery':
            require(self.stage == 'quarantined' and d['readback'] == entry,
                    'recovery needs clearance and matching state')
            self.stage = 'recovered_abort'
            return
        require(self.stage == 'restore_due', 'unexpected restoration')
        status = d['status']
        if status in ('match', 'unchanged'):
            require(d['proof'] is not None and d['readback'] == entry,
                    'unproved restoration')
            require((status == 'unchanged') == (entry is None), 'snapshot mismatch')
            self.stage = 'assess'
        else:
            if status == 'mismatch':
                require(entry and d['readback'] and entry != d['readback'] and d['proof'],
                        'unproved mismatch')
            else:
                require(d['readback'] is None, 'unknown readback must be null')
            self.stage = 'quarantined'

    def apply(self, event, record_hash, realm, revoked):
        kind, d, producer = event['kind'], event['data'], event['producer']
        clock, ns = event['clock_id'], event['monotonic_ns']
        require(self.last == event['cause'], 'stale or unrelated cause')
        require(ns >= self.times.get(clock, 0), 'monotonic clock regressed')
        controller = self.context['controller_id']
        if kind in ('before', 'decision', 'next_decision'):
            require(producer == controller, 'wrong controller')
        if kind in ('authority', 'restoration', 'recovery', 'grade', 'correction',
                    'confirmation', 'revoke'):
            require(producer not in (controller, self.producers.get('action')),
                    'independent evidence required')
        if kind in ('lease', 'snapshot', 'action', 'confirmation'):
            require(not revoked, 'revoked')

        if kind == 'before':
            require(self.stage == 'new', 'reused measurement')
            self.stage = 'intent'
        elif kind == 'decision':
            require(self.stage == 'intent' and d['choice'] in
                    ('measure_once', 'abstain', 'report'), 'invalid initial decision')
            self.stage = 'decided'
        elif kind == 'authority':
            require(self.stage == 'decided' and self.data['decision']['choice'] == 'measure_once',
                    'no request for authority')
            self.stage = 'authority_recorded'
        elif kind == 'lease':
            require(self.stage == 'authority_recorded' and
                    self.data['authority']['status'] == 'granted', 'no recorded grant')
            self.stage = 'leased'
        elif kind == 'snapshot':
            require(self.stage == 'leased', 'not leased')
            self.stage = 'armed'
        elif kind == 'action':
            require(self.stage == 'armed', 'no durable armed snapshot')
            require(producer != self.producers['authority'],
                    'authority and action require distinct producers')
            self.stage = 'dispatched'
        elif kind == 'after':
            require(self.stage in ('intent', 'decided', 'authority_recorded', 'leased',
                                   'armed', 'dispatched'), 'unexpected outcome')
            self._after(event, realm)
        elif kind in ('restoration', 'recovery'):
            self._restore(kind, d)
        elif kind in ('grade', 'correction'):
            if kind == 'grade':
                require(self.stage == 'assess' and self.data['after']['result'] is not None,
                        'no result to grade')
            else:
                require(self.grade_hash == d['supersedes'], 'stale grade correction')
                self.corrections += 1
                self.data.pop('next_decision', None)
                self.data.pop('confirmation', None)
                self.confirmation_hash = None
                d = d['grade']
            self.data['grade'] = d
            self.producers['grade'] = producer
            self.grade_hash = record_hash
            self.stage = 'graded'
        elif kind == 'confirmation':
            require(self.stage == 'graded' and d['grade'] == self.grade_hash,
                    'confirmation must bind current grade')
            require(producer != self.producers['grade'], 'grader cannot confirm itself')
            if d['status'] == 'confirmed':
                require(d['proof'] and d['long_run'] and self.data['grade']['verdict'] == 'pass',
                        'incomplete confirmation')
            self.confirmation_hash = record_hash
            self.stage = 'reviewed'
        elif kind == 'next_decision':
            require(self.stage in ('assess', 'graded', 'reviewed', 'recovered_abort'),
                    'unresolved attempt')
            choices = {'stop', 'hold', 'reject'}
            if not revoked and self.stage != 'recovered_abort':
                choices.add('next_candidate')
                if self.stage == 'reviewed' and self.data['confirmation']['status'] == 'confirmed':
                    choices.add('retain')
            require(d['choice'] in choices, 'invalid disposition')
            self.reconciled = True
            self.stage = 'closed'
        elif kind == 'revoke':
            require('revoke' not in self.data, 'already revoked')
        else:
            raise Invalid('unknown transition')

        if kind != 'correction':
            self.data[kind] = d
        self.producers[kind] = producer
        self.raw.update(raw_refs(event))
        self.commitments.add(record_hash)
        if kind == 'before':
            self.commitments.update(d[k] for k in ('build_id', 'release_id', 'plan_digest',
                                                   'registry_id', 'controller_sha256',
                                                   'environment_sha256') if d[k] is not None)
            self.commitments.add(d['model']['revision'])
            self.commitments.update(d['inputs'].values())
        elif kind in ('decision', 'next_decision'):
            self.commitments.update(d['inputs'])
        elif kind in ('grade', 'correction'):
            self.commitments.add(d['rubric'])
        self.times[clock] = ns
        self.last = record_hash


class History:
    """One replay space per journal. The order of attempts is first intent order."""

    def __init__(self, realm):
        self.realm = realm
        self.attempts = {}
        self.by_id = {}
        self.jobs = set()
        self.leases = set()
        self.fences = {}
        self.revoked_proofs = set()

    def revoked(self, attempt):
        grant = attempt.data.get('authority', {}).get('proof')
        return 'revoke' in attempt.data or grant in self.revoked_proofs

    def add(self, record):
        event = record['event']
        validate(event)
        kind, mid, data = event['kind'], event['measurement_id'], event['data']
        require(event['event_id'] not in self.by_id, 'duplicate event')
        if kind == 'before':
            require(mid not in self.attempts, 'duplicate intent')
            self.attempts[mid] = Attempt(event)
        require(mid in self.attempts, 'missing intent')
        attempt = self.attempts[mid]
        if kind == 'lease':
            target = data['target_id']
            require(data['lease_id'] not in self.leases and
                    data['fence'] > self.fences.get(target, 0), 'lease or fence reuse')
            for other in self.attempts.values():
                if 'lease' in other.data and not other.reconciled:
                    require(other.data['lease']['target_id'] != target and
                            other.context['device_group'] != attempt.context['device_group'],
                            'unreconciled lease')
            self.leases.add(data['lease_id'])
            self.fences[target] = data['fence']
        if kind == 'action':
            require(data['job_id'] not in self.jobs, 'duplicate job')
            self.jobs.add(data['job_id'])
        attempt.apply(event, record['digest'], self.realm, self.revoked(attempt))
        # Either record may arrive first. Never propagate an absent proof.
        if kind in ('authority', 'revoke') and 'revoke' in attempt.data:
            proof = attempt.data.get('authority', {}).get('proof')
            if proof is not None:
                self.revoked_proofs.add(proof)
        self.by_id[event['event_id']] = record
