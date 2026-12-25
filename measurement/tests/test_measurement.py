"""Synthetic schema, lifecycle, grading and export acceptance cases."""

from copy import deepcopy
from dataclasses import replace
from math import gcd

from measurement import IntegrityError, Invalid, Journal, canonical, validate
from measurement.schema import ORIGINS
from .support import Synthetic, context, decision, empty, grade, h, treatment


class ContractTests(Synthetic):
    def test_closed_schema_and_pre_release_build(self):
        f = self.new()
        before = f.event('before', context())
        validate(before)
        for change in ({'schema': 'lab/experiment/2.0.0'}, {'extra': 'grant'},
                       {'utc': '2026-02-30T00:00:00Z'}, {'utc': '2026-01-01T00:00:00+02:00'},
                       {'clock_id': ''}, {'monotonic_ns': True}, {'monotonic_ns': -1},
                       {'monotonic_ns': 1.0}, {'monotonic_ns': 2**64}):
            with self.subTest(fields=list(change)), self.assertRaises(Invalid):
                f.j.append({**before, **change})
        for change in ({'inputs': {}}, {'registry_id': 'z' * 64}, {'seeds': {'a': False}},
                       {'budget': {'memory_mb': 1}}, {'build_id': h('release')},
                       {'requested': {**treatment(), 'authority': 'granted'}}):
            with self.subTest(fields=list(change)), self.assertRaises(Invalid):
                f.j.append({**before, 'data': {**context(), **change}})
        self.assertEqual(f.j.records(), ())
        f.begin(release_id=None)
        self.assertEqual(f.j.records()[0]['event']['data']['build_id'], h('candidate'))

    def test_each_context_binding_required(self):
        # Validation reads only the event, not the journal's raw proof objects.
        f = self.new(seed_proofs=False)
        for field in context():
            data = context()
            del data[field]
            with self.subTest(field=field), self.assertRaises(Invalid):
                validate(f.event('before', data))

    def test_decision_is_one_type_and_cannot_grant(self):
        f = self.new()
        f.begin()
        for invalid in ({'choice': 'measure_once', 'rationale': 'test'},
                        {'outcome': 'reject', 'reason': 'test'}, decision('retain'),
                        {**decision('measure_once'), 'grant': True}):
            with self.assertRaises(Invalid):
                f.send('decision', invalid)
        f.send('decision', decision('measure_once'))
        with self.assertRaises(Invalid):
            f.lease()
        with self.assertRaises(Invalid):
            f.send('authority', {'status': 'granted', 'proof': h('grant')},
                   producer='synthetic-controller')
        with self.assertRaises(Invalid):
            f.send('authority', {'status': 'granted', 'proof': h('absent')})
        with self.assertRaises(Invalid):
            f.action()
        self.assertFalse(f.row()['action_recorded'])

    def test_authority_producer_cannot_record_action(self):
        f = self.new()
        f.begin()
        f.send('decision', decision('measure_once'))
        f.send('authority', {'status': 'granted', 'proof': h('grant')},
               producer='synthetic-issuer')
        f.lease()
        f.arm_snapshot()
        armed = f.j.verify()
        action = {'job_id': 'j1', 'binding': h('binding'), 'resolved': treatment()}
        with self.assertRaises(Invalid):
            f.send('action', action, producer='synthetic-issuer')
        self.assertEqual(f.j.verify(), armed)
        self.assertFalse(f.row()['action_recorded'])
        f.send('action', action)  # Same event and job IDs, independent worker.
        self.assertTrue(f.row()['action_recorded'])

    def test_cause_idempotence_and_immutable_ids(self):
        f = self.new()
        first = f.begin()
        event = f.j.records()[0]['event']
        f.request()
        self.assertEqual(f.j.append(event), first)
        self.assertEqual(len(f.j.records()), 3)
        with self.assertRaises(Invalid):
            f.j.append({**event, 'utc': '2026-01-01T00:00:00Z'})
        with self.assertRaises(Invalid):
            f.send('after', empty(), cause=first)
        with self.assertRaises(Invalid):
            f.send('before', context(), cause=None)
        with self.assertRaises(Invalid):
            f.send('after', empty(), measurement_id='other')
        self.assertEqual(f.j.verify(), f.last)

    def test_no_run_and_denial_have_no_numbers(self):
        for status, outcome in (('denied', 'denied'), ('missing', 'no_run'), (None, 'no_run')):
            f = self.new()
            f.begin()
            if status:
                f.request(status)
            else:
                f.send('decision', decision('abstain'))
            with self.assertRaises(Invalid):
                f.lease()
            with self.assertRaises(Invalid):
                f.send('after', {**f.result(), 'outcome': outcome, 'reason': 'test'})
            f.send('after', empty(outcome))
            with self.assertRaises(Invalid):
                f.send('grade', grade())
            f.close()
            row = f.row()
            self.assertEqual((row['outcome'], row['stage']), (outcome, 'closed'))
            for key in ('occupied_ns', 'peak_bytes', 'verified_positive', 'vu_per_min_ratio',
                        'grade', 'restoration'):
                self.assertIsNone(row[key])
            self.assertFalse(row['action_recorded'])

    def test_origin_variants_and_root_separation(self):
        f = self.new()
        observed = {'unknown'}
        for origin in ('estimated', 'source_verified', 'measured_elsewhere'):
            f.begin()
            f.send('decision', decision('report'))
            d = {**f.result(), 'outcome': 'reported', 'origin': origin}
            with self.assertRaises(Invalid):
                f.send('after', {**d, 'basis': None})
            if origin == 'estimated':
                with self.assertRaises(Invalid):
                    f.send('after', d)
                d['result'].update(observed=None, readback=None)
            if origin == 'source_verified':
                d['result'] = None
            f.send('after', d)
            f.close()
            observed.add(f.row()['origin'])
        f.dispatch()
        with self.assertRaises(Invalid):
            f.send('after', {**f.result(), 'origin': 'measured_here'})
        f.send('after', f.result())
        observed.add(f.row()['origin'])
        other = self.new('live')
        other.dispatch()
        with self.assertRaises(Invalid):
            other.send('after', {**other.result(), 'origin': 'dry_run'})
        other.send('after', other.result())
        observed.add(other.row()['origin'])
        self.assertEqual(observed, set(ORIGINS))
        self.assertEqual(f.view()['confirmed_frontier'], [])

    def test_duration_never_uses_utc_or_another_clock(self):
        f = self.new()
        f.dispatch()
        with self.assertRaises(Invalid):
            f.send('after', f.result(), monotonic_ns=1)
        with self.assertRaises(Invalid):
            f.send('after', f.result(), clock_id='different')
        f.send('after', f.result(), utc='2025-01-01T00:00:00Z')
        self.assertEqual(f.row()['attempt_ns'], 6_000_000_000)
        g = self.new()
        g.dispatch()
        g.send('after', empty(), clock_id='rebooted', monotonic_ns=0)
        self.assertIsNone(g.row()['attempt_ns'])
        self.assertIsNone(g.row()['occupied_ns'])

    def test_resource_units_and_monotonic_limits(self):
        f = self.new()
        f.dispatch()
        for change in ({'energy_uj': 1}, {'energy_domain': 'unknown'}, {'tokens': -1},
                       {'occupied_ns': 0}, {'occupied_ns': 7_000_000_000},
                       {'engine_ns': 3_000_000_000}, {'mb': 1}):
            with self.subTest(change=change), self.assertRaises(Invalid):
                f.send('after', f.result(**change))
        f.send('after', f.result(energy_uj=0, energy_domain='synthetic', temperature_mc=-50))
        self.assertEqual(f.j.verify(), f.last)


class RecoveryTests(Synthetic):
    def test_interruption_before_decision_and_before_snapshot(self):
        f = self.new()
        f.begin()
        f.send('after', empty())
        f.close('hold')
        f.begin()
        f.request()
        f.lease()
        with self.assertRaises(Invalid):
            f.action()
        f.send('after', empty())
        with self.assertRaises(Invalid):
            f.close()
        with self.assertRaises(Invalid):
            f.restore('match')
        f.restore('unchanged')
        f.close('stop')
        self.assertEqual(f.row()['restoration'], 'unchanged')
        self.assertEqual(f.view()['confirmed_frontier'], [])

    def test_missing_restoration_quarantines_and_blocks_reuse(self):
        f = self.new()
        f.dispatch()
        f.send('after', empty())
        f.restore('unknown')
        self.assertEqual(f.row()['stage'], 'quarantined')
        with self.assertRaises(Invalid):
            f.close()
        f.begin()
        f.request()
        with self.assertRaises(Invalid):
            f.lease()
        self.assertEqual(f.view()['history'][0]['stage'], 'quarantined')

    def test_failed_normal_restore_only_recovers_to_abort(self):
        f = self.new('live')
        f.dispatch()
        f.send('after', f.result())
        with self.assertRaises(Invalid):
            f.send('restoration', {'status': 'match', 'readback': h('readback'),
                                   'proof': h('restore')})
        f.restore('mismatch')
        correction = {'clearance': h('clearance'), 'proof': h('restore'), 'readback': h('entry')}
        with self.assertRaises(Invalid):
            f.send('recovery', {**correction, 'clearance': None})
        with self.assertRaises(Invalid):
            f.send('recovery', correction, producer='synthetic-worker')
        f.send('recovery', correction)
        with self.assertRaises(Invalid):
            f.send('grade', grade())
        with self.assertRaises(Invalid):
            f.close('next_candidate')
        f.close('reject')
        self.assertTrue(f.row()['recovered_abort'])
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [])

    def test_next_candidate_new_arm_fence_and_job(self):
        f = self.new()
        f.dispatch()
        f.send('after', {**f.result(), 'outcome': 'failed', 'reason': 'synthetic-error'})
        f.restore()
        f.close('next_candidate')
        f.begin(requested=treatment(4))
        f.request()
        with self.assertRaises(Invalid):
            f.lease(fence=1)
        with self.assertRaises(Invalid):
            f.lease(lease_id='l1')
        f.lease()
        f.arm_snapshot()
        with self.assertRaises(Invalid):
            f.action(job_id='j1')
        f.action(resolved=treatment(4))
        self.assertEqual([r['stage'] for r in f.view()['history']], ['closed', 'dispatched'])


class ProjectionTests(Synthetic):
    def test_empty_and_allowlist(self):
        f = self.new()
        self.assertEqual(f.view()['history'], [])
        self.assertEqual(f.view()['confirmed_frontier'], [])
        f.complete()
        export = f.j.project(f.review())
        self.assertNotIn(b'synthetic', export)
        self.assertNotIn(h('basis').encode(), export)
        self.assertNotIn(f.last.encode(), export)
        self.assertNotIn(b'2026-', export)
        self.assertIn(b'synthetic', canonical(list(f.j.records())))
        self.assertEqual(f.row()['vu_per_min_ratio'], [210, 1])
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [])

    def test_live_format_requires_fresh_external_scope_and_confirmation(self):
        f = self.new('live')
        f.complete()
        r = f.review()
        self.assertEqual(f.view()['confirmed_frontier'], [])
        self.assertEqual(f.view(r)['confirmed_frontier'], [1])
        with self.assertRaises(Invalid):
            f.view({'confirmed': True})
        for attr in ('release_id', 'build_id', 'registry_id', 'plan_digest', 'tip', 'plan_id',
                     'confirmations'):
            wrong = {'confirmations': frozenset(), 'plan_id': 'P00'}.get(attr, h('wrong'))
            with self.subTest(attr=attr):
                self.assertFalse(f.row(replace(r, **{attr: wrong}))['eligible'])
        for revoked in (h('grant'), h('release'), f.hashes['confirmation'], f.hashes['grade'],
                        f.hashes['authority']):
            with self.subTest(revoked=revoked):
                self.assertFalse(f.row(replace(r, revoked=frozenset([revoked])))['eligible'])

    def test_missing_and_inconsistent_points_never_dominate(self):
        f = self.new('live')
        f.complete()
        f.complete(before={'release_id': None})
        f.complete(result=f.result(peak_bytes=None))
        f.complete(result=f.result(peak_bytes=2048))
        f.complete(grading=grade(uncertainty=None))
        f.complete(grading=grade(negative_failures=1))
        f.complete(grading=grade(verified_positive=None))
        result = f.result()
        result['result'].update(observed=None, readback=None)
        f.complete(result=result)
        result = f.result()
        result['result']['observed'] = treatment(1)
        f.complete(result=result)
        view = f.view(f.review())
        self.assertEqual(view['confirmed_frontier'], [1])
        self.assertEqual(sum(row['eligible'] for row in view['history']), 1)

    def test_missing_raw_evidence_is_not_a_zero(self):
        f = self.new('live')
        f.complete()
        r = f.review()
        (f.path / 'raw' / h('basis')).unlink()
        with self.assertRaises(IntegrityError):
            f.j.verify()
        self.assertTrue(f.row(r)['missing_raw'])
        self.assertEqual(f.view(r)['confirmed_frontier'], [])

    def test_unconfirmed_unfinished_and_revoked_points(self):
        f = self.new('live')
        f.dispatch()
        f.send('after', f.result())
        f.restore()
        f.send('grade', grade())
        self.assertFalse(f.row(f.review())['eligible'])
        f.confirm('unconfirmed')
        f.close('hold')
        f.complete()
        f.complete()
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [2, 3])
        f.send('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [])
        self.assertTrue(all(r['revoked'] for r in f.view()['history']))
        f.begin()
        f.request()
        with self.assertRaises(Invalid):
            f.lease()

    def test_grant_revocation_in_either_order(self):
        grant = ('authority', {'status': 'granted', 'proof': h('grant')})
        revoke = ('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
        projections = []
        for first, second in ((revoke, grant), (grant, revoke)):
            f = self.new('live')
            f.complete()  # Earlier retained point using this grant.
            f.begin()
            f.send('decision', decision('measure_once'))
            f.send(*first)
            self.assertEqual(f.view(f.review())['confirmed_frontier'], [1])
            f.send(*second)
            self.assertEqual(f.view(f.review())['confirmed_frontier'], [])
            with self.assertRaises(Invalid):
                f.lease()
            f.send('after', empty('no_run'))
            f.close()
            f.begin()
            self.assertFalse(f.row()['revoked'])  # No proof is not a shared grant.
            f.request()
            with self.assertRaises(Invalid):
                f.lease()
            f.send('after', empty('no_run'))
            f.close()
            f.begin()
            f.send('decision', decision('measure_once'))
            other = f.j.put_raw(b'synthetic:other-grant')
            f.send('authority', {'status': 'granted', 'proof': other})
            f.lease()
            self.assertEqual([r['revoked'] for r in f.view()['history']],
                             [True, True, True, False])
            projections.append(f.j.project(f.review()))
        self.assertEqual(*projections)

    def test_superseding_grade_invalidates_confirmation_and_decision(self):
        f = self.new('live')
        f.complete()
        prior = f.review()
        old = f.hashes['grade']
        prefix = (f.path / 'events.jsonl').read_bytes()
        data = {'reason': 'regrade', 'supersedes': old,
                'grade': grade(verdict='fail', verified_positive=0, proof=h('corrected'))}
        new = f.send('correction', data)
        self.assertTrue((f.path / 'events.jsonl').read_bytes().startswith(prefix))
        self.assertEqual(f.row()['grade'], 'fail')
        self.assertIsNone(f.row()['next_decision'])
        self.assertIsNone(f.row()['reported_confirmation'])
        self.assertFalse(f.row(prior)['eligible'])
        with self.assertRaises(Invalid):
            f.send('correction', data)
        with self.assertRaises(Invalid):
            f.confirm()
        f.send('correction', {**data, 'supersedes': new, 'grade': grade(verified_positive=4)})
        self.assertFalse(f.row(f.review())['eligible'])
        with self.assertRaises(Invalid):
            f.send('confirmation', {'grade': old, 'proof': h('confirm'),
                                    'status': 'confirmed', 'long_run': h('long_run')})
        f.confirm()
        f.close('retain')
        self.assertFalse(f.row(replace(prior, tip=f.last))['eligible'])
        self.assertEqual(f.row(f.review())['vu_per_min_ratio'], [120, 1])
        self.assertEqual(f.row()['corrections'], 2)
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [1])
        self.assertEqual(Journal(f.base, 'live').verify(), f.last)

    def test_corrected_disposition_blocks_conflicting_leases_until_closed(self):
        f = self.new()
        f.complete()
        corrected = f.send('correction', {'reason': 'regrade', 'supersedes': f.hashes['grade'],
                                           'grade': grade(verdict='fail')})
        for group, target in (('other-group', 'synthetic-target'),
                              ('synthetic-group', 'other-target')):
            f.begin(device_group=group)
            f.request()
            with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
                f.lease(target_id=target)
            f.send('after', empty('no_run'))
            f.close()
        f.begin(device_group='other-group')
        f.request()
        f.lease(target_id='other-target')
        f.send('after', empty('interrupted'))
        f.send('restoration', {'status': 'unchanged', 'readback': None, 'proof': h('restore')})
        f.close()
        latest_arm = f.arm
        f.arm, f.last = 1, corrected
        f.close()
        f.arm = latest_arm
        f.begin()
        f.request()
        f.lease()

    def test_exact_frontier_is_cohort_local(self):
        f = self.new('live')
        f.complete()
        f.complete(result=f.result(occupied_ns=1_999_999_999, peak_bytes=500))
        f.complete(result=f.result(peak_bytes=400))
        f.complete(before={'lane': 'different'}, result=f.result(peak_bytes=700))
        self.assertEqual(f.view(f.review())['confirmed_frontier'], [2, 3, 4])

    def test_valid_large_count_rebuilds_without_float_rounding(self):
        f = self.new()
        n = 2**63 - 1
        f.complete(grading=grade(verified_positive=n), result=f.result(occupied_ns=123457))
        scale = gcd(n * 60_000_000_000, 123457)
        self.assertEqual(f.row()['vu_per_min_ratio'], [n * 60_000_000_000 // scale, 123457 // scale])
