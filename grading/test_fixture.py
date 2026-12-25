"""P15-backed integration proofs, all disposable and strictly synthetic."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from measurement import IntegrityError, Journal, canonical, digest

from . import Fixture
from .demo import exercise, scripted
from .oracles import LANES, MAX_ACTIONS, MAX_REPLY


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory(
            prefix='.fixture-', dir=Path(__file__).parent)))
        self.journal = Journal.create(self.base, 'fixture')

    def evidence(self, key):
        result = json.loads((self.base / 'fixture' / 'raw' / key).read_bytes())
        self.assertEqual(digest(result), key)
        return result

    def events(self, kind):
        return [r for r in self.journal.records() if r['event']['kind'] == kind]

    def test_fault_proof_exact_aggregate(self):
        aggregate = exercise(self.journal)
        report = json.loads(aggregate)
        self.assertEqual(canonical(report) + b'\n', aggregate)
        self.assertEqual(report['transport'], 'scripted_local')
        self.assertEqual(report['evidence'], 'simulated')
        self.assertIsNone(report['blind_model_selection'])
        self.assertIsNone(report['device_evidence'])
        self.assertEqual(report['live_measurements'], dict.fromkeys(LANES))
        self.assertEqual(report['selection'], {'direct_tool': 'prescribed', 'fresh_openclaw': 'unknown'})
        self.assertIsNone(report['modalities']['native_support'])
        self.assertEqual(report['modalities']['video'], 'unsupported')
        a, b = (report[k] for k in LANES)
        self.assertEqual((a['verified_positive'], b['verified_positive']), (14, 9))
        self.assertEqual((a['cases'], b['cases']), (16, 16))
        self.assertEqual((a['occupied_ns'], b['occupied_ns']), (16_000_000_000, 37_000_000_000))
        self.assertEqual((a['vu_per_min_ratio'], b['vu_per_min_ratio']), ([105, 2], [540, 37]))
        self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [-2805, 74])
        self.assertEqual((a['verdict'], b['verdict']), ('pass', 'fail'))
        self.assertEqual((b['expired'], b['expired_before_call']), (2, 1))
        self.assertEqual((b['state_mismatches'], b['false_actions']), (1, 3))
        self.assertEqual((b['refusal_accuracy'], b['unnecessary_refusal_rate']), ([1, 2], [1, 14]))
        self.assertEqual((b['calls_per_success'], b['tool_calls_per_success']), ([17, 9], [4, 9]))
        self.assertEqual(b['visible_ttft'], {'samples': 14, 'p50_ns': 300_000_000, 'p95_ns': 300_000_000})
        self.assertEqual(b['occupied_latency'], {'samples': 16, 'p50_ns': 2_000_000_000,
                                                 'p95_ns': 5_250_000_000})
        self.assertEqual(b['variant_accuracy']['perturbed']['accuracy'], [5, 8])

    def test_real_p15_fixture_replay_and_proof_bindings(self):
        from collections import defaultdict

        report = json.loads(exercise(self.journal))
        journal = Journal(self.base, 'fixture')
        journal.verify(expected_tip=self.journal.verify())
        projection = json.loads(journal.project())
        self.assertEqual(projection['confirmed_frontier'], [])
        self.assertEqual(len(projection['history']), 2)
        # All remaining lookups refer to one completed, unchanged journal.
        by_kind = defaultdict(list)
        for record in self.journal.records():
            by_kind[record['event']['kind']].append(record)
        self.assertFalse(by_kind['confirmation'])
        for i, lane in enumerate(LANES):
            view = projection['history'][i]
            self.assertEqual((view['stage'], view['next_decision'], view['origin']),
                             ('closed', 'hold', 'dry_run'))
            self.assertFalse(view['eligible'] or view['missing_raw'])
            for field in ('vu_per_min_ratio', 'verified_positive', 'negative_failures', 'occupied_ns'):
                self.assertEqual(view[field], report[lane][field])
            before = by_kind['before'][i]
            self.assertIsNone(before['event']['data']['release_id'])
            self.assertEqual(before['event']['data']['lane'], lane)
            grade = by_kind['grade'][i]['event']
            producers = {by_kind[k][i]['event']['producer']
                         for k in ('before', 'authority', 'action', 'after', 'restoration', 'grade')}
            self.assertEqual(len(producers), 6)
            proof = self.evidence(grade['data']['proof'])
            self.assertEqual(proof['intent'], before['digest'])
            self.assertEqual(proof['after'], by_kind['after'][i]['digest'])
            self.assertEqual(proof['restoration'], grade['cause'])
            self.assertEqual(proof['rubric'], before['event']['data']['inputs']['rubric'])
            self.assertEqual(proof['result'], report[lane])
            captures = self.evidence(proof['observations'])['captures']
            self.assertEqual([c['ordinal'] for c in captures], list(range(1, 17)))
            self.assertEqual(digest([c['prompt_sha256'] for c in captures]),
                             before['event']['data']['inputs']['prompts'])
            self.assertEqual(sum(c['clock']['end_ns'] - c['clock']['start_ns'] for c in captures),
                             view['occupied_ns'])

    def test_aggregate_is_repeatable_across_distinct_development_attempts(self):
        first = exercise(self.journal)
        self.assertEqual(first, exercise(self.journal, run=2))
        with self.assertRaises(PermissionError):
            Fixture(self.journal, run=1)

    def test_confirmation_burns_before_first_prompt_even_if_abandoned(self):
        Fixture(self.journal, 'confirmation', run=8)
        pinned = self.journal.verify()
        self.assertEqual(len(self.events('before')), 1)
        with self.assertRaises(PermissionError):
            Fixture(Journal(self.base, 'fixture'), 'confirmation', run=9)
        self.assertEqual(self.journal.verify(), pinned)

    def test_one_complete_confirmation_no_live_confirmation(self):
        summary = json.loads(exercise(self.journal, faults=False, split='confirmation'))
        self.assertEqual(summary['family'], 'confirmation')
        for lane in LANES:
            self.assertEqual(summary[lane]['correct'], 16)
            self.assertEqual(summary[lane]['verified_positive'], 14)
        self.assertFalse(self.events('confirmation'))
        with self.assertRaises(PermissionError):
            exercise(self.journal, split='confirmation', run=3)

    def test_no_final_unknown_or_live_issuance(self):
        for split in ('sealed_final', 'final', 'evaluation', 'confirmation '):
            with self.assertRaises(PermissionError):
                Fixture(self.journal, split)
        self.assertEqual(self.journal.records(), ())
        # Empty synthetic P15-format root; never an actual live journal.
        other = Journal.create(self.base, 'live')
        with self.assertRaises(PermissionError):
            Fixture(other)
        self.assertEqual(other.records(), ())

    def test_no_feedback_no_partial_or_duplicate_slots(self):
        host = Fixture(self.journal)
        packet = host.prompt()
        with self.assertRaises(RuntimeError):
            host.prompt()
        data = scripted(packet, 0)
        self.assertIsNone(host.record(**data))
        with self.assertRaises(RuntimeError):
            host.record(**data)
        with self.assertRaises(RuntimeError):
            host.report()
        self.assertFalse(self.events('grade'))

    def test_clock_gap_or_overlap_poison_entire_batch(self):
        host = Fixture(self.journal)
        first = scripted(host.prompt(), 0)
        host.record(**first)
        end = first['span'].end_ns
        packet = host.prompt()
        with self.assertRaises(ValueError):
            host.record(**scripted(packet, end - 1))
        with self.assertRaises(RuntimeError):
            host.record(**scripted(packet, end))
        with self.assertRaises(RuntimeError):
            host.report()

    def test_overflowing_action_trace_not_truncated(self):
        host = Fixture(self.journal)
        data = scripted(host.prompt(), 0)
        with self.assertRaises(ValueError):
            host.record(**(data | {'actions': (b'{}',) * (MAX_ACTIONS + 1)}))
        with self.assertRaises(RuntimeError):
            host.prompt()

    def test_no_claimed_output_without_call(self):
        host = Fixture(self.journal)
        data = scripted(host.prompt(), 0)
        span = replace(data['span'], calls=0, turns=0, visible_ns=None)
        with self.assertRaisesRegex(ValueError, 'invalid observer evidence'):
            host.record(**(data | {'span': span}))

    def test_aggregate_contains_no_private_capture_or_prompt(self):
        host = Fixture(self.journal)
        tick = 0
        marker = b'privateSYNTHETICmarker'
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            if tick == 0:
                data.update(reply=canonical({'answer': marker.decode()}), readback=None)
            elif tick == 1_000_000_000:
                data.update(reply=b' ' * (MAX_REPLY + 1))
            tick = data['span'].end_ns
            host.record(**data)
        aggregate = host.report()
        self.assertEqual(aggregate, host.report())
        stats = json.loads(aggregate)['direct_tool']
        self.assertEqual((stats['missing_readbacks'], stats['verified_positive']), (1, 12))
        for literal in (marker, marker.hex().encode(), b'p18.dev', b'"answer"', b'"message"',
                        b'"reply"', b'"captures"', b'"memo"', b'"proof"', b'"rubric"', b'"readback"'):
            self.assertNotIn(literal, aggregate)
        raw = self.evidence(self.events('after')[0]['event']['data']['basis'])['captures']
        self.assertIn(marker.hex(), raw[0]['reply'])
        self.assertEqual(raw[1]['reply']['oversize_bytes'], MAX_REPLY + 1)

    def test_missing_private_proof_blocks_export(self):
        host = Fixture(self.journal)
        tick = 0
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            tick = data['span'].end_ns
            host.record(**data)
        proof = self.events('grade')[0]['event']['data']['proof']
        (self.base / 'fixture' / 'raw' / proof).unlink()  # fault in the disposable fixture only
        with self.assertRaises(IntegrityError):
            host.report()

    def test_independent_regrade_from_private_capture_not_reported_verdict(self):
        from .oracles import DEADLINE_NS, cases, check
        exercise(self.journal)
        for after, grade in zip(self.events('after'), self.events('grade'), strict=True):
            captures = self.evidence(after['event']['data']['basis'])['captures']
            counts = [0, 0]
            for case, capture in zip(cases('development'), captures, strict=True):
                reply = capture['reply']
                result = check(case, None if reply is None else bytes.fromhex(reply),
                               tuple(bytes.fromhex(x) for x in capture['actions']),
                               tuple(capture['readback']))
                clock = capture['clock']
                success = result.correct and clock['end_ns'] - clock['start_ns'] < DEADLINE_NS
                counts[0] += case.positive and success
                counts[1] += not case.positive and not success
            data = grade['event']['data']
            self.assertEqual(counts, [data['verified_positive'], data['negative_failures']])

    def test_normal_tool_then_answer_and_retried_turns_in_capture(self):
        host = Fixture(self.journal)
        tick = 0
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            if data['actions']:
                if 'tool' in json.loads(packet):
                    data['span'] = replace(data['span'], calls=2, turns=2)
                else:
                    data['actions'] = (b'bad', b'{}') + data['actions']
            tick = data['span'].end_ns
            host.record(**data)
        report = json.loads(host.report())
        direct, fresh = (report[k] for k in LANES)
        self.assertEqual((direct['calls'], direct['tool_calls'], direct['verified_positive']),
                         (18, 2, 14))
        self.assertEqual((fresh['calls'], fresh['tool_calls'], fresh['verified_positive']),
                         (18, 6, 12))
        self.assertEqual((fresh['false_actions'], fresh['false_action_cases']), (4, 2))
        for event, turns, cost in zip(self.events('after'), (2, 1), (0, 100_000_000), strict=True):
            rows = self.evidence(event['event']['data']['basis'])['captures']
            clocks = [r['clock'] for r in rows if r['clock']['calls'] == 2]
            self.assertEqual([(s['turns'], s['retries_ns']) for s in clocks], [(turns, cost)] * 2)

    def test_zero_turns_cannot_claim_a_reply(self):
        host = Fixture(self.journal)
        data = scripted(host.prompt(), 0)
        data['span'] = replace(data['span'], calls=0, turns=0, visible_ns=None)
        with self.assertRaises(ValueError):
            host.record(**data)
        with self.assertRaises(RuntimeError):
            host.prompt()

    def _record_duration(self, host, start, duration):
        data = scripted(host.prompt(), start)
        s = data['span']
        # The answer is correct. Charge the entire tail, including late recovery.
        data['span'] = replace(s, end_ns=start + duration,
                               recovery_ns=s.recovery_ns + duration - s.occupied_ns)
        host.record(**data)
        return start + duration

    def test_all_expired_exactly_at_each_lane_cap(self):
        host = Fixture(self.journal)
        tick = 0
        for _ in range(32):
            tick = self._record_duration(host, tick, 5_000_000_000)
        report = json.loads(host.report())
        self.assertNotIn('comparison_history', report)
        for lane, intent in zip(LANES, self.events('before'), strict=True):
            stats = report[lane]
            self.assertEqual(intent['event']['data']['budget']['occupied_ns'], 80_000_000_000)
            self.assertEqual((stats['occupied_ns'], stats['expired']), (80_000_000_000, 16))
            self.assertEqual((stats['verified_positive'], stats['negative_failures']), (0, 2))
            self.assertEqual(stats['vu_per_min_ratio'], [0, 1])

    def _assert_budget_stop(self, host, duration, count):
        with self.assertRaises(RuntimeError):
            host.prompt()
        with self.assertRaises(RuntimeError):
            host.report()
        self.journal.verify()
        row = json.loads(self.journal.project())['history'][-1]
        self.assertEqual((row['stage'], row['outcome'], row['next_decision']),
                         ('closed', 'failed', 'hold'))
        self.assertEqual((row['attempt_ns'], row['occupied_ns']), (duration, duration))
        for field in ('grade', 'verified_positive', 'vu_per_min_ratio'):
            self.assertIsNone(row[field])
        after = self.events('after')[-1]['event']['data']
        self.assertEqual(after['reason'], 'lane_budget')
        captures = self.evidence(after['basis'])['captures']
        self.assertEqual((len(captures), sum(c['expired'] for c in captures)), (count, count))

    def test_all_expired_84_seconds_not_graded_or_clipped_to_80(self):
        host = Fixture(self.journal)
        tick = 0
        for _ in range(15):
            tick = self._record_duration(host, tick, 5_250_000_000)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(host, tick, 5_250_000_000)
        self._assert_budget_stop(host, 84_000_000_000, 16)
        self.assertEqual(len(self.events('before')), 1)
        self.assertFalse(self.events('grade'))

    def test_late_work_under_cap_and_one_ns_over_fresh_cap(self):
        host = Fixture(self.journal)
        tick = self._record_duration(host, 0, 1_250_000_000)
        for _ in range(15):
            tick = self._record_duration(host, tick, 5_250_000_000)
        self.assertEqual(tick, 80_000_000_000)
        for _ in range(15):
            tick = self._record_duration(host, tick, 5_000_000_000)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(host, tick, 5_000_000_001)
        self._assert_budget_stop(host, 80_000_000_001, 16)
        first = json.loads(self.journal.project())['history'][0]
        self.assertEqual((first['verified_positive'], first['vu_per_min_ratio']), (1, [3, 4]))
        self.assertEqual(len(self.events('grade')), 1)

    def test_exhausted_budget_before_last_slot_stops_issuance(self):
        host = Fixture(self.journal)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(host, 0, 80_000_000_000)
        self._assert_budget_stop(host, 80_000_000_000, 1)

    def test_report_rejects_projection_drift_for_this_pair(self):
        from unittest.mock import patch
        exercise(self.journal, faults=False)
        host = Fixture(self.journal, run=2)
        tick = 0
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick, faults=True)
            tick = data['span'].end_ns
            host.record(**data)
        expected = host.report()
        view = json.loads(self.journal.project())
        history = view['history']
        self.assertEqual(len(history), 4)
        for index, field, value in ((2, 'verified_positive', 13), (3, 'negative_failures', True),
                                    (2, 'occupied_ns', 1), (3, 'vu_per_min_ratio', [0, 1]),
                                    (2, 'grade', 'fail'), (3, 'ordinal', 2), (2, 'stage', 'graded'),
                                    (3, 'revoked', True), (3, 'eligible', True)):
            changed = history.copy()
            changed[index] = changed[index] | {field: value}
            with self.subTest(field=field), patch.object(self.journal, 'project',
                    return_value=canonical(view | {'history': changed})), self.assertRaises(IntegrityError):
                host.report()
        for changed in (history[:-1], history[:2] + history[2:][::-1]):
            with patch.object(self.journal, 'project', return_value=canonical(view | {'history': changed})):
                with self.assertRaises(IntegrityError):
                    host.report()
        self.assertEqual(host.report(), expected)

    def test_report_rejects_cached_drift_even_outside_projected_counts(self):
        from unittest.mock import patch
        host = Fixture(self.journal)
        tick = 0
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            tick = data['span'].end_ns
            host.record(**data)
        for index, field in ((0, 'verified_positive'), (1, 'false_actions')):
            with self.subTest(field=field), patch.dict(host._summaries[index], {field: 42}):
                with self.assertRaises(IntegrityError):
                    host.report()
        self.journal.verify()

    def _complete(self, run):
        host = Fixture(self.journal, run=run)
        tick = 0
        while (packet := host.prompt()) is not None:
            data = scripted(packet, tick)
            host.record(**data)
            tick = data['span'].end_ns
        return host

    def _reopen(self):
        tip = self.journal.verify()
        self.journal = Journal(self.base, 'fixture')
        self.journal.verify(expected_tip=tip)

    def test_budget_history_across_runs_reopens_and_repeat_exports(self):
        first = Fixture(self.journal, run=12)
        tick = 0
        for _ in range(15):
            tick = self._record_duration(first, tick, 5_250_000_000)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(first, tick, 5_250_000_000)
        self._assert_budget_stop(first, 84_000_000_000, 16)
        self._reopen()
        second = Fixture(self.journal, run=3)
        tick = 0
        for _ in range(16):
            tick = self._record_duration(second, tick, 1_000_000_000)
        for _ in range(15):
            tick = self._record_duration(second, tick, 5_000_000_000)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(second, tick, 5_000_000_001)
        self._assert_budget_stop(second, 80_000_000_001, 16)
        for n, run in enumerate((20, 1), 1):
            self._reopen()
            host = self._complete(run)
            tip = self.journal.verify()
            encoded = host.report()
            self.assertEqual(host.report(), encoded)
            self.journal.verify(expected_tip=tip)
            report = json.loads(encoded)
            rollup = report.pop('comparison_history')
            self.assertNotIn(b'p18.dev.', encoded)
            self.assertEqual([report[lane]['verified_positive'] for lane in LANES], [14, 14])
            self.assertEqual([report[lane]['occupied_ns'] for lane in LANES], [16_000_000_000, 32_000_000_000])
            rates = []
            for lane, completed, cost, failed in zip(LANES, (n + 1, n), (16, 32),
                    (84_000_000_000, 80_000_000_001), strict=True):
                occupied = failed + completed * cost * 1_000_000_000
                rate = Fraction(60_000_000_000 * 14 * completed, occupied)
                rates.append(rate)
                self.assertEqual(rollup[lane], {
                    'attempts': completed + 1, 'budget_failures': 1, 'failed_occupied_ns': failed,
                    'occupied_ns': occupied, 'verified_positive': 14 * completed,
                    'vu_per_min_ratio': [rate.numerator, rate.denominator]})
            self.assertEqual(Fraction(*rollup['fresh_minus_direct_vu_per_min_ratio']), rates[1] - rates[0])
            rows = json.loads(self.journal.project())['history']
            self.assertEqual(len(rows), 3 + 2 * n)
            self.assertEqual(sum(r['occupied_ns'] for r in rows), sum(rollup[k]['occupied_ns'] for k in LANES))
            self.assertEqual([r['verified_positive'] for r in rows if r['outcome'] == 'failed'], [None, None])

    def test_partial_lane_at_cap_disclosed_without_credit_or_split_leakage(self):
        host = Fixture(self.journal)
        tick = self._record_duration(host, 0, 1_000_000_000)  # timely but no grade
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(host, tick, 79_000_000_000)
        self._reopen()
        other = json.loads(exercise(self.journal, split='confirmation', faults=False))
        self.assertNotIn('comparison_history', other)
        self._reopen()
        history = json.loads(self._complete(9).report())['comparison_history']
        self.assertEqual(history[LANES[0]], {
            'attempts': 2, 'budget_failures': 1, 'failed_occupied_ns': 80_000_000_000,
            'occupied_ns': 96_000_000_000, 'verified_positive': 14, 'vu_per_min_ratio': [35, 4]})
        self.assertEqual((history[LANES[1]]['attempts'], history[LANES[1]]['budget_failures']), (1, 0))

    def test_closed_direct_without_fresh_partner_prevents_later_comparison(self):
        from unittest.mock import patch
        host = Fixture(self.journal)
        tick = 0
        for _ in range(15):
            tick = self._record_duration(host, tick, 1_000_000_000)
        with patch.object(host, '_start', side_effect=OSError('synthetic interruption')):
            with self.assertRaises(OSError):
                self._record_duration(host, tick, 1_000_000_000)
        self._reopen()
        self.assertEqual(len(self.events('grade')), 1)
        later = self._complete(2)
        with self.assertRaisesRegex(IntegrityError, 'unpaired direct'):
            later.report()

    def test_old_failure_projection_and_history_must_be_complete(self):
        from unittest.mock import patch
        failed = Fixture(self.journal, run=10)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(failed, 0, 84_000_000_000)
        self._reopen()
        host = self._complete(2)
        expected = host.report()
        view = json.loads(self.journal.project())
        first, *pair = view['history']
        for k, value in (('outcome', 'completed'), ('verified_positive', 0), ('grade', 'fail'),
                         ('occupied_ns', 80_000_000_000), ('attempt_ns', 1), ('ordinal', True),
                         ('missing_raw', True), ('revoked', True), ('next_decision', 'stop')):
            changed = view | {'history': [first | {k: value}, *pair]}
            with self.subTest(field=k), patch.object(self.journal, 'project', return_value=canonical(changed)):
                with self.assertRaises(IntegrityError):
                    host.report()
        # Even jointly shortened views cannot make the first attempt disappear.
        tail = tuple(r for r in self.journal.records() if r['event']['measurement_id'] != 'p18.dev.10.direct_tool')
        changed = view | {'history': [row | {'ordinal': i} for i, row in enumerate(pair, 1)]}
        with patch.object(self.journal, 'records', return_value=tail), \
                patch.object(self.journal, 'project', return_value=canonical(changed)):
            with self.assertRaises(IntegrityError):
                host.report()
        self.assertEqual(host.report(), expected)
        basis = self.events('after')[0]['event']['data']['basis']
        (self.base / 'fixture' / 'raw' / basis).unlink()  # disposable prior observation only
        with self.assertRaises(IntegrityError):
            host.report()

    def test_incompatible_historical_intent_blocks_export(self):
        from unittest.mock import patch
        from . import fixture
        with patch.object(fixture, '_rubric', return_value=digest('different synthetic rubric')):
            host = Fixture(self.journal)
            with self.assertRaisesRegex(RuntimeError, 'lane budget'):
                self._record_duration(host, 0, 81_000_000_000)
        self._reopen()
        later = self._complete(2)
        with self.assertRaisesRegex(IntegrityError, 'incompatible fixture history'):
            later.report()

    def _nanosecond_report(self, direct_ns, fresh_ns):
        host = Fixture(self.journal, run=2)
        tick = 0
        for total in (direct_ns, fresh_ns):
            duration, extra = divmod(total, 16)
            for i in range(16):
                tick = self._record_duration(host, tick, duration + (i < extra))
        tip = self.journal.verify()
        encoded = host.report()
        self.assertEqual(host.report(), encoded)
        self.journal.verify(expected_tip=tip)
        return json.loads(encoded)

    def _assert_wide_delta(self, section, direct_ns, fresh_ns):
        for lane, ns in zip(LANES, (direct_ns, fresh_ns), strict=True):
            self.assertEqual(section[lane]['occupied_ns'], ns)
            self.assertEqual(section[lane]['verified_positive'], 14)
        delta = Fraction(60_000_000_000 * 14, fresh_ns) - Fraction(60_000_000_000 * 14, direct_ns)
        self.assertGreater(abs(delta.numerator), 2**63)
        self.assertEqual(section['fresh_minus_direct_vu_per_min_ratio'],
                         [delta.numerator, delta.denominator])

    def test_nanosecond_pair_slower_fresh(self):
        times = (35_000_000_003, 49_000_000_009)
        self._assert_wide_delta(self._nanosecond_report(*times), *times)

    def test_nanosecond_pair_faster_fresh(self):
        times = (49_000_000_009, 35_000_000_003)
        self._assert_wide_delta(self._nanosecond_report(*times), *times)

    def _history_after_stop(self, failed_lane):
        first = Fixture(self.journal)
        tick = 0
        if failed_lane == LANES[1]:
            # Complete direct at the cap, with zero credit, before fresh fails.
            for _ in range(16):
                tick = self._record_duration(first, tick, 5_000_000_000)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(first, tick, 89_000_000_002)
        self._assert_budget_stop(first, 89_000_000_002, 1)
        self._reopen()
        # A tie isolates the history difference from the current one.
        report = self._nanosecond_report(40_000_000_007, 40_000_000_007)
        self.assertEqual(report['fresh_minus_direct_vu_per_min_ratio'], [0, 1])
        history = report['comparison_history']
        self.assertEqual(history[failed_lane]['failed_occupied_ns'], 89_000_000_002)
        return history

    def test_nanosecond_history_slower_fresh(self):
        history = self._history_after_stop(LANES[1])
        self._assert_wide_delta(history, 120_000_000_007, 129_000_000_009)

    def test_nanosecond_history_faster_fresh(self):
        history = self._history_after_stop(LANES[0])
        self._assert_wide_delta(history, 129_000_000_009, 40_000_000_007)

    def test_versioned_pair_without_history_in_each_family(self):
        for split in ('development', 'confirmation'):
            raw = exercise(self.journal, split=split)
            report = json.loads(raw)
            self.assertEqual((report['schema'], report['family']), ('lab/useful-work/2.0.0', split))
            self.assertNotIn('comparison_history', report)
            self.assertEqual(raw, canonical(report) + b'\n')

    def test_one_version_covers_wide_pair_and_reopened_history(self):
        from measurement import Invalid

        first = Fixture(self.journal)
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(first, 0, 89_000_000_002)
        self._reopen()
        report = self._nanosecond_report(35_000_000_003, 49_000_000_009)
        self.assertEqual(report['schema'], 'lab/useful-work/2.0.0')
        history = report['comparison_history']
        self.assertEqual(set(history), {*LANES, 'fresh_minus_direct_vu_per_min_ratio'})
        self._assert_wide_delta(report, 35_000_000_003, 49_000_000_009)
        self._assert_wide_delta(history, 124_000_000_005, 49_000_000_009)
        with self.assertRaises(Invalid):
            canonical(report)  # P15 is not the aggregate report codec.

    def test_controller_rejects_stale_report_format_without_rewriting_proofs(self):
        from unittest.mock import patch
        from . import fixture

        host = self._complete(1)
        tip = self.journal.verify()
        expected = host.report()
        stale = json.loads(expected) | {'schema': 'lab/useful-work/1.0.0'}
        with patch.object(fixture, 'comparison', return_value=stale), self.assertRaises(ValueError):
            host.report()
        self.journal.verify(expected_tip=tip)
        self.assertEqual(host.report(), expected)

    def _assert_lease_refusal(self, split='confirmation', run=1):
        from measurement import Invalid

        self._reopen()
        tip = self.journal.verify()
        records = self.journal.records()
        raw = self.base / 'fixture' / 'raw'
        objects = set(raw.iterdir())
        with self.assertRaisesRegex(Invalid, 'unreconciled lease'):
            Fixture(self.journal, split, run=run)
        self.assertEqual(self.journal.verify(), tip)
        self.assertEqual(self.journal.records(), records)
        self.assertEqual(set(raw.iterdir()), objects)

    def test_pending_lease_spends_neither_confirmation_nor_development(self):
        active = Fixture(self.journal, run=1)
        self._assert_lease_refusal()
        self._assert_lease_refusal('development', run=2)
        self._assert_lease_refusal(run=9)
        self.assertEqual(len(self.events('before')), 1)
        # The original writer still has its exact pin. A normal budget stop
        # closes that lease, not the denied run, and stays in the denominator.
        with self.assertRaisesRegex(RuntimeError, 'lane budget'):
            self._record_duration(active, 0, 80_000_000_000)
        history = json.loads(self._complete(2).report())['comparison_history']
        self.assertEqual(history[LANES[0]]['failed_occupied_ns'], 80_000_000_000)
        self.assertEqual(json.loads(exercise(self.journal, split='confirmation'))['family'], 'confirmation')

    def test_corrected_disposition_preflight_spends_nothing_until_closed(self):
        exercise(self.journal)
        records = self.journal.records()
        original_grade = next(r for r in records if r['event']['kind'] == 'grade')
        mid = original_grade['event']['measurement_id']
        closed = next(r for r in records if r['event']['measurement_id'] == mid
                      and r['event']['kind'] == 'next_decision')
        event = original_grade['event']
        correction = self.journal.append(event | {
            'event_id': mid + '.correction', 'kind': 'correction', 'cause': closed['digest'],
            'data': {'reason': 'regrade', 'supersedes': original_grade['digest'],
                     'grade': event['data']}})
        self._assert_lease_refusal()
        self._assert_lease_refusal('development', run=2)
        self.journal.append(closed['event'] | {
            'event_id': mid + '.next_decision.corrected', 'cause': correction})
        tip = self.journal.verify()
        objects = set((self.base / 'fixture' / 'raw').iterdir())
        with self.assertRaisesRegex(IntegrityError, 'incompatible fixture history'):
            Fixture(self.journal, 'development', run=2)
        self.assertEqual(self.journal.verify(), tip)
        self.assertEqual(set((self.base / 'fixture' / 'raw').iterdir()), objects)
        self.assertEqual(json.loads(exercise(self.journal, split='confirmation'))['family'],
                         'confirmation')

    def test_corrected_disposition_preflight_blocks_same_target_in_other_group(self):
        from measurement.tests.support import Flow, grade

        self.base = self.base / 'other-group'
        self.base.mkdir()
        f = Flow(self.base, 'fixture')
        self.journal = f.j
        f.begin(device_group='other-group')
        f.request()
        f.lease(target_id='p18.confirmation.' + LANES[0])
        f.arm_snapshot()
        f.action()
        f.send('after', f.result())
        f.restore()
        f.send('grade', grade())
        f.close()
        f.send('correction', {'reason': 'regrade', 'supersedes': f.hashes['grade'],
                              'grade': grade(verdict='fail')})
        self._assert_lease_refusal()
        # A different target and group is still usable.
        Fixture(self.journal, 'development', run=2)

    def test_abandoned_lease_requires_reconciled_abort_before_one_confirmation(self):
        from unittest.mock import patch
        from measurement import Interrupted

        Fixture(self.journal)
        self._assert_lease_refusal()
        action = self.events('action')[0]['event']
        entry = self.events('snapshot')[0]['event']['data']['entry']
        controller = self.events('before')[0]['event']['data']['controller_id']

        def append(kind, producer, **data):
            return self.journal.append(action | {
                'event_id': action['measurement_id'] + '.' + kind, 'kind': kind,
                'producer': producer, 'cause': self.journal.verify(), 'data': data})

        append('after', 'fixture-observer', origin='unknown', outcome='interrupted',
               reason='abandoned', basis=None, result=None)
        append('restoration', 'fixture-reset', status='unknown', readback=None, proof=None)
        self._assert_lease_refusal()
        recovered = append('recovery', 'fixture-recovery', readback=entry,
                           clearance=self.journal.put_raw(b'synthetic clearance'),
                           proof=self.journal.put_raw(b'synthetic entry restored'))
        self._assert_lease_refusal()  # Recovery alone is not a disposition.
        # Interrupt a real prepared disposition. Only P15 may finish its exact line.
        with patch('measurement.journal._append_bytes', side_effect=OSError('interruption')):
            with self.assertRaisesRegex(OSError, 'interruption'):
                append('next_decision', controller, choice='hold', reason='abort', inputs=[recovered])
        self.journal = Journal(self.base, 'fixture')
        with self.assertRaises(Interrupted):
            Fixture(self.journal, 'confirmation')
        tip = self.journal.recover()
        self._reopen()
        closed = self.journal.records()
        self.assertEqual(closed[-1]['digest'], tip)
        row, = json.loads(self.journal.project())['history']
        self.assertEqual((row['stage'], row['recovered_abort'], row['next_decision'], row['grade']),
                         ('closed', True, 'hold', None))
        report = json.loads(exercise(self.journal, split='confirmation', faults=False))
        self.assertEqual([report[lane]['verified_positive'] for lane in LANES], [14, 14])
        self.assertNotIn('comparison_history', report)
        self.assertEqual(self.journal.records()[:len(closed)], closed)
        self._reopen()
        with self.assertRaises(PermissionError):
            Fixture(self.journal, 'confirmation', run=2)
        with self.assertRaisesRegex(IntegrityError, 'incompatible fixture history'):
            self._complete(2).report()  # The interrupted development run did not disappear.

    def _runtime_sources(self):
        root = Path(__file__).resolve().parents[1]
        return {p.relative_to(root): p.read_bytes() for package in ('grading', 'measurement')
                for p in (root / package).glob('*.py') if not p.name.startswith('test_')}

    def test_runtime_source_commitment_in_both_lanes_and_on_export(self):
        from hashlib import sha256
        from unittest.mock import patch
        from measurement import SCHEMA_DIGEST
        from . import fixture

        host = self._complete(1)
        expected = host.report()
        sources = {p.as_posix(): sha256(data).hexdigest() for p, data in self._runtime_sources().items()}
        rubric = digest({'p15_schema': SCHEMA_DIGEST, 'sources': sources})
        for before, grade in zip(self.events('before'), self.events('grade'), strict=True):
            context = before['event']['data']
            self.assertEqual(context['build_id'], digest({'fixture': rubric}))
            self.assertEqual(context['inputs']['rubric'], rubric)
            self.assertEqual(context['controller_sha256'], rubric)
            self.assertEqual(grade['event']['data']['rubric'], rubric)
        tip = self.journal.verify()
        with patch.object(fixture, '_rubric', return_value=digest('changed sources')):
            with self.assertRaises(IntegrityError):
                host.report()
        self.journal.verify(expected_tip=tip)
        self.assertEqual(host.report(), expected)

    def test_individual_source_changes_reject_mixed_build_history(self):
        import subprocess
        import sys

        sources = self._runtime_sources()
        expected = exercise(self.journal)
        current = self.events('before')[0]['event']['data']
        # Cold imports from disposable package copies; the unchanged relocation
        # must work. Only a comment differs in each subsequent independent case.
        for i, changed in enumerate([None, *sorted(sources)]):
            with self.subTest(changed=changed):
                root = self.base / f'case-{i}'
                for path, data in sources.items():
                    dest = root / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data + (b'\n# synthetic variation\n' if path == changed else b''))
                child = subprocess.run([sys.executable, '-BEs', '-c',
                    'from grading.demo import exercise; from measurement import Journal; '
                    'exercise(Journal.create(".", "fixture"))'], cwd=root, capture_output=True, timeout=30)
                self.assertEqual(child.returncode, 0, child.stderr)
                journal = Journal(root, 'fixture')
                original = journal.records()
                prior = original[0]['event']['data']
                self.assertEqual(prior['inputs']['prompts'], current['inputs']['prompts'])
                if changed is None:
                    self.assertEqual(prior, current)
                    self.assertEqual(exercise(journal, run=2), expected)
                else:
                    self.assertNotEqual(prior['build_id'], current['build_id'])
                    self.assertNotEqual(prior['inputs']['rubric'], current['inputs']['rubric'])
                    with self.assertRaisesRegex(IntegrityError, 'incompatible fixture history'):
                        exercise(journal, run=2)
                journal.verify()
                self.assertEqual(journal.records()[:len(original)], original)
