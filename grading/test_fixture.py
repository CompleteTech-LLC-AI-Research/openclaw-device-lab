"""P15-backed integration proofs, all disposable and strictly synthetic."""

from dataclasses import replace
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
        report = json.loads(exercise(self.journal))
        journal = Journal(self.base, 'fixture')
        journal.verify(expected_tip=self.journal.verify())
        projection = json.loads(journal.project())
        self.assertEqual(projection['confirmed_frontier'], [])
        self.assertEqual(len(projection['history']), 2)
        self.assertFalse(self.events('confirmation'))
        for i, lane in enumerate(LANES):
            view = projection['history'][i]
            self.assertEqual((view['stage'], view['next_decision'], view['origin']),
                             ('closed', 'hold', 'dry_run'))
            self.assertFalse(view['eligible'] or view['missing_raw'])
            for field in ('vu_per_min_ratio', 'verified_positive', 'negative_failures', 'occupied_ns'):
                self.assertEqual(view[field], report[lane][field])
            before = self.events('before')[i]
            self.assertIsNone(before['event']['data']['release_id'])
            self.assertEqual(before['event']['data']['lane'], lane)
            grade = self.events('grade')[i]['event']
            producers = {self.events(k)[i]['event']['producer']
                         for k in ('before', 'authority', 'action', 'after', 'restoration', 'grade')}
            self.assertEqual(len(producers), 6)
            proof = self.evidence(grade['data']['proof'])
            self.assertEqual(proof['intent'], before['digest'])
            self.assertEqual(proof['after'], self.events('after')[i]['digest'])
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
        with self.assertRaises(ValueError):
            host.record(**(data | {'span': replace(data['span'], calls=0, visible_ns=None)}))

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
