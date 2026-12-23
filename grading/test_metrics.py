"""Independent arithmetic examples. All times are synthetic integer nanoseconds."""

from dataclasses import replace
from fractions import Fraction
import unittest

from .metrics import PHASES, Row, Span, comparison, summarize
from .oracles import Check, DEADLINE_NS


def clock(ns=1000, visible=10, calls=1):
    return Span(0, ns, 1, 2, ns - 42, 4, 5, 6, 7, 8, 9, calls, visible,
                turns=int(bool(calls)))


def sample(*, ns=1000, correct=True, positive=True, refused=False, false=0, tools=0,
           calls=1, visible=10, variant='base'):
    return Row('mock', variant, positive, Check(correct, refused, false, 'match'),
               clock(ns, visible, calls), tools)


class MetricTests(unittest.TestCase):
    def test_full_denominator_and_separate_counts(self):
        rows = [sample(calls=2, tools=1), sample(positive=False, refused=True),
                sample(correct=False, refused=True), sample(correct=False, ns=200),
                sample(correct=False, false=1, tools=2, variant='perturbed'),
                sample(positive=False, refused=True, correct=False, false=2, tools=2),
                sample(ns=DEADLINE_NS, variant='perturbed')]
        result = summarize(rows)
        self.assertEqual(result['verified_positive'], 1)
        self.assertEqual(result['correct'], 2)
        self.assertEqual(result['negative_failures'], 1)
        self.assertEqual(result['verdict'], 'fail')
        self.assertEqual(result['expired'], 1)
        self.assertEqual(result['occupied_ns'], DEADLINE_NS + 5200)
        self.assertEqual(Fraction(*result['vu_per_min_ratio']), Fraction(60_000_000_000, 5_000_005_200))
        self.assertEqual(result['refusal_accuracy'], [1, 2])
        self.assertEqual(result['unnecessary_refusal_rate'], [1, 5])
        self.assertEqual(result['false_actions'], 3)
        self.assertEqual(result['false_action_rate'], [2, 7])
        self.assertEqual(result['calls_per_success'], [8, 1])
        self.assertEqual(result['tool_calls_per_success'], [5, 1])
        self.assertEqual(result['variant_accuracy']['base']['accuracy'], [2, 5])
        self.assertEqual(result['variant_accuracy']['perturbed']['accuracy'], [0, 1])

    def test_each_phase_including_ssh_is_charged_exactly_once(self):
        row = sample(ns=45)
        self.assertEqual(summarize([row])['phases'], dict(zip(PHASES, range(1, 10))))
        for name in PHASES:
            with self.subTest(name=name):
                span = replace(row.span, **{name: getattr(row.span, name) + 3}, end_ns=48)
                stats = summarize([replace(row, span=span)])
                self.assertEqual(stats['occupied_ns'], 48)
                self.assertEqual(stats['vu_per_min_ratio'], [1_250_000_000, 1])

    def test_exact_deadline_and_late_correct_replies(self):
        for delta in (-1, 0, 1):
            stats = summarize([sample(ns=DEADLINE_NS + delta),
                               sample(ns=DEADLINE_NS + delta, positive=False, refused=True)])
            self.assertEqual(stats['expired'], 0 if delta < 0 else 2)
            self.assertEqual(stats['verified_positive'], int(delta < 0))
            self.assertEqual(stats['negative_failures'], int(delta >= 0))
            self.assertEqual(stats['occupied_ns'], 2 * (DEADLINE_NS + delta))

    def test_nearest_rank_occupied_and_visible_from_queue_entry(self):
        rows = [sample(ns=100 + i, visible=i) for i in range(20, 0, -1)]
        stats = summarize(rows)
        self.assertEqual(stats['occupied_latency'], {'samples': 20, 'p50_ns': 110, 'p95_ns': 119})
        self.assertEqual(stats['visible_ttft'], {'samples': 20, 'p50_ns': 10, 'p95_ns': 19})
        shifted = replace(clock(), start_ns=500, end_ns=1500, visible_ns=510)
        self.assertEqual(summarize([replace(sample(), span=shifted)])['visible_ttft']['p50_ns'], 10)

    def test_no_success_no_visibility_no_invented_ratios(self):
        stats = summarize([sample(correct=False, visible=None, calls=0)])
        self.assertEqual(stats['vu_per_min_ratio'], [0, 1])
        self.assertEqual(stats['visible_ttft'], {'samples': 0, 'p50_ns': None, 'p95_ns': None})
        for k in ('calls_per_success', 'tool_calls_per_success', 'refusal_accuracy'):
            self.assertIsNone(stats[k])
        self.assertIsNone(stats['variant_accuracy']['perturbed']['accuracy'])
        with self.assertRaises(ValueError):
            summarize([])

    def test_reject_bad_observer_clocks(self):
        for changes in ({'start_ns': True}, {'end_ns': 999}, {'start_ns': -1},
                        {'queue_ns': -2, 'loading_ns': 5}, {'visible_ns': False},
                        {'visible_ns': 0}, {'visible_ns': 1001}, {'calls': 0},
                        {'calls': 129}, {'calls': True}, {'grading_ns': 0, 'end_ns': 992},
                        {'verification_ns': 0, 'end_ns': 994}, {'ssh_ns': 7.0},
                        {'end_ns': 2**64}, {'calls': 2, 'retries_ns': 0, 'end_ns': 995}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(clock(), **changes)

    def test_delta_is_difference_of_exact_rates_not_average_of_cases(self):
        direct = summarize([sample(ns=101), sample(ns=103, correct=False)])
        fresh = summarize([sample(ns=500), sample(ns=201, correct=False)])
        result = comparison('development', direct, fresh)
        self.assertEqual(Fraction(*result['fresh_minus_direct_vu_per_min_ratio']),
                         Fraction(60_000_000_000, 701) - Fraction(60_000_000_000, 204))
        self.assertIsNone(result['device_evidence'])
        self.assertIsNone(result['blind_model_selection'])
        self.assertEqual(result['selection']['fresh_openclaw'], 'unknown')

    def test_multiple_calls_require_explicit_turns_even_with_retry_time(self):
        for retry in (0, 5):
            with self.subTest(retry=retry), self.assertRaisesRegex(ValueError, 'explicit turns'):
                Span(0, 100, 1, 2, 63 - retry, 4, retry, 6, 7, 8, 9, 2, 10)
        with self.assertRaisesRegex(ValueError, 'explicit turns'):
            replace(clock(calls=3), turns=None)

    def test_omission_unambiguous_for_zero_and_one_call(self):
        for calls in (0, 1):
            span = Span(0, 100, 1, 2, 63, 4, 0, 6, 7, 8, 9, calls, None)
            self.assertEqual((span.turns, span.retry_calls), (calls, 0))

    def test_explicit_retry_requires_billing(self):
        with self.assertRaisesRegex(ValueError, 'unreconciled span'):
            Span(0, 100, 1, 2, 63, 4, 0, 6, 7, 8, 9, 2, 10, turns=1)
        span = Span(0, 100, 1, 2, 58, 4, 5, 6, 7, 8, 9, 2, 10, turns=1)
        stats = summarize([replace(sample(), span=span)])
        self.assertEqual((span.retry_calls, stats['calls_per_success']), (1, [2, 1]))
        self.assertEqual((stats['occupied_ns'], stats['phases']['retries_ns']), (100, 5))

    def test_two_ordinary_turns_without_retry(self):
        span = Span(0, 100, 1, 2, 63, 4, 0, 6, 7, 8, 9, 2, 10, turns=2)
        self.assertEqual((span.turns, span.retry_calls), (2, 0))
        stats = summarize([replace(sample(tools=1), span=span)])
        self.assertEqual(stats['calls_per_success'], [2, 1])
        self.assertEqual(stats['tool_calls_per_success'], [1, 1])
        self.assertEqual((stats['occupied_ns'], stats['phases']['retries_ns']), (100, 0))

    def test_mixed_turns_and_true_retries_reconcile(self):
        span = replace(clock(calls=3), turns=2)
        self.assertEqual((span.turns, span.retry_calls), (2, 1))
        stats = summarize([replace(sample(), span=span)])
        self.assertEqual(stats['calls_per_success'], [3, 1])
        self.assertEqual((stats['occupied_ns'], stats['phases']['retries_ns']), (1000, 5))
        for changes in ({'turns': 0}, {'turns': -1}, {'turns': True}, {'turns': 4},
                        {'turns': 2.0}, {'retries_ns': 0, 'end_ns': 995},
                        {'calls': 0, 'turns': 1, 'visible_ns': None}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(span, **changes)
        empty = clock(calls=0, visible=None)
        self.assertEqual((empty.turns, empty.retry_calls), (0, 0))

    def test_history_difference_can_need_a_wider_denominator_than_either_lane(self):
        import json
        from .metrics import budget_history, encode_report
        from .oracles import LANES

        direct, fresh = LANES
        lanes = [summarize([sample(ns=ns, positive=i < 14) for i in range(16)])
                 for ns in (1_000_000_000, 2_000_000_000)]
        report = comparison('development', *lanes)
        # Each failed duration fits a single clock. Their lane totals span runs.
        for a, b in ((2**64 + 1, 2**64 + 3), (2**64 + 3, 2**64 + 1)):
            with self.subTest(direct=a):
                report['comparison_history'] = budget_history([
                    (direct, a - 32_000_000_000, None), (direct, 16_000_000_000, 0),
                    (fresh, b - 32_000_000_000, None), (direct, 16_000_000_000, 14),
                    (fresh, 32_000_000_000, 14)])
                delta = Fraction(840_000_000_000, b) - Fraction(840_000_000_000, a)
                self.assertGreater(delta.denominator, 2**128)
                history = json.loads(encode_report(report))['comparison_history']
                self.assertEqual(history['fresh_minus_direct_vu_per_min_ratio'],
                                 [delta.numerator, delta.denominator])

    def test_report_width_exception_is_bounded_and_local(self):
        from measurement import Invalid, canonical
        from .metrics import encode_report

        lane = summarize([sample()])
        report = comparison('development', lane, lane)
        field = 'fresh_minus_direct_vu_per_min_ratio'
        self.assertEqual(encode_report(report), canonical(report))
        for bad in ([1], [True, 1], [1.0, 1], [1, 0], [1, -1],
                    [2**190, 1], [-(2**190), 1], [1, 2**190]):
            with self.subTest(delta=bad), self.assertRaises(ValueError):
                encode_report(report | {field: bad})
        for value in (-(2**63) - 1, 2**128, 1.5):
            with self.subTest(value=value), self.assertRaises(Invalid):
                encode_report(report | {'direct_tool': lane | {'occupied_ns': value}})
        with self.assertRaises(Invalid):
            canonical(report | {field: [-(2**80), 1]})

    def test_retry_wait_alone_does_not_identify_retried_calls(self):
        for calls in (0, 1, 2):
            span = clock(calls=calls, visible=None)
            measured = replace(span, turns=None if calls < 2 else 2)
            self.assertGreater(measured.retries_ns, 0)
            self.assertEqual((measured.turns, measured.retry_calls), (calls, 0))

    def test_exact_report_version_required_even_for_small_pairs(self):
        from measurement import canonical
        from .metrics import encode_report

        lane = summarize([sample()])
        report = comparison('development', lane, lane)
        self.assertEqual(report['schema'], 'lab/useful-work/2.0.0')
        self.assertNotIn('comparison_history', report)
        self.assertEqual(encode_report(report), canonical(report))
        for tag in (None, True, 2, ['lab/useful-work/2.0.0'], 'lab/experiment/1.0.0',
                    'lab/useful-work/1.0.0', 'lab/useful-work/2.0.0 ', 'lab/useful-work/2.1.0'):
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                encode_report(report | {'schema': tag})
        del report['schema']
        with self.assertRaises(ValueError):
            encode_report(report)

    def _budget_report(self):
        from .metrics import budget_history
        from .oracles import LANES

        direct, fresh = LANES
        lane = summarize([sample()])
        history = budget_history([(direct, 80_000_000_000, None),
                                  (direct, 1000, 1), (fresh, 1000, 1)])
        return comparison('development', lane, lane) | {'comparison_history': history}

    def test_report_rejects_mixed_or_unsupported_scopes(self):
        from .metrics import encode_report

        report = self._budget_report()
        history = report['comparison_history']
        with self.assertRaises(ValueError):
            encode_report(report | {'family': 'sealed_final'})
        for bad in (None, [], history | {'schema': report['schema']},
                    history | {'direct_tool': {}}, history | {'fresh_openclaw': None},
                    {k: v for k, v in history.items() if k != 'direct_tool'}):
            with self.subTest(history=bad), self.assertRaises(ValueError):
                encode_report(report | {'comparison_history': bad})
        for change in ({'family': 'confirmation'}, {'evidence': 'measured_here'}, {'extra': 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                encode_report(report | change)

    def test_both_difference_slots_have_the_same_local_wire_limit(self):
        import json
        from measurement import Invalid, canonical
        from .metrics import encode_report

        field = 'fresh_minus_direct_vu_per_min_ratio'
        limit = 2**190
        for scope in (None, 'comparison_history'):
            report = self._budget_report()
            section = report if scope is None else report[scope]
            for sign in (-1, 1):
                # Wire boundaries, not rates inferred from the sample rows.
                section[field] = [sign * (limit - 1), limit - 2]
                with self.subTest(scope=scope, sign=sign):
                    self.assertEqual(json.loads(encode_report(report)), report)
                    with self.assertRaises(Invalid):
                        canonical(report)
            for bad in (None, (1, 2), [1, True], [False, 1], [1.0, 1], [1, 0], [1, -1],
                        [limit, 1], [-limit, 1], [1, limit]):
                section[field] = bad
                with self.subTest(scope=scope, delta=bad), self.assertRaises(ValueError):
                    encode_report(report)
            section[field] = [1, limit - 1]
            self.assertEqual(json.loads(encode_report(report)), report)
            for value in (-(2**63) - 1, 2**128):
                section['direct_tool']['vu_per_min_ratio'] = [value, 1]
                with self.subTest(scope=scope, value=value), self.assertRaises(Invalid):
                    encode_report(report)
