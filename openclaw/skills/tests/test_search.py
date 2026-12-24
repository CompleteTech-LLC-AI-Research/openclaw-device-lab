import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
from search import search, verify_report


class Ticks:
    def __init__(self, step=1):
        self.value = 0
        self.step = step
    def __call__(self):
        self.value += self.step
        return self.value


def runner(config, split, seed, timeout_s):
    return dict(elapsed_ns=80 if config['x'] == 2 else 100, correct=4, total=4,
                peak_bytes=100, effective=config, case_digest=hashlib.sha256(split.encode()).hexdigest(),
                restored=True, details={})


class SearchTests(unittest.TestCase):
    def run_search(self, fn=runner, **kwargs):
        return search({'x': 1}, {'x': [1, 2]}, fn, clock=Ticks(), **kwargs)

    def test_promotion_and_replay(self):
        events = []
        r = self.run_search(on_event=events.append)
        self.assertEqual(r['incumbent'], {'x': 2})
        self.assertEqual(r['trials'][0]['reason'], 'confirmed_gain')
        self.assertEqual(len(r['trials'][0]['samples']), 8)
        self.assertEqual(events, r['events'])
        self.assertTrue(verify_report(r))
        bad = copy.deepcopy(r)
        bad['trials'][0]['decision'] = 'reject'
        self.assertFalse(verify_report(bad))
        bad = copy.deepcopy(r)
        next(e for e in bad['events'] if e['kind'] == 'after')['result']['elapsed_ns'] = 1
        self.assertFalse(verify_report(bad))

    def test_ties_use_three_pairs_without_confirmation(self):
        def tied(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            r['elapsed_ns'] = 100
            return r
        r = self.run_search(tied)
        self.assertEqual(r['incumbent'], {'x': 1})
        self.assertEqual(r['trials'][0]['reason'], 'insufficient_gain')
        self.assertEqual(len(r['trials'][0]['samples']), 6)
        self.assertTrue(verify_report(r))

    def test_wrong_output_and_effective_mismatch(self):
        for field in ('correct', 'effective'):
            def wrong(c, s, seed, timeout):
                r = runner(c, s, seed, timeout)
                if c['x'] == 2:
                    r[field] = 3 if field == 'correct' else {'x': 1}
                return r
            r = self.run_search(wrong)
            self.assertEqual(r['incumbent'], {'x': 1})
            self.assertEqual(r['trials'][0]['reason'], 'quality_failed' if field == 'correct' else 'effective_mismatch')
            self.assertTrue(verify_report(r))

    def test_quarantine_and_callback_interrupt(self):
        def fail(c, s, seed, timeout):
            if s != 'baseline':
                raise RuntimeError('private detail')
            return runner(c, s, seed, timeout)
        r = self.run_search(fail)
        self.assertEqual(r['stop'], 'quarantine')
        self.assertNotIn('private detail', str(r))
        self.assertTrue(verify_report(r))
        def interrupt(e):
            if e['kind'] == 'before':
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.run_search(on_event=interrupt)


    def test_fresh_confirmation_and_zero_peak(self):
        def stale(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            if s.startswith('confirm-'):
                r['case_digest'] = hashlib.sha256(b'dev').hexdigest()
            return r
        r = self.run_search(stale)
        self.assertEqual(r['trials'][0]['reason'], 'confirmation_not_fresh')
        self.assertEqual(r['incumbent'], {'x': 1})
        self.assertTrue(verify_report(r))
        def zero(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            r['peak_bytes'] = 0
            return r
        self.assertEqual(self.run_search(zero)['stop'], 'invalid_result')

    def test_consumed_confirmation_cannot_be_reused(self):
        def repeated(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            if s.startswith('confirm-'):
                r['case_digest'] = hashlib.sha256(b'same-confirm').hexdigest()
                if c['x'] == 2:
                    r['elapsed_ns'] = 100
            elif c['x'] == 3:
                r['elapsed_ns'] = 80
            return r
        r = search({'x': 1}, {'x': [1, 2, 3]}, repeated, clock=Ticks())
        self.assertEqual([t['reason'] for t in r['trials']],
                         ['insufficient_gain', 'confirmation_not_fresh'])
        self.assertTrue(verify_report(r))

    def test_incumbent_failure_and_error_shapes(self):
        def fail(c, s, seed, timeout):
            if s == 'dev' and c['x'] == 1:
                return {'error': 'unavailable', 'restored': True, 'elapsed_ns': 2}
            return runner(c, s, seed, timeout)
        r = self.run_search(fail)
        self.assertEqual(r['stop'], 'incumbent_runner_error')
        self.assertEqual(len(r['trials']), 1)
        self.assertTrue(verify_report(r))
        r = self.run_search(lambda *args: [])
        self.assertEqual(r['stop'], 'quarantine')
        self.assertTrue(verify_report(r))

    def test_priority_survives_roundtrip(self):
        base = {'scheduler': 0, 'context': 0, 'memory': 0, 'precision': 0,
                'model': 0, 'engine': 0}
        space = {k: [0, 1] for k in base}
        def tie(c, s, seed, timeout):
            return dict(elapsed_ns=100, correct=1, total=1, peak_bytes=1, effective=c,
                        case_digest=hashlib.sha256(s.encode()).hexdigest(), restored=True, details={})
        r = search(base, json.loads(json.dumps(space, sort_keys=True)), tie,
                   clock=Ticks(), max_trials=6)
        changed = [next(k for k in base if t['candidate'][k] != t['before'][k]) for t in r['trials']]
        self.assertEqual(changed, ['engine', 'model', 'precision', 'context', 'memory', 'scheduler'])
        self.assertTrue(verify_report(r))

    def test_limits(self):
        r = self.run_search(max_trials=0)
        self.assertEqual((r['stop'], len(r['trials'])), ('trial_limit', 0))
        self.assertTrue(verify_report(r))
        r = search({'x': 1}, {'x': [1, 2]}, runner, seconds=1, clock=Ticks(400_000_000))
        self.assertEqual(r['stop'], 'budget_exhausted')
        self.assertTrue(verify_report(r))
        with self.assertRaises(ValueError):
            self.run_search(max_trials=True)

    def test_coverage_fairness_early_rejection_and_replay(self):
        base = {'engine': 0, 'model': 0, 'vm_swappiness': 0,
                'sched_autogroup_enabled': 0, 'affinity': 0, 'fixed': 0}
        space = {k: [0, 1] for k in base}
        space['fixed'] = [0]
        def tie(c, s, seed, timeout):
            return dict(elapsed_ns=100, correct=1, total=1, peak_bytes=1,
                        effective=c, case_digest=hashlib.sha256(s.encode()).hexdigest(),
                        restored=True, details={})
        r = search(base, space, tie, strategy='coverage', clock=Ticks(),
                   max_trials=3, plateau=10)
        changes = [next(k for k in base if t['candidate'][k] != t['before'][k])
                   for t in r['trials']]
        self.assertEqual(changes, ['engine', 'model', 'sched_autogroup_enabled'])
        self.assertTrue(all(len(t['samples']) == 2 for t in r['trials']))
        self.assertTrue(r['coverage']['fixed']['fixed'])
        self.assertEqual(r['coverage']['engine']['candidate_count'], 1)
        self.assertEqual(r['coverage']['engine']['attempted'], [1])
        self.assertEqual(r['coverage']['affinity']['deferred'],
                         [{'value': 1, 'reason': 'trial_limit'}])
        self.assertTrue(verify_report(r))
        altered = copy.deepcopy(r)
        altered['coverage']['engine']['candidate_count'] = 0
        self.assertFalse(verify_report(altered))

    def test_coverage_does_not_reverse_and_explores_combinations(self):
        def faster(c, s, seed, timeout):
            elapsed = 100 - 20 * c['engine'] - 10 * c['memory']
            return dict(elapsed_ns=elapsed, correct=1, total=1, peak_bytes=1,
                        effective=c, case_digest=hashlib.sha256(s.encode()).hexdigest(),
                        restored=True, details={})
        r = search({'engine': 0, 'memory': 0}, {'engine': [0, 1], 'memory': [0, 1]},
                   faster, strategy='coverage', clock=Ticks(), max_trials=5)
        self.assertEqual([t['candidate'] for t in r['trials']],
                         [{'engine': 1, 'memory': 0}, {'engine': 1, 'memory': 1},
                          {'engine': 0, 'memory': 1}])
        self.assertEqual(r['incumbent'], {'engine': 1, 'memory': 1})
        self.assertEqual(r['stop'], 'space_exhausted')
        self.assertTrue(verify_report(r))

    def test_coverage_consumes_failed_confirmation_and_preserves_classic(self):
        def failing_confirmation(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            if s.startswith('confirm-'):
                r['case_digest'] = hashlib.sha256(b'confirmation').hexdigest()
                if c['x'] == 2:
                    r['correct'] = 3
            elif c['x'] == 3:
                r['elapsed_ns'] = 80
            return r
        r = search({'x': 1}, {'x': [1, 2, 3]}, failing_confirmation,
                   strategy='coverage', clock=Ticks())
        self.assertEqual([t['reason'] for t in r['trials']],
                         ['quality_failed', 'confirmation_not_fresh'])
        self.assertTrue(verify_report(r))
        classic = self.run_search()
        self.assertNotIn('strategy', classic['plan'])
        self.assertNotIn('coverage', classic)
        with self.assertRaises(ValueError):
            self.run_search(strategy='unknown')

    def test_coverage_prior_dev_cohorts_cannot_be_confirmation(self):
        for scenario in ('failed_quality', 'mismatched_pair', 'earlier_pair'):
            with self.subTest(scenario=scenario):
                holdout = hashlib.sha256(b'confirm-2').hexdigest()
                first_trial = True
                def measured(c, s, seed, timeout):
                    nonlocal first_trial
                    r = runner(c, s, seed, timeout)
                    r['elapsed_ns'] = 100 if c['x'] == 1 else 80
                    if s == 'dev' and c['x'] == 2:
                        if scenario == 'failed_quality':
                            r['case_digest'], r['correct'] = holdout, 3
                        elif scenario == 'mismatched_pair':
                            r['case_digest'] = holdout
                        elif seed == 29:
                            r['correct'] = 3
                    if scenario == 'earlier_pair' and first_trial and s == 'dev' and seed == 17:
                        r['case_digest'] = holdout
                    if c['x'] == 2 and s == 'dev' and (scenario != 'earlier_pair' or seed == 29):
                        first_trial = False
                    return r
                r = search({'x': 1}, {'x': [1, 2, 3]}, measured,
                           strategy='coverage', clock=Ticks(), max_trials=2)
                self.assertEqual(r['trials'][0]['reason'],
                                 'cohort_mismatch' if scenario == 'mismatched_pair' else 'quality_failed')
                self.assertEqual(r['trials'][1]['reason'], 'confirmation_not_fresh')
                self.assertEqual(r['incumbent'], {'x': 1})
                self.assertTrue(verify_report(r))

    def test_coverage_failed_confirmation_cannot_be_later_dev(self):
        seen_confirmation = False
        def measured(c, s, seed, timeout):
            nonlocal seen_confirmation
            r = runner(c, s, seed, timeout)
            r['elapsed_ns'] = 100 if c['x'] == 1 else 80
            if s == 'confirm-1':
                seen_confirmation = True
                r['correct'] = 3
            elif s == 'dev' and seen_confirmation:
                r['case_digest'] = hashlib.sha256(b'confirm-1').hexdigest()
            return r
        r = search({'x': 1}, {'x': [1, 2, 3]}, measured,
                   strategy='coverage', clock=Ticks(), max_trials=2)
        self.assertEqual([t['reason'] for t in r['trials']],
                         ['quality_failed', 'confirmation_not_fresh'])
        self.assertEqual(r['incumbent'], {'x': 1})
        self.assertTrue(verify_report(r))

    def test_pre_policy_coverage_win_is_archival_only(self):
        def measured(c, s, seed, timeout):
            result = runner(c, s, seed, timeout)
            result['elapsed_ns'] = 80 if c['x'] != 1 else 100
            if s == 'dev' and c['x'] == 2:
                result['correct'] = 3
            return result

        # Reconstruct the synthetic report captured on a55be1f without
        # keeping a second implementation or a large literal event stream.
        old = search({'x': 1}, {'x': [1, 2, 3]}, measured, strategy='coverage',
                     max_trials=2, clock=Ticks())
        self.assertEqual(old['plan'].pop('cohort_policy'), 'run/1')
        reused = hashlib.sha256(b'confirm-2').hexdigest()
        old['trials'][0]['samples'][-1]['result']['case_digest'] = reused
        for event in old['events']:
            if event['kind'] == 'after' and event['trial'] == 1 and event['lane'] == 'candidate':
                event['result']['case_digest'] = reused
        encoded = json.dumps(old, sort_keys=True, separators=(',', ':')).encode()
        self.assertEqual(hashlib.sha256(encoded).hexdigest(),
                         'c2cb75d8ecbe0fac249e0fdb92d5ac0513ac68b870b8c6f2b52d07a00d5e2b9e')
        self.assertEqual(old['incumbent'], {'x': 3})
        self.assertFalse(verify_report(old))
        self.assertTrue(verify_report(old, allow_legacy=True))
        old['plan']['cohort_policy'] = 'run/1'
        self.assertFalse(verify_report(old, allow_legacy=True))
        with self.assertRaises(ValueError):
            self.run_search(strategy='coverage', cohort_policy='unknown')

    def test_coverage_repeated_dev_and_fresh_confirmation_are_valid(self):
        r = self.run_search(strategy='coverage')
        self.assertEqual(r['trials'][0]['reason'], 'confirmed_gain')
        self.assertEqual(r['incumbent'], {'x': 2})
        self.assertTrue(verify_report(r))

    def test_coverage_budget_and_quarantine_are_replayable(self):
        r = search({'x': 1}, {'x': [1, 2]}, runner, strategy='coverage',
                   seconds=1, clock=Ticks(400_000_000))
        self.assertEqual(r['stop'], 'budget_exhausted')
        self.assertEqual(r['coverage']['x']['deferred'],
                         [{'value': 2, 'reason': 'budget_exhausted'}])
        self.assertTrue(verify_report(r))

        def broken(c, s, seed, timeout):
            r = runner(c, s, seed, timeout)
            if s == 'dev' and c['x'] == 2:
                r['restored'] = False
            return r
        r = self.run_search(broken, strategy='coverage')
        self.assertEqual(r['stop'], 'quarantine')
        self.assertEqual(r['incumbent'], {'x': 1})
        self.assertEqual(r['coverage']['x']['attempted'], [2])
        self.assertTrue(verify_report(r))


if __name__ == '__main__':
    unittest.main()
