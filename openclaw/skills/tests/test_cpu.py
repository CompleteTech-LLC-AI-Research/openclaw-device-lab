"""Portable tests. Run with -I -B in a disposable working directory on Linux."""
import copy
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tracemalloc
import unittest
from unittest.mock import patch

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'
sys.path.insert(0, str(SKILL / 'scripts'))
import bench
import core
import protocol as wire
import retrieval as nn


def invoke(script, cwd, *args, data=b''):
    return subprocess.run([sys.executable, '-I', '-B', str(script), *args], input=data,
                          capture_output=True, cwd=cwd, timeout=18, check=False)


def snapshot(root):
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


class ModelTests(unittest.TestCase):
    def test_two_pass_workload_and_oracle(self):
        a, b = wire.prepare(), wire.prepare()
        self.assertEqual(a, b)
        rows = a.context['cases']
        self.assertEqual([sum(r['kind'] == k for r in rows) for k in ('regular', 'tie', 'negative')], [32, 8, 8])
        self.assertEqual(len({r['input_sha256'] for r in rows}), 48)
        self.assertEqual(len(set(a.context['implementations'].values())), 3)

    def test_all_plans_match_independent_oracle(self):
        docs, queries = nn.generate()
        correct, hits = nn.oracle(docs, queries)
        for plan in nn.PLANS.values():
            engine = plan(docs)
            self.assertEqual([engine.predict(q) for _, q in queries], correct)
            self.assertEqual(engine.hits, hits)

    def test_boundary_tie_vote_multiplicity_and_no_match(self):
        docs = (('z', 'w w'), ('b', 'w'), ('a', 'w'), ('a', 'w other'))
        queries = (('tie', 'w w'), ('negative', 'absent'))
        expected = [{'ids': [0, 1, 2], 'label': 'a'}, {'ids': [], 'label': None}]
        self.assertEqual(nn.oracle(docs, queries)[0], expected)
        for plan in nn.PLANS.values():
            self.assertEqual([plan(docs).predict(s) for _, s in queries], expected)


class CounterfactualTests(unittest.TestCase):
    """Illustrative numbers only. These objects are not records from the CLI."""
    @classmethod
    def setUpClass(cls):
        cls.c = wire.prepare().context

    def metrics(self, ns, *, error=100, replace=None, peak=1024, latency=1, contract=None):
        c = contract or self.c
        samples = [{'input_sha256': r['input_sha256'], 'answer_sha256': r['expected_sha256'],
                    'latency_ns': latency} for r in c['cases']]
        for i, answer in (replace or {}).items():
            samples[i]['answer_sha256'] = core.digest(answer)
        return wire.grade(c, {'samples': samples, 'occupied_ns': ns, 'time_error_ns': error, 'peak_bytes': peak})

    def test_positives_only_all_cases_in_denominator(self):
        g = self.metrics(10_000)
        self.assertEqual(Fraction(*g['vu_per_min_ratio']), Fraction(40 * 60_000_000_000, 10_000))
        self.assertEqual((g['samples'], g['correct'], g['negative'], g['tie_correct']), (48, 48, 8, 8))

    def test_faster_wrong_order_and_wrong_label_each_lose(self):
        task = wire.prepare(); a = nn.oracle(task.docs, task.queries)[0][4]
        for bad in ({**a, 'ids': a['ids'][::-1]}, {**a, 'label': 'incorrect'}):
            g = self.metrics(1_000, replace={4: bad}); old = self.metrics(10_000)
            self.assertGreater(Fraction(*g['vu_per_min_ratio']), Fraction(*old['vu_per_min_ratio']))
            self.assertEqual(g['tie_correct'], 7)
            self.assertEqual(core.decision(old, g), {'choice': 'reject_candidate', 'reason': 'quality_failed'})

    def test_wrong_no_match_loses_without_earning_work(self):
        g = self.metrics(1_000, replace={5: {'ids': [1], 'label': 'cobalt'}})
        self.assertEqual((g['verified_positive'], g['negative_failures']), (40, 1))
        self.assertEqual(core.decision(self.metrics(10_000), g)['choice'], 'reject_candidate')

    def test_no_gain_or_exact_tie(self):
        old = self.metrics(10_000)
        for ns in (10_000, 20_000):
            self.assertEqual(core.decision(old, self.metrics(ns)), {'choice': 'keep_scan', 'reason': 'no_useful_rate_gain'})

    def test_touching_or_overlapping_intervals_abstain(self):
        old = self.metrics(10_000, error=1000)
        for ns in (8000, 8100):
            self.assertEqual(core.decision(old, self.metrics(ns, error=1000))['reason'], 'gain_within_uncertainty')

    def test_strict_bounded_improvement_only(self):
        self.assertEqual(core.decision(self.metrics(10_000), self.metrics(7000))['choice'], 'exploratory_keep')

    def test_resource_issues_and_bad_incumbent_block(self):
        for key, value, why in [('max_peak_bytes', 512, 'resource_limit'),
                                ('max_latency_ns', 99, 'latency_limit'), ('max_occupied_ns', 1050, 'resource_limit')]:
            c = {**self.c, 'limits': {**self.c['limits'], key: value}}
            bad = self.metrics(1000, contract=c); good = self.metrics(10_000)
            self.assertEqual(core.decision(good, bad), {'choice': 'reject_candidate', 'reason': why})
            self.assertEqual(core.decision(bad, good)['choice'], 'hold')

    def test_no_grade_for_unreconciled_span(self):
        for ns, error, latency in [(1000, 1000, 1), (1000, 1, 30)]:
            with self.assertRaises(core.Invalid): self.metrics(ns, error=error, latency=latency)


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = bench.experiment('scan', BytesIO(), bench.initial_state())
        cls.raw = wire.seal(cls.record)

    def denied_before_control(self, raw):
        state = bench.initial_state()
        with patch.object(bench, 'Control', side_effect=AssertionError('unexpected activation')):
            with self.assertRaises(core.Invalid): bench.experiment('index', BytesIO(raw), state)
        self.assertEqual(state['action'], 'none')
        self.assertEqual(state['restoration']['status'], 'not_activated')
        self.assertFalse(tracemalloc.is_tracing())

    def test_only_exact_canonical_line_is_accepted(self):
        self.assertEqual(wire.seal(wire.open_wire(self.raw)), self.raw)
        for raw in (self.raw[:-1], self.raw + b' ', self.raw * 2, self.raw.replace(b'local_scan', b'local_mock'),
                    b'{"schema":1,"schema":1}\n', b'{"value":NaN}', b'', b'x' * (wire.LIMITS['max_wire_bytes']+1)):
            with self.subTest(size=len(raw)): self.denied_before_control(raw)

    def test_resealed_changed_input_or_commitment_refused(self):
        paths = [('context', k) for k in ('scope', 'release_sha256', 'model_sha256', 'workload_sha256',
                 'rubric_sha256', 'environment_sha256', 'case_count', 'seed', 'documents', 'controller')]
        paths += [('context', 'environment', 'version'), ('context', 'implementations', 'scan'),
                  ('context', 'implementations', 'index'), ('context', 'limits', 'max_peak_bytes'),
                  ('context', 'cases', 4, 'expected_sha256'), ('before', 'binding', 'treatment'),
                  ('before', 'binding', 'implementation_sha256'), ('before', 'binding_sha256')]
        for path in paths:
            with self.subTest(path=path):
                b = copy.deepcopy(self.record); obj = b
                for k in path[:-1]: obj = obj[k]
                obj[path[-1]] = 'changed'
                self.denied_before_control(wire.seal(b))

    def test_resealed_claims_cannot_supply_authority_or_confirmation(self):
        for key, bad in [('authority', 'granted'), ('confirmation', 'confirmed'), ('confirmed_frontier', [1]),
                         ('restoration', None), ('persistence', 'active'), ('extra', 42)]:
            b = copy.deepcopy(self.record); b[key] = bad
            self.denied_before_control(wire.seal(b))
        for origin in ('dry_run', 'estimated', 'source_verified', 'measured_elsewhere', 'unknown'):
            b = copy.deepcopy(self.record); b['after']['origin'] = origin
            self.denied_before_control(wire.seal(b))

    def test_resealed_missing_wrong_or_reordered_answers_refused(self):
        for change in ('order', 'answer', 'missing', 'advertised_grade'):
            b = copy.deepcopy(self.record); rows = b['after']['result']['samples']
            if change == 'order': rows[0], rows[1] = rows[1], rows[0]
            if change == 'answer': rows[0]['answer_sha256'] = rows[5]['answer_sha256']
            if change == 'missing': rows.pop()
            if change == 'advertised_grade': b['grading']['correct'] = True
            self.denied_before_control(wire.seal(b))

    def test_resealed_inconsistent_costs_and_control_refused(self):
        for key, value in [('peak_bytes', True), ('peak_bytes', wire.LIMITS['max_peak_bytes']+1),
                           ('occupied_ns', -1), ('time_error_ns', 0)]:
            b = copy.deepcopy(self.record); b['after']['result'][key] = value
            self.denied_before_control(wire.seal(b))
        b = copy.deepcopy(self.record); b['after']['result']['phases_ns']['build'] += 1
        self.denied_before_control(wire.seal(b))
        b = copy.deepcopy(self.record); b['restoration']['readback_sha256'] = b['before']['binding_sha256']
        self.denied_before_control(wire.seal(b))

    def test_single_candidate_no_baseline_rebenchmark(self):
        calls = []; original = nn.Scan.predict
        def counted(obj, query):
            calls.append(query)
            return original(obj, query)
        with patch.object(nn.Scan, 'predict', counted), patch.object(nn.Index, '__init__', side_effect=AssertionError('second candidate')):
            b = bench.experiment('cached', BytesIO(self.raw), bench.initial_state())
        self.assertEqual(len(calls), 2 * len(wire.PROBES))
        self.assertEqual(b['before']['binding']['baseline_sha256'], sha256(self.raw).hexdigest())
        self.assertEqual(b['after']['result']['signal']['documents_examined'], nn.DOCUMENTS * nn.CASES)

    def test_failure_stop_and_budget_cleanup(self):
        for exc in (RuntimeError('injected'), KeyboardInterrupt(), TimeoutError('injected'), MemoryError('injected')):
            state = bench.initial_state()
            with patch.object(nn.Index, 'predict', side_effect=exc), self.assertRaises(type(exc)):
                bench.experiment('index', BytesIO(self.raw), state)
            self.assertEqual(state['action'], 'local_index')
            self.assertEqual(state['restoration']['status'], 'match')
            self.assertEqual(state['restoration']['entry_sha256'], state['restoration']['readback_sha256'])
            self.assertEqual(state['cleanup'], 'released_no_persistence')
            self.assertFalse(tracemalloc.is_tracing())

    def test_mismatching_restoration_fails_closed(self):
        entry = wire.expected_control(self.record['context']); state = bench.initial_state()
        with patch.object(bench.Control, 'readback', side_effect=[entry, core.digest('not the control')]), self.assertRaises(core.Invalid):
            bench.experiment('cached', BytesIO(self.raw), state)
        self.assertEqual(state['restoration']['status'], 'mismatch')
        self.assertEqual(state['cleanup'], 'released_readback_unverified')
        self.assertFalse(tracemalloc.is_tracing())


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(dir=Path.cwd(), prefix='disposable-')
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name); cls.install = cls.root / 'minimal install λ' / 'device-lab'
        shutil.copytree(SKILL, cls.install)
        cls.cwd = cls.root / 'unrelated 例'; cls.cwd.mkdir()
        cls.script = cls.install / 'scripts' / 'bench.py'; cls.files = snapshot(cls.install)
        out = invoke(cls.script, cls.cwd, 'baseline'); assert out.returncode == 0 and not out.stderr
        cls.raw = out.stdout; cls.record = wire.open_wire(cls.raw)

    def tearDown(self):
        self.assertEqual(self.files, snapshot(self.install))
        self.assertEqual(list(self.cwd.iterdir()), [])

    def test_help_does_no_benchmark(self):
        out = invoke(self.script, self.cwd, '--help')
        self.assertEqual(out.returncode, 0); self.assertFalse(out.stderr)
        for word in (b'baseline', b'cached', b'index', b'Stop'): self.assertIn(word, out.stdout)

    def test_stop_after_baseline(self):
        r = self.record
        self.assertEqual(self.raw.count(b'\n'), 1)
        self.assertEqual((r['kind'], r['action'], r['decision'], r['baseline_grade']), ('baseline', 'local_scan', wire.BASE_DECISION, None))
        self.assertIsNone(r['before']['binding']['baseline_sha256'])
        self.assertEqual(r['restoration']['status'], 'match'); self.assertEqual(r['confirmed_frontier'], [])

    def test_each_named_candidate_separately_quality_and_accounting(self):
        for plan in ('cached', 'index'):
            out = invoke(self.script, self.cwd, 'compare', '--candidate', plan, data=self.raw)
            self.assertEqual((out.returncode, out.stderr, out.stdout.count(b'\n')), (0, b'', 1))
            r = wire.open_wire(out.stdout); g = r['grading']; res = r['after']['result']
            self.assertEqual(r['before']['binding'], wire.binding(self.record['context'], plan, sha256(self.raw).hexdigest()))
            self.assertEqual((g['verified_positive'], g['negative_failures'], g['tie_correct'], g['correct']), (40, 0, 8, 48))
            self.assertEqual(r['decision'], core.decision(self.record['grading'], g))  # no winner or speed floor asserted
            self.assertEqual(r['context'], self.record['context']); self.assertEqual(r['restoration']['status'], 'match')
            self.assertEqual(r['confirmation'], 'not_verified'); self.assertEqual(r['confirmed_frontier'], [])
            self.assertEqual(sum(res['phases_ns'].values()), res['occupied_ns'])
            self.assertEqual(g['latency'], core._latency(s['latency_ns'] for s in res['samples']))
            self.assertEqual(Fraction(*g['vu_per_min_ratio']), Fraction(60_000_000_000 * 40, res['occupied_ns']))
            self.assertEqual(res['signal']['document_splits'], nn.DOCUMENTS)
            self.assertEqual(r['cleanup'], 'released_no_persistence')

    def test_clean_process_deterministic_semantics_not_timing(self):
        out = invoke(self.script, self.cwd, 'baseline'); self.assertEqual(out.returncode, 0)
        r = wire.open_wire(out.stdout)
        self.assertEqual(r['context'], self.record['context']); self.assertEqual(r['before']['binding'], self.record['before']['binding'])
        answers = lambda b: [s['answer_sha256'] for s in b['after']['result']['samples']]
        self.assertEqual(answers(r), answers(self.record)); self.assertEqual(r['restoration'], self.record['restoration'])

    def test_unauthorized_options_and_inputs_are_no_runs(self):
        for args, data in [(('compare',), b''), (('compare','--candidate','scan'), self.raw), (('compare','--candidate','unknown'), self.raw),
                           (('compare','--candidate','cached','--candidate','index'), self.raw), (('baseline','--seed','2'), b''),
                           (('baseline',), b'arbitrary'), (('compare','--candidate','index'), b'{}')]:
            out = invoke(self.script, self.cwd, *args, data=data)
            self.assertNotEqual(out.returncode, 0); self.assertEqual(out.stdout, b'')
            x = json.loads(out.stderr); self.assertEqual(x['outcome'], 'denied')
            self.assertEqual((x['result'], x['grading'], x['action'], x['authority']), (None, None, 'none', 'none'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
