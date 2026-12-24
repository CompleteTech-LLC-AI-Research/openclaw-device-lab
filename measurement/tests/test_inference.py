"""All captures, clocks, machines and out-of-band pins in this file are synthetic."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import unittest

from measurement import Invalid, canonical, digest
from measurement.inference import LIMIT, PAIR, VERDICT, MeasurementPins, verify
from measurement.tests.support import Synthetic, h


SECOND = 1_000_000_000


def fixture(*, requested='cuda', accelerator='cuda', observed='cuda', accel_probe='match',
            cpu_probe='match', origin='dry_run', realm='fixture', occupied_limit=4*SECOND):
    """Small ordered known-answer workload. Digests commit only to synthetic data."""
    cases = [{'input_sha256': h(k + ' input'), 'expected_sha256': h(k + ' answer'),
              'positive': k == 'positive'} for k in ('positive', 'negative control')]
    c = dict(context_sha256=h('common experiment context'), workload_sha256=h('work'),
             model_sha256=h('revision'), rubric_sha256=h('exact output oracle'), seed=17,
             units=dict(time='ns', memory='byte', work='verified_positive'), cases=cases,
             max_latency_ns=SECOND, max_occupied_ns=occupied_limit, max_peak_bytes=8192, max_batch=4)
    profiles = []
    for name, batch, probe in [('cpu', 1, 'match'), ('cpu', 2, cpu_probe), (accelerator, 2, accel_probe)]:
        if name is None or probe == 'absent':
            continue
        profiles.append(dict(backend=name, batch=batch, target_sha256=h(name + ' target'),
                             runtime_sha256=h(name + ' runtime'),
                             probe_capture_sha256=None if probe == 'missing' else h(f'{name} {batch} capture'),
                             probe_answer_sha256=h('wrong') if probe == 'wrong' else cases[0]['expected_sha256']))
    cap = dict(machine_sha256=h('machine'), environment_sha256=h('environment'),
               contract_sha256=digest(c), origin=origin, profiles=profiles)

    def run(lane, backend, batch, occupied, latency):
        actual = next((digest(p) for p in profiles if (p['backend'], p['batch']) == (backend, batch)),
                      h('unidentified observed profile'))
        return dict(contract_sha256=digest(c), capability_sha256=digest(cap), origin=origin,
                    outcome='reported' if origin == 'measured_elsewhere' else 'completed',
                    result=dict(profile_sha256=actual, capture_sha256=h(lane + ' immutable capture'),
                                peak_bytes=4096, occupied_ns=occupied, time_error_ns=0,
                                samples=[dict(input_sha256=r['input_sha256'], answer_sha256=r['expected_sha256'],
                                              latency_ns=latency) for r in cases]))

    base = run('baseline', 'cpu', 1, 2*SECOND, SECOND//2)
    return dict(schema=PAIR, realm=realm, contract=c, capability=cap, baseline=base,
                candidate=dict(backend=requested, batch=2, baseline_sha256=digest(base),
                               run=run('candidate', observed, 2, SECOND, SECOND//4)))


class PairTests(unittest.TestCase):
    def held(self, p, reason, *, pins=None):
        v = verify(p, pins=pins)
        self.assertEqual((v['decision'], v['reasons']), ('hold', [reason]))
        self.assertEqual((v['benchmark_admissibility'], v['metrics']), ('inadmissible', None))
        return v

    def test_known_answer_accelerator_and_exact_useful_work(self):
        p = fixture(); saved = deepcopy(p)
        r = verify(p)
        self.assertEqual(r['decision'], 'prefer_candidate')
        self.assertEqual(r['support'], {'status': 'supported', 'backend': 'cuda',
                                       'reasons': ['requested_probe_match']})
        self.assertEqual(r['benchmark_admissibility'], 'fixture_only')
        self.assertEqual(r['metrics']['baseline']['vu_per_min_ratio'], [30, 1])
        self.assertEqual(r['metrics']['candidate']['vu_per_min_ratio'], [60, 1])
        self.assertEqual(r['metrics']['candidate']['negative_failures'], 0)
        self.assertEqual((r['action'], r['device_authority'], r['restoration'], r['confirmation']),
                         ('none', 'none', 'not_verified', 'not_verified'))
        self.assertEqual(p, saved)
        self.assertEqual(r, verify(p))
        self.assertNotIn(p['capability']['machine_sha256'], str(r))

    def test_cpu_only_and_supported_cpu_fallback(self):
        for requested, status in [('cpu', 'supported'), ('cuda', 'cpu_fallback')]:
            with self.subTest(requested=requested):
                r = verify(fixture(requested=requested, accelerator=None, observed='cpu'))
                self.assertEqual((r['decision'], r['support']['status'], r['support']['backend']),
                                 ('prefer_candidate', status, 'cpu'))

    def test_unknown_adapter_never_qualified_even_with_matching_bytes(self):
        p = fixture(requested='novel', accelerator='novel', observed='cpu')
        r = verify(p)
        self.assertEqual(r['support'], {'status': 'cpu_fallback', 'backend': 'cpu',
                                       'reasons': ['requested_unknown_backend', 'cpu_probe_match']})
        self.assertEqual(r['decision'], 'prefer_candidate')
        self.held(fixture(requested='novel', accelerator='novel', observed='novel'),
                  'candidate_observed_profile_mismatch')

    def test_incompatible_and_missing_profiles_differ(self):
        for accel, cpu, status, reasons in [
                ('wrong', 'wrong', 'unsupported', ['requested_incompatible_probe', 'cpu_incompatible_probe']),
                ('missing', 'absent', 'insufficient_evidence', ['requested_probe_missing', 'cpu_profile_missing'])]:
            with self.subTest(status=status):
                r = self.held(fixture(accel_probe=accel, cpu_probe=cpu), 'no_qualified_candidate_profile')
                self.assertEqual(r['support'], dict(status=status, backend=None, reasons=reasons))
        self.held(fixture(accel_probe='wrong'), 'candidate_observed_profile_mismatch')

    def test_baseline_seal_covers_measurements_and_readbacks(self):
        p = fixture(); p['baseline']['result']['samples'][0]['latency_ns'] += 1
        self.held(p, 'baseline_seal_mismatch')
        p = fixture(); p['baseline']['result']['profile_sha256'] = h('unqualified')
        p['candidate']['baseline_sha256'] = digest(p['baseline'])
        self.held(p, 'baseline_profile_unqualified')

    def test_equal_labels_cannot_mix_devices_environments_or_capability_receipts(self):
        for changed in ('machine_sha256', 'environment_sha256', 'probe_capture_sha256', 'runtime_sha256'):
            with self.subTest(changed=changed):
                p = fixture(); cap = p['capability']
                subject = cap if changed in cap else cap['profiles'][-1]
                subject[changed] = h('different ' + changed)
                p['candidate']['run']['capability_sha256'] = digest(cap)
                self.held(p, 'baseline_context_mismatch')

    def test_common_contract_binds_model_inputs_workload_rubric_seed_and_limits(self):
        for field in ('model_sha256', 'workload_sha256', 'rubric_sha256', 'context_sha256', 'seed',
                      'max_latency_ns', 'cases'):
            with self.subTest(field=field):
                p = fixture(); c = p['contract']
                if field == 'cases':
                    c[field][-1]['input_sha256'] = h('other input')
                elif field in ('seed', 'max_latency_ns'):
                    c[field] += 1
                else:
                    c[field] = h('other revision')
                self.held(p, 'capability_contract_mismatch')
                cap = p['capability']; cap['contract_sha256'] = digest(c)
                p['candidate']['run'].update(contract_sha256=digest(c), capability_sha256=digest(cap))
                self.held(p, 'baseline_context_mismatch')

    def test_mixed_candidate_context_and_reused_capture_are_rejected(self):
        for field in ('capability_sha256', 'contract_sha256'):
            p = fixture(); p['candidate']['run'][field] = h('alien capture context')
            self.held(p, 'candidate_context_mismatch')
        p = fixture(); p['candidate']['run']['result']['capture_sha256'] = p['baseline']['result']['capture_sha256']
        self.held(p, 'reused_benchmark_capture')

    def test_omitted_swapped_or_duplicate_input_is_not_comparable(self):
        for mode in ('omitted', 'swapped', 'duplicate'):
            with self.subTest(mode=mode):
                p = fixture(); rows = p['candidate']['run']['result']['samples']
                if mode == 'omitted': rows.pop()
                if mode == 'swapped': rows.reverse()
                if mode == 'duplicate': rows[1] = deepcopy(rows[0])
                self.held(p, 'candidate_input_manifest_mismatch')

    def test_faster_wrong_or_missing_answer_including_negative_controls(self):
        for i, wrong in [(0, h('wrong')), (1, h('wrong')), (0, None)]:
            with self.subTest(case=i, missing=wrong is None):
                p = fixture(); p['candidate']['run']['result']['samples'][i]['answer_sha256'] = wrong
                v = verify(p); m = v['metrics']['candidate']
                self.assertEqual((v['decision'], v['reasons']), ('reject_candidate', ['candidate_quality_failed']))
                self.assertEqual((m['verified_positive'], m['negative_failures']), (int(i == 1), int(i == 1)))
                self.assertEqual(m['vu_per_min_ratio'], [60, 1] if i == 1 else [0, 1])

    def test_inadmissible_incumbent_is_not_a_winnable_reference(self):
        p = fixture(); p['baseline']['result']['samples'][0]['answer_sha256'] = h('wrong')
        p['candidate']['baseline_sha256'] = digest(p['baseline'])
        v = verify(p)
        self.assertEqual((v['decision'], v['reasons']), ('hold', ['baseline_quality_failed']))

    def test_latency_peak_occupied_and_batch_bounds(self):
        for reason in ('latency_limit', 'resource_limit', 'batch_limit'):
            with self.subTest(reason=reason):
                p = fixture(); a = p['candidate']['run']['result']
                if reason == 'latency_limit':
                    a['occupied_ns'] = SECOND + SECOND//2; a['samples'][0]['latency_ns'] = SECOND+1
                elif reason == 'resource_limit':
                    a['peak_bytes'] = p['contract']['max_peak_bytes']+1
                else:
                    p['candidate']['batch'] = p['contract']['max_batch']+1
                v = verify(p)
                self.assertEqual((v['decision'], v['reasons']), ('reject_candidate', ['candidate_'+reason]))
        p = fixture(); a = p['candidate']['run']['result']; a['occupied_ns'] = p['contract']['max_occupied_ns']; a['time_error_ns'] = 1
        self.assertEqual(verify(p)['reasons'], ['candidate_resource_limit'])

    def test_no_gain_and_gain_inside_uncertainty_keep_incumbent(self):
        for occupied, error, reason in [(2*SECOND, 0, 'no_useful_rate_gain'),
                                        (2*SECOND+1, 0, 'no_useful_rate_gain'),
                                        (2*SECOND-1, 1, 'gain_within_uncertainty')]:
            with self.subTest(occupied=occupied):
                p = fixture(); p['candidate']['run']['result'].update(occupied_ns=occupied, time_error_ns=error)
                v = verify(p); self.assertEqual((v['decision'], v['reasons']), ('keep_incumbent', [reason]))

    def test_one_tick_gain_above_float_resolution_remains_exact(self):
        p = fixture(occupied_limit=2**63+1)
        p['baseline']['result']['occupied_ns'] = 2**63+1
        p['candidate']['baseline_sha256'] = digest(p['baseline'])
        p['candidate']['run']['result']['occupied_ns'] = 2**63
        self.assertEqual(verify(p)['decision'], 'prefer_candidate')

    def test_impossible_accounting_does_not_produce_a_rate(self):
        for change in ({'occupied_ns': 1}, {'time_error_ns': SECOND}):
            p = fixture(); p['candidate']['run']['result'].update(change)
            self.held(p, 'candidate_unreconciled_time')

    def test_origins_and_fixture_masquerade(self):
        self.held(fixture(realm='live'), 'realm_origin_mismatch')
        self.held(fixture(origin='measured_here'), 'realm_origin_mismatch')
        for origin in ('estimated', 'source_verified'):
            self.held(fixture(realm='live', origin=origin), 'origin_not_benchmark')
        p = fixture(); p['candidate']['run']['origin'] = 'measured_elsewhere'
        self.held(p, 'mixed_origins')
        p = fixture(realm='live', origin='measured_elsewhere'); p['candidate']['run']['outcome'] = 'completed'
        self.held(p, 'origin_outcome_mismatch')
        for field in ('pins', 'confirmed', 'restored'):
            p = fixture(); p[field] = True
            with self.assertRaisesRegex(Invalid, 'invalid_fields'): verify(p)

    def test_only_separately_pinned_exact_live_format_is_comparable(self):
        # Mock trusted host snapshots, not real hardware evidence or a signature.
        for origin in ('measured_here', 'measured_elsewhere'):
            with self.subTest(origin=origin):
                original = fixture(realm='live', origin=origin)
                prior_seal = digest(original['baseline'])
                host = MeasurementPins(origin, prior_seal, digest(original))
                received = json.loads(canonical(original))
                self.held(received, 'independent_pins_missing')
                v = verify(received, pins=host)
                self.assertEqual((v['benchmark_admissibility'], v['decision'], v['confirmation']),
                                 ('independently_pinned_measurement', 'prefer_candidate', 'not_verified'))
                received['candidate']['run']['result']['peak_bytes'] += 1
                self.held(received, 'independent_pins_mismatch', pins=host)
                received['baseline']['result']['occupied_ns'] += 1
                received['candidate']['baseline_sha256'] = digest(received['baseline'])
                self.held(received, 'independent_pins_mismatch',
                          pins=MeasurementPins(origin, prior_seal, digest(received)))
                other = 'measured_here' if origin == 'measured_elsewhere' else 'measured_elsewhere'
                self.held(original, 'independent_pins_mismatch', pins=MeasurementPins(other, prior_seal, digest(original)))

    def test_denied_no_run_and_interrupted_have_no_benchmark(self):
        for outcome in ('no_run', 'denied', 'interrupted', 'failed'):
            with self.subTest(outcome=outcome):
                p = fixture(); a = p['candidate']['run']; data = a['result']
                a.update(result=None, outcome=outcome, origin='unknown')
                v = self.held(p, 'candidate_'+outcome); self.assertEqual(v['origins']['candidate'], 'unknown')
                a['result'] = data
                with self.assertRaises(Invalid): verify(p)

    def test_wire_types_units_and_ambiguous_profiles_fail_closed(self):
        for bad in (False, -1, 0, 2**64, 0.5):
            p = fixture(); p['candidate']['run']['result']['occupied_ns'] = bad
            with self.subTest(bad=bad), self.assertRaises(Invalid): verify(p)
        p = fixture(); p['contract']['units']['time'] = 'ms'
        with self.assertRaisesRegex(Invalid, 'unsupported_units'): verify(p)
        p = fixture(); p['capability']['profiles'] += [deepcopy(p['capability']['profiles'][0])]
        with self.assertRaisesRegex(Invalid, 'ambiguous_profile'): verify(p)


class CliTests(Synthetic):
    def test_two_cold_rebuilds_from_empty_cwd_and_read_only_failure(self):
        root = Path(__file__).resolve().parents[2]
        argv = [sys.executable, '-IB', '-c', 'import sys,runpy; sys.path.insert(0,sys.argv.pop()); '
                'runpy.run_module("measurement.inference",run_name="__main__",alter_sys=True)', str(root)]
        p = fixture(); raw = canonical(p); expected = canonical(verify(p))+b'\n'
        for data, code, output in [(raw, 0, expected), (raw, 0, expected),
                                   (b'{"a":1,"a":2}', 2, canonical({'schema': VERDICT, 'error': 'duplicate_key'})+b'\n'),
                                   (b'x'*(LIMIT+1), 2, canonical({'schema': VERDICT, 'error': 'packet_too_large'})+b'\n')]:
            child = subprocess.run(argv, input=data, cwd=self.area, capture_output=True, timeout=15)
            self.assertEqual((child.returncode, child.stdout, child.stderr), (code, output, b''))
            self.assertEqual(list(self.area.iterdir()), [])

    def test_stock_module_stdin_holds_live_claims_and_reports_bad_json(self):
        argv = [sys.executable, '-BEs', '-m', 'measurement.inference']
        root = Path(__file__).resolve().parents[2]
        for raw, code, key, val in [(canonical(fixture(origin='measured_elsewhere', realm='live')), 0,
                                    'reasons', ['independent_pins_missing']),
                                   (b'not a packet', 2, 'error', 'invalid_json_or_input')]:
            child = subprocess.run(argv, input=raw, cwd=root, capture_output=True, timeout=15)
            self.assertEqual((child.returncode, child.stderr), (code, b''))
            self.assertEqual(json.loads(child.stdout)[key], val)


if __name__ == '__main__':
    unittest.main()
