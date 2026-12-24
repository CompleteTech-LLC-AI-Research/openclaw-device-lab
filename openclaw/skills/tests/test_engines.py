"""Offline adapter contract tests; no model, device, or network access."""
import copy
import json
import os
from hashlib import sha256
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import engines


def manifest():
    base = {'engine': 'onnxruntime', 'model': 'fp32', 'context': 4,
            'padding': 'context', 'memory': 'default'}
    return {'schema': 'device-lab/onnx-classifier/1', 'pad_id': 7,
            'models': {'fp32': {'path': '/private/model', 'sha256': 'a'*64, 'family': 'classifier', 'precision': 'fp32'},
                       'int8': {'path': '/private/int8', 'sha256': 'b'*64, 'family': 'classifier', 'precision': 'int8'}},
            'cases': {'baseline': [{'input_ids': [1, 2, 3], 'expected': 1}],
                      'dev': [{'input_ids': [4, 5, 6], 'expected': 0}],
                      'confirm-1': [{'input_ids': [8], 'expected': 1}]},
            'baseline': base,
            'space': {'engine': ['onnxruntime', 'openvino'], 'model': ['fp32', 'int8'],
                      'context': [2, 4, 8], 'padding': ['context', 'bucket'],
                      'memory': ['default', 'optimized']}}


class Logits:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))
    def __getitem__(self, key):
        return self.rows[key]


class ContractTests(unittest.TestCase):
    def test_plan_no_import_or_artifact_access(self):
        m = manifest()
        with patch.object(engines, '_artifact', side_effect=AssertionError):
            base, space = engines.plan(m)
        base['context'] = 2
        space['engine'].append('other')
        self.assertEqual(m['baseline']['context'], 4)
        self.assertEqual(len(m['space']['engine']), 2)

    def test_structure_refuses_duplicate_cases_and_bad_shapes(self):
        for mutation, code in [
            (lambda m: m['cases']['dev'].append(m['cases']['baseline'][0]), 'duplicate_case'),
            (lambda m: m['cases']['dev'][0].update(input_ids=[True]), 'invalid_cases'),
            (lambda m: m['space']['context'].append(True), 'invalid_config'),
            (lambda m: m['models']['int8'].update(sha256='a'*64), 'duplicate_model'),
        ]:
            m = manifest(); mutation(m)
            with self.subTest(code=code), self.assertRaisesRegex(engines.EngineError, '^'+code+'$'):
                engines.plan(m)

    def test_padding_digests_and_wrong_answers(self):
        m = manifest(); observed = []
        def predict(ids, mask):
            observed.append((ids, mask))
            return Logits([[0.0, 1.0]])
        with patch.object(engines, '_artifact', return_value=b'model'), patch.object(engines, '_open', return_value=predict):
            a = engines.measure(m, m['baseline'], 'baseline', 1)
            b = engines.measure(m, {**m['baseline'], 'context': 4, 'padding': 'bucket'}, 'baseline', 9)
            wrong = engines.measure(m, m['baseline'], 'dev', 1)
        self.assertEqual(observed[0], ([1, 2, 3, 7], [1, 1, 1, 0]))
        self.assertEqual(observed[1], observed[0])
        self.assertEqual(a['case_digest'], b['case_digest'])
        self.assertNotEqual(a['case_digest'], wrong['case_digest'])
        self.assertEqual((a['correct'], a['total'], wrong['correct']), (1, 1, 0))
        self.assertEqual(b['effective']['padding'], 'bucket')

    def test_refusals_before_artifact(self):
        m = manifest()
        for cfg, split, seed, code in [
            ({**m['baseline'], 'context': 2}, 'baseline', 1, 'context_overflow'),
            (m['baseline'], 'confirm-2', 1, 'split_missing'),
            (m['baseline'], 'baseline', True, 'invalid_seed'),
            ({**m['baseline'], 'engine': 'auto'}, 'baseline', 1, 'invalid_config'),
        ]:
            with self.subTest(code=code), patch.object(engines, '_artifact', side_effect=AssertionError), self.assertRaisesRegex(engines.EngineError, '^'+code+'$'):
                engines.measure(m, cfg, split, seed)

    def test_invalid_output_and_sanitized_exception(self):
        m = manifest()
        for prediction, code in [(lambda *_: Logits([[1, 1]]), 'ambiguous_output'),
                                  (lambda *_: Logits([[float('nan'), 1]]), 'invalid_output'),
                                  (lambda *_: (_ for _ in ()).throw(RuntimeError('private content')), 'inference_failed')]:
            with patch.object(engines, '_artifact', return_value=b'model'), patch.object(engines, '_open', return_value=prediction), self.assertRaisesRegex(engines.EngineError, '^'+code+'$'):
                engines.measure(m, m['baseline'], 'baseline', 1)

    def test_asset_digest_fails_before_parser(self):
        import tempfile
        with tempfile.NamedTemporaryFile() as f:
            f.write(b'wrong'); f.flush()
            with self.assertRaisesRegex(engines.EngineError, '^artifact_digest$'):
                engines._artifact({'path': f.name, 'sha256': sha256(b'right').hexdigest()})

    def test_external_tensor_rejected(self):
        import tempfile
        tensor = types.SimpleNamespace(DESCRIPTOR=types.SimpleNamespace(full_name='onnx.TensorProto'),
                                       external_data=['shard'], data_location=1)
        field = types.SimpleNamespace(message_type=True, is_repeated=True)
        model = types.SimpleNamespace(DESCRIPTOR=types.SimpleNamespace(full_name='onnx.ModelProto'),
                                      ListFields=lambda: [(field, [tensor])])
        onnx = types.SimpleNamespace(load_model_from_string=lambda _: model)
        with tempfile.NamedTemporaryFile() as f:
            f.write(b'model'); f.flush()
            with patch.dict(sys.modules, {'onnx': onnx}), self.assertRaisesRegex(engines.EngineError, '^external_data$'):
                engines._artifact({'path': f.name, 'sha256': sha256(b'model').hexdigest()})

    def test_onnxruntime_effective_options_and_drift_after_run(self):
        class Options:
            pass
        class Session:
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
                self.calls = 0
                self.asserted = providers
            def get_providers(self):
                self.calls += 1
                return ['CPUExecutionProvider'] if self.calls < 3 else ['other']
            def get_session_options(self):
                return self.options
            def get_inputs(self):
                return [types.SimpleNamespace(name=n, type='tensor(int64)', shape=[1, None])
                        for n in ('input_ids', 'attention_mask')]
            def get_outputs(self):
                return [object()]
            def run(self, _, feed):
                return [Logits([[0, 1]])]
        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                                    get_available_providers=lambda: ['CPUExecutionProvider'])
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': types.SimpleNamespace(asarray=lambda x, **_: x, int64=object())}):
            predict = engines._open('onnxruntime', b'model', 'optimized')
            with self.assertRaisesRegex(engines.EngineError, '^provider_drift$'):
                predict([1, 2], [1, 1])

    def test_cuda_dispatch_proof_and_refusals(self):
        class Options:
            def __init__(self):
                self.entries = {}
            def add_session_config_entry(self, key, value):
                self.entries[key] = value
            def get_session_config_entry(self, key):
                return self.entries[key]
        class Session:
            events = None
            provider = 'CUDAExecutionProvider'
            last_dir = None
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
                assert providers == [('CUDAExecutionProvider', {'device_id': 0})]
                Session.last_dir = os.path.dirname(sess_options.profile_file_prefix)
            def disable_fallback(self):
                pass
            def get_providers(self):
                return [self.provider, 'CPUExecutionProvider']
            def get_provider_options(self):
                return {'CUDAExecutionProvider': {'device_id': '0'}}
            def get_session_options(self):
                return self.options
            def get_inputs(self):
                return [types.SimpleNamespace(name=n, type='tensor(int64)', shape=[1, None])
                        for n in ('input_ids', 'attention_mask')]
            def get_outputs(self):
                return [object()]
            def run(self, _, feed):
                return [Logits([[0, 1]])]
            def end_profiling(self):
                path = self.options.profile_file_prefix + '.json'
                with open(path, 'w') as f:
                    json.dump(self.events, f)
                return path
        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                                    get_available_providers=lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
        numpy = types.SimpleNamespace(asarray=lambda x, **_: x, int64=object())
        m = manifest()
        m['space']['engine'].append('onnxruntime-cuda')
        cfg = {**m['baseline'], 'engine': 'onnxruntime-cuda'}
        event = lambda provider: {'cat': 'Node', 'name': 'private_kernel_time', 'ts': 1, 'dur': 1, 'args': {'provider': provider}}
        run = {'cat': 'Session', 'name': 'model_run', 'ts': 0, 'dur': 3}
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': numpy}), patch.object(engines, '_artifact', return_value=b'model'):
            for events, succeeds in [([event('CUDAExecutionProvider')], True),
                                     ([event('CPUExecutionProvider')], False),
                                     ([event('CUDAExecutionProvider'), event('CPUExecutionProvider')], False),
                                     ([], False), ([{'cat': 'Node', 'name': 'x_kernel_time', 'args': {}}], False)]:
                Session.events = [run, *events]
                if succeeds:
                    result = engines.measure(m, cfg, 'baseline', 1)
                    self.assertEqual(result['details']['dispatch']['cuda_node_events'], 1)
                    self.assertTrue(result['details']['dispatch']['dispatch_verified'])
                    self.assertNotIn('private_kernel_time', json.dumps(result))
                else:
                    with self.assertRaisesRegex(engines.EngineError, '^dispatch_unverified$'):
                        engines.measure(m, cfg, 'baseline', 1)
                self.assertFalse(os.path.exists(Session.last_dir))
            Session.provider = 'CPUExecutionProvider'
            with self.assertRaisesRegex(engines.EngineError, '^provider_drift$'):
                engines.measure(m, cfg, 'baseline', 1)
            self.assertFalse(os.path.exists(Session.last_dir))
        m['baseline']['engine'] = 'onnxruntime-cuda'
        with self.assertRaisesRegex(engines.EngineError, '^gpu_baseline_forbidden$'):
            engines.plan(m)

    def test_cuda_run_evidence_is_distinct_and_unambiguous(self):
        import tempfile

        def run(ts, duration):
            return {'cat': 'Session', 'name': 'model_run', 'ts': ts, 'dur': duration}

        def node(ts, duration):
            return {'cat': 'Node', 'name': 'x_kernel_time', 'ts': ts, 'dur': duration,
                    'args': {'provider': 'CUDAExecutionProvider'}}

        cases = [
            ('separate', [run(0, 3), run(4, 3), node(1, 1), node(5, 1)], True),
            ('adjacent', [run(0, 3), run(3, 3), node(1, 1), node(4, 1)], True),
            ('repeated runs', [run(0, 3), run(0, 3), node(1, 1)], False),
            ('overlap', [run(0, 4), run(3, 3), node(1, 1), node(4, 1)], False),
            ('missing run evidence', [run(0, 3), run(4, 3), node(1, 1)], False),
            ('repeated nodes cannot cover a missing run',
             [run(0, 3), run(4, 3), node(1, 1), node(1, 1)], False),
            ('coincident nodes in one run', [run(0, 3), run(4, 3), node(1, 1), node(1, 1), node(5, 1)], True),
            ('unassociated node', [run(0, 3), run(4, 3), node(1, 1), node(5, 1), node(8, 1)], False),
            ('ambiguous boundary', [run(0, 3), run(3, 3), node(1, 1), node(3, 0), node(4, 1)], False),
            ('zero run', [run(0, 0), run(4, 3), node(0, 0), node(5, 1)], False),
            ('infinite run end', [run(1e308, 1e308), run(4, 3), node(5, 1)], False),
            ('infinite node end', [run(0, 3), run(4, 3), node(1, 1), node(1e308, 1e308)], False),
        ]
        for name, events, valid in cases:
            with self.subTest(name=name):
                scratch = tempfile.TemporaryDirectory()
                path = os.path.join(scratch.name, 'profile.json')
                with open(path, 'w') as f:
                    json.dump(events, f)
                predictor = engines._CudaPredictor(types.SimpleNamespace(end_profiling=lambda: path), [], None, scratch)
                predictor.runs = 2
                if valid:
                    self.assertEqual(predictor.finish()['inference_runs'], 2)
                else:
                    with self.assertRaisesRegex(engines.EngineError, '^dispatch_unverified$'):
                        predictor.finish()
                self.assertFalse(os.path.exists(scratch.name))

    def test_non_regular_and_inert_context_refused(self):
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            fifo = os.path.join(d, 'fifo')
            os.mkfifo(fifo)
            with self.assertRaisesRegex(engines.EngineError, '^invalid_artifact$'):
                engines._artifact({'path': fifo, 'sha256': 'a'*64})
        m = manifest()
        with patch.object(engines, '_artifact', side_effect=AssertionError), self.assertRaisesRegex(engines.EngineError, '^inert_context$'):
            engines.measure(m, {**m['baseline'], 'context': 8, 'padding': 'bucket'}, 'baseline', 1)

    def test_provider_drift_and_options(self):
        class Options:
            pass
        class Session:
            def __init__(self, raw, sess_options, providers):
                self.options = sess_options
            def get_providers(self):
                return ['CPUExecutionProvider', 'other']
        ort = types.SimpleNamespace(SessionOptions=Options, InferenceSession=Session,
                                    get_available_providers=lambda: ['CPUExecutionProvider'])
        with patch.dict(sys.modules, {'onnxruntime': ort, 'numpy': types.SimpleNamespace()}), self.assertRaisesRegex(engines.EngineError, '^provider_drift$'):
            engines._open('onnxruntime', b'model', 'optimized')


if __name__ == '__main__':
    unittest.main()
