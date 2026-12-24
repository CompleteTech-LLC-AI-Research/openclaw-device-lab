import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

PATH = Path(__file__).resolve().parents[1] / 'device-lab/scripts/gguf_adapter.py'
spec = importlib.util.spec_from_file_location('device_lab_gguf', PATH)
gguf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gguf)


class FakeLlama:
    metadata = {'general.architecture': 'family', 'general.version': 'v1',
                'tokenizer.ggml.model': 'tokenizer', 'general.file_type': '2'}
    mutation = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.n_batch = kwargs['n_batch']
        self.model_params = types.SimpleNamespace(n_gpu_layers=kwargs['n_gpu_layers'], use_mmap=kwargs['use_mmap'])
        self.context_params = types.SimpleNamespace(**{k: kwargs[k] for k in ('n_ctx', 'n_batch', 'n_threads', 'n_threads_batch')})
        self.scores = [[0, 1, 3, 2] for _ in range(kwargs['n_ctx'])]
        self.closed = False
        self.n_tokens = 0
        if self.mutation:
            self.mutation(self)

    def n_ctx(self):
        return self.context_params.n_ctx

    def n_vocab(self):
        return 4

    def tokenize(self, prompt, add_bos, special):
        assert add_bos and not special
        return [0, {b'a': 1, b'dev': 2, b'confirm': 3}[prompt.split()[0]]]

    def reset(self):
        self.n_tokens = 0

    def eval(self, tokens):
        self.n_tokens += len(tokens)

    def close(self):
        self.closed = True


class GGUFTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = os.path.join(self.temp.name, 'model.gguf')
        with open(self.path, 'wb') as f:
            f.write(b'operator artifact')
        self.manifest = {
            'schema': 'device-lab/gguf/1',
            'model': {'family': 'family', 'revision': 'v1', 'tokenizer': 'tokenizer',
                      'variants': [{'id': 'q4', 'path': self.path, 'file_type': 2,
                                    'sha256': hashlib.sha256(b'operator artifact').hexdigest()}]},
            'base': {'variant': 'q4', 'n_ctx': 16, 'n_batch': 8, 'n_threads': 2, 'use_mmap': True},
            'space': {'n_threads': [1, 2], 'use_mmap': [False]},
            'cases': {'baseline': [{'prompt': 'a secret prompt', 'expected_token': 2}],
                      'dev': [{'prompt': 'dev prompt', 'expected_token': 1}],
                      'confirm-1': [{'prompt': 'confirm prompt', 'expected_token': 2}]},
        }
        self.fake = types.SimpleNamespace(Llama=FakeLlama, __version__='0.3.0')
        affinity = mock.patch.object(gguf.os, 'sched_getaffinity', return_value={0, 1}, create=True)
        affinity.start()
        self.addCleanup(affinity.stop)
        self.modules = mock.patch.dict(sys.modules, {'llama_cpp': self.fake})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        FakeLlama.mutation = None
        self.addCleanup(setattr, FakeLlama, 'mutation', None)

    def measure(self, config=None, split='baseline'):
        return gguf.measure(self.manifest, config or self.manifest['base'], split, 42)

    def test_plan_does_not_read_or_import_and_returns_copies(self):
        with mock.patch('os.open', side_effect=AssertionError('opened')):
            base, space = gguf.plan(self.manifest)
        base['n_ctx'] = 5
        space['n_threads'].append(3)
        self.assertEqual(self.manifest['base']['n_ctx'], 16)
        self.assertEqual(self.manifest['space']['n_threads'], [1, 2])
        self.assertEqual(set(space), set(self.manifest['base']))
        self.assertEqual(space['use_mmap'], [True, False])
        self.assertEqual(space['n_ctx'], [16])

    def test_matched_digest_and_correctness(self):
        first = self.measure()
        candidate = dict(self.manifest['base'], n_threads=1, use_mmap=False)
        second = self.measure(candidate)
        self.assertEqual((first['correct'], first['total']), (1, 1))
        self.assertEqual(first['case_digest'], second['case_digest'])
        self.assertEqual(len(first['case_digest']), 64)
        self.assertEqual(second['effective'], candidate)
        self.assertEqual(second['details']['runtime_version'], '0.3.0')
        self.assertEqual(second['details']['model_sha256'], self.manifest['model']['variants'][0]['sha256'])
        self.assertEqual(second['details']['file_type'], 2)
        self.assertEqual(gguf.measure(self.manifest, candidate, 'baseline', 99)['case_digest'], first['case_digest'])
        self.assertEqual(self.measure(split='dev')['correct'], 0)
        self.assertNotIn('secret prompt', str(first))
        self.assertNotIn(self.path, str(first))

    def test_refuse_unpinned_shards_and_overlapping_cases(self):
        for mutate in (
            lambda m: m['model']['variants'][0].update(path='/tmp/model-00001-of-00002.gguf'),
            lambda m: m['cases']['dev'][0].update(prompt=m['cases']['baseline'][0]['prompt']),
            lambda m: m['model']['variants'][0].update(sha256='x' * 64),
            lambda m: m.update(schema='wrong'),
            lambda m: m['base'].update(n_threads=True),
            lambda m: m['cases']['baseline'].append(dict(m['cases']['baseline'][0])),
            lambda m: m['model']['variants'].append(dict(m['model']['variants'][0], id='alias')),
            lambda m: m['model']['variants'].append(dict(m['model']['variants'][0], id='alias', sha256='a' * 64)),
        ):
            manifest = copy.deepcopy(self.manifest)
            mutate(manifest)
            with self.subTest(manifest=manifest['schema']), self.assertRaises(gguf.GGUFError):
                gguf.plan(manifest)

    def test_distinct_strings_with_identical_tokens_rejected_before_grading(self):
        for split in ('dev', 'confirm-1'):
            rows = self.manifest['cases'][split]
            rows.append({'prompt': 'dev alias', 'expected_token': 2})
            try:
                with self.subTest(split=split), mock.patch.object(FakeLlama, 'eval') as evaluate:
                    with self.assertRaisesRegex(gguf.GGUFError, '^duplicate_token_sequence$'):
                        self.measure()
                    evaluate.assert_not_called()
            finally:
                rows.pop()

    def test_case_binding_uses_effective_tokens(self):
        before = self.measure()['case_digest']
        self.manifest['cases']['baseline'][0]['prompt'] = 'a different string'
        self.assertEqual(self.measure()['case_digest'], before)
        with mock.patch.object(FakeLlama, 'tokenize', autospec=True,
                               side_effect=lambda self, raw, **kw: [1, raw[0] % 4]):
            self.assertNotEqual(self.measure()['case_digest'], before)

    def test_digest_mismatch_and_missing_artifact(self):
        with open(self.path, 'ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(gguf.GGUFError, '^sha256_mismatch$'):
            self.measure()
        os.unlink(self.path)
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_artifact$'):
            self.measure()

    def test_missing_library_and_no_fallback(self):
        with mock.patch.dict(sys.modules, {'llama_cpp': None}):
            with self.assertRaisesRegex(gguf.GGUFError, '^llama_cpp_unavailable$'):
                self.measure()

    def test_mismatched_metadata_and_unsupported_options_refused(self):
        for mutate, code in (
            (lambda m: setattr(m, 'metadata', {}), 'metadata_mismatch'),
            (lambda m: setattr(m.context_params, 'n_threads', 1), 'unsupported_options'),
            (lambda m: setattr(m.model_params, 'n_gpu_layers', 1), 'unsupported_options'),
        ):
            FakeLlama.mutation = staticmethod(mutate)
            with self.subTest(code=code), self.assertRaisesRegex(gguf.GGUFError, '^' + code + '$'):
                self.measure()

    def test_refuse_context_overflow_and_unplanned_config(self):
        FakeLlama.mutation = staticmethod(lambda m: setattr(m, 'tokenize', lambda *a, **k: [1] * 16))
        with self.assertRaisesRegex(gguf.GGUFError, '^context_exceeded$'):
            self.measure()
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_config$'):
            self.measure(dict(self.manifest['base'], n_threads=99))


    def test_ties_and_history_reset(self):
        def tie(m):
            m.scores = [[0, 3, 3, 2] for _ in range(16)]
        FakeLlama.mutation = staticmethod(tie)
        self.assertEqual(self.measure()['correct'], 0)
        def broken_reset(m):
            m.n_tokens = 1
            m.reset = lambda: None
        FakeLlama.mutation = staticmethod(broken_reset)
        with self.assertRaisesRegex(gguf.GGUFError, '^unsupported_options$'):
            self.measure()

    def test_oversubscription_close_and_fifo_refused(self):
        config = dict(self.manifest['base'], n_threads=2)
        with mock.patch.object(gguf.os, 'sched_getaffinity', return_value={0}):
            with self.assertRaisesRegex(gguf.GGUFError, '^oversubscribed$'):
                self.measure(config)
        def close_failure(m):
            def fail():
                raise RuntimeError('private')
            m.close = fail
        FakeLlama.mutation = staticmethod(close_failure)
        with self.assertRaisesRegex(gguf.GGUFError, '^close_failed$'):
            self.measure()
        os.unlink(self.path)
        os.mkfifo(self.path)
        with self.assertRaisesRegex(gguf.GGUFError, '^invalid_artifact$'):
            self.measure()

    def test_inference_errors_are_sanitized(self):
        def fail(model):
            raise RuntimeError('private path and prompt')
        FakeLlama.mutation = staticmethod(fail)
        with self.assertRaisesRegex(gguf.GGUFError, '^inference_failed$'):
            self.measure()


if __name__ == '__main__':
    unittest.main()
