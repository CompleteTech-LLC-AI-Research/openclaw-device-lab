"""Operator-provisioned, single-file ONNX CPU classifier adapters.

This module never downloads artifacts. The caller provides isolation, time and memory
limits, manifest authentication, and evidence handling. Errors contain no private data.
"""
import hashlib
import json
import math
import os
import stat
import re


class EngineError(ValueError):
    """A bounded, non-sensitive refusal code."""


def _need(condition, code):
    if not condition:
        raise EngineError(code)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=True).encode('ascii')).hexdigest()


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def plan(manifest):
    """Validate the closed manifest structurally, without opening files or imports."""
    _need(type(manifest) is dict and set(manifest) == {'schema', 'models', 'cases', 'space', 'baseline', 'pad_id'}, 'invalid_manifest')
    _need(manifest['schema'] == 'device-lab/onnx-classifier/1', 'invalid_schema')
    _need(_integer(manifest['pad_id'], 0, 2**31-1), 'invalid_manifest')
    models, cases, space, base = (manifest[k] for k in ('models', 'cases', 'space', 'baseline'))
    _need(type(models) is dict and 1 <= len(models) <= 16, 'invalid_models')
    for name, model in models.items():
        _need(type(name) is str and re.fullmatch(r'[a-zA-Z0-9_-]{1,32}', name) is not None, 'invalid_models')
        _need(type(model) is dict and set(model) == {'path', 'sha256', 'family', 'precision'}, 'invalid_models')
        _need(type(model['path']) is str and 0 < len(model['path']) <= 4096 and '\x00' not in model['path'] and os.path.isabs(model['path']), 'invalid_models')
        _need(type(model['family']) is str and re.fullmatch(r'[A-Za-z0-9_-]{1,64}', model['family']) is not None and model['precision'] in ('fp32', 'int8'), 'invalid_models')
        _need(type(model['sha256']) is str and re.fullmatch(r'[0-9a-f]{64}', model['sha256']) is not None, 'invalid_models')
    _need(len({m['family'] for m in models.values()}) == 1 and len({m['precision'] for m in models.values()}) == len(models), 'invalid_models')
    _need(len({m['sha256'] for m in models.values()}) == len(models), 'duplicate_model')
    _need(type(cases) is dict and 2 <= len(cases) <= 258 and {'baseline', 'dev'} <= cases.keys(), 'invalid_cases')
    seen = set()
    for split, rows in cases.items():
        _need(type(split) is str and (split in ('baseline', 'dev') or re.fullmatch(r'confirm-[1-9][0-9]{0,5}', split)), 'invalid_split')
        _need(type(rows) is list and 1 <= len(rows) <= 256, 'invalid_cases')
        for row in rows:
            _need(type(row) is dict and set(row) == {'input_ids', 'expected'}, 'invalid_cases')
            ids = row['input_ids']
            _need(type(ids) is list and 1 <= len(ids) <= 8192 and all(_integer(x, 0, 2**31-1) for x in ids), 'invalid_cases')
            _need(_integer(row['expected'], 0, 65535), 'invalid_cases')
            key = tuple(ids)
            _need(key not in seen, 'duplicate_case')
            seen.add(key)
    keys = {'engine', 'model', 'context', 'padding', 'memory'}
    _need(type(space) is dict and set(space) == keys and type(base) is dict and set(base) == keys, 'invalid_config')
    allowed = {'engine': {'onnxruntime', 'openvino'}, 'model': set(models),
               'padding': {'context', 'bucket'}, 'memory': {'default', 'optimized'}}
    for key, values in space.items():
        _need(type(values) is list and 1 <= len(values) <= 16, 'invalid_config')
        _need(all((type(x) is str and x in allowed[key]) if key != 'context' else _integer(x, 1, 8192) for x in values), 'invalid_config')
        _need(len(set(values)) == len(values) and base[key] in values and type(base[key]) is type(values[0]), 'invalid_config')
    return dict(base), {k: list(v) for k, v in space.items()}


def _artifact(spec):
    try:
        fd = os.open(spec['path'], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, 'rb') as f:
            _need(stat.S_ISREG(os.fstat(f.fileno()).st_mode), 'invalid_artifact')
            raw = f.read(512 * 1024 * 1024 + 1)
        _need(0 < len(raw) <= 512 * 1024 * 1024, 'invalid_artifact')
        _need(hashlib.sha256(raw).hexdigest() == spec['sha256'], 'artifact_digest')
        import onnx
        model = onnx.load_model_from_string(raw)
        # Inspect every nested protobuf message, including tensor attributes and subgraphs.
        def inspect(message):
            if message.DESCRIPTOR.full_name == 'onnx.TensorProto':
                _need(not message.external_data and message.data_location != 1, 'external_data')
            for field, value in message.ListFields():
                if field.message_type is not None:
                    if field.is_repeated:
                        for item in value:
                            inspect(item)
                    else:
                        inspect(value)
        inspect(model)
        return raw
    except EngineError:
        raise
    except ImportError:
        raise EngineError('dependency_missing') from None
    except Exception:
        raise EngineError('artifact_unavailable') from None


def _open(engine, raw, memory):
    """Return a predictor that checks CPU provider selection at each invocation."""
    try:
        import numpy as np
        if engine == 'onnxruntime':
            import onnxruntime as ort
            _need('CPUExecutionProvider' in ort.get_available_providers(), 'provider_unavailable')
            options = ort.SessionOptions()
            options.enable_mem_pattern = memory == 'optimized'
            options.enable_cpu_mem_arena = memory == 'optimized'
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(raw, sess_options=options, providers=['CPUExecutionProvider'])
            _need(session.get_providers() == ['CPUExecutionProvider'], 'provider_drift')
            actual = session.get_session_options()
            _need(actual.enable_mem_pattern == (memory == 'optimized') and actual.enable_cpu_mem_arena == (memory == 'optimized') and actual.intra_op_num_threads == 1 and actual.inter_op_num_threads == 1, 'profile_mismatch')
            inputs = session.get_inputs()
            _need({i.name for i in inputs} in ({'input_ids', 'attention_mask'}, {'input_ids', 'attention_mask', 'token_type_ids'}) and all(i.type == 'tensor(int64)' and len(i.shape) == 2 for i in inputs), 'unsupported_model')
            _need(len(session.get_outputs()) == 1, 'unsupported_model')
            def predict(ids, mask):
                feed = {'input_ids': np.asarray([ids], dtype=np.int64), 'attention_mask': np.asarray([mask], dtype=np.int64)}
                if len(inputs) == 3:
                    feed['token_type_ids'] = np.zeros((1, len(ids)), dtype=np.int64)
                _need(session.get_providers() == ['CPUExecutionProvider'], 'provider_drift')
                result = session.run(None, feed)
                _need(session.get_providers() == ['CPUExecutionProvider'], 'provider_drift')
                return result[0]
            return predict
        _need(memory == 'default', 'unsupported_profile')
        import openvino as ov
        core = ov.Core()
        model = core.read_model(model=raw)
        compiled = core.compile_model(model, 'CPU', {'INFERENCE_NUM_THREADS': '1'})
        devices = compiled.get_property('EXECUTION_DEVICES')
        _need(list(devices) == ['CPU'], 'provider_drift')
        _need(int(compiled.get_property('INFERENCE_NUM_THREADS')) == 1, 'profile_mismatch')
        inputs = list(compiled.inputs)
        names = {p.get_any_name() for p in inputs}
        _need(names in ({'input_ids', 'attention_mask'}, {'input_ids', 'attention_mask', 'token_type_ids'}) and all(str(p.element_type) in ('<Type: \'int64_t\'>', 'i64') and len(p.partial_shape) == 2 for p in inputs), 'unsupported_model')
        _need(len(compiled.outputs) == 1, 'unsupported_model')
        def predict(ids, mask):
            feed = {'input_ids': np.asarray([ids], dtype=np.int64), 'attention_mask': np.asarray([mask], dtype=np.int64)}
            if len(inputs) == 3:
                feed['token_type_ids'] = np.zeros((1, len(ids)), dtype=np.int64)
            _need(list(compiled.get_property('EXECUTION_DEVICES')) == ['CPU'], 'provider_drift')
            result = compiled(feed)
            _need(list(compiled.get_property('EXECUTION_DEVICES')) == ['CPU'], 'provider_drift')
            return result[compiled.output(0)]
        return predict
    except EngineError:
        raise
    except ImportError:
        raise EngineError('dependency_missing') from None
    except Exception:
        raise EngineError('unsupported_model') from None


def measure(manifest, config, split, seed):
    """Run one deterministic ordered split; execution limits belong to the caller."""
    _, space = plan(manifest)
    _need(type(config) is dict and set(config) == set(space), 'invalid_config')
    _need(all(type(config[k]) is type(space[k][0]) and config[k] in space[k] for k in space), 'invalid_config')
    _need(type(split) is str and split in manifest['cases'], 'split_missing')
    _need(_integer(seed, 0, 2**64-1), 'invalid_seed')
    rows = manifest['cases'][split]
    _need(all(len(row['input_ids']) <= config['context'] for row in rows), 'context_overflow')
    lengths = [config['context'] if config['padding'] == 'context' else min(config['context'], 1 << (len(row['input_ids'])-1).bit_length()) for row in rows]
    _need(config['padding'] != 'bucket' or max(lengths) == config['context'], 'inert_context')
    raw = _artifact(manifest['models'][config['model']])
    predict = _open(config['engine'], raw, config['memory'])
    correct = 0
    try:
        for row, length in zip(rows, lengths):
            ids = row['input_ids']
            padded = ids + [manifest['pad_id']] * (length - len(ids))
            logits = predict(padded, [1] * len(ids) + [0] * (length - len(ids)))
            _need(tuple(logits.shape[:1]) == (1,) and len(logits.shape) == 2 and 2 <= logits.shape[1] <= 65536, 'invalid_output')
            scores = [float(x) for x in logits[0]]
            _need(all(math.isfinite(x) for x in scores), 'invalid_output')
            highest = max(scores)
            _need(scores.count(highest) == 1, 'ambiguous_output')
            correct += scores.index(highest) == row['expected']
    except EngineError:
        raise
    except Exception:
        raise EngineError('inference_failed') from None
    return {'correct': correct, 'total': len(rows), 'effective': dict(config),
            'case_digest': _hash(rows), 'details': {'cases': len(rows), 'artifact_sha256': manifest['models'][config['model']]['sha256'], 'runtime': config['engine'], 'padded_min': min(lengths), 'padded_max': max(lengths)}}
