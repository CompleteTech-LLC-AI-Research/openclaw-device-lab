"""One disposable inference arm. Only system_tuning.run_worker launches this."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import system_tuning as system


def measure(payload):
    import resource
    from core import digest, require
    import profiles

    require(type(payload) is dict and set(payload) == {
        'controls', 'config', 'split', 'seed', 'cuda', 'build', 'profile', 'binding',
        'runtimes'}, 'invalid_request')
    require(digest(payload['profile']) == payload['binding'], 'manifest_drift')
    require(profiles.versions(payload['profile']) == payload['runtimes'], 'runtime_drift')
    from tune import build_digest
    require(payload['build'] == build_digest(), 'build_changed')
    require(digest(system.parent_state()) == payload['controls'], 'control_drift')
    config, split, seed = payload['config'], payload['split'], payload['seed']
    controls, _ = system.control_space()
    settings = {k: config[k] for k in controls}
    profile = {k: v for k, v in config.items() if k not in controls}
    if profile.get('engine') in ('cuda-64', 'cuda-128'):
        require(payload['cuda'] is True, 'cuda_disabled')
    observed = system.apply_controls(settings)
    result = profiles.measure(payload['profile'], profile, split, seed)
    # Check for runtime-induced drift even when the calculation was correct.
    after = system.parent_state()
    require(observed == {**settings, **after}, 'control_drift')
    result['effective'].update(settings)
    result['details']['controls_sha256'] = digest(observed)
    result['peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return result


def main():
    if (os.geteuid() == 0 or sys.platform != 'linux' or not sys.flags.isolated
            or not sys.flags.dont_write_bytecode or len(sys.argv) != 1):
        return 2
    system.guard_parent()
    import json
    from core import canonical, Invalid
    from kernels import KernelError
    from engines import EngineError
    from gguf_adapter import GGUFError

    try:
        raw = sys.stdin.buffer.read(1048577)
        if len(raw) > 1048576:
            return 2
        result = measure(json.loads(raw))
    except (KernelError, EngineError, GGUFError, Invalid) as exc:
        result = {'error': str(exc)}
    except MemoryError:
        result = {'error': 'worker_memory_limit'}
    except Exception:
        result = {'error': 'measurement_failed'}
    sys.stdout.buffer.write(canonical(result) + b'\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
