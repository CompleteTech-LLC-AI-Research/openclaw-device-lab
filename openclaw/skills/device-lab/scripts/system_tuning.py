"""Linux process-local controls for disposable, unprivileged workers.

Call apply_controls only in a new worker: nice and hard resource limits need not
be reversible in the calling process. No setting here changes the host policy.
"""
import ctypes
import json
import os
from pathlib import Path
import resource
import selectors
import signal
import subprocess
import sys
import tempfile
import time

_MAX_INPUT = 1048576
_MAX_OUTPUT = 1048576
_guarded_pid = None
_KEYS = frozenset(('affinity', 'scheduler', 'nice_delta', 'address_mib'))


def guard_parent():
    """Exit on parent death; reject a missing or changed expected parent."""
    text = os.environ.get('DEVICE_LAB_PARENT', '')
    if not text.isascii() or not text.isdecimal() or int(text) <= 1:
        raise RuntimeError('parent_unverified')
    expected = int(text)
    if os.getppid() != expected:
        raise RuntimeError('parent_unverified')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), 'parent_guard_failed')
    if os.getppid() != expected:
        raise RuntimeError('parent_unverified')
    global _guarded_pid
    _guarded_pid = os.getpid()


def parent_state():
    """Read effective controls of the calling process, or raise if unavailable."""
    if sys.platform != 'linux':
        raise OSError('linux_required')
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    return {'affinity_cpus': sorted(os.sched_getaffinity(0)),
            'scheduler_policy': os.sched_getscheduler(0),
            'nice': os.getpriority(os.PRIO_PROCESS, 0),
            'address_soft_bytes': soft, 'address_hard_bytes': hard}


def control_space():
    state = parent_state()
    base = {'affinity': 'inherit', 'scheduler': 'inherit', 'nice_delta': 0, 'address_mib': 0}
    space = {'affinity': ['inherit'], 'scheduler': ['inherit'],
             'nice_delta': [0], 'address_mib': [0]}
    if len(state['affinity_cpus']) > 1:
        space['affinity'].append('single')
    if hasattr(os, 'SCHED_BATCH') and state['scheduler_policy'] == os.SCHED_OTHER:
        space['scheduler'].append('batch')
    if state['nice'] <= 14:
        space['nice_delta'].append(5)
    cap = 1024 * 1024 * 1024
    if all(v == resource.RLIM_INFINITY or v >= cap
           for v in (state['address_soft_bytes'], state['address_hard_bytes'])):
        space['address_mib'].append(1024)
    return base, space


def apply_controls(config):
    """Apply and verify controls in the current disposable worker process."""
    if _guarded_pid != os.getpid():
        raise RuntimeError('worker_guard_required')
    if type(config) is not dict or set(config) != _KEYS:
        raise ValueError('invalid_controls')
    before = parent_state()
    _, space = control_space()
    for key, allowed in space.items():
        value = config[key]
        if not any(type(value) is type(x) and value == x for x in allowed):
            raise ValueError('unsupported_control')
    expected_cpus = before['affinity_cpus'][:1] if config['affinity'] == 'single' else before['affinity_cpus']
    if config['affinity'] == 'single':
        os.sched_setaffinity(0, expected_cpus)
    expected_scheduler = os.SCHED_BATCH if config['scheduler'] == 'batch' else before['scheduler_policy']
    if config['scheduler'] == 'batch':
        os.sched_setscheduler(0, expected_scheduler, os.sched_param(0))
    expected_nice = before['nice'] + config['nice_delta']
    if config['nice_delta']:
        os.setpriority(os.PRIO_PROCESS, 0, expected_nice)
    expected_soft = config['address_mib'] * 1024 * 1024 if config['address_mib'] else before['address_soft_bytes']
    if config['address_mib']:
        resource.setrlimit(resource.RLIMIT_AS, (expected_soft, before['address_hard_bytes']))
    observed = parent_state()
    expected = {'affinity_cpus': expected_cpus, 'scheduler_policy': expected_scheduler,
                'nice': expected_nice, 'address_soft_bytes': expected_soft,
                'address_hard_bytes': before['address_hard_bytes']}
    if observed != expected:
        raise RuntimeError('control_readback_mismatch')
    return {**config, **observed}


def _kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _group_gone(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:
        pass
    return False


def run_worker(payload, timeout_s):
    """Run the bundled worker without ambient environment, and reap its group."""
    start = time.monotonic_ns()
    proc = None
    state = None
    output = bytearray()
    stderr = bytearray()
    result = None
    error = 'worker_failed'
    group_clean = False
    scratch = None
    try:
        if (type(timeout_s) not in (int, float) or not 0 < timeout_s <= 300):
            raise ValueError('invalid_timeout')
        raw = json.dumps(payload, allow_nan=False, separators=(',', ':')).encode('utf-8')
        if len(raw) > _MAX_INPUT:
            raise ValueError('input_too_large')
        state = parent_state()
        script = Path(__file__).resolve().with_name('worker.py')
        scratch = tempfile.TemporaryDirectory(prefix='device-lab-worker-')
        env = {'PATH': '/usr/bin:/bin', 'LANG': 'C', 'LC_ALL': 'C',
               'HOME': scratch.name, 'XDG_CACHE_HOME': scratch.name,
               'CUPY_CACHE_DIR': scratch.name, 'PYTHONDONTWRITEBYTECODE': '1',
               'DEVICE_LAB_PARENT': str(os.getpid())}
        # Never broaden an existing GPU mask or initialize CUDA for CPU arms.
        gpu = (payload.get('cuda') is True and
               payload.get('config', {}).get('engine') in ('cuda-64', 'cuda-128'))
        if not gpu:
            env['CUDA_VISIBLE_DEVICES'] = '-1'
        elif 'CUDA_VISIBLE_DEVICES' in os.environ:
            env['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES']
        env['HIP_VISIBLE_DEVICES'] = '-1'
        env['TMPDIR'] = scratch.name
        proc = subprocess.Popen([sys.executable, '-I', '-B', str(script)], cwd=scratch.name,
                                env=env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True, close_fds=True)
        deadline = start / 1_000_000_000 + timeout_s
        with selectors.DefaultSelector() as sel:
            for stream, event, label in ((proc.stdin, selectors.EVENT_WRITE, 'in'),
                                          (proc.stdout, selectors.EVENT_READ, 'out'),
                                          (proc.stderr, selectors.EVENT_READ, 'err')):
                os.set_blocking(stream.fileno(), False)
                sel.register(stream, event, label)
            sent = 0
            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    error = 'timeout'
                    break
                for key, _ in sel.select(min(remaining, 0.1)):
                    stream, label = key.fileobj, key.data
                    if label == 'in':
                        try:
                            n = os.write(stream.fileno(), raw[sent:]) if sent < len(raw) else 0
                        except BrokenPipeError:
                            n = 0
                        sent += n
                        if sent == len(raw) or not n:
                            sel.unregister(stream)
                            stream.close()
                    else:
                        try:
                            chunk = os.read(stream.fileno(), 65536)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            sel.unregister(stream)
                            stream.close()
                        else:
                            target = output if label == 'out' else stderr
                            target.extend(chunk)
                            if len(target) > _MAX_OUTPUT:
                                error = 'output_limit'
                                break
                if error == 'output_limit':
                    break
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    error = 'timeout'
                else:
                    try:
                        end = time.monotonic() + remaining
                        while True:
                            info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                            if info is not None:
                                break
                            if time.monotonic() >= end:
                                raise subprocess.TimeoutExpired(proc.args, timeout_s)
                            time.sleep(min(0.01, max(0, end - time.monotonic())))
                        code = info.si_status if info.si_code == os.CLD_EXITED else -info.si_status
                        if code == 0 and not stderr:
                            decoded = json.loads(output.decode('utf-8'))
                            if type(decoded) is dict and 'restored' not in decoded and 'elapsed_ns' not in decoded:
                                result = decoded
                            else:
                                error = 'invalid_response'
                        elif code == 0:
                            error = 'unexpected_stderr'
                    except subprocess.TimeoutExpired:
                        error = 'timeout'
                    except (UnicodeError, ValueError):
                        error = 'invalid_response'
    except (OSError, ValueError, TypeError, OverflowError):
        error = 'worker_unavailable' if state is not None else 'invalid_request'
    finally:
        if proc is not None:
            try:
                _kill_group(proc.pid)
                proc.wait(timeout=2)
                group_clean = _group_gone(proc.pid)
            except (OSError, subprocess.TimeoutExpired):
                group_clean = False
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream and not stream.closed:
                    stream.close()
        if scratch is not None:
            try:
                scratch.cleanup()
            except OSError:
                group_clean = False
        try:
            restored = bool(state is not None and group_clean and parent_state() == state)
        except OSError:
            restored = False
    if not restored:
        result = None
        error = 'cleanup_unverified'
    response = result if result is not None else {'error': error}
    return {**response, 'restored': restored, 'elapsed_ns': time.monotonic_ns() - start}
