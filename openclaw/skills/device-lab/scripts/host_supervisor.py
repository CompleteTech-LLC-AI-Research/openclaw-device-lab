"""Trusted service-side supervision for an explicitly enrolled host.

This is an embedding API, not an installer or authorization source. The service
manager must restart this parent after failure. A preprovisioned independent
external guard must fence the worker and cause a restart if the parent dies or
the armed deadline expires. The admission/fencing callbacks are trusted host
integration, never supplied by a client. No processes start on import.
"""
import functools
import json
import math
import multiprocessing
import os
import secrets
import time
import threading
from dataclasses import dataclass
from typing import Protocol

from host_controls import Hold, _SPECS


@dataclass(frozen=True)
class Binding:
    boot: str
    session: str
    peer: int
    controls: tuple


class HostAuthority(Protocol):
    """Preprovisioned authority and independently enforced external guard.

    All methods return literal True on success. check independently verifies the
    enrolled boot, session, exact peer, exact controls, lease and phase. fence
    prevents every prior worker/writer from writing and waits for worker death;
    None means any previous service owner. arm_guard must durably arrange fencing
    and service restart on deadline OR parent death, before returning. disarm_guard
    is idempotent by transaction and accepts a newly admitted recovery lease, even
    when a journal was saved before guard registration. It releases the guard
    only after verified restoration. release must revoke the specific lease and
    its writer rights before returning. Optional poll(binding, lease, transaction,
    deadline) must return literal True; it runs only in the supervising parent.
    These guarantees cannot be supplied
    by a cooperative worker, a PID check, or a file lock.
    """
    def check(self, binding: Binding, phase: str, lease: str,
              transaction: str | None, deadline: float | None) -> bool: ...
    def fence(self, binding: Binding, process: object | None) -> bool: ...
    def arm_guard(self, binding: Binding, lease: str, transaction: str,
                  deadline: float) -> bool: ...
    def disarm_guard(self, binding: Binding, lease: str, transaction: str) -> bool: ...
    def release(self, binding: Binding, lease: str) -> bool: ...


_PHASES = frozenset(('begin', 'space', 'prepare', 'register', 'apply',
                     'restore', 'recover', 'disarm'))


def _controller(factory, supervisor, binding):
    controller = factory(supervisor)
    if getattr(controller, 'allowed', None) != dict(binding.controls):
        raise Hold('policy_mismatch')
    return controller


def _worker_main(conn, worker, factory, binding):
    try:
        completed = worker(_controller(factory, _Proxy(conn), binding))
        _send(conn, ['completed', completed is True])
    finally:
        conn.close()


def _serve_socket(sock, peer, controller):
    import host_bridge
    return host_bridge.handle_one(sock, controller, peer, _defer_end=True)


_LIMIT = 2048

def _send(conn, value):
    raw = json.dumps(value, separators=(',', ':'), allow_nan=False).encode('ascii')
    if len(raw) > _LIMIT:
        raise ValueError('message_too_large')
    conn.send_bytes(raw)

def _recv(conn):
    raw = conn.recv_bytes(_LIMIT)
    return json.loads(raw.decode('ascii'),
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))


class _Proxy:
    def __init__(self, conn):
        self.conn = conn

    def _call(self, name, *args):
        _send(self.conn, [name, list(args)])
        try:
            reply = _recv(self.conn)
            if type(reply) is not list or len(reply) != 2:
                raise ValueError('invalid_reply')
            ok, result = reply
        except (EOFError, OSError, ValueError):
            raise Hold('supervisor_lost') from None
        if ok is not True:
            raise Hold('supervision_refused')
        return result

    def begin(self): return self._call('begin')
    def attest(self, lease, phase): return self._call('attest', lease, phase)
    def register(self, lease, transaction_id, timeout_s):
        return self._call('register', lease, transaction_id, timeout_s)
    def disarm(self, lease, transaction_id): return self._call('disarm', lease, transaction_id)
    def end(self, lease): return self._call('end', lease)
    def recovery_lease(self, transaction_id):
        raise Hold('recovery_is_parent_only')


class SupervisorService:
    """Supervise exactly one worker; controller_factory(supervisor) builds Controller.

    worker is trusted service code receiving a Controller and must serve only the
    configured peer. Worker and factory must be spawn-picklable trusted objects
    that carry no authority, admission, guard, or fencing capabilities. The
    factory must construct the same fixed-policy Controller.
    The parent uses controller_factory(self) for recovery. The service manager
    must run/restart this parent and the independent guard described above.
    monotonic deadlines and the binding are meaningful only on the enrolled boot.
    """
    def __init__(self, authority: HostAuthority, controller_factory, *, boot: str,
                 peer: int, allowed: dict, clock=time.monotonic, context=None):
        if type(boot) is not str or not boot or len(boot) > 128 or type(peer) is not int or peer < 0:
            raise ValueError('invalid_binding')
        if type(allowed) is not dict or not allowed or not set(allowed) <= _SPECS.keys():
            raise ValueError('invalid_policy')
        controls = []
        for name, values in sorted(allowed.items()):
            lo, hi = _SPECS[name][1:]
            if (type(values) not in (list, tuple) or not 1 <= len(values) <= 16 or
                any(type(v) is not int or not lo <= v <= hi for v in values) or
                len(set(values)) != len(values)):
                raise ValueError('invalid_policy')
            controls.append((name, tuple(values)))
        self.binding = Binding(boot, secrets.token_hex(32), peer, tuple(controls))
        self.authority, self.factory, self.clock = authority, controller_factory, clock
        self.context = context or multiprocessing.get_context('spawn')
        if hasattr(self.context, 'get_start_method') and self.context.get_start_method() != 'spawn':
            raise ValueError('spawn_required')
        self.lease = self.transaction = self.deadline = None
        self.recovering = False
        self.used = False
        self._startup_done = False
        self._startup_result = None
        self._lifecycle_lock = threading.Lock()

    def _check(self, phase, lease):
        return (phase in _PHASES and lease is not None and lease == self.lease and
                self.authority.check(self.binding, phase, lease, self.transaction, self.deadline) is True)

    def begin(self):
        if self.lease is not None or self.recovering:
            raise Hold('lease_busy')
        self.lease = secrets.token_hex(32)
        if not self._check('begin', self.lease):
            self.lease = None
            raise Hold('admission_lost')
        return self.lease

    def attest(self, lease, phase):
        if self.deadline is not None and not self.recovering and self.clock() >= self.deadline:
            return False
        if phase in ('apply',) and self.transaction is None:
            return False
        return self._check(phase, lease)

    def register(self, lease, transaction_id, timeout_s):
        if (not self._check('register', lease) or self.transaction is not None or
            type(transaction_id) is not str or len(transaction_id) != 32 or
            any(c not in '0123456789abcdef' for c in transaction_id) or
            type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or
            not 0 < timeout_s <= 300):
            raise Hold('invalid_registration')
        deadline = self.clock() + timeout_s
        if not math.isfinite(deadline):
            raise Hold('invalid_deadline')
        self.transaction, self.deadline = transaction_id, deadline
        if (not self._check('register', lease) or
            self.authority.arm_guard(self.binding, lease, transaction_id, deadline) is not True):
            raise Hold('guard_unavailable')
        return True

    def disarm(self, lease, transaction_id):
        if not self._check('disarm', lease) or transaction_id != self.transaction:
            raise Hold('invalid_disarm')
        if self.authority.disarm_guard(self.binding, lease, transaction_id) is not True:
            raise Hold('guard_disarm_failed')
        self.transaction = self.deadline = None
        return True

    def end(self, lease):
        if self.lease is None or lease != self.lease or self.transaction is not None:
            raise Hold('invalid_end')
        if self.authority.release(self.binding, lease) is not True:
            raise Hold('lease_release_failed')
        self.lease = None

    def recovery_lease(self, transaction_id):
        if not self.recovering or type(transaction_id) is not str:
            raise Hold('recovery_forbidden')
        self.lease = secrets.token_hex(32)
        self.transaction = transaction_id
        self.deadline = None
        if not self._check('recover', self.lease):
            raise Hold('recovery_refused')
        return self.lease

    def _fence_and_recover(self, process):
        if self.authority.fence(self.binding, process) is not True:
            raise Hold('fencing_failed')
        if process is not None:
            if process.is_alive():
                raise Hold('owner_still_alive')
            process.join()
            if process.is_alive():
                raise Hold('owner_still_alive')
        self.lease = self.transaction = self.deadline = None
        self.recovering = True
        try:
            return _controller(self.factory, self, self.binding).recover()
        finally:
            self.recovering = False

    def recover_pending(self):
        """Fence and recover at startup, before accepting any connection."""
        if not self._lifecycle_lock.acquire(blocking=False):
            raise Hold('service_busy')
        try:
            return self._ensure_recovered()
        finally:
            self._lifecycle_lock.release()

    def _ensure_recovered(self):
        if not self._startup_done:
            self._startup_result = self._fence_and_recover(None)
            self._startup_done = True
        return self._startup_result

    def serve_connection(self, sock):
        """Serve one accepted local connection for the enrolled peer only."""
        import host_bridge
        try:
            if host_bridge._uid(sock) != self.binding.peer:
                raise host_bridge.BridgeError('unauthorized')
            completed = self.run(functools.partial(_serve_socket, sock, self.binding.peer),
                                 _report_completion=True)
            if completed is True:
                host_bridge._send(sock, {'ok': True, 'value': True})
        finally:
            sock.close()

    def run(self, worker, *, _parent_started=None, _report_completion=False):
        """Run once, fencing and recovering both before and after the worker."""
        if not self._lifecycle_lock.acquire(blocking=False):
            raise Hold('service_busy')
        try:
            if self.used:
                raise Hold('service_already_used')
            self.used = True
            self._ensure_recovered()
            completed = self._run_worker(worker, _parent_started)
            if _report_completion:
                return completed
        finally:
            self._lifecycle_lock.release()

    def _run_worker(self, worker, parent_started):
        parent, child = self.context.Pipe(duplex=True)
        process = self.context.Process(target=_worker_main, args=(child, worker, self.factory, self.binding))
        started = False
        completed = released = False
        recovery = None
        try:
            # A malicious peer cannot stall the parent after sending a partial
            # multiprocessing frame. A partial read is treated as failure.
            if hasattr(parent, 'fileno'):
                os.set_blocking(parent.fileno(), False)
            process.start()
            started = True
            child.close()
            if parent_started is not None:
                parent_started()
            heartbeat = getattr(self.authority, 'poll', None)
            next_poll = self.clock()
            while True:
                now = self.clock()
                if self.deadline is not None and now >= self.deadline:
                    break
                if heartbeat is not None and now >= next_poll:
                    if heartbeat(self.binding, self.lease, self.transaction, self.deadline) is not True:
                        raise Hold('authority_poll_failed')
                    next_poll = self.clock() + 1.0
                remaining = None if self.deadline is None else max(0, self.deadline - self.clock())
                if heartbeat is not None:
                    wait = max(0, next_poll - self.clock())
                    remaining = wait if remaining is None else min(remaining, wait)
                if not parent.poll(remaining):
                    if heartbeat is None:
                        break
                    continue
                try:
                    message = _recv(parent)
                except (EOFError, OSError, ValueError, UnicodeError, RecursionError):
                    break
                try:
                    if (type(message) is list and len(message) == 2 and
                            message[0] == 'completed' and message[1] is True):
                        completed = released and self.lease is None and self.transaction is None and self.deadline is None
                        break
                    if (type(message) is not list or len(message) != 2 or
                        type(message[0]) is not str or
                        message[0] not in ('begin', 'attest', 'register', 'disarm', 'end') or
                        type(message[1]) is not list):
                        raise Hold('invalid_request')
                    if self.deadline is not None and self.clock() >= self.deadline:
                        break
                    result = getattr(self, message[0])(*message[1])
                    if message[0] == 'end':
                        released = True
                    _send(parent, [True, result])
                except Exception:
                    try:
                        _send(parent, [False, None])
                    except (BrokenPipeError, EOFError, OSError):
                        pass
                    break
        finally:
            parent.close()
            child.close()
            if started:
                self._startup_done = False
                try:
                    recovery = self._fence_and_recover(process)
                    self._startup_result = recovery
                    self._startup_done = True
                except BaseException:
                    if not process.is_alive():
                        process.join()
                    raise

        return (completed and type(recovery) is dict and
                set(recovery) == {'recovered', 'verified'} and
                recovery['recovered'] is False and recovery['verified'] is True and
                self.lease is None and self.transaction is None and self.deadline is None and
                not process.is_alive())
