"""Authority for one pre-provisioned, isolated systemd host service.

This is not an installer. The reviewed policy, code and their parent directories
must be owned by root and not writable by other users. The service unit MUST be
pre-verified: a single instance, NotifyAccess=main, KillMode=control-group,
Restart=always, hard final kill, watchdog, and no competing sysctl writers. The
service entry must recover the fixed durable journal before admitting clients.
A systemd watchdog fences a stalled parent eventually, not at an exact deadline.
No policy or path is accepted from a client, command line, or manifest.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import time

from host_controls import Hold, _SPECS

_POLICY = '/etc/openclaw-device-lab/host-policy.json'
_JOURNAL = '/var/lib/openclaw-device-lab/transaction.json'
_RELEASE = ('host_authority.py', 'host_supervisor.py', 'host_controls.py',
            'host_bridge.py', 'host_service.py')
_HEX = re.compile(r'[0-9a-f]{64}\Z')
_BOOT = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z')


def _wire(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')


def _protected(path, limit=1048576):
    """Read a regular root-owned file under non-writable root-owned directories."""
    path = Path(path)
    if not path.is_absolute():
        raise Hold('untrusted_path')
    for directory in (path.parent, *path.parent.parents):
        st = os.lstat(directory)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022:
            raise Hold('untrusted_directory')
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022:
            raise Hold('untrusted_file')
        data = bytearray()
        while len(data) <= limit:
            chunk = os.read(fd, min(65536, limit + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
        if len(data) > limit:
            raise Hold('file_too_large')
        return bytes(data)
    finally:
        os.close(fd)


def release_digest():
    """Offline enrollment helper; run against the installed, protected release."""
    root = Path(__file__).absolute().parent
    hashes = {name: hashlib.sha256(_protected(root / name)).hexdigest() for name in _RELEASE}
    return hashlib.sha256(_wire(hashes)).hexdigest()


def _policy(raw):
    try:
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError('duplicate_key')
                result[key] = value
            return result
        p = json.loads(raw, object_pairs_hook=pairs,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        if (type(p) is not dict or set(p) != {'version', 'machine_sha256', 'boot_id', 'peer_uid',
                                               'release_sha256', 'expires_unix', 'allowed'} or
            type(p['version']) is not int or p['version'] != 1 or
            type(p['machine_sha256']) is not str or not _HEX.fullmatch(p['machine_sha256']) or
            type(p['release_sha256']) is not str or not _HEX.fullmatch(p['release_sha256']) or
            type(p['boot_id']) is not str or not _BOOT.fullmatch(p['boot_id']) or
            type(p['peer_uid']) is not int or p['peer_uid'] <= 0 or
            type(p['expires_unix']) is not int or p['expires_unix'] <= 0 or
            type(p['allowed']) is not dict or not p['allowed'] or not set(p['allowed']) <= _SPECS.keys()):
            raise ValueError()
        for name, values in p['allowed'].items():
            lo, hi = _SPECS[name][1:]
            if (type(values) is not list or not 1 <= len(values) <= 16 or
                any(type(v) is not int or not lo <= v <= hi for v in values) or
                len(set(values)) != len(values)):
                raise ValueError()
        return p
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise Hold('invalid_policy') from None


class SystemRuntime:
    """Fixed Linux probes and systemd notify; no subprocesses or command shell."""
    def __init__(self):
        self.pid = os.getpid()

    def policy(self):
        return _protected(_POLICY, 16384)

    def identity(self):
        machine = _protected('/etc/machine-id', 128).strip()
        if not re.fullmatch(b'[0-9a-f]{32}', machine):
            raise Hold('invalid_machine_id')
        fd = os.open('/proc/sys/kernel/random/boot_id', os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            boot = os.read(fd, 128).decode('ascii').strip()
        finally:
            os.close(fd)
        return hashlib.sha256(machine).hexdigest(), boot, release_digest()

    def journal_id(self):
        data = _protected(_JOURNAL, 8192)
        try:
            record = json.loads(data)
            value = record['id']
            if type(value) is not str or not re.fullmatch(r'[0-9a-f]{32}', value):
                raise ValueError()
            return value
        except (ValueError, TypeError, KeyError, UnicodeError):
            raise Hold('invalid_journal') from None

    def now(self): return time.time()
    def monotonic(self): return time.monotonic()
    def parent_alive(self): return os.getpid() == self.pid and os.getppid() == 1

    def notify(self, message):
        address = os.environ.get('NOTIFY_SOCKET', '')
        watchdog = os.environ.get('WATCHDOG_USEC', '')
        watchdog_pid = os.environ.get('WATCHDOG_PID', str(self.pid))
        if (not address or not watchdog.isascii() or not watchdog.isdecimal() or
            int(watchdog) < 2_000_000 or watchdog_pid != str(self.pid)):
            return False
        if address.startswith('@'):
            address = '\0' + address[1:]
        elif not address.startswith('/'):
            return False
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_CLOEXEC) as sock:
            sock.connect(address)
            return sock.send(message.encode('ascii')) == len(message)


class Authority:
    """Main-process admission and fencing authority for the fixed service."""
    @classmethod
    def load(cls):
        return cls(SystemRuntime())

    def __init__(self, runtime):
        # runtime is supplied by preinstalled service code, never by its peer.
        self.runtime = runtime
        self.raw = runtime.policy()
        self.policy = _policy(self.raw)
        self.allowed = {k: tuple(v) for k, v in self.policy['allowed'].items()}
        self.peer, self.boot = self.policy['peer_uid'], self.policy['boot_id']
        self.binding = self.lease = self.guard = None
        self.recovery = False
        self._identity()

    def _identity(self):
        if (not self.runtime.parent_alive() or self.runtime.policy() != self.raw or
            self.runtime.identity() != (self.policy['machine_sha256'], self.boot, self.policy['release_sha256'])):
            raise Hold('identity_or_policy_changed')

    def _valid_binding(self, binding):
        return (binding.boot == self.boot and binding.peer == self.peer and
                binding.controls == tuple(sorted(self.allowed.items())) and
                type(binding.session) is str and re.fullmatch(r'[0-9a-f]{64}', binding.session) is not None)

    def _valid(self, binding, phase, lease, transaction, deadline):
        self._identity()
        if (phase not in ('begin', 'space', 'prepare', 'register', 'apply', 'restore', 'recover', 'disarm') or
            not self._valid_binding(binding) or type(lease) is not str or not re.fullmatch(r'[0-9a-f]{64}', lease)):
            return False
        if self.binding is None:
            if phase not in ('begin', 'recover'):
                return False
            self.binding, self.lease, self.recovery = binding, lease, phase == 'recover'
        if self.binding != binding or self.lease != lease:
            return False
        if phase in ('begin', 'space', 'prepare', 'register', 'apply') and self.runtime.now() >= self.policy['expires_unix']:
            return False
        if self.recovery and phase not in ('recover', 'restore', 'disarm'):
            return False
        if transaction is not None:
            if type(transaction) is not str or not re.fullmatch(r'[0-9a-f]{32}', transaction):
                return False
            if self.runtime.journal_id() != transaction:
                return False
        if phase == 'apply' and (self.guard is None or self.guard != (transaction, deadline) or
                                 self.runtime.monotonic() >= deadline):
            return False
        if deadline is not None and (type(deadline) not in (int, float) or not math.isfinite(deadline)):
            return False
        return True

    def check(self, binding, phase, lease, transaction, deadline):
        try:
            return self._valid(binding, phase, lease, transaction, deadline) is True
        except (Hold, OSError, ValueError, AttributeError):
            return False

    def arm_guard(self, binding, lease, transaction, deadline):
        try:
            if (self.guard is not None or not self._valid(binding, 'register', lease, transaction, deadline) or
                deadline is None or self.runtime.monotonic() >= deadline):
                return False
            self.guard = (transaction, deadline)
            return True
        except (Hold, OSError, ValueError, AttributeError):
            return False

    def disarm_guard(self, binding, lease, transaction):
        try:
            if not self._valid(binding, 'disarm', lease, transaction, None):
                return False
            if self.guard is not None and self.guard[0] != transaction:
                return False
            self.guard = None
            return True
        except (Hold, OSError, ValueError, AttributeError):
            return False

    def release(self, binding, lease):
        try:
            self._identity()
            if self.binding != binding or self.lease != lease or self.guard is not None:
                return False
            self.binding = self.lease = None
            self.recovery = False
            return True
        except (Hold, OSError, ValueError, AttributeError):
            return False

    def fence(self, binding, process):
        try:
            self._identity()
            if not self._valid_binding(binding):
                return False
            if process is not None:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=1)
                if process.is_alive():
                    return False
            # Old service cgroup must already have been killed by systemd before
            # startup; process=None is only valid under that unit guarantee.
            self.binding = self.lease = self.guard = None
            self.recovery = False
            return True
        except (Hold, OSError, ValueError, AttributeError, AssertionError):
            return False

    def poll(self, binding, lease, transaction, deadline):
        try:
            self._identity()
            if not self._valid_binding(binding):
                return False
            if lease is None and self.lease is not None:
                return False
            if lease is not None:
                if binding != self.binding or lease != self.lease:
                    return False
                if not self.recovery and self.runtime.now() >= self.policy['expires_unix']:
                    return False
            if self.guard is not None and self.guard != (transaction, deadline):
                return False
            if self.guard is None and (transaction is not None or deadline is not None):
                return False
            if deadline is not None and self.runtime.monotonic() >= deadline:
                return False
            return self.runtime.notify('WATCHDOG=1') is True
        except (Hold, OSError, ValueError, AttributeError):
            return False

    def heartbeat(self):
        try:
            self._identity()
            if self.guard is not None or self.binding is not None:
                return False
            return self.runtime.notify('WATCHDOG=1') is True
        except (Hold, OSError, ValueError, AttributeError):
            return False

    def ready(self):
        try:
            self._identity()
            if self.guard is not None or self.binding is not None:
                return False
            return self.runtime.notify('READY=1') is True
        except (Hold, OSError, ValueError, AttributeError):
            return False
