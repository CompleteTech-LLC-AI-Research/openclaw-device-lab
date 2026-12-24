"""Optional trusted-host Linux control service; never an authorization source.

This module is for a preinstalled, separately authorized local controller. Its
backend and supervisor are trusted host integration objects, not data from a
campaign, manifest, CLI, worker, or evidence stream. No supervisor is bundled.
The supervisor MUST independently enforce exclusive ownership of these sysctls
against every other writer, monitor the lease, and invoke recover after death.
procfs offers no atomic compare-and-swap; read-before-write alone is not a lock.
Changing a setting is reversible; effects such as page reclaim need not be.
"""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat

# Fixed kernel paths only. Never derive a path or operation from caller input.
_SPECS = {
    'vm_swappiness': ('/proc/sys/vm/swappiness', 0, 200),
    'sched_autogroup_enabled': ('/proc/sys/kernel/sched_autogroup_enabled', 0, 1),
}
_MAX_JOURNAL = 8192


class Hold(RuntimeError):
    """State is uncertain; stop the campaign and require supervised recovery."""


class ProcBackend:
    """Fixed, bounded procfs operations; intended only for the trusted service."""
    def read(self, name):
        path, lo, hi = _SPECS[name]
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            raw = os.read(fd, 33)
        finally:
            os.close(fd)
        if len(raw) > 32 or not raw.endswith(b'\n') or not raw[:-1].isdigit():
            raise Hold('invalid_readback')
        value = int(raw[:-1])
        if not lo <= value <= hi:
            raise Hold('invalid_readback')
        return value

    def write(self, name, value):
        path, lo, hi = _SPECS[name]
        if type(value) is not int or not lo <= value <= hi:
            raise Hold('invalid_value')
        fd = os.open(path, os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            raw = (str(value) + '\n').encode('ascii')
            if os.write(fd, raw) != len(raw):
                raise Hold('short_write')
        finally:
            os.close(fd)


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def _journal(record):
    # Detect accidental corruption even when it produces another valid integer.
    # Authenticity still depends on the protected, single-writer directory.
    return _encode({**record, 'sha256': hashlib.sha256(_encode(record)).hexdigest()})


class _Receipt:
    __slots__ = ('owner', 'record', 'digest')
    def __init__(self, owner, record):
        self.owner = owner
        self.record = record
        self.digest = hashlib.sha256(_encode(record)).hexdigest()


class Controller:
    """Controller used only by a trusted embedding, with an external supervisor.

    supervisor interface (all calls must be independently authenticated):
      begin() -> opaque lease; attest(lease, phase) -> True;
      register(lease, transaction_id, timeout_s) -> True;
      disarm(lease, transaction_id) -> True (idempotent); end(lease) -> None;
      recovery_lease(transaction_id) -> opaque lease.
    register durably arms an independent watchdog before returning. On process
    death or timeout it must call recover in a trusted service, after fencing the
    old owner. attest must establish host identity, exclusive writer ownership,
    lease validity, and, after register, an active watchdog, including for
    each read/write. Restore
    and recovery attestations must remain available after the arm deadline.
    state_dir and its parent path must be pre-provisioned, durable, local and
    trusted. The state directory must be owned by the service UID and mode 0700.
    """
    def __init__(self, backend, supervisor, state_dir, allowed, *, enrollment=None):
        if (enrollment is not None and (type(enrollment) is not str or len(enrollment) != 64 or
                any(c not in '0123456789abcdef' for c in enrollment))):
            raise ValueError('invalid_enrollment')
        self.enrollment = enrollment
        if type(allowed) is not dict or not allowed or not set(allowed) <= _SPECS.keys():
            raise ValueError('invalid_policy')
        self.allowed = {}
        for name, values in allowed.items():
            lo, hi = _SPECS[name][1:]
            if (type(values) not in (list, tuple) or not 1 <= len(values) <= 16 or
                any(type(v) is not int or not lo <= v <= hi for v in values) or
                len(set(values)) != len(values)):
                raise ValueError('invalid_policy')
            self.allowed[name] = tuple(values)
        self.backend, self.supervisor = backend, supervisor
        self.directory = Path(state_dir)
        self._lock = self._dir_fd = self._lease = self._active = None
        self._baseline = None

    @staticmethod
    def _check_file(fd):
        st = os.fstat(fd)
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or
                stat.S_IMODE(st.st_mode) != 0o600 or st.st_nlink != 1):
            raise Hold('insecure_state_file')

    def _exists(self, name):
        try:
            os.stat(name, dir_fd=self._dir_fd, follow_symlinks=False)
            return True
        except FileNotFoundError:
            return False

    def _acquire(self):
        if self._lock is not None or self._dir_fd is not None:
            raise Hold('already_locked')
        directory = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW)
        fd = None
        try:
            st = os.fstat(directory)
            if (not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or
                    stat.S_IMODE(st.st_mode) != 0o700):
                raise Hold('insecure_state_dir')
            fd = os.open('lock', os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW |
                         os.O_NONBLOCK, 0o600, dir_fd=directory)
            self._check_file(fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise Hold('lock_unavailable') from None
            self._dir_fd, self._lock = directory, fd
        except BaseException:
            if fd is not None:
                os.close(fd)
            os.close(directory)
            raise

    def _release(self):
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None
        if self._dir_fd is not None:
            os.close(self._dir_fd)
            self._dir_fd = None
        self._baseline = None

    def _attest(self, phase):
        if self._lock is None or self._lease is None or self.supervisor.attest(self._lease, phase) is not True:
            raise Hold('admission_lost')

    def _read(self, name, phase):
        self._attest(phase)
        value = self.backend.read(name)
        lo, hi = _SPECS[name][1:]
        if type(value) is not int or not lo <= value <= hi:
            raise Hold('invalid_readback')
        return value

    def _write(self, name, value, phase):
        self._attest(phase)
        self.backend.write(name, value)

    def _sync_dir(self):
        os.fsync(self._dir_fd)

    def _save(self, record):
        raw = _journal(record)
        fd = os.open('transaction.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                     os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=self._dir_fd)
        try:
            self._check_file(fd)
            if os.write(fd, raw) != len(raw):
                raise Hold('journal_short_write')
            os.fsync(fd)
        finally:
            os.close(fd)
        self._sync_dir()

    def _load(self):
        fd = os.open('transaction.json', os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW |
                     os.O_NONBLOCK, dir_fd=self._dir_fd)
        try:
            self._check_file(fd)
            raw = os.read(fd, _MAX_JOURNAL + 1)
        finally:
            os.close(fd)
        if len(raw) > _MAX_JOURNAL:
            raise Hold('invalid_journal')
        try:
            r = json.loads(raw)
            if (type(r) is not dict or
                set(r) != {'version', 'id', 'original', 'target', 'enrollment', 'sha256'} or
                type(r['version']) is not int or r['version'] != 1 or r['enrollment'] != self.enrollment or
                type(r['id']) is not str or len(r['id']) != 32 or
                any(c not in '0123456789abcdef' for c in r['id']) or
                type(r['original']) is not dict or type(r['target']) is not dict or
                not r['original'] or set(r['original']) != set(r['target']) or
                not set(r['original']) <= self.allowed.keys()):
                raise ValueError()
            del r['sha256']
            for name in r['original']:
                lo, hi = _SPECS[name][1:]
                if any(type(v) is not int or not lo <= v <= hi for v in (r['original'][name], r['target'][name])):
                    raise ValueError()
                if r['target'][name] not in (r['original'][name], *self.allowed[name]):
                    raise ValueError()
            if _journal(r) != raw:
                raise ValueError()
            return r
        except (ValueError, TypeError, KeyError, UnicodeError):
            raise Hold('invalid_journal') from None

    def _clear(self, record):
        self._attest('disarm')
        if self.supervisor.disarm(self._lease, record['id']) is not True:
            raise Hold('watchdog_disarm_failed')
        os.unlink('transaction.json', dir_fd=self._dir_fd)
        self._sync_dir()

    @contextlib.contextmanager
    def run(self):
        self._acquire()
        try:
            if self._exists('transaction.json'):
                raise Hold('recovery_required')
            self._lease = self.supervisor.begin()
            self._attest('begin')
            try:
                yield self
            finally:
                if self._active is not None:
                    self.finish_arm(self._active)
        finally:
            try:
                # An uncertain transaction must keep the watchdog and lease
                # alive for the independent supervisor to fence and recover.
                if self._lease is not None and not self._exists('transaction.json'):
                    self.supervisor.end(self._lease)
            finally:
                self._lease = None
                self._release()

    def space(self):
        self._attest('space')
        if self._active is not None:
            raise Hold('arm_active')
        result = {}
        for name, values in self.allowed.items():
            try:
                current = self._read(name, 'space')
            except FileNotFoundError:
                continue
            result[name] = list(dict.fromkeys((current, *values)))
        self._baseline = {name: values[0] for name, values in result.items()}
        return result

    def start_arm(self, config, timeout_s):
        self._attest('prepare')
        if self._active is not None or self._exists('transaction.json'):
            raise Hold('recovery_required')
        if (type(config) is not dict or not config or not set(config) <= set(self.allowed) or
            type(timeout_s) not in (int, float) or not 0 < timeout_s <= 300):
            raise ValueError('invalid_arm')
        originals = {name: self._read(name, 'prepare') for name in sorted(config)}
        if self._baseline is not None and any(
                name not in self._baseline or self._baseline[name] != value
                for name, value in originals.items()):
            raise Hold('control_drift')
        for name, value in config.items():
            if type(value) is not int or value not in (originals[name], *self.allowed[name]):
                raise ValueError('invalid_arm')
        record = {'version': 1, 'enrollment': self.enrollment,
                  'id': secrets.token_hex(16), 'original': originals,
                  'target': dict(sorted(config.items()))}
        receipt = _Receipt(self, record)
        self._save(record)
        self._baseline = None
        self._active = receipt
        self._attest('register')
        if self.supervisor.register(self._lease, record['id'], timeout_s) is not True:
            raise Hold('watchdog_unavailable')
        for name, target in record['target'].items():
            if self._read(name, 'apply') != originals[name]:
                raise Hold('control_drift')
            if target != originals[name]:
                self._write(name, target, 'apply')
            if self._read(name, 'apply') != target:
                raise Hold('apply_mismatch')
        return receipt

    def _restore(self, record):
        # Preflight all fields before any restoration, avoiding known drift.
        for name, original in record['original'].items():
            if self._read(name, 'restore') not in (original, record['target'][name]):
                raise Hold('control_drift')
        for name, original in reversed(list(record['original'].items())):
            value = self._read(name, 'restore')
            if value not in (original, record['target'][name]):
                raise Hold('control_drift')
            if value != original:
                self._write(name, original, 'restore')
            if self._read(name, 'restore') != original:
                raise Hold('restore_mismatch')
        for name, original in record['original'].items():
            if self._read(name, 'restore') != original:
                raise Hold('restore_mismatch')

    def finish_arm(self, receipt):
        if not isinstance(receipt, _Receipt) or receipt is not self._active or receipt.owner is not self:
            raise Hold('invalid_receipt')
        record = receipt.record
        if self._load() != record:
            raise Hold('journal_changed')
        # A completed arm must still have exactly the values applied to it.
        for name, target in record['target'].items():
            if self._read(name, 'restore') != target:
                raise Hold('control_drift')
        self._restore(record)
        self._clear(record)
        self._active = None
        return {'verified': True, 'applied': dict(record['target']),
                'restored': dict(record['original']), 'tx_digest': receipt.digest}

    def recover(self):
        """Supervisor-only entry after fencing the prior owner; idempotent."""
        self._acquire()
        try:
            try:
                record = self._load()
            except FileNotFoundError:
                return {'recovered': False, 'verified': True}
            self._lease = self.supervisor.recovery_lease(record['id'])
            self._attest('recover')
            self._restore(record)
            self._clear(record)
            return {'recovered': True, 'verified': True,
                    'restored': dict(record['original']),
                    'tx_digest': hashlib.sha256(_encode(record)).hexdigest()}
        finally:
            try:
                # An uncertain transaction must keep the watchdog and lease
                # alive for the independent supervisor to fence and recover.
                if self._lease is not None and not self._exists('transaction.json'):
                    self.supervisor.end(self._lease)
            finally:
                self._lease = None
                self._release()
