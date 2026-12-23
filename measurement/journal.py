"""One private POSIX JSONL history and a separately committed head per realm."""

from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import uuid

from .replay import History
from .schema import (IntegrityError, Interrupted, Invalid, MAX_EVENT, SCHEMA_DIGEST,
                     VERSION, canonical, digest, raw_refs, require, validate)


_LOG = 'events.jsonl'
_TIP = 'tip.json'
_LIMIT = MAX_EVENT + 4096
_SAFE = os.O_NOFOLLOW | os.O_NONBLOCK


def _ensure(ok):
    if not ok:
        raise IntegrityError('inconsistent journal or evidence')


def _check_file(fd, directory=False):
    st = os.fstat(fd)
    _ensure(st.st_uid == os.geteuid() and not st.st_mode & 0o077)
    _ensure(stat.S_ISDIR(st.st_mode) if directory else
            stat.S_ISREG(st.st_mode) and st.st_nlink == 1)


@contextmanager
def _file(path, flags=os.O_RDONLY):
    fd = os.open(path, flags | _SAFE, 0o600)
    try:
        _check_file(fd)
        yield fd
    finally:
        os.close(fd)


def _sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY | _SAFE)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_all(fd, blob):
    view = memoryview(blob)
    while view:
        n = os.write(fd, view)
        if n <= 0:
            raise OSError('no write progress')
        view = view[n:]


def _atomic(path, blob):
    # Only called under the journal lock. A pre-rename scratch file is not a commit.
    tmp = path.parent / '.next'
    tmp.unlink(missing_ok=True)
    with _file(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL) as fd:
        _write_all(fd, blob)
        os.fsync(fd)
    os.replace(tmp, path)
    _sync_dir(path.parent)


def _append_bytes(root, blob):
    with _file(root / _LOG, os.O_WRONLY | os.O_APPEND) as fd:
        _write_all(fd, blob)
        os.fsync(fd)


def _header(realm, journal_id):
    return {'realm': realm, 'journal_id': journal_id, 'schema': VERSION,
            'schema_sha256': SCHEMA_DIGEST}


def _genesis(header):
    return {'header': header, 'seq': 0, 'size': 0, 'digest': digest(header), 'pending': None}


def _record(tip, event):
    body = {**tip['header'], 'seq': tip['seq'] + 1, 'previous': tip['digest'],
            'payload_sha256': digest(event['data']), 'event': event}
    return {**body, 'digest': digest(body)}


def _advance(tip, record, length):
    return {'header': tip['header'], 'seq': record['seq'], 'digest': record['digest'],
            'size': tip['size'] + length, 'pending': None}


def _store_tip(root, tip):
    _atomic(root / _TIP, canonical({'body': tip, 'checksum': digest(tip)}) + b'\n')


def _decode(blob):
    obj = json.loads(blob)
    _ensure(type(obj) is dict and canonical(obj) + b'\n' == blob)
    return obj


def _scan(root, realm, recovering):
    with _file(root / _TIP) as fd, os.fdopen(fd, 'rb', closefd=False) as stream:
        wrapper = _decode(stream.read(_LIMIT + 1))
        _ensure(not stream.read(1))
    tip = wrapper['body']
    _ensure(wrapper.keys() == {'body', 'checksum'} and wrapper['checksum'] == digest(tip))
    uid = tip['header']['journal_id']
    _ensure(re.fullmatch('[a-f0-9]{32}', uid))
    cursor = _genesis(_header(realm, uid))
    history = History(realm)
    _ensure(type(tip['size']) is int and tip['size'] >= 0)
    with _file(root / _LOG) as fd, os.fdopen(fd, 'rb', closefd=False) as stream:
        while cursor['size'] < tip['size']:
            line = stream.readline(_LIMIT + 1)
            _ensure(0 < len(line) <= _LIMIT)
            record = _decode(line)
            _ensure(canonical(_record(cursor, record['event'])) + b'\n' == line)
            history.add(record)
            cursor = _advance(cursor, record, len(line))
        _ensure(canonical(cursor) == canonical({**tip, 'pending': None}))
        tail = stream.read(_LIMIT + 1)
    pending = tip['pending']
    if pending is None:
        _ensure(not tail)
        return cursor, history, None
    _ensure(canonical(pending) == canonical(_record(cursor, pending['event'])))
    history.add(pending)
    line = canonical(pending) + b'\n'
    _ensure(len(line) <= _LIMIT and line.startswith(tail))
    if not recovering:
        raise Interrupted('prepared append: call recover, never repeat the action')
    return _advance(cursor, pending, len(line)), history, line[len(tail):]


def _load(root, realm, recovering=False):
    try:
        return _scan(root, realm, recovering)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OSError) as exc:
        raise IntegrityError('unreadable or invalid history') from exc


def _present(path, key):
    try:
        with _file(path / key) as fd:
            h = sha256()
            while block := os.read(fd, 65536):
                h.update(block)
            _ensure(h.hexdigest() == key)
            return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise IntegrityError('unsafe private object') from exc


def _missing(root, history):
    refs = {key for attempt in history.attempts.values() for key in attempt.raw}
    return {key for key in refs if not _present(root / 'raw', key)}


class Journal:
    """Caller supplies an existing trusted private base. Opening never initializes."""

    def __init__(self, base, realm):
        require(realm in ('fixture', 'live'), 'unknown realm')
        path = Path(base).absolute()
        require(path.resolve(strict=True) == path and path.is_dir(), 'unsafe base')
        self._realm = realm
        self._root = path / realm

    @classmethod
    def create(cls, base, realm):
        journal = cls(base, realm)
        root = journal._root
        root.mkdir(mode=0o700)  # exclusive; never reset a missing or damaged tip
        _sync_dir(root.parent)
        (root / 'raw').mkdir(mode=0o700)
        with journal._locked():
            with _file(root / _LOG, os.O_CREAT | os.O_EXCL | os.O_WRONLY) as fd:
                os.fsync(fd)
            _store_tip(root, _genesis(_header(realm, uuid.uuid4().hex)))
        return journal

    @contextmanager
    def _locked(self):
        root = self._root
        fd = os.open(root, os.O_DIRECTORY | _SAFE)
        try:
            _check_file(fd, directory=True)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raw = os.open(root / 'raw', os.O_DIRECTORY | _SAFE)
            try:
                _check_file(raw, directory=True)
                yield root
            finally:
                os.close(raw)
        finally:
            os.close(fd)

    def put_raw(self, blob):
        """Store opaque private evidence by hash. Never used as a file name from input."""
        require(type(blob) is bytes and blob, 'nonempty private bytes required')
        key = sha256(blob).hexdigest()
        with self._locked() as root:
            _load(root, self._realm)
            raw = root / 'raw'
            if _present(raw, key):
                # A prior rename can be visible even if its directory sync failed.
                _sync_dir(raw)
            else:
                _atomic(raw / key, blob)
        return key

    def append(self, event):
        """Return the record digest. Exact retries are reads, not new events."""
        event = json.loads(canonical(event))
        validate(event)
        with self._locked() as root:
            tip, history, _ = _load(root, self._realm)
            old = history.by_id.get(event['event_id'])
            if old is not None:
                require(old['event'] == event, 'conflicting retry')
                return old['digest']
            record = _record(tip, event)
            history.add(record)
            refs = raw_refs(event)
            if refs:
                raw = root / 'raw'
                require(all(_present(raw, key) for key in refs), 'missing raw evidence')
                # A failed put_raw can leave a visible rename. Sync before prepare.
                _sync_dir(raw)
            line = canonical(record) + b'\n'
            _store_tip(root, {**tip, 'pending': record})
            _append_bytes(root, line)
            _store_tip(root, _advance(tip, record, len(line)))
            return record['digest']

    def recover(self):
        """Finish precisely one prepared line; never truncate or adopt another tail."""
        with self._locked() as root:
            tip, _, remaining = _load(root, self._realm, recovering=True)
            if remaining is not None:
                _append_bytes(root, remaining)  # fsync even when the whole line survived
                _store_tip(root, tip)
            return tip['digest']

    def verify(self, expected_tip=None):
        """Verify the complete chain, private objects and optional external head pin."""
        with self._locked() as root:
            tip, history, _ = _load(root, self._realm)
            _ensure(expected_tip is None or tip['digest'] == expected_tip)
            _ensure(not _missing(root, history))
            return tip['digest']

    def records(self):
        """Private decoded history; not an export interface."""
        with self._locked() as root:
            _, history, _ = _load(root, self._realm)
            return tuple(history.by_id.values())

    def project(self, review=None):
        """Regenerate allowlisted bytes under the same lock as verification."""
        from .projection import render
        with self._locked() as root:
            tip, history, _ = _load(root, self._realm)
            return render(history, tip['digest'], _missing(root, history), review)
