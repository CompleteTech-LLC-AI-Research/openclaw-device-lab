"""Small, fail-closed primitives shared by the offline release tools."""
import hashlib
import json
import math
import os
import re
import sqlite3
import stat
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


class Hold(ValueError):
    pass


def require(ok, reason='invalid evidence'):
    if not ok:
        raise Hold(reason)


def fields(obj, names, optional=''):
    required = set(names.split())
    require(type(obj) is dict and required <= obj.keys() <= required.union(optional.split()),
            'missing or unexpected field')


def text(s):
    return type(s) is str and 0 < len(s) <= 4096 and s.isprintable() and bool(s.strip())


def digest(s):
    return type(s) is str and re.fullmatch('[a-f0-9]{64}', s) is not None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def utc(s):
    require(text(s) and re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|\+00:00)', s),
            'UTC timestamp required')
    return datetime.fromisoformat(s)


def now():
    return datetime.now(UTC)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def decode(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), 'duplicate JSON key')
        return obj

    def finite(s):
        n = float(s)
        require(math.isfinite(n))
        return n

    value = json.loads(raw.decode('utf-8'), object_pairs_hook=unique,
                       parse_constant=finite, parse_float=finite)
    encode(value)  # reject unpaired surrogates
    return value


def private(path, *, write=False):
    """Operator owns the directory. Never resolve a redirect into a checkout."""
    p = Path(path).absolute()
    require(p.resolve() == p and p.parent.is_dir(), 'unsafe private path')
    for root in p.parents:
        require(not os.path.lexists(root / '.git') and root.name != '.git'
                and not ((root / 'HEAD').exists() and (root / 'objects').exists()),
                'private storage must be outside Git')
    if write:
        st = p.parent.stat()
        require(st.st_uid == os.getuid() and not st.st_mode & 0o077, 'owner-only directory required')
    return p


def raw_file(path):
    p = Path(path)
    st = p.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size <= 32 << 20,
            'unsafe file')
    return p.read_bytes()


def load(path, pin):
    data = raw_file(private(path))
    require(digest(pin) and sha(data) == pin, 'external fingerprint mismatch')
    return decode(data)


def save(path, value):
    data = encode(value) + b'\n'
    p = private(path, write=True)
    with os.fdopen(os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600), 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return sha(data)


def cli(main):
    os.umask(0o077)
    try:
        print(encode(main()).decode())
    except Hold as e:
        sys.exit('HOLD: ' + str(e))  # only fixed, non-sensitive messages
    except (ValueError, TypeError, AttributeError, KeyError, IndexError, OSError, OverflowError, RecursionError,
            sqlite3.Error, subprocess.SubprocessError):
        sys.exit('HOLD: invalid input, storage or tool failure')
