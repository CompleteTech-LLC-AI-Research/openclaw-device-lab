"""Passive, privacy-preserving inventory; no device initialization or subprocesses."""
import hashlib
import json
import os
import platform
import re
import sys
from fractions import Fraction
from pathlib import PurePosixPath

SCHEMA = 'device-lab/hardware/1'
_MAX_READ = 65536
# cpuinfo grows with the number of logical processors; keep a separate finite
# limit without increasing the limits for cgroup, memory, or device files.
_MAX_CPUINFO_READ = 8 * 1024 * 1024
_MAX_ENTRIES = 4096
_VENDORS = {'0x10de': 'nvidia', '0x1002': 'amd', '0x8086': 'intel'}


class Source:
    """System boundary, replaceable with an in-memory source for tests."""
    def os_name(self):
        return sys.platform

    def architecture(self):
        return platform.machine()

    def affinity(self):
        return sorted(os.sched_getaffinity(0))

    def logical_count(self):
        return os.cpu_count()

    def physical_memory(self):
        return os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')

    def address_limit(self):
        import resource
        value = resource.getrlimit(resource.RLIMIT_AS)[0]
        return None if value == resource.RLIM_INFINITY else value

    def read(self, path):
        limit = _MAX_CPUINFO_READ if path == '/proc/cpuinfo' else _MAX_READ
        with open(path, 'rb') as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError('oversized')
        if path == '/proc/cpuinfo' and not raw.endswith(b'\n'):
            raise ValueError('truncated cpu info')
        return raw.decode('ascii')

    def listdir(self, path):
        entries = os.listdir(path)
        if len(entries) > _MAX_ENTRIES:
            raise ValueError('oversized')
        return entries


def _number(text):
    text = text.strip()
    if not text or not text.isascii() or not text.isdecimal():
        raise ValueError('invalid number')
    return int(text)


def _meminfo(src):
    values = {}
    for line in src.read('/proc/meminfo').splitlines():
        key, sep, value = line.partition(':')
        if key in ('MemTotal', 'MemAvailable'):
            parts = value.split()
            if not sep or key in values or len(parts) != 2 or parts[1] != 'kB':
                raise ValueError('invalid meminfo')
            values[key] = _number(parts[0]) * 1024
    total, available = values['MemTotal'], values['MemAvailable']
    if total <= 0 or available > total:
        raise ValueError('invalid meminfo')
    return total, available


def _unescape(value):
    # mountinfo uses octal escapes for whitespace and backslash.
    if re.search(r'\\(?![0-7]{3})', value):
        raise ValueError('invalid mount escape')
    return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)), value)


def _absolute(path):
    p = PurePosixPath(path)
    if not path.startswith('/') or '..' in p.parts or '\x00' in path:
        raise ValueError('invalid cgroup path')
    return p


def _hierarchy(src, controller):
    memberships = []
    for line in src.read('/proc/self/cgroup').splitlines():
        parts = line.split(':', 2)
        if len(parts) != 3:
            raise ValueError('invalid cgroup')
        ctrls = parts[1].split(',') if parts[1] else []
        if (controller in ctrls) or (parts[0] == '0' and not ctrls):
            memberships.append((not ctrls, _absolute(parts[2])))
    mounts = []
    for line in src.read('/proc/self/mountinfo').splitlines():
        before, sep, after = line.partition(' - ')
        fields, tail = before.split(), after.split()
        if not sep or len(fields) < 6 or len(tail) < 3:
            raise ValueError('invalid mountinfo')
        unified = tail[0] == 'cgroup2'
        if unified or (tail[0] == 'cgroup' and controller in tail[2].split(',')):
            mounts.append((unified, _absolute(_unescape(fields[3])), _absolute(_unescape(fields[4]))))
    matches = []
    for unified, member in memberships:
        for mount_unified, root, mount in mounts:
            if unified != mount_unified:
                continue
            try:
                relative = member.relative_to(root)
            except ValueError:
                continue
            matches.append((unified, mount, relative, root == PurePosixPath('/')))
    if len(matches) != 1:
        raise ValueError('ambiguous cgroup')
    unified, mount, relative, apparent_root = matches[0]
    current = mount / relative
    paths = []
    while True:
        paths.append(str(current))
        if current == mount:
            break
        current = current.parent
    return unified, paths, apparent_root


def _v2_missing_is_unconstrained(src, paths, index, controller, apparent_root):
    # A controller's files do not exist at the visible v2 root. At a child,
    # absence is meaningful only when its parent demonstrably did not enable
    # the controller. Missing or inaccessible evidence remains unknown.
    def controllers(path):
        words = src.read(path).split()
        if len(words) != len(set(words)) or any(not re.fullmatch(r'[a-z][a-z0-9_]*', word) for word in words):
            raise ValueError('invalid controller list')
        return set(words)
    if controller not in controllers(paths[-1] + '/cgroup.controllers'):
        return False
    if index == len(paths) - 1:
        return apparent_root
    return controller not in controllers(paths[index + 1] + '/cgroup.subtree_control')


def _memory_cgroup(src):
    unified, paths, apparent_root = _hierarchy(src, 'memory')
    limits, headrooms = [], []
    for index, path in enumerate(paths):
        try:
            limit_text = src.read(path + ('/memory.max' if unified else '/memory.limit_in_bytes')).strip()
        except FileNotFoundError:
            if unified and _v2_missing_is_unconstrained(src, paths, index, 'memory', apparent_root):
                continue
            raise
        # cgroup v1 expresses unlimited as a page-aligned near-LONG_MAX sentinel.
        limit = None if unified and limit_text == 'max' else _number(limit_text)
        if not unified and limit >= 0x7ffffffffffff000:
            limit = None
        current = _number(src.read(path + ('/memory.current' if unified else '/memory.usage_in_bytes')))
        if limit is not None:
            limits.append(limit)
            headrooms.append(max(0, limit - current))
    return min(limits, default=None), min(headrooms, default=None)


def _cpu_cgroup(src):
    unified, paths, apparent_root = _hierarchy(src, 'cpu')
    quotas = []
    for index, path in enumerate(paths):
        if unified:
            try:
                parts = src.read(path + '/cpu.max').split()
            except FileNotFoundError:
                if _v2_missing_is_unconstrained(src, paths, index, 'cpu', apparent_root):
                    continue
                raise
            if len(parts) != 2:
                raise ValueError('invalid cpu.max')
            quota, period = parts
        else:
            quota = src.read(path + '/cpu.cfs_quota_us').strip()
            period = src.read(path + '/cpu.cfs_period_us').strip()
        period = _number(period)
        if period == 0:
            raise ValueError('invalid cpu period')
        if quota not in ('max', '-1'):
            quota = _number(quota)
            if quota == 0:
                raise ValueError('invalid cpu quota')
            quotas.append(Fraction(quota, period))
        elif (unified and quota != 'max') or (not unified and quota != '-1'):
            raise ValueError('invalid unlimited quota')
    value = min(quotas, default=None)
    return [value.numerator, value.denominator] if value is not None else None


def _cpu_features(src, affinity):
    # Intersect only fully identified allowed CPUs. Unknown or absent fields never
    # imply instruction support, including on heterogeneous systems.
    allowed = {'sse4_2', 'avx2', 'avx512f', 'neon', 'asimd'}
    sections = src.read('/proc/cpuinfo').split('\n\n')
    rows = {}
    for section in sections:
        fields = {}
        for line in section.splitlines():
            key, sep, value = line.partition(':')
            key = key.strip().lower()
            if sep and key in ('processor', 'flags', 'features'):
                if key in fields:
                    raise ValueError('duplicate cpu field')
                fields[key] = value.strip()
        if not fields:
            continue
        if 'processor' not in fields or ('flags' in fields) == ('features' in fields):
            raise ValueError('incomplete cpu info')
        number = _number(fields['processor'])
        if number in rows:
            raise ValueError('duplicate cpu')
        rows[number] = set(fields.get('flags', fields.get('features', '')).lower().split()) & allowed
    if not affinity or not set(affinity) <= rows.keys():
        raise ValueError('incomplete cpu info')
    return sorted(set.intersection(*(rows[n] for n in affinity)))


def _gpu(src, root, drm=False):
    counts = dict(nvidia=0, amd=0, intel=0, other=0)
    entries = src.listdir(root)
    if len(entries) > _MAX_ENTRIES:
        raise ValueError('oversized')
    entries = [entry for entry in entries if re.fullmatch(r'card[0-9]+', entry)] if drm else entries
    if not entries:
        return {'status': 'unknown', 'counts': None}
    for entry in entries:
        if '/' in entry or entry in ('.', '..'):
            raise ValueError('invalid entry')
        base = root + '/' + entry + ('/device' if drm else '')
        if not drm:
            cls = src.read(base + '/class').strip().lower()
            if not re.fullmatch(r'0x[0-9a-f]{6}', cls):
                raise ValueError('invalid PCI class')
            if not cls.startswith('0x03'):
                continue
        vendor = src.read(base + '/vendor').strip().lower()
        if not re.fullmatch(r'0x[0-9a-f]{4}', vendor):
            raise ValueError('invalid vendor')
        counts[_VENDORS.get(vendor, 'other')] += 1
    # Empty inventory does not establish absence in a container.
    return {'status': 'observed', 'counts': counts} if sum(counts.values()) else {'status': 'unknown', 'counts': None}


def probe(source=None):
    """Return bounded passive observations; unknowns never imply readiness."""
    src = source or Source()
    result = {'schema': SCHEMA,
              'platform': {'os': None, 'architecture': None, 'supported': False},
              'cpu': {'logical_count': None, 'affinity_count': None, 'features': None,
                      'visible_quota_cores': None, 'quota_cores': None, 'cgroup_status': 'unknown'},
              'memory': {'total_bytes': None, 'available_bytes': None, 'visible_cgroup_limit_bytes': None,
                         'visible_cgroup_headroom_bytes': None, 'effective_available_bytes': None,
                         'address_limit_bytes': None, 'cgroup_status': 'unknown'},
              'gpu': {'pci': {'status': 'unknown', 'counts': None},
                      'drm': {'status': 'unknown', 'counts': None}, 'backend_status': 'not_checked'}}
    try:
        os_name = src.os_name()
        if isinstance(os_name, str) and re.fullmatch(r'[a-z0-9_-]{1,32}', os_name):
            result['platform']['os'] = os_name
        arch = src.architecture()
        if isinstance(arch, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,32}', arch):
            result['platform']['architecture'] = arch.lower()
    except (OSError, ValueError, AttributeError):
        pass
    try:
        count = src.logical_count()
        if type(count) is int and count > 0:
            result['cpu']['logical_count'] = count
    except (OSError, ValueError, AttributeError):
        pass
    if result['platform']['os'] != 'linux':
        try:
            total = src.physical_memory()
            if type(total) is int and total > 0:
                result['memory']['total_bytes'] = total
        except (OSError, ValueError, AttributeError):
            pass
        return result
    result['platform']['supported'] = True
    try:
        affinity = src.affinity()
        if not isinstance(affinity, (list, tuple, set)) or not affinity or any(type(n) is not int or n < 0 for n in affinity) or len(set(affinity)) != len(affinity):
            raise ValueError('invalid affinity')
        result['cpu']['affinity_count'] = len(affinity)
        try:
            result['cpu']['features'] = _cpu_features(src, affinity)
        except (OSError, ValueError, KeyError, UnicodeError):
            pass
    except (OSError, ValueError, AttributeError):
        pass
    try:
        limit = src.address_limit()
        if limit is None or (type(limit) is int and limit >= 0):
            result['memory']['address_limit_bytes'] = limit
    except (OSError, ValueError, AttributeError):
        pass
    try:
        total, available = _meminfo(src)
        result['memory'].update(total_bytes=total, available_bytes=available)
    except (OSError, ValueError, KeyError, UnicodeError):
        pass
    try:
        limit, headroom = _memory_cgroup(src)
        mem = result['memory']
        mem.update(visible_cgroup_limit_bytes=limit, visible_cgroup_headroom_bytes=headroom, cgroup_status='visible_only')
        # Even a mount rooted at "/" may be relative to a cgroup namespace.
        # Neither visible headroom nor a system snapshot attests the full tree.
    except (OSError, ValueError, KeyError, UnicodeError):
        pass
    try:
        result['cpu'].update(visible_quota_cores=_cpu_cgroup(src), cgroup_status='visible_only')
    except (OSError, ValueError, KeyError, UnicodeError):
        pass
    for name, path, drm in [('pci', '/sys/bus/pci/devices', False), ('drm', '/sys/class/drm', True)]:
        try:
            result['gpu'][name] = _gpu(src, path, drm)
        except (OSError, ValueError, KeyError, UnicodeError):
            pass
    return result


def identity(inventory):
    """Digest stable, non-unique capability observations, excluding live limits."""
    obj = {'schema': inventory['schema'], 'platform': inventory['platform'],
           'memory_total_bytes': inventory['memory']['total_bytes'],
           'memory_visible_cgroup_limit_bytes': inventory['memory']['visible_cgroup_limit_bytes'],
           'memory_cgroup_status': inventory['memory']['cgroup_status'],
           'cpu_logical_count': inventory['cpu']['logical_count'],
           'cpu_features': inventory['cpu']['features'],
           'cpu_visible_quota_cores': inventory['cpu']['visible_quota_cores'],
           'cpu_cgroup_status': inventory['cpu']['cgroup_status'],
           'gpu': {'pci': inventory['gpu']['pci'], 'drm': inventory['gpu']['drm']}}
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')
    return hashlib.sha256(raw).hexdigest()
