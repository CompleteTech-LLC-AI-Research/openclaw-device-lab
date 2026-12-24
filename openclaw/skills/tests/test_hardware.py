"""Offline hardware tests using only synthetic OS and filesystem sources."""
import copy
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import hardware


class Fake:
    def __init__(self):
        self.files = {
            '/proc/meminfo': 'MemTotal: 8192 kB\nMemAvailable: 4096 kB\n',
            '/proc/self/cgroup': '0::/tenant/job\n',
            '/proc/self/mountinfo': '1 0 0:1 / /cg rw - cgroup2 cgroup rw\n',
            '/cg/tenant/job/memory.max': '3000000', '/cg/tenant/job/memory.current': '1000000',
            '/cg/tenant/memory.max': '2500000', '/cg/tenant/memory.current': '1500000',
            '/cg/memory.max': 'max', '/cg/memory.current': '2000000',
            '/cg/tenant/job/cpu.max': '250000 100000',
            '/cg/tenant/cpu.max': '150000 100000', '/cg/cpu.max': 'max 100000',
        }
        self.dirs = {'/sys/bus/pci/devices': [], '/sys/class/drm': []}
        self.os = 'linux'
        self.reads = []
    def os_name(self): return self.os
    def architecture(self): return 'x86_64'
    def affinity(self): return [0, 1, 2, 3]
    def logical_count(self): return 8
    def physical_memory(self): return 999999
    def address_limit(self): return 6000000
    def read(self, path):
        self.reads.append(path)
        v = self.files[path]
        if isinstance(v, Exception): raise v
        return v
    def listdir(self, path):
        self.reads.append(path)
        v = self.dirs[path]
        if isinstance(v, Exception): raise v
        return v


class HardwareTests(unittest.TestCase):
    def test_v2_ancestors_and_limits(self):
        result = hardware.probe(Fake())
        self.assertEqual(result['cpu'], {'affinity_count': 4, 'quota_cores': None, 'visible_quota_cores': [3, 2], 'cgroup_status': 'visible_only', 'logical_count': 8, 'features': None})
        self.assertEqual(result['memory'], {'total_bytes': 8388608, 'available_bytes': 4194304,
            'visible_cgroup_limit_bytes': 2500000, 'visible_cgroup_headroom_bytes': 1000000,
            'effective_available_bytes': None, 'address_limit_bytes': 6000000, 'cgroup_status': 'visible_only'})
        self.assertEqual(result['gpu']['pci']['status'], 'unknown')

    def test_v1_mapped_root_and_unlimited(self):
        f = Fake()
        f.files['/proc/self/cgroup'] = '5:memory:/tenant/job\n4:cpu,cpuacct:/tenant/job\n'
        f.files['/proc/self/mountinfo'] = ('1 0 0:1 /tenant /mem rw - cgroup cgroup rw,memory\n'
                                           '2 0 0:2 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n')
        f.files.update({'/mem/job/memory.limit_in_bytes': '4000000', '/mem/job/memory.usage_in_bytes': '1000000',
                        '/mem/memory.limit_in_bytes': '9223372036854771712', '/mem/memory.usage_in_bytes': '123',
                        '/cpu/job/cpu.cfs_quota_us': '-1', '/cpu/job/cpu.cfs_period_us': '100000',
                        '/cpu/cpu.cfs_quota_us': '50000', '/cpu/cpu.cfs_period_us': '100000'})
        result = hardware.probe(f)
        self.assertEqual(result['memory']['visible_cgroup_headroom_bytes'], 3000000)
        self.assertEqual(result['cpu']['visible_quota_cores'], [1, 2])
        self.assertEqual(result['memory']['cgroup_status'], 'visible_only')
        self.assertIsNone(result['memory']['effective_available_bytes'])
        self.assertIsNone(result['cpu']['quota_cores'])

    def test_namespace_root_cannot_attest_effective_limits(self):
        f = Fake()
        f.files['/proc/self/cgroup'] = '0::/\n'
        f.files.update({'/cg/memory.max': '3000000', '/cg/cpu.max': '300000 100000'})
        data = hardware.probe(f)
        self.assertEqual(data['memory']['visible_cgroup_headroom_bytes'], 1000000)
        self.assertEqual(data['cpu']['visible_quota_cores'], [3, 1])
        self.assertIsNone(data['cpu']['quota_cores'])
        self.assertIsNone(data['memory']['effective_available_bytes'])

    def test_unlimited_and_escaped_mount(self):
        f = Fake()
        f.files['/proc/self/cgroup'] = '0::/tenant\n'
        f.files['/proc/self/mountinfo'] = r'1 0 0:1 / /cg\040space rw - cgroup2 cgroup rw' + '\n'
        f.files.update({'/cg space/tenant/memory.max': 'max', '/cg space/tenant/memory.current': '2',
                        '/cg space/memory.max': 'max', '/cg space/memory.current': '3',
                        '/cg space/tenant/cpu.max': 'max 100000', '/cg space/cpu.max': 'max 100000'})
        r = hardware.probe(f)
        self.assertEqual(r['memory']['cgroup_status'], 'visible_only')
        self.assertIsNone(r['memory']['visible_cgroup_limit_bytes'])
        self.assertIsNone(r['memory']['effective_available_bytes'])
        self.assertIsNone(r['cpu']['visible_quota_cores'])
        self.assertEqual(r['cpu']['cgroup_status'], 'visible_only')

    def test_v2_root_and_undelegated_child(self):
        f = Fake()
        f.files.update({'/cg/cgroup.controllers': 'cpu memory',
                        '/cg/cpu.max': FileNotFoundError(), '/cg/memory.max': FileNotFoundError(),
                        '/cg/tenant/job/cpu.max': FileNotFoundError(),
                        '/cg/tenant/cgroup.subtree_control': 'memory'})
        r = hardware.probe(f)
        self.assertEqual(r['cpu']['cgroup_status'], 'visible_only')
        self.assertEqual(r['cpu']['visible_quota_cores'], [3, 2])
        self.assertEqual(r['memory']['cgroup_status'], 'visible_only')
        self.assertEqual(r['memory']['visible_cgroup_headroom_bytes'], 1000000)

    def test_v2_missing_requires_positive_evidence(self):
        for key, content in [('/cg/cgroup.controllers', 'memory'),
                             ('/cg/cgroup.controllers', PermissionError()),
                             ('/cg/tenant/cgroup.subtree_control', 'cpu memory'),
                             ('/cg/tenant/cgroup.subtree_control', PermissionError()),
                             ('/cg/tenant/cgroup.subtree_control', '???')]:
            f = Fake()
            f.files.update({'/cg/cgroup.controllers': 'cpu memory',
                            '/cg/tenant/cgroup.subtree_control': 'memory',
                            '/cg/tenant/job/cpu.max': FileNotFoundError()})
            f.files[key] = content
            self.assertEqual(hardware.probe(f)['cpu']['cgroup_status'], 'unknown')
        f = Fake(); f.files['/proc/self/mountinfo'] = '1 0 0:1 /tenant /cg rw - cgroup2 cgroup rw\n'
        f.files['/cg/cgroup.controllers'] = 'cpu memory'; f.files['/cg/cpu.max'] = FileNotFoundError()
        f.files['/cg/job/cpu.max'] = '100000 100000'
        self.assertEqual(hardware.probe(f)['cpu']['cgroup_status'], 'unknown')
        f = Fake(); f.files['/cg/memory.max'] = PermissionError()
        f.files['/cg/cgroup.controllers'] = 'cpu memory'
        self.assertEqual(hardware.probe(f)['memory']['cgroup_status'], 'unknown')
        f = Fake(); f.files['/cg/tenant/job/memory.current'] = FileNotFoundError()
        f.files['/cg/cgroup.controllers'] = 'cpu memory'
        self.assertEqual(hardware.probe(f)['memory']['cgroup_status'], 'unknown')

    def test_unknown_on_missing_malformed_or_inaccessible(self):
        for key, value in [('/cg/tenant/memory.max', 'bogus'), ('/cg/memory.current', PermissionError()),
                           ('/proc/self/mountinfo', 'bad'), ('/cg/tenant/cpu.max', '1 0')]:
            f = Fake(); f.files[key] = value
            result = hardware.probe(f)
            if 'cpu.max' in key:
                self.assertEqual(result['cpu']['cgroup_status'], 'unknown')
            else:
                self.assertEqual(result['memory']['cgroup_status'], 'unknown')
                self.assertIsNone(result['memory']['effective_available_bytes'])
        f = Fake(); f.files['/proc/meminfo'] = 'MemTotal: 10 kB\nMemAvailable: 11 kB\n'
        self.assertIsNone(hardware.probe(f)['memory']['total_bytes'])

    def test_no_linux_reads_on_other_os(self):
        f = Fake(); f.os = 'darwin'
        r = hardware.probe(f)
        self.assertFalse(r['platform']['supported']); self.assertEqual(f.reads, [])
        self.assertEqual(r['cpu']['logical_count'], 8); self.assertEqual(r['memory']['total_bytes'], 999999)
        self.assertEqual(r['gpu']['backend_status'], 'not_checked')

    def test_cpu_features_intersect_allowed_cpus_and_unknown_on_missing(self):
        f = Fake()
        f.files['/proc/cpuinfo'] = '\n\n'.join(
            'processor : %d\nflags : sse4_2 avx2 %s' % (n, 'avx512f' if n != 2 else '')
            for n in range(4))
        self.assertEqual(hardware.probe(f)['cpu']['features'], ['avx2', 'sse4_2'])
        f.files['/proc/cpuinfo'] = 'processor: 0\nflags: avx2\n'
        self.assertIsNone(hardware.probe(f)['cpu']['features'])
        f.files['/proc/cpuinfo'] = '\n\n'.join('processor: %d\nFeatures: neon asimd' % n for n in range(4))
        self.assertEqual(hardware.probe(f)['cpu']['features'], ['asimd', 'neon'])

    def test_large_cpuinfo_uses_bounded_reader_and_requires_complete_records(self):
        class BoundedFake(Fake):
            def affinity(self): return list(range(64))
            def read(self, path):
                if path == '/proc/cpuinfo':
                    return hardware.Source.read(self, path)
                return super().read(path)

        def features(raw):
            with patch('builtins.open', return_value=io.BytesIO(raw)):
                return hardware.probe(BoundedFake())['cpu']['features']

        rows = [f'processor: {n}\nmodel name: {"x" * 1200}\n'
                f'flags: sse4_2 {"avx2" if n != 63 else ""}\n' for n in range(64)]
        raw = '\n'.join(rows).encode('ascii')
        self.assertGreater(len(raw), hardware._MAX_READ)
        self.assertEqual(features(raw), ['sse4_2'])
        self.assertIsNone(features(raw[:-1]))
        self.assertIsNone(features(raw.replace(b'processor: 63', b'processor: invalid')))
        with patch.object(hardware, '_MAX_CPUINFO_READ', len(raw)):
            self.assertEqual(features(raw), ['sse4_2'])
            self.assertIsNone(features(raw + b'\n'))
        with patch('builtins.open', return_value=io.BytesIO(b'x' * (hardware._MAX_READ + 1))):
            with self.assertRaises(ValueError):
                hardware.Source().read('/proc/meminfo')

    def test_gpu_vendor_counts_and_no_readiness(self):
        f = Fake()
        f.dirs['/sys/bus/pci/devices'] = ['one', 'two', 'three', 'nonvideo']
        for key, vendor in [('one', '0x10de'), ('two', '0x1002'), ('three', '0x8086'), ('nonvideo', '0xffff')]:
            root = '/sys/bus/pci/devices/' + key
            f.files[root + '/vendor'] = vendor
            f.files[root + '/class'] = '0x020000' if key == 'nonvideo' else '0x030000'
        f.dirs['/sys/class/drm'] = ['card0', 'card0-DP-1']
        f.files['/sys/class/drm/card0/device/vendor'] = '0x8086'
        r = hardware.probe(f)
        self.assertEqual(r['gpu']['pci']['counts'], {'nvidia': 1, 'amd': 1, 'intel': 1, 'other': 0})
        self.assertEqual(r['gpu']['drm']['counts']['intel'], 1)
        self.assertEqual(r['gpu']['backend_status'], 'not_checked')
        f.files['/sys/bus/pci/devices/two/vendor'] = PermissionError()
        self.assertEqual(hardware.probe(f)['gpu']['pci'], {'status': 'unknown', 'counts': None})

    def test_identity_excludes_live_observations_and_tracks_limits(self):
        a = hardware.probe(Fake()); b = copy.deepcopy(a)
        b['memory']['available_bytes'] = 100; b['memory']['effective_available_bytes'] = 1
        b['memory']['visible_cgroup_headroom_bytes'] = 2; b['cpu']['affinity_count'] = 1
        self.assertEqual(hardware.identity(a), hardware.identity(b))
        b['memory']['visible_cgroup_limit_bytes'] += 1
        self.assertNotEqual(hardware.identity(a), hardware.identity(b))
        b = copy.deepcopy(a); b['cpu']['visible_quota_cores'] = [1, 1]
        self.assertNotEqual(hardware.identity(a), hardware.identity(b))
        self.assertEqual(len(hardware.identity(a)), 64)


if __name__ == '__main__': unittest.main()
