"""Admission tests: no actual system identity, procfs, systemd or signals."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import host_authority as auth
from host_supervisor import Binding

BOOT = '01234567-89ab-cdef-0123-456789abcdef'
TX = 'a' * 32
LEASE = 'b' * 64


class Runtime:
    def __init__(self):
        self.p = {'version': 1, 'machine_sha256': 'c' * 64, 'boot_id': BOOT,
                  'peer_uid': 1000, 'release_sha256': 'd' * 64, 'expires_unix': 100,
                  'allowed': {'vm_swappiness': [20, 60]}}
        self.wall, self.mono = 50, 1
        self.ok = True
        self.messages = []
        self.tx = TX
        self.identity_value = ('c' * 64, BOOT, 'd' * 64)

    def policy(self): return json.dumps(self.p, sort_keys=True).encode()
    def identity(self): return self.identity_value
    def journal_id(self): return self.tx
    def now(self): return self.wall
    def monotonic(self): return self.mono
    def parent_alive(self): return self.ok
    def notify(self, text):
        self.messages.append(text)
        return True


class Process:
    def __init__(self, terminate_works):
        self.alive, self.terminate_works = True, terminate_works
        self.operations = []
    def is_alive(self): return self.alive
    def terminate(self):
        self.operations.append('terminate')
        if self.terminate_works: self.alive = False
    def kill(self):
        self.operations.append('kill')
        self.alive = False
    def join(self, timeout): self.operations.append(('join', timeout))


class HostAuthority(unittest.TestCase):
    def setUp(self):
        self.rt = Runtime()
        self.a = auth.Authority(self.rt)
        self.b = Binding(BOOT, 'e' * 64, 1000, (('vm_swappiness', (20, 60)),))

    def test_lifecycle_and_bounded_fencing(self):
        self.assertTrue(self.a.ready())
        self.assertTrue(self.a.check(self.b, 'begin', LEASE, None, None))
        self.assertTrue(self.a.check(self.b, 'register', LEASE, TX, 10.0))
        self.assertTrue(self.a.arm_guard(self.b, LEASE, TX, 10.0))
        self.assertTrue(self.a.check(self.b, 'apply', LEASE, TX, 10.0))
        self.assertTrue(self.a.poll(self.b, LEASE, TX, 10.0))
        self.assertTrue(self.a.disarm_guard(self.b, LEASE, TX))
        self.assertTrue(self.a.disarm_guard(self.b, LEASE, TX))
        self.assertTrue(self.a.release(self.b, LEASE))
        p = Process(False)
        self.assertTrue(self.a.fence(self.b, p))
        self.assertEqual(p.operations, ['terminate', ('join', 1), 'kill', ('join', 1)])

    def test_deadline_denies_ping(self):
        self.assertTrue(self.a.check(self.b, 'begin', LEASE, None, None))
        self.assertTrue(self.a.arm_guard(self.b, LEASE, TX, 10.0))
        self.rt.mono = 10
        self.assertFalse(self.a.poll(self.b, LEASE, TX, 10.0))
        self.assertEqual(self.rt.messages, [])

    def test_expired_enrollment_permits_only_recovery(self):
        self.rt.wall = 100
        self.assertFalse(self.a.check(self.b, 'begin', LEASE, None, None))
        self.assertTrue(self.a.fence(self.b, None))
        self.assertTrue(self.a.check(self.b, 'recover', LEASE, TX, None))
        self.assertTrue(self.a.check(self.b, 'restore', LEASE, TX, None))
        self.assertFalse(self.a.check(self.b, 'apply', LEASE, TX, None))
        self.assertTrue(self.a.disarm_guard(self.b, LEASE, TX))
        self.assertTrue(self.a.release(self.b, LEASE))

    def test_identity_policy_or_binding_change_refuses(self):
        self.assertFalse(self.a.check(Binding(BOOT, 'e' * 64, 0, self.b.controls), 'begin', LEASE, None, None))
        self.rt.identity_value = ('f' * 64, BOOT, 'd' * 64)
        self.assertFalse(self.a.heartbeat())
        self.rt.identity_value = ('c' * 64, BOOT, 'd' * 64)
        self.rt.p['expires_unix'] = 101
        self.assertFalse(self.a.heartbeat())
        self.assertEqual(self.rt.messages, [])

    def test_journal_lease_parent_and_guard_checks(self):
        self.assertTrue(self.a.check(self.b, 'begin', LEASE, None, None))
        self.assertFalse(self.a.check(self.b, 'apply', LEASE, TX, 10.0))
        self.rt.tx = 'f' * 32
        self.assertFalse(self.a.arm_guard(self.b, LEASE, TX, 10.0))
        self.rt.tx = TX
        self.assertTrue(self.a.arm_guard(self.b, LEASE, TX, 10.0))
        self.assertFalse(self.a.release(self.b, LEASE))
        self.assertFalse(self.a.poll(self.b, 'f' * 64, TX, 10.0))
        self.rt.ok = False
        self.assertFalse(self.a.poll(self.b, LEASE, TX, 10.0))
        self.assertFalse(self.a.fence(self.b, Process(True)))

    def test_invalid_policy_and_duplicates(self):
        self.rt.p['peer_uid'] = 0
        with self.assertRaises(auth.Hold): auth.Authority(self.rt)
        with self.assertRaises(auth.Hold): auth._policy(b'{"version":1,"version":1}')


if __name__ == '__main__':
    unittest.main()
