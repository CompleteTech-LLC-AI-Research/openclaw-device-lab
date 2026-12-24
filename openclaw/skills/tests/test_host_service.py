"""Service integration using synthetic policy, sysctls, and local sockets only."""
import hashlib
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import host_authority
import host_bridge
import host_service
from host_controls import Controller, Hold
from host_supervisor import SupervisorService

BOOT = '01234567-89ab-cdef-0123-456789abcdef'
POLICY = {'vm_swappiness': (20, 40)}


class SyntheticBackend:
    def __init__(self, directory):
        self.path = Path(directory) / 'synthetic-value'
        self.events = Path(directory) / 'synthetic-events'
    def read(self, name):
        if name != 'vm_swappiness': raise AssertionError(name)
        return int(self.path.read_text())
    def write(self, name, value):
        if name != 'vm_swappiness': raise AssertionError(name)
        self.path.write_text(str(value))
        with self.events.open('a') as event:
            event.write(str(value) + '\n')


class ControllerFactory:
    # Spawned child receives only synthetic paths and policy, no authority.
    def __init__(self, directory, enrollment):
        self.directory, self.enrollment = directory, enrollment
    def __call__(self, supervisor):
        return Controller(SyntheticBackend(self.directory), supervisor, self.directory,
                          POLICY, enrollment=self.enrollment)


class SyntheticRuntime:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.policy_data = {'version': 1, 'machine_sha256': 'c' * 64, 'boot_id': BOOT,
                            'peer_uid': os.getuid(), 'release_sha256': 'd' * 64,
                            'expires_unix': int(time.time()) + 600,
                            'allowed': {'vm_swappiness': [20, 40]}}
        self.messages = []
    def policy(self): return json.dumps(self.policy_data, sort_keys=True).encode()
    def identity(self): return ('c' * 64, BOOT, 'd' * 64)
    def journal_id(self):
        return json.loads((self.directory / 'transaction.json').read_text())['id']
    def now(self): return time.time()
    def monotonic(self): return time.monotonic()
    def parent_alive(self): return True
    def notify(self, value):
        self.messages.append(value)
        return True


class TrackingAuthority(host_authority.Authority):
    def __init__(self, runtime):
        super().__init__(runtime)
        self.worker_dead = threading.Event()
        self.released = threading.Event()
    def fence(self, binding, process):
        result = super().fence(binding, process)
        if process is not None and result and not process.is_alive():
            self.worker_dead.set()
        return result
    def release(self, binding, lease):
        result = super().release(binding, lease)
        if result: self.released.set()
        return result


class StopLoop(Exception): pass


class ServiceTests(unittest.TestCase):
    def test_run_recovers_before_ready_and_after_each_authorized_peer(self):
        events = []
        class Authority:
            peer = 42
            def ready(self): events.append('ready'); return True
            def heartbeat(self): events.append('heartbeat'); return True
        class Owner:
            def __init__(self, number): self.number = number
            def recover_pending(self): events.append(('recover', self.number)); return {'verified': True}
            def serve_connection(self, client): events.append(('serve', self.number, client.label))
        class Client:
            def __init__(self, label): self.label = label
            def __enter__(self): return self
            def __exit__(self, *args): events.append(('close', self.label))
        class Listener:
            def __init__(self): self.clients = iter([Client('bad'), Client('good')])
            def settimeout(self, value): events.append(('timeout', value))
            def accept(self):
                try: return next(self.clients), None
                except StopIteration: raise StopLoop()
        owners = []
        def create(_):
            owner = Owner(len(owners))
            owners.append(owner)
            return owner
        with patch.object(host_bridge, '_uid', side_effect=[99, 42]):
            with self.assertRaises(StopLoop): host_service._run(Authority(), Listener(), create)
        self.assertLess(events.index(('recover', 0)), events.index('ready'))
        self.assertNotIn(('serve', 0, 'bad'), events)
        self.assertLess(events.index(('serve', 0, 'good')), events.index(('recover', 1)))
        self.assertEqual(events[-1], 'heartbeat')

    def test_unverified_recovery_blocks_ready_and_accept(self):
        events = []
        class Authority:
            def ready(self): events.append('ready'); return True
        class Owner:
            def recover_pending(self): events.append('recover'); return {'verified': False}
        class Listener:
            def settimeout(self, value): events.append('listen')
        with self.assertRaises(Hold): host_service._run(Authority(), Listener(), lambda _: Owner())
        self.assertEqual(events, ['recover'])

    def test_post_connection_recovery_failure_prevents_another_accept(self):
        events = []
        class Authority:
            peer = 42
            def ready(self): return True
            def heartbeat(self): events.append('heartbeat'); return True
        class Owner:
            def __init__(self, ok): self.ok = ok
            def recover_pending(self): events.append(('recover', self.ok)); return {'verified': self.ok}
            def serve_connection(self, client): events.append('serve')
        class Client:
            def __enter__(self): return self
            def __exit__(self, *args): pass
        class Listener:
            def settimeout(self, value): pass
            def accept(self): events.append('accept'); return Client(), None
        owners = iter([Owner(True), Owner(False)])
        with patch.object(host_bridge, '_uid', return_value=42):
            with self.assertRaises(Hold): host_service._run(Authority(), Listener(), lambda _: next(owners))
        self.assertEqual(events, [('recover', True), 'heartbeat', 'accept', 'serve', ('recover', False)])

    def test_heartbeat_stops_immediately_when_trust_is_lost(self):
        events = []
        class Authority:
            def ready(self): events.append('ready'); return True
            def heartbeat(self): events.append('heartbeat'); return False
        class Owner:
            def recover_pending(self): events.append('recover'); return {'verified': True}
        class Listener:
            def settimeout(self, value): pass
            def accept(self): events.append('accept'); raise AssertionError()
        with self.assertRaises(Hold): host_service._run(Authority(), Listener(), lambda _: Owner())
        self.assertEqual(events, ['recover', 'ready', 'heartbeat'])

    def test_spawned_supervisor_real_protocol_and_synthetic_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            os.chmod(directory, 0o700)
            Path(directory, 'synthetic-value').write_text('40')
            runtime = SyntheticRuntime(directory)
            authority = TrackingAuthority(runtime)
            enrollment = hashlib.sha256(authority.raw).hexdigest()
            supervisor = SupervisorService(authority, ControllerFactory(directory, enrollment),
                                           boot=BOOT, peer=os.getuid(), allowed=POLICY)
            client, server = socket.socketpair()
            client.settimeout(10)
            errors = []
            def serve():
                try: supervisor.serve_connection(server)
                except BaseException as exc: errors.append(exc)
            thread = threading.Thread(target=serve)
            thread.start()
            try:
                def request(value):
                    host_bridge._send(client, value)
                    reply = host_bridge._recv(client)
                    self.assertEqual(reply['ok'], True, reply)
                    return reply['value']
                self.assertIs(request({'op': 'begin'}), True)
                self.assertEqual(request({'op': 'space'}), {'vm_swappiness': [40, 20]})
                token = request({'op': 'start', 'config': {'vm_swappiness': 20}, 'timeout_s': 5})
                self.assertEqual(Path(directory, 'synthetic-value').read_text(), '20')
                result = request({'op': 'finish', 'receipt': token})
                self.assertEqual(result['applied'], {'vm_swappiness': 20})
                self.assertEqual(result['restored'], {'vm_swappiness': 40})
                self.assertEqual(len(result['tx_digest']), 64)
                self.assertIs(request({'op': 'end'}), True)
                self.assertTrue(authority.released.is_set())
                self.assertTrue(authority.worker_dead.is_set(), 'end acknowledged before fencing worker')
            finally:
                client.close()
                thread.join(timeout=10)
            self.assertFalse(thread.is_alive(), 'supervisor did not exit')
            self.assertEqual(errors, [])
            self.assertEqual(Path(directory, 'synthetic-events').read_text().splitlines(), ['20', '40'])
            self.assertFalse(Path(directory, 'transaction.json').exists())
            self.assertIsNone(authority.lease)
            self.assertIsNone(authority.guard)
            self.assertIn('WATCHDOG=1', runtime.messages)


if __name__ == '__main__': unittest.main()
