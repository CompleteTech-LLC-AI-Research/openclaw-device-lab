import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
from host_controls import Controller, Hold
import host_bridge
from host_supervisor import SupervisorService, _Proxy


class Authority:
    def __init__(self):
        self.events = []
        self.deny = None
        self.fence_ok = True
        self.guard_ok = True
        self.release_ok = True

    def check(self, binding, phase, lease, transaction, deadline):
        self.events.append(('check', phase, binding, lease, transaction, deadline))
        return phase != self.deny

    def fence(self, binding, process):
        self.events.append(('fence', process))
        if process and self.fence_ok:
            process.alive = False
        return self.fence_ok

    def arm_guard(self, binding, lease, transaction, deadline):
        self.events.append(('arm', transaction, deadline))
        return self.guard_ok

    def disarm_guard(self, binding, lease, transaction):
        self.events.append(('disarm', transaction))
        return True

    def release(self, binding, lease):
        self.events.append(('release', lease))
        return self.release_ok


class Backend:
    def __init__(self):
        self.values = {'vm_swappiness': 40}
        self.writes = []

    def read(self, name): return self.values[name]
    def write(self, name, value):
        self.writes.append((name, value))
        self.values[name] = value


class Conn:
    def __init__(self, messages):
        self.messages = list(messages)
        self.responses = []
    def poll(self, timeout): return bool(self.messages)
    def recv(self): return self.messages.pop(0)
    def send_bytes(self, value): self.responses.append(json.loads(value))
    def recv_bytes(self, limit):
        value = self.messages.pop(0)
        return json.dumps(value).encode('ascii')
    def close(self): pass


class Process:
    def __init__(self, **kwargs): self.alive = False
    def start(self): self.alive = True
    def is_alive(self): return self.alive
    def join(self): pass


class Context:
    def __init__(self, messages): self.parent = Conn(messages)
    def Pipe(self, duplex): return self.parent, Conn([])
    def Process(self, **kwargs): return Process(**kwargs)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        os.chmod(self.temp.name, 0o700)
        self.auth = Authority()
        self.backend = Backend()
        self.ctx = Context([])
        self.now = 100.0
        self.policy = {'vm_swappiness': (20, 40)}
        self.service = SupervisorService(self.auth, self.factory, boot='boot-1', peer=42,
                                         allowed=self.policy, clock=lambda: self.now,
                                         context=self.ctx)

    def factory(self, supervisor):
        return Controller(self.backend, supervisor, self.temp.name, self.policy)

    def journal(self):
        record = {'version': 1, 'enrollment': None, 'id': 'a' * 32, 'original': {'vm_swappiness': 40},
                  'target': {'vm_swappiness': 20}}
        Path(self.temp.name, 'transaction.json').write_text(
            json.dumps(record, sort_keys=True, separators=(',', ':')))
        os.chmod(Path(self.temp.name, 'transaction.json'), 0o600)
        self.backend.values['vm_swappiness'] = 20

    def test_startup_fences_then_restores_journal(self):
        self.journal()
        self.service.run(lambda controller: None)
        self.assertEqual(self.backend.values['vm_swappiness'], 40)
        self.assertEqual(self.auth.events[0], ('fence', None))
        self.assertEqual(self.backend.writes, [('vm_swappiness', 40)])
        self.assertFalse(Path(self.temp.name, 'transaction.json').exists())
        self.assertEqual(sum(e[0] == 'fence' for e in self.auth.events), 2)

    def test_fence_failure_blocks_recovery(self):
        self.journal()
        self.auth.fence_ok = False
        with self.assertRaises(Hold): self.service.run(lambda controller: None)
        self.assertEqual(self.backend.values['vm_swappiness'], 20)
        self.assertTrue(Path(self.temp.name, 'transaction.json').exists())

    def test_binding_and_deadline_enforced_each_phase(self):
        lease = self.service.begin()
        self.assertTrue(self.service.attest(lease, 'prepare'))
        self.assertTrue(self.service.register(lease, 'a' * 32, 5))
        self.assertTrue(self.service.attest(lease, 'apply'))
        checks = [e for e in self.auth.events if e[0] == 'check']
        self.assertTrue(all(e[2] == self.service.binding for e in checks))
        self.assertEqual(self.service.binding.peer, 42)
        self.assertEqual(self.service.binding.controls, (('vm_swappiness', (20, 40)),))
        self.now = 105
        self.assertFalse(self.service.attest(lease, 'apply'))
        self.assertFalse(self.service.attest('wrong', 'restore'))

    def test_guard_failure_and_phase_denial_are_closed(self):
        lease = self.service.begin()
        self.auth.guard_ok = False
        with self.assertRaises(Hold): self.service.register(lease, 'a' * 32, 1)
        self.auth.deny = 'apply'
        self.assertFalse(self.service.attest(lease, 'apply'))
        self.assertFalse(self.service.attest(lease, 'made_up'))

    def test_worker_loss_fences_before_recovery(self):
        # Simulate a worker leaving an uncertain transaction while parent is alive.
        self.journal()
        # Leave the journal for the second recovery by creating it after startup.
        original = self.service._fence_and_recover
        calls = []
        def injected(process):
            calls.append(process)
            if process is None:
                original(process)
                self.journal()
                return
            return original(process)
        self.service._fence_and_recover = injected
        self.service.run(lambda controller: None)
        self.assertIsNotNone(calls[1])
        self.assertFalse(calls[1].alive)
        self.assertEqual(self.backend.values['vm_swappiness'], 40)

    def test_parent_deadline_fences_and_restores_even_when_worker_hangs(self):
        outer = self
        class TimedConn(Conn):
            def __init__(self):
                super().__init__([])
                self.step = 0
            def poll(self, timeout):
                if self.step < 2: return True
                outer.journal()
                outer.now += timeout
                return False
            def recv_bytes(self, limit):
                self.step += 1
                message = (['begin', []] if self.step == 1 else
                    ['register', [self.responses[0][1], 'a' * 32, 5]])
                return json.dumps(message).encode('ascii')
        self.ctx.parent = TimedConn()
        self.service.run(lambda controller: None)
        self.assertEqual(self.backend.values['vm_swappiness'], 40)
        self.assertIn(('arm', 'a' * 32, 105.0), self.auth.events)
        events = [e[0] for e in self.auth.events]
        self.assertLess(events.index('arm'), len(events) - 1 - events[::-1].index('fence'))
        self.assertIn('disarm', events)

    def test_proxy_uses_bounded_json_and_refuses_parent_loss(self):
        conn = Conn([[True, 'lease']])
        self.assertEqual(_Proxy(conn).begin(), 'lease')
        self.assertEqual(conn.responses, [['begin', []]])
        class Lost(Conn):
            def recv_bytes(self, limit): raise EOFError()
        with self.assertRaises(Hold): _Proxy(Lost([])).begin()

    def _completion_context(self, completion=True, join_failure=False):
        outer = self
        class CompletionConn(Conn):
            def __init__(self):
                super().__init__([])
                self.step = 0
            def poll(self, timeout):
                return self.step < 3
            def recv_bytes(self, limit):
                self.step += 1
                if self.step == 1:
                    value = ['begin', []]
                elif self.step == 2:
                    value = ['end', [self.responses[0][1]]]
                else:
                    value = ['completed', completion]
                return json.dumps(value).encode('ascii')
        class CompletedProcess(Process):
            def join(self):
                outer.auth.events.append(('join',))
                if join_failure:
                    raise RuntimeError('join_failed')
        class CompletedContext(Context):
            def __init__(self): self.parent = CompletionConn()
            def Process(self, **kwargs): return CompletedProcess(**kwargs)
        return CompletedContext()

    def test_serve_connection_acknowledges_only_after_release_fence_join_and_empty_journal(self):
        client, server = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        self.service = SupervisorService(self.auth, self.factory, boot='boot-1',
            peer=os.getuid(), allowed=self.policy, clock=lambda: self.now,
            context=self._completion_context())
        self.service.serve_connection(server)
        self.assertEqual(host_bridge._recv(client), {'ok': True, 'value': True})
        events = [e[0] for e in self.auth.events]
        self.assertLess(events.index('release'), len(events) - 1 - events[::-1].index('fence'))
        self.assertLess(len(events) - 1 - events[::-1].index('fence'), events.index('join'))
        self.assertFalse(Path(self.temp.name, 'transaction.json').exists())
        self.assertEqual(server.fileno(), -1)

    def test_failed_completion_never_acknowledges(self):
        for scenario in ('release', 'fence', 'join', 'malformed', 'recovery'):
            with self.subTest(scenario=scenario):
                self.auth = Authority()
                context = self._completion_context(completion=1 if scenario == 'malformed' else True,
                                                   join_failure=scenario == 'join')
                service = SupervisorService(self.auth, self.factory, boot='boot-1',
                    peer=os.getuid(), allowed=self.policy, clock=lambda: self.now, context=context)
                if scenario == 'release':
                    self.auth.release_ok = False
                if scenario == 'fence':
                    original = self.auth.fence
                    def fence(binding, process):
                        if process is not None:
                            return False
                        return original(binding, process)
                    self.auth.fence = fence
                if scenario == 'recovery':
                    original = service._fence_and_recover
                    def recover(process):
                        if process is not None:
                            self.journal()
                        return original(process)
                    service._fence_and_recover = recover
                client, server = socket.socketpair()
                try:
                    try:
                        service.serve_connection(server)
                    except (Hold, RuntimeError):
                        pass
                    with self.assertRaises(host_bridge.BridgeError):
                        host_bridge._recv(client)
                    self.assertEqual(server.fileno(), -1)
                finally:
                    client.close()
                    server.close()

    def test_startup_recovery_is_reusable_and_overlap_is_refused(self):
        self.journal()
        result = self.service.recover_pending()
        self.assertTrue(result['verified'])
        self.assertEqual(self.service.recover_pending(), result)
        self.assertEqual(sum(e[0] == 'fence' for e in self.auth.events), 1)
        self.service._lifecycle_lock.acquire()
        try:
            with self.assertRaises(Hold): self.service.recover_pending()
        finally:
            self.service._lifecycle_lock.release()
        self.service.run(lambda controller: None)
        self.assertEqual(sum(e[0] == 'fence' for e in self.auth.events), 2)

    def test_unauthorized_peer_cannot_trigger_fencing_or_recovery(self):
        client, server = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        with self.assertRaises(host_bridge.BridgeError):
            self.service.serve_connection(server)
        self.assertEqual(self.auth.events, [])
        self.assertEqual(server.fileno(), -1)

    def test_end_requires_lease_release(self):
        with self.assertRaises(Hold): self.service.end(None)
        lease = self.service.begin()
        self.auth.release_ok = False
        with self.assertRaises(Hold): self.service.end(lease)
        self.assertEqual(self.service.lease, lease)
        self.auth.release_ok = True
        self.service.end(lease)
        self.assertIsNone(self.service.lease)
        self.assertEqual(self.auth.events[-1], ('release', lease))

    def test_heartbeat_runs_during_idle_and_failure_fences(self):
        outer = self
        class IdleConn(Conn):
            def poll(self, timeout):
                outer.now += timeout
                return False
        self.ctx.parent = IdleConn([])
        calls = []
        def heartbeat(binding, lease, transaction, deadline):
            calls.append((outer.now, lease, transaction, deadline))
            return len(calls) < 3
        self.auth.poll = heartbeat
        with self.assertRaises(Hold): self.service.run(lambda controller: None)
        self.assertEqual([c[0] for c in calls], [100, 101, 102])
        self.assertEqual(sum(e[0] == 'fence' for e in self.auth.events), 2)

    def test_heartbeat_runs_during_busy_requests(self):
        outer = self
        class BusyConn(Conn):
            def poll(self, timeout):
                outer.now += .6
                return True
            def recv_bytes(self, limit):
                return json.dumps(['attest', ['wrong', 'space']]).encode('ascii')
        self.ctx.parent = BusyConn([])
        calls = []
        def heartbeat(binding, lease, transaction, deadline):
            calls.append(outer.now)
            return len(calls) < 3
        self.auth.poll = heartbeat
        with self.assertRaises(Hold): self.service.run(lambda controller: None)
        self.assertGreaterEqual(calls[1], 101)
        self.assertEqual(len(calls), 3)

    def test_invalid_policy_and_nonfinite_timeout(self):
        with self.assertRaises(ValueError):
            SupervisorService(self.auth, self.factory, boot='b', peer=42,
                              allowed={'vm_swappiness': [True]})
        lease = self.service.begin()
        with self.assertRaises(Hold): self.service.register(lease, 'a' * 32, float('nan'))


if __name__ == '__main__': unittest.main()
