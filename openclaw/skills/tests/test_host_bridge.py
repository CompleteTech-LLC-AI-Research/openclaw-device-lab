import contextlib
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import host_bridge as bridge
import host_controls as host
from test_host_controls import Backend, Supervisor


class Controller:
    def __init__(self):
        self.active = None
        self.events = []
        self.bad_evidence = False

    @contextlib.contextmanager
    def run(self):
        self.events.append('begin')
        try:
            yield self
        finally:
            if self.active:
                self.finish_arm(self.active)
            self.events.append('end')

    def space(self):
        return {'vm_swappiness': [60, 20]}

    def start_arm(self, config, timeout_s):
        self.events.append('start')
        self.active = object()
        return self.active

    def finish_arm(self, receipt):
        assert receipt is self.active
        self.active = None
        self.events.append('finish')
        return {'verified': True, 'applied': {'vm_swappiness': 20},
                'restored': {'vm_swappiness': 59 if self.bad_evidence else 60}, 'tx_digest': 'a' * 64}


class ClientSocket:
    def __init__(self, sock):
        self.sock = sock
    def connect(self, path):
        assert path == '/run/openclaw-device-lab/controls.sock'
    def __getattr__(self, key):
        return getattr(self.sock, key)


class BridgeTests(unittest.TestCase):
    def test_unreachable_service_is_a_hold(self):
        with patch.object(bridge.socket, 'socket', side_effect=FileNotFoundError()):
            with self.assertRaisesRegex(bridge.BridgeError, 'service_unavailable'):
                with bridge.HostBridge().run():
                    self.fail('unexpected lease')

    def start_server(self, controller, uid=42):
        client, server = socket.socketpair()
        failures = []
        def serve():
            try:
                bridge.handle_one(server, controller, uid)
            except Exception as exc:
                failures.append(exc)
        thread = threading.Thread(target=serve)
        thread.start()
        self.addCleanup(lambda: (client.close(), thread.join(3)))
        return client, thread, failures

    def test_complete_serialized_session_and_opaque_receipt(self):
        controller = Controller()
        with patch.object(bridge, '_uid', return_value=0):
            sock, thread, failures = self.start_server(controller, uid=0)
            with patch.object(bridge.socket, 'socket', return_value=ClientSocket(sock)):
                with bridge.HostBridge().run() as host:
                    self.assertEqual(host.space(), {'vm_swappiness': [60, 20]})
                    token = host.start_arm({'vm_swappiness': 20}, 5)
                    self.assertIs(type(token), str)
                    with self.assertRaises(bridge.BridgeError):
                        host.finish_arm('invalid')
                    self.assertEqual(host.finish_arm(token)['restored'], {'vm_swappiness': 60})
                    with self.assertRaises(bridge.BridgeError):
                        host.finish_arm(token)
            thread.join(3)
        self.assertEqual(failures, [])
        self.assertEqual(controller.events, ['begin', 'start', 'finish', 'end'])

    def test_deferred_end_returns_completion_without_child_ack(self):
        controller = Controller()
        client, server = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        results = []
        with patch.object(bridge, '_uid', return_value=42):
            thread = threading.Thread(target=lambda: results.append(
                bridge.handle_one(server, controller, 42, _defer_end=True)))
            thread.start()
            bridge._send(client, {'op': 'begin'})
            self.assertTrue(bridge._recv(client)['ok'])
            bridge._send(client, {'op': 'end'})
            thread.join(3)
            self.assertFalse(thread.is_alive())
            with self.assertRaises(bridge.BridgeError):
                bridge._recv(client)
        self.assertEqual(results, [True])
        self.assertEqual(controller.events, ['begin', 'end'])

    def test_disconnect_restores_and_invalid_request_stops(self):
        controller = Controller()
        with patch.object(bridge, '_uid', return_value=42):
            sock, thread, _ = self.start_server(controller)
            bridge._send(sock, {'op': 'begin'})
            self.assertTrue(bridge._recv(sock)['ok'])
            bridge._send(sock, {'op': 'space'})
            bridge._recv(sock)
            bridge._send(sock, {'op': 'start', 'config': {'vm_swappiness': 20}, 'timeout_s': 1})
            bridge._recv(sock)
            sock.close()
            thread.join(3)
        self.assertEqual(controller.events, ['begin', 'start', 'finish', 'end'])

    def test_auth_bad_frames_and_untrusted_values(self):
        controller = Controller()
        with patch.object(bridge, '_uid', return_value=99):
            sock, thread, failures = self.start_server(controller)
            thread.join(3)
        self.assertIsInstance(failures[0], bridge.BridgeError)
        self.assertEqual(controller.events, [])
        for frame in (struct.pack('!I', bridge._LIMIT + 1), b'\0\0\0\x17{"op":"begin","op":1}  '):
            with patch.object(bridge, '_uid', return_value=42):
                sock, thread, _ = self.start_server(Controller())
                sock.sendall(frame)
                sock.shutdown(socket.SHUT_WR)
                thread.join(3)
                self.assertFalse(thread.is_alive())
        for bad in ({'vm_swappiness': True}, {'vm_swappiness': 201}, {'path': 1}):
            with self.assertRaises(bridge.BridgeError):
                bridge._config(bad)
        for bad in (True, 0, float('nan'), 301):
            with self.assertRaises(bridge.BridgeError):
                bridge._timeout(bad)

    def test_refuses_unverified_evidence(self):
        controller = Controller()
        controller.bad_evidence = True
        with patch.object(bridge, '_uid', return_value=42):
            sock, thread, _ = self.start_server(controller)
            for message in ({'op': 'begin'}, {'op': 'space'},
                            {'op': 'start', 'config': {'vm_swappiness': 20}, 'timeout_s': 2}):
                bridge._send(sock, message)
                reply = bridge._recv(sock)
                self.assertTrue(reply['ok'])
            bridge._send(sock, {'op': 'finish', 'receipt': reply['value']})
            self.assertFalse(bridge._recv(sock)['ok'])
            thread.join(3)
        self.assertEqual(controller.events, ['begin', 'start', 'finish', 'end'])

    def test_duplicate_start_closes_and_restores(self):
        controller = Controller()
        with patch.object(bridge, '_uid', return_value=42):
            sock, thread, _ = self.start_server(controller)
            for message in ({'op': 'begin'}, {'op': 'space'},
                            {'op': 'start', 'config': {'vm_swappiness': 20}, 'timeout_s': 1}):
                bridge._send(sock, message)
                self.assertTrue(bridge._recv(sock)['ok'])
            bridge._send(sock, {'op': 'start', 'config': {'vm_swappiness': 20}, 'timeout_s': 1})
            self.assertFalse(bridge._recv(sock)['ok'])
            thread.join(3)
        self.assertEqual(controller.events, ['begin', 'start', 'finish', 'end'])

    def test_parallel_session_refused(self):
        first = Controller()
        with patch.object(bridge, '_uid', return_value=42):
            sock, thread, _ = self.start_server(first)
            bridge._send(sock, {'op': 'begin'})
            self.assertTrue(bridge._recv(sock)['ok'])
            other, other_thread, failures = self.start_server(Controller())
            other_thread.join(3)
            self.assertIsInstance(failures[0], bridge.BridgeError)
            sock.close()
            thread.join(3)
        self.assertEqual(first.events, ['begin', 'end'])

    def test_controller_rejects_drift_between_space_and_arm(self):
        with tempfile.TemporaryDirectory() as directory:
            backend, supervisor = Backend(), Supervisor()
            controller = host.Controller(backend, supervisor, directory, {'vm_swappiness': [20, 60]})
            with patch.object(bridge, '_uid', return_value=42):
                sock, thread, failures = self.start_server(controller)
                bridge._send(sock, {'op': 'begin'})
                self.assertTrue(bridge._recv(sock)['ok'])
                bridge._send(sock, {'op': 'space'})
                self.assertEqual(bridge._recv(sock)['value']['vm_swappiness'][0], 60)
                backend.values['vm_swappiness'] = 20
                bridge._send(sock, {'op': 'start', 'config': {'vm_swappiness': 60}, 'timeout_s': 1})
                self.assertFalse(bridge._recv(sock)['ok'])
                thread.join(3)
            self.assertFalse(thread.is_alive())
            self.assertEqual(failures, [])
            self.assertEqual(backend.writes, [])
            self.assertFalse(supervisor.registered)
            self.assertFalse((Path(directory) / 'transaction.json').exists())

    def test_client_refuses_nonroot_server(self):
        a, b = socket.socketpair()
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        with patch.object(bridge.socket, 'socket', return_value=ClientSocket(a)), patch.object(bridge, '_uid', return_value=1000):
            with self.assertRaises(bridge.BridgeError):
                with bridge.HostBridge().run():
                    pass


if __name__ == '__main__':
    unittest.main()
