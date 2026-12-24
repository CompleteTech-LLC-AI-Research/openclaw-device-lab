"""Fixed local protocol for a separately provisioned trusted host controller.

The server is embedded by a trusted service; this module does not install one,
create a listening socket, enroll callers, or supply a privileged supervisor.
"""
import contextlib
import json
import math
import secrets
import socket
import struct
import threading

_PATH = '/run/openclaw-device-lab/controls.sock'
_LIMIT = 8192
_AXES = {'vm_swappiness': (0, 200), 'sched_autogroup_enabled': (0, 1)}
_SERVER_LOCK = threading.Lock()


class BridgeError(RuntimeError):
    pass


def _uid(sock):
    return struct.unpack('3i', sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]


def _pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError('duplicate_key')
        result[k] = v
    return result


def _recv_exact(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise BridgeError('connection_closed')
        data.extend(chunk)
    return bytes(data)


def _recv(sock):
    size = struct.unpack('!I', _recv_exact(sock, 4))[0]
    if not 0 < size <= _LIMIT:
        raise BridgeError('invalid_message')
    try:
        return json.loads(_recv_exact(sock, size).decode('utf-8'), object_pairs_hook=_pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise BridgeError('invalid_message') from exc


def _send(sock, value):
    try:
        raw = json.dumps(value, separators=(',', ':'), allow_nan=False).encode('utf-8')
    except (TypeError, ValueError, RecursionError) as exc:
        raise BridgeError('invalid_message') from exc
    if not 0 < len(raw) <= _LIMIT:
        raise BridgeError('invalid_message')
    sock.sendall(struct.pack('!I', len(raw)) + raw)


def _config(value, *, empty=False):
    if type(value) is not dict or (not value and not empty) or not set(value) <= _AXES.keys():
        raise BridgeError('invalid_controls')
    for name, number in value.items():
        lo, hi = _AXES[name]
        if type(number) is not int or not lo <= number <= hi:
            raise BridgeError('invalid_controls')
    return dict(value)


def _space(value):
    if type(value) is not dict or not set(value) <= _AXES.keys():
        raise BridgeError('invalid_space')
    result = {}
    for key, values in value.items():
        if type(values) is not list or not 1 <= len(values) <= 17:
            raise BridgeError('invalid_space')
        for v in values:
            _config({key: v})
        if len(set(values)) != len(values):
            raise BridgeError('invalid_space')
        result[key] = list(values)
    return result


def _timeout(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 300:
        raise BridgeError('invalid_timeout')
    return value


def _evidence(value, config, baseline):
    if (type(value) is not dict or set(value) != {'verified', 'applied', 'restored', 'tx_digest'}
            or value['verified'] is not True or _config(value['applied']) != config
            or _config(value['restored']) != baseline
            or type(value['tx_digest']) is not str or len(value['tx_digest']) != 64
            or any(c not in '0123456789abcdef' for c in value['tx_digest'])):
        raise BridgeError('unverified_restore')
    return {'verified': True, 'applied': dict(config), 'restored': dict(baseline),
            'tx_digest': value['tx_digest']}


class HostBridge:
    """Unprivileged client; requires a pre-provisioned root-owned service."""
    def __init__(self):
        self._sock = None
        self._space = None
        self._active = None
        self._lock = threading.RLock()

    def _request(self, message):
        if not self._lock.acquire(blocking=False):
            raise BridgeError('concurrent_call')
        try:
            if self._sock is None:
                raise BridgeError('not_running')
            _send(self._sock, message)
            reply = _recv(self._sock)
            if type(reply) is not dict or set(reply) != {'ok', 'value'} or reply['ok'] is not True:
                raise BridgeError('service_refused')
            return reply['value']
        except (OSError, ValueError) as exc:
            raise BridgeError('service_unavailable') from exc
        finally:
            self._lock.release()

    @contextlib.contextmanager
    def run(self):
        if not self._lock.acquire(blocking=False):
            raise BridgeError('concurrent_call')
        if self._sock is not None:
            self._lock.release()
            raise BridgeError('already_running')
        sock = None
        try:
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(10)
                sock.connect(_PATH)
                if _uid(sock) != 0:
                    raise BridgeError('untrusted_service')
            except OSError as exc:
                raise BridgeError('service_unavailable') from exc
            self._sock = sock
            if self._request({'op': 'begin'}) is not True:
                raise BridgeError('service_refused')
            yield self
            if self._active is not None:
                raise BridgeError('arm_active')
            if self._request({'op': 'end'}) is not True:
                raise BridgeError('cleanup_unverified')
        finally:
            self._sock = None
            self._space = None
            self._active = None
            if sock is not None:
                sock.close()
            self._lock.release()

    def space(self):
        if self._active is not None:
            raise BridgeError('arm_active')
        self._space = _space(self._request({'op': 'space'}))
        return {k: list(v) for k, v in self._space.items()}

    def start_arm(self, config, timeout_s):
        config = _config(config)
        _timeout(timeout_s)
        if self._active is not None or self._space is None:
            raise BridgeError('invalid_state')
        if any(k not in self._space or v not in self._space[k] for k, v in config.items()):
            raise BridgeError('invalid_controls')
        token = self._request({'op': 'start', 'config': config, 'timeout_s': timeout_s})
        if type(token) is not str or len(token) != 64 or any(c not in '0123456789abcdef' for c in token):
            raise BridgeError('invalid_receipt')
        self._active = (token, config, {k: self._space[k][0] for k in config})
        return token

    def finish_arm(self, receipt):
        if self._active is None or type(receipt) is not str or receipt != self._active[0]:
            raise BridgeError('invalid_receipt')
        _, config, baseline = self._active
        result = _evidence(self._request({'op': 'finish', 'receipt': receipt}), config, baseline)
        self._active = None
        self._space = None
        return result


def handle_one(sock, controller, authorized_uid, *, _defer_end=False):
    """Serve one accepted socket using a trusted, already configured controller.

    Caller supplies the server-side policy UID; neither it nor controller is
    derived from client input. The controller must independently recover on
    process death and timeout. This function never accepts a listening address.
    """
    if type(authorized_uid) is not int or authorized_uid < 0 or _uid(sock) != authorized_uid:
        sock.close()
        raise BridgeError('unauthorized')
    if not _SERVER_LOCK.acquire(blocking=False):
        sock.close()
        raise BridgeError('busy')
    ctx = None
    begun = False
    active = None
    choices = None
    try:
        sock.settimeout(310)
        while True:
            msg = _recv(sock)
            if type(msg) is not dict or type(msg.get('op')) is not str:
                raise BridgeError('invalid_message')
            op = msg['op']
            if op == 'begin' and set(msg) == {'op'} and not begun:
                ctx = controller.run()
                ctx.__enter__()
                begun = True
                value = True
            elif op == 'space' and set(msg) == {'op'} and begun and active is None:
                choices = _space(controller.space())
                value = choices
            elif op == 'start' and set(msg) == {'op', 'config', 'timeout_s'} and begun and active is None and choices is not None:
                config = _config(msg['config'])
                _timeout(msg['timeout_s'])
                if any(k not in choices or v not in choices[k] for k, v in config.items()):
                    raise BridgeError('invalid_controls')
                baseline = {k: choices[k][0] for k in config}
                internal = controller.start_arm(config, msg['timeout_s'])
                token = secrets.token_hex(32)
                active = (token, internal, config, baseline)
                value = token
            elif op == 'finish' and set(msg) == {'op', 'receipt'} and begun and active is not None:
                token, internal, config, baseline = active
                if type(msg['receipt']) is not str or not secrets.compare_digest(msg['receipt'], token):
                    raise BridgeError('invalid_receipt')
                value = _evidence(controller.finish_arm(internal), config, baseline)
                active = None
                choices = None
            elif op == 'end' and set(msg) == {'op'} and begun and active is None:
                closing, ctx = ctx, None
                begun = False
                closing.__exit__(None, None, None)
                if not _defer_end:
                    _send(sock, {'ok': True, 'value': True})
                    return
                return True
            else:
                raise BridgeError('invalid_state')
            _send(sock, {'ok': True, 'value': value})
    except Exception:
        # Never expose privileged errors or untrusted strings to the client.
        try:
            _send(sock, {'ok': False, 'value': None})
        except Exception:
            pass
    finally:
        try:
            if ctx is not None and begun:
                ctx.__exit__(None, None, None)
        finally:
            sock.close()
            _SERVER_LOCK.release()
