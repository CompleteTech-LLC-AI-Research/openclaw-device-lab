"""Fixed Linux service entry. Never launch from an agent workspace."""
import fcntl
from functools import partial
import hashlib
import os
from pathlib import Path
import socket
import stat
import sys

# Only a separately installed immutable service closure may be imported.
_ROOT = Path('/opt/openclaw-device-lab/controller')
_STATE = Path('/var/lib/openclaw-device-lab')
_RUN = Path('/run/openclaw-device-lab')


def _controller(allowed, enrollment, supervisor):
    from host_controls import Controller, ProcBackend
    return Controller(ProcBackend(), supervisor, _STATE, allowed, enrollment=enrollment)


def _supervisor(authority):
    from host_supervisor import SupervisorService
    factory = partial(_controller, authority.allowed, hashlib.sha256(authority.raw).hexdigest())
    return SupervisorService(authority, factory, boot=authority.boot, peer=authority.peer,
                             allowed=authority.allowed)


def _run(authority, listener, create=_supervisor):
    from host_bridge import _uid
    from host_controls import Hold
    owner = create(authority)
    if owner.recover_pending().get('verified') is not True or authority.ready() is not True:
        raise Hold('startup_hold')
    listener.settimeout(1)
    while True:
        if authority.heartbeat() is not True:
            raise Hold('lost_authority')
        try:
            client, _ = listener.accept()
        except TimeoutError:
            continue
        with client:
            if _uid(client) != authority.peer:
                continue
            owner.serve_connection(client)
        owner = create(authority)
        if owner.recover_pending().get('verified') is not True:
            raise Hold('recovery_hold')


def _serve():
    from host_authority import Authority
    from host_bridge import _PATH
    from host_controls import Hold
    for path, mode in ((_RUN, 0o711), (_STATE, 0o700)):
        st = path.lstat()
        if st.st_uid != 0 or not stat.S_ISDIR(st.st_mode) or stat.S_IMODE(st.st_mode) != mode:
            raise Hold('untrusted_directory')
    authority = Authority.load()
    os.umask(0o077)
    # One listener and one controller worker. A busy server has no job queue.
    with open(_RUN / 'owner.lock', 'a', encoding='ascii') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            st = os.lstat(_PATH)
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISSOCK(st.st_mode) or st.st_uid != 0:
                raise Hold('unexpected_socket')
            os.unlink(_PATH)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(_PATH)
            try:
                os.chmod(_PATH, 0o660)
                listener.listen(0)
                _run(authority, listener)
            finally:
                os.unlink(_PATH)


if __name__ in ('__main__', '__mp_main__'):
    if (not sys.flags.isolated or not sys.flags.dont_write_bytecode or not sys.flags.no_site
            or sys.platform != 'linux' or os.geteuid() != 0 or len(sys.argv) != 1
            or Path(__file__) != _ROOT / 'host_service.py'):
        raise SystemExit(2)
    sys.path.insert(0, str(_ROOT))

if __name__ == '__main__':
    try:
        _serve()
    except Exception:
        # Never log an enrollment, journal, peer or policy.
        print('Device Lab host controller on hold. Check protected local state.', file=sys.stderr)
        sys.exit(3)
