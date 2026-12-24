"""Exercise the installed host-control CLI with an isolated, fake bridge."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SKILL = Path(__file__).resolve().parents[1] / 'device-lab'

# This replaces HostBridge in the disposable skill copy and makes even accidental
# calls to the original bridge's socket constructor fail before connecting.
FAKE_BRIDGE = b'''
import os as _fake_os
import hashlib as _fake_hashlib
from pathlib import Path as _FakePath

def _no_socket(*args, **kwargs):
    raise AssertionError('real sockets forbidden in installed test')
socket.socket = _no_socket

class HostBridge:
    def __init__(self):
        self.counter = 0
        self.active = None

    @contextlib.contextmanager
    def run(self):
        _FakePath('fake-host-lease').write_text('opened')
        yield self
        if _fake_os.environ.get('HOST_TEST_FAIL') == 'end':
            raise BridgeError('cleanup_unverified')
        if self.active is not None:
            raise BridgeError('arm_active')

    def space(self):
        return {'vm_swappiness': [60, 20]}

    def start_arm(self, config, timeout_s):
        if self.active is not None:
            raise BridgeError('arm_active')
        self.counter += 1
        receipt = _fake_hashlib.sha256(str(self.counter).encode()).hexdigest()
        self.active = (receipt, dict(config))
        return receipt

    def finish_arm(self, receipt):
        if self.active is None or receipt != self.active[0]:
            raise BridgeError('invalid_receipt')
        if _fake_os.environ.get('HOST_TEST_FAIL') == 'finish':
            raise BridgeError('unverified_restore')
        _, config = self.active
        self.active = None
        return {'verified': True, 'applied': config, 'restored': {'vm_swappiness': 60},
                'tx_digest': _fake_hashlib.sha256(('tx-' + receipt).encode()).hexdigest()}
'''


def rechain(records):
    prior = '0' * 64
    lines = []
    for seq, record in enumerate(records):
        body = {'seq': seq, 'prior': prior, 'kind': record['kind'], 'data': record['data']}
        wire = json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')
        prior = sha256(wire).hexdigest()
        lines.append(json.dumps({**body, 'sha256': prior}, sort_keys=True,
                                separators=(',', ':'), ensure_ascii=True).encode('ascii') + b'\n')
    return b''.join(lines)


class InstalledHostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.skill = cls.root / 'private skill'
        shutil.copytree(SKILL, cls.skill)
        cls.script = cls.skill / 'scripts' / 'tune.py'
        bridge = cls.script.with_name('host_bridge.py')
        bridge.write_bytes(bridge.read_bytes() + FAKE_BRIDGE)

    def setUp(self):
        (self.root / 'fake-host-lease').unlink(missing_ok=True)

    def invoke(self, *args, data=b'', code=0, fail=''):
        result = subprocess.run([sys.executable, '-IB', str(self.script), *args],
                                input=data, cwd=self.root, capture_output=True, timeout=45,
                                env={'HOME': str(self.root), 'PATH': '/usr/bin:/bin',
                                     'HOST_TEST_FAIL': fail})
        self.assertEqual(result.returncode, code, result.stderr or result.stdout[-1200:])
        return result.stdout

    def test_plan_is_offline_and_baseline_refused(self):
        plan = json.loads(self.invoke('plan', '--host-controls', '--axes', 'vm_swappiness'))
        self.assertIsInstance(plan['plan'], dict)
        self.assertFalse((self.root / 'fake-host-lease').exists())
        self.invoke('baseline', '--host-controls', code=2)
        self.assertFalse((self.root / 'fake-host-lease').exists())

    def test_run_verify_and_forged_restoration(self):
        raw = self.invoke('run', '--host-controls', '--axes', 'vm_swappiness',
                          '--trials', '1', '--seconds', '30')
        self.assertTrue((self.root / 'fake-host-lease').exists())
        replay = json.loads(self.invoke('verify', data=raw))
        self.assertEqual(replay['status'], 'replayed')
        records = [json.loads(line) for line in raw.splitlines()]
        restoration = next(record for record in records
                           if record['kind'] == 'host_restore' or
                           (record['kind'] == 'event' and record['data'].get('kind') == 'host_restore'))
        restoration['data']['restored']['vm_swappiness'] = 20
        self.invoke('verify', data=rechain(records), code=2)

    def test_finish_and_end_failure_withhold_outcome(self):
        for failure in ('finish', 'end'):
            with self.subTest(failure=failure):
                raw = self.invoke('run', '--host-controls', '--axes', 'vm_swappiness',
                                  '--trials', '1', '--seconds', '30', code=3, fail=failure)
                records = [json.loads(line) for line in raw.splitlines()]
                self.assertNotIn('outcome', [record['kind'] for record in records])
                replay = json.loads(self.invoke('verify', data=raw, code=3))
                self.assertIsNone(replay['recommendation'])


if __name__ == '__main__':
    unittest.main()
