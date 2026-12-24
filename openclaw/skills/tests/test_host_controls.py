"""Host controller contract tests using only a fake kernel and supervisor."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
import host_controls as host


class Backend:
    def __init__(self):
        self.values = {'vm_swappiness': 60, 'sched_autogroup_enabled': 1}
        self.writes = []
        self.fail = None

    def read(self, name):
        if name not in self.values:
            raise FileNotFoundError(name)
        return self.values[name]

    def write(self, name, value):
        self.writes.append((name, value))
        if self.fail == (name, value):
            raise OSError('fake failure')
        self.values[name] = value


class Supervisor:
    def __init__(self):
        self.phases = []
        self.ended = 0
        self.registered = set()
        self.denied = set()

    def begin(self):
        return object()

    def recovery_lease(self, transaction_id):
        return object()

    def attest(self, lease, phase):
        self.phases.append(phase)
        return phase not in self.denied

    def register(self, lease, transaction_id, timeout_s):
        self.registered.add(transaction_id)
        return True

    def disarm(self, lease, transaction_id):
        self.registered.discard(transaction_id)
        return True

    def end(self, lease):
        self.ended += 1


class HostControls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.backend = Backend()
        self.supervisor = Supervisor()
        self.policy = {'vm_swappiness': [20, 60], 'sched_autogroup_enabled': [0, 1]}
        self.controller = host.Controller(self.backend, self.supervisor, self.tmp.name, self.policy)

    def test_space_drift_is_rejected_before_journal_or_writes(self):
        with self.controller.run():
            offered = self.controller.space()
            offered['vm_swappiness'][0] = 15  # Caller cannot change the stored baseline.
            self.backend.values['vm_swappiness'] = 20
            for _ in range(2):
                with self.assertRaisesRegex(host.Hold, 'control_drift'):
                    self.controller.start_arm({'vm_swappiness': 60}, 1)
            self.assertEqual(self.backend.writes, [])
            self.assertFalse(self.supervisor.registered)
            self.assertFalse((Path(self.tmp.name) / 'transaction.json').exists())
            # Refreshing the offered space establishes a new baseline.
            self.controller.space()
            receipt = self.controller.start_arm({'vm_swappiness': 60}, 1)
            self.controller.finish_arm(receipt)
            # Direct calls still work without an intervening space().
            receipt = self.controller.start_arm({'vm_swappiness': 60}, 1)
            self.controller.finish_arm(receipt)

    def test_space_omitted_axis_is_not_a_baseline(self):
        del self.backend.values['sched_autogroup_enabled']
        with self.controller.run():
            self.controller.space()
            self.backend.values['sched_autogroup_enabled'] = 1
            with self.assertRaisesRegex(host.Hold, 'control_drift'):
                self.controller.start_arm({'sched_autogroup_enabled': 0}, 1)
            self.assertEqual(self.backend.writes, [])

    def test_private_owned_directory_and_lock_are_required(self):
        directory = Path(self.tmp.name)
        directory.chmod(0o750)
        with self.assertRaises(host.Hold):
            with self.controller.run():
                pass
        directory.chmod(0o700)
        with patch.object(host.os, 'geteuid', return_value=os.geteuid() + 1):
            with self.assertRaises(host.Hold):
                with self.controller.run():
                    pass
        link = directory.parent / (directory.name + '-link')
        link.symlink_to(directory, target_is_directory=True)
        self.addCleanup(link.unlink, missing_ok=True)
        linked = host.Controller(self.backend, self.supervisor, link, self.policy)
        with self.assertRaises(OSError):
            with linked.run():
                pass
        lock = directory / 'lock'
        lock.write_bytes(b'')
        lock.chmod(0o644)
        with self.assertRaises(host.Hold):
            with self.controller.run():
                pass
        lock.chmod(0o600)
        hardlink = directory / 'other-link'
        os.link(lock, hardlink)
        with self.assertRaises(host.Hold):
            with self.controller.run():
                pass
        hardlink.unlink()
        lock.unlink()
        lock.symlink_to('missing')
        with self.assertRaises(OSError):
            with self.controller.run():
                pass

    def test_lock_and_journal_owner_and_type_checks(self):
        directory = Path(self.tmp.name)
        lock = directory / 'lock'
        lock.write_bytes(b'')
        lock.chmod(0o600)
        original_fstat = os.fstat
        def foreign_file(fd):
            result = original_fstat(fd)
            if host.stat.S_ISREG(result.st_mode):
                fields = list(result)
                fields[4] = os.geteuid() + 1
                return os.stat_result(fields)
            return result
        with patch.object(host.os, 'fstat', side_effect=foreign_file):
            with self.assertRaisesRegex(host.Hold, 'insecure_state_file'):
                with self.controller.run():
                    pass
        lock.unlink()
        os.mkfifo(lock, 0o600)
        with self.assertRaisesRegex(host.Hold, 'insecure_state_file'):
            with self.controller.run():
                pass
        lock.unlink()
        journal = directory / 'transaction.json'
        os.mkfifo(journal, 0o600)
        with self.assertRaisesRegex(host.Hold, 'insecure_state_file'):
            self.controller.recover()
        self.assertEqual(self.backend.writes, [])

    def test_insecure_journal_is_never_read_or_recovered(self):
        journal = Path(self.tmp.name) / 'transaction.json'
        journal.write_text('{}')
        journal.chmod(0o644)
        with self.assertRaisesRegex(host.Hold, 'insecure_state_file'):
            self.controller.recover()
        journal.chmod(0o600)
        link = journal.with_name('extra-link')
        os.link(journal, link)
        with self.assertRaisesRegex(host.Hold, 'insecure_state_file'):
            self.controller.recover()
        link.unlink()
        journal.unlink()
        journal.symlink_to('missing')
        with self.assertRaises(OSError):
            self.controller.recover()
        with self.assertRaises(host.Hold):
            with self.controller.run():
                pass
        self.assertEqual(self.backend.writes, [])

    def test_recover_rejects_valid_looking_corruption_and_out_of_policy_target(self):
        journal = Path(self.tmp.name) / 'transaction.json'
        record = dict(version=1, id='a' * 32, enrollment=None, original={'vm_swappiness': 60},
                      target={'vm_swappiness': 20})
        for raw, observed in ((host._journal(record).replace(b':60}', b':50}'), 20),
                              (host._journal(dict(record, target={'vm_swappiness': 25})), 25)):
            journal.write_bytes(raw)
            journal.chmod(0o600)
            self.backend.values['vm_swappiness'] = observed
            with self.assertRaisesRegex(host.Hold, 'invalid_journal'):
                self.controller.recover()
            self.assertEqual(journal.read_bytes(), raw)
            self.assertEqual(self.backend.writes, [])

    def test_recovery_rejects_other_enrollment_without_writes(self):
        for bad in ('A' * 64, '0' * 63, 'g' * 64, 1):
            with self.assertRaises(ValueError):
                host.Controller(self.backend, self.supervisor, self.tmp.name, self.policy, enrollment=bad)
        enrolled = host.Controller(self.backend, self.supervisor, self.tmp.name, self.policy,
                                   enrollment='a' * 64)
        self.backend.fail = ('vm_swappiness', 60)
        with self.assertRaises(OSError):
            with enrolled.run():
                enrolled.start_arm({'vm_swappiness': 20}, 1)
        journal = json.loads((Path(self.tmp.name) / 'transaction.json').read_bytes())
        self.assertEqual(journal['enrollment'], 'a' * 64)
        writes = list(self.backend.writes)
        self.backend.fail = None
        for enrollment in (None, 'b' * 64):
            other = host.Controller(self.backend, self.supervisor, self.tmp.name, self.policy,
                                    enrollment=enrollment)
            with self.assertRaisesRegex(host.Hold, 'invalid_journal'):
                other.recover()
            self.assertEqual(self.backend.writes, writes)
            self.assertTrue(self.supervisor.registered)
        same = host.Controller(self.backend, self.supervisor, self.tmp.name, self.policy,
                               enrollment='a' * 64)
        self.assertTrue(same.recover()['verified'])
        self.assertEqual(self.backend.values['vm_swappiness'], 60)

    def test_apply_readback_restore_and_evidence(self):
        with self.controller.run():
            self.assertEqual(self.controller.space()['vm_swappiness'], [60, 20])
            receipt = self.controller.start_arm({'vm_swappiness': 20, 'sched_autogroup_enabled': 0}, 1)
            self.assertEqual(self.backend.values, {'vm_swappiness': 20, 'sched_autogroup_enabled': 0})
            result = self.controller.finish_arm(receipt)
            self.assertEqual(result['applied'], {'vm_swappiness': 20, 'sched_autogroup_enabled': 0})
            self.assertEqual(result['restored'], {'vm_swappiness': 60, 'sched_autogroup_enabled': 1})
            self.assertTrue(result['verified'])
            self.assertEqual(len(result['tx_digest']), 64)
            json.dumps(result)
        self.assertEqual(self.supervisor.ended, 1)
        self.assertFalse(self.supervisor.registered)
        self.assertFalse((Path(self.tmp.name) / 'transaction.json').exists())

    def test_unavailable_axis_and_bad_inputs(self):
        del self.backend.values['sched_autogroup_enabled']
        with self.controller.run():
            self.assertEqual(set(self.controller.space()), {'vm_swappiness'})
            for config in ({'vm_swappiness': True}, {'vm_swappiness': 199}, {'anything': 1}, {}):
                with self.assertRaises(ValueError):
                    self.controller.start_arm(config, 1)
            with self.assertRaises(ValueError):
                self.controller.start_arm({'vm_swappiness': 20}, float('nan'))
        self.assertEqual(self.backend.writes, [])

    def test_failure_holds_watchdog_and_recovery_is_idempotent(self):
        self.backend.fail = ('vm_swappiness', 60)
        with self.assertRaises(OSError):
            with self.controller.run():
                self.controller.start_arm({'vm_swappiness': 20}, 1)
        self.assertEqual(self.supervisor.ended, 0)
        self.assertTrue(self.supervisor.registered)
        with self.assertRaises(host.Hold):
            with self.controller.run():
                pass
        self.backend.fail = None
        recovered = self.controller.recover()
        self.assertTrue(recovered['recovered'])
        self.assertEqual(self.backend.values['vm_swappiness'], 60)
        self.assertEqual(self.controller.recover(), {'recovered': False, 'verified': True})

    def test_drift_never_overwritten_and_lease_retained(self):
        with self.assertRaises(host.Hold):
            with self.controller.run():
                self.controller.start_arm({'vm_swappiness': 20}, 1)
                self.backend.values['vm_swappiness'] = 15
        writes = list(self.backend.writes)
        with self.assertRaises(host.Hold):
            self.controller.recover()
        self.assertEqual(self.backend.writes, writes)
        self.assertEqual(self.supervisor.ended, 0)

    def test_interruption_restores_and_lock_excludes_other_controller(self):
        other = host.Controller(self.backend, self.supervisor, self.tmp.name, self.policy)
        with self.assertRaises(KeyboardInterrupt):
            with self.controller.run():
                with self.assertRaises(host.Hold):
                    with other.run():
                        pass
                self.controller.start_arm({'vm_swappiness': 20}, 1)
                raise KeyboardInterrupt()
        self.assertEqual(self.backend.values['vm_swappiness'], 60)

    def test_partial_apply_is_recovered_after_restart(self):
        self.backend.fail = ('vm_swappiness', 20)
        with self.assertRaises(host.Hold):
            with self.controller.run():
                # Sorted order applies autogroup first; second write fails.
                self.controller.start_arm({'vm_swappiness': 20, 'sched_autogroup_enabled': 0}, 1)
        self.assertEqual(self.backend.values['sched_autogroup_enabled'], 0)
        self.backend.fail = None
        restarted = host.Controller(self.backend, self.supervisor, self.tmp.name, self.policy)
        self.assertTrue(restarted.recover()['verified'])
        self.assertEqual(self.backend.values, {'vm_swappiness': 60, 'sched_autogroup_enabled': 1})

    def test_corrupt_journal_holds_without_writes(self):
        (Path(self.tmp.name) / 'transaction.json').write_bytes(b'{')
        with self.assertRaises(host.Hold):
            self.controller.recover()
        self.assertEqual(self.backend.writes, [])
        self.assertTrue((Path(self.tmp.name) / 'transaction.json').exists())

    def test_lost_admission_stops_writes_and_retains_recovery(self):
        with self.assertRaises(host.Hold):
            with self.controller.run():
                self.controller.start_arm({'vm_swappiness': 20}, 1)
                self.supervisor.denied.add('restore')
        self.assertEqual(self.backend.writes, [('vm_swappiness', 20)])
        self.assertEqual(self.supervisor.ended, 0)
        self.supervisor.denied.clear()
        self.assertTrue(self.controller.recover()['verified'])


if __name__ == '__main__':
    unittest.main()
