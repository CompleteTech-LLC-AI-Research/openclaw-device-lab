"""Search/transaction boundary with an in-memory service and no host access."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'device-lab' / 'scripts'))
from core import Invalid
from host_bridge import BridgeError
from host_trials import Lane, requested, verify


class LaneTests(unittest.TestCase):
    def setUp(self):
        self.service = Mock()
        self.key = 'vm_swappiness'
        self.settings = {self.key: [60, 20]}
        self.service.space.return_value = self.settings
        self.service.start_arm.return_value = 'private'
        self.proof = dict(verified=True, applied={self.key: 20},
                          restored={self.key: 60}, tx_digest='d' * 64)
        self.service.finish_arm.return_value = self.proof
        self.config = {'engine': 'sparse', self.key: 20}
        self.send = Mock()
        self.lane = Lane(self.service, [self.key], True, self.send)

    def test_worker_never_sees_host_controls_or_receipt(self):
        def run(local, limit):
            self.assertEqual(local, {'engine': 'sparse'})
            self.assertTrue(0 < limit < 27)
            return dict(elapsed_ns=1, effective=local, restored=True)
        result = self.lane.measure(self.config, 30, run)
        self.assertEqual(result['effective'], self.config)
        self.assertGreater(result['elapsed_ns'], 1)
        self.send.assert_called_once_with('host_restore', self.proof)
        self.assertNotIn('private', str(self.send.call_args))
        with self.assertRaises(BridgeError):
            self.lane.measure(self.config, 30, run)
        self.assertTrue(self.lane.pending)

    def test_keyboard_interrupt_runs_verified_inverse(self):
        with self.assertRaises(KeyboardInterrupt):
            self.lane.measure(self.config, 30, Mock(side_effect=KeyboardInterrupt))
        self.service.finish_arm.assert_called_once_with('private')
        self.send.assert_called_once_with('host_restore', self.proof)
        self.assertTrue(self.lane.pending)

    def test_drift_and_low_time_block_before_start(self):
        for new, duration in (({self.key: [45, 20]}, 30), (self.settings, 3)):
            self.service.space.return_value = self.settings
            lane = Lane(self.service, [self.key], True, self.send)
            self.service.space.return_value = new
            with self.assertRaises(BridgeError):
                lane.measure(self.config, duration, Mock())
        self.service.start_arm.assert_not_called()

    def test_denied_setting_or_unknown_controls(self):
        with self.assertRaises(Invalid):
            requested(['engine'], True)
        with self.assertRaises(BridgeError):
            Lane(self.service, [self.key, 'sched_autogroup_enabled'], True, self.send)
        self.service.space.return_value = {'untrusted': [2, 3]}
        with self.assertRaises(BridgeError):
            Lane(self.service, [self.key], True, self.send)
        self.service.start_arm.assert_not_called()

    def test_negative_worker_result_is_preserved_with_receipt(self):
        run = Mock(return_value=dict(error='worker_failed', elapsed_ns=1, restored=True))
        result = self.lane.measure(self.config, 30, run)
        self.assertEqual(result['error'], 'worker_failed')
        self.assertTrue(result['restored'])
        self.assertFalse(self.lane.pending)
        self.send.assert_called_once_with('host_restore', self.proof)

    def test_drop_misorder_reuse_or_fabricate_any_receipt(self):
        header = {'host': {'state': 'enrolled', 'axes': [self.key]},
                  'plan': {'space': self.settings, 'base': {self.key: 60}}}
        events = [{'kind': 'before'}, {'kind': 'after', 'config': self.config,
                   'result': {'error': 'worker_failed', 'restored': True}}]
        verify(header, events, [(1, self.proof)])
        for variant in ([], [(0, self.proof)], [(1, dict(self.proof, verified=1))],
                        [(1, dict(self.proof, token='private'))],
                        [(1, dict(self.proof, applied={self.key: 60}))]):
            with self.assertRaises((Invalid, BridgeError)):
                verify(header, events, variant)
        with self.assertRaises(Invalid):
            verify(header, events * 2, [(1, self.proof), (3, deepcopy(self.proof))])


if __name__ == '__main__':
    unittest.main()
