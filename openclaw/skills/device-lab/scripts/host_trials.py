"""Bind a search arm to a lease, a verified transaction and its restoration."""
import time

from core import require
from host_bridge import BridgeError, _AXES, _config, _space, _evidence

AXES = frozenset(_AXES)
# The worker itself may need up to two seconds to reap an interrupted group.
_RESERVE = 3


def requested(axes, enabled):
    if not enabled:
        return []
    selection = AXES if axes is None else AXES.intersection(axes)
    require(selection, 'missing_host_axis')
    return sorted(selection)


class Lane:
    def __init__(self, service, axes, exact, send):
        self.service, self.send = service, send
        self.offered = _space(service.space())
        self.space = {key: self.offered[key] for key in axes if key in self.offered}
        if (not self.space or (exact and set(self.space) != set(axes))
                or not any(len(v) > 1 for v in self.space.values())):
            raise BridgeError('no_eligible_control')
        self.base = {key: values[0] for key, values in self.space.items()}
        self.seen = set()
        self.pending = False

    def measure(self, config, timeout_s, run):
        """Only local worker parameters cross into the model subprocess."""
        start = time.monotonic_ns()
        deadline = start + int(min(timeout_s, 300) * 1_000_000_000)
        remaining = lambda: (deadline - time.monotonic_ns()) / 1_000_000_000
        local = {key: value for key, value in config.items() if key not in AXES}
        controls = _config({key: value for key, value in config.items() if key in AXES})
        if (controls.keys() != self.base.keys() or self.pending
                or any(v not in self.space[key] for key, v in controls.items())):
            raise BridgeError('invalid_arm')
        self.pending = True
        if _space(self.service.space()) != self.offered:
            raise BridgeError('host_drift')
        budget = remaining()
        if budget <= _RESERVE:
            raise BridgeError('recovery_reserve')
        token = self.service.start_arm(controls, budget)
        try:
            duration = remaining() - _RESERVE
            if duration <= 0:
                raise BridgeError('recovery_reserve')
            result = run(local, duration)
        finally:
            # Run even on cancellation or an exception. A disconnect delegates
            # restoration to the enrolled service and leaves an incomplete log.
            receipt = _evidence(self.service.finish_arm(token), controls, self.base)
            if receipt['tx_digest'] in self.seen:
                raise BridgeError('duplicate_transaction')
            self.seen.add(receipt['tx_digest'])
            self.send('host_restore', receipt)
        end = time.monotonic_ns()
        if end >= deadline:
            raise BridgeError('late_restoration')
        if 'error' not in result:
            effective = result['effective']
            require(not AXES.intersection(effective), 'unexpected_worker_control')
            result = {**result, 'effective': {**effective, **receipt['applied']}}
        self.pending = False
        return {**result, 'elapsed_ns': end - start}


def verify(header, events, receipts):
    """Require a distinct readback between every before/after event pair."""
    plan = header['plan']
    keys = AXES.intersection(plan['space'])
    if not keys:
        require(header['host'] == {'state': 'off'} and not receipts, 'unexpected_host')
        return
    expected = {'state': 'enrolled', 'axes': sorted(keys)}
    require(header['host'] == expected, 'missing_host')
    base = _config({k: plan['base'][k] for k in keys})
    space = _space({k: plan['space'][k] for k in keys})
    require(all(base[k] == v[0] for k, v in space.items()), 'changed_baseline')
    justified = [(i, e) for i, e in enumerate(events)
                 if e['kind'] == 'after' and e.get('result') is not None]
    require(len(receipts) == len(justified), 'missing_receipt')
    seen = set()
    for (i, event), (position, proof) in zip(justified, receipts):
        require(i == position and events[i-1]['kind'] == 'before', 'receipt_order')
        controls = {key: event['config'][key] for key in keys}
        receipt = _evidence(proof, controls, base)
        tx = receipt['tx_digest']
        require(tx not in seen, 'duplicate_transaction')
        seen.add(tx)
