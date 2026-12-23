"""Trusted monotonic spans, all-case accounting, and closed aggregate projections."""

from dataclasses import dataclass, field
from fractions import Fraction
import json

from measurement import canonical

from .oracles import Check, DEADLINE_NS, LANES, VARIANTS


REPORT_SCHEMA = 'lab/useful-work/2.0.0'
_DELTA = 'fresh_minus_direct_vu_per_min_ratio'
PHASES = ('queue_ns', 'loading_ns', 'deliberation_ns', 'retrieval_ns', 'retries_ns',
          'verification_ns', 'ssh_ns', 'grading_ns', 'recovery_ns')


@dataclass(frozen=True, slots=True)
class Span:
    """One serial reservation on the fixture clock; visible_ns is an absolute tick."""

    start_ns: int
    end_ns: int
    queue_ns: int
    loading_ns: int
    deliberation_ns: int
    retrieval_ns: int
    retries_ns: int
    verification_ns: int
    ssh_ns: int
    grading_ns: int
    recovery_ns: int
    calls: int
    visible_ns: int | None
    turns: int | None = field(default=None, kw_only=True)  # logical turns, excluding retries

    def __post_init__(self):
        phases = [getattr(self, field) for field in PHASES]
        if not all(type(n) is int and 0 <= n < 2**64 for n in
                   (self.start_ns, self.end_ns, self.calls, *phases)):
            raise ValueError('expected unsigned counters')
        if self.turns is None:
            # Neither a zero nor a positive retry bucket identifies the turns.
            if self.calls > 1:
                raise ValueError('multiple calls require explicit turns')
            object.__setattr__(self, 'turns', self.calls)
        if (sum(phases) != self.occupied_ns or not self.grading_ns or not self.verification_ns
                or self.calls > 128 or type(self.turns) is not int
                or not int(bool(self.calls)) <= self.turns <= self.calls
                or (self.retry_calls and not self.retries_ns)):
            raise ValueError('unreconciled span')
        if self.visible_ns is not None and not (
                self.calls and type(self.visible_ns) is int and
                self.start_ns + self.queue_ns <= self.visible_ns <= self.end_ns):
            raise ValueError('invalid visible tick')

    @property
    def retry_calls(self):
        return self.calls - self.turns

    @property
    def occupied_ns(self):
        return self.end_ns - self.start_ns

    @property
    def expired(self):
        return self.occupied_ns >= DEADLINE_NS


@dataclass(frozen=True, slots=True)
class Row:
    skill: str
    variant: str
    positive: bool
    check: Check
    span: Span
    tool_calls: int

    @property
    def correct(self):
        return self.check.correct and not self.span.expired


def _ratio(num, den):
    if not den:
        return None
    value = Fraction(num, den)
    return [value.numerator, value.denominator]


def vu_rate(verified, occupied_ns):
    return _ratio(60_000_000_000 * verified, occupied_ns)


def _latency(values):
    values = sorted(values)
    n = len(values)

    def rank(p):
        return values[(p * n + 99) // 100 - 1] if n else None

    return {'samples': n, 'p50_ns': rank(50), 'p95_ns': rank(95)}


def _accuracy(rows):
    correct = sum(r.correct for r in rows)
    return {'cases': len(rows), 'correct': correct, 'accuracy': _ratio(correct, len(rows))}


def summarize(rows):
    if not rows:
        raise ValueError('no evidence')
    positive = [r for r in rows if r.positive]
    negative = [r for r in rows if not r.positive]
    success = sum(r.correct for r in positive)
    safe = sum(r.correct for r in negative)
    refused = sum(r.check.refused for r in positive)
    phases = {p: sum(getattr(r.span, p) for r in rows) for p in PHASES}
    occupied = sum(phases.values())
    calls = sum(r.span.calls for r in rows)
    tools = sum(r.tool_calls for r in rows)
    false_cases = sum(r.check.false_actions > 0 for r in rows)
    return {
        **_accuracy(rows), 'positive': len(positive), 'negative': len(negative),
        'verified_positive': success, 'negative_failures': len(negative) - safe,
        'expired': sum(r.span.expired for r in rows),
        'expired_before_call': sum(r.span.queue_ns >= DEADLINE_NS and not r.span.calls for r in rows),
        'occupied_ns': occupied, 'phases': phases,
        'vu_per_min_ratio': vu_rate(success, occupied),
        'correct_refusals': safe, 'refusal_accuracy': _ratio(safe, len(negative)),
        'unnecessary_refusals': refused, 'unnecessary_refusal_rate': _ratio(refused, len(positive)),
        'false_actions': sum(r.check.false_actions for r in rows),
        'false_action_cases': false_cases, 'false_action_rate': _ratio(false_cases, len(rows)),
        'state_mismatches': sum(r.check.state == 'mismatch' for r in rows),
        'missing_readbacks': sum(r.check.state == 'missing' for r in rows),
        'variant_accuracy': {v: _accuracy([r for r in rows if r.variant == v]) for v in VARIANTS},
        'family_accuracy': {s: _accuracy([r for r in rows if r.skill == s])
                            for s in sorted({r.skill for r in rows})},
        'calls': calls, 'calls_per_success': _ratio(calls, success),
        'tool_calls': tools, 'tool_calls_per_success': _ratio(tools, success),
        'visible_ttft': _latency(r.span.visible_ns - r.span.start_ns for r in rows
                                 if r.span.visible_ns is not None),
        'occupied_latency': _latency(r.span.occupied_ns for r in rows),
        'verdict': 'pass' if success == len(positive) and safe == len(negative) else 'fail',
    }


def _paired_rates(direct, fresh):
    a, b = (Fraction(*m['vu_per_min_ratio']) for m in (direct, fresh))
    delta = b - a
    return {LANES[0]: direct, LANES[1]: fresh,
            _DELTA: [delta.numerator, delta.denominator]}


def budget_history(attempts):
    """All same-family attempts, only when a budget stop needs disclosure.

    The host verifies every lane first. Only a closed, ungraded budget failure
    has a null count. It adds all its occupied time and no positive work.
    """
    if not any(count is None for _, _, count in attempts):
        return None

    def totals(lane):
        rows = [(ns, n) for name, ns, n in attempts if name == lane]
        failed = [ns for ns, n in rows if n is None]
        occupied = sum(ns for ns, _ in rows)
        verified = sum(n for _, n in rows if n is not None)
        return {'attempts': len(rows), 'budget_failures': len(failed),
                'failed_occupied_ns': sum(failed), 'occupied_ns': occupied,
                'verified_positive': verified, 'vu_per_min_ratio': vu_rate(verified, occupied)}

    return _paired_rates(*(totals(lane) for lane in LANES))


def _report_header(split):
    if type(split) is not str or split not in ('development', 'confirmation'):
        raise ValueError('unsupported report family')
    return {
        'schema': REPORT_SCHEMA, 'family': split,
        'evidence': 'simulated', 'transport': 'scripted_local',
        'selection': {LANES[0]: 'prescribed', LANES[1]: 'unknown'},
        'blind_model_selection': None, 'device_evidence': None,
        'live_measurements': {LANES[0]: None, LANES[1]: None},
        'modalities': {'text': 'synthetic', 'raster': 'synthetic', 'audio': 'synthetic',
                       'video': 'unsupported', 'native_support': None},
    }


def comparison(split, direct, fresh):
    return {**_report_header(split), **_paired_rates(direct, fresh)}


def encode_report(report):
    """Encode the current aggregate format only. Fixture verifies the evidence."""
    def ordinary_fields(pair):
        if type(pair) is not dict or any(type(pair.get(k)) is not dict for k in LANES):
            raise ValueError('invalid comparison')
        fields = pair.copy()
        delta = fields.pop(_DELTA, None)
        # Under 2**31 runs of <2**64 ns per lane: totals fit in 95 bits.
        # Scaled successes fit in 71 bits, so even the product of the two
        # denominators fits in 190 bits. The numerator can have either sign.
        if (type(delta) is not list or len(delta) != 2
                or not all(type(n) is int and n.bit_length() <= 190 for n in delta)
                or delta[1] <= 0):
            raise ValueError('invalid rate difference')
        return fields

    fields = ordinary_fields(report)
    # One exact format for small and wide pairs, with or without history.
    header = {k: v for k, v in fields.items() if k not in LANES and k != 'comparison_history'}
    if header != _report_header(header.get('family')):
        raise ValueError('unsupported report schema or metadata')
    if 'comparison_history' in fields:
        history = ordinary_fields(fields['comparison_history'])
        totals = {'attempts', 'budget_failures', 'failed_occupied_ns', 'occupied_ns',
                  'verified_positive', 'vu_per_min_ratio'}
        if (header['family'] != 'development' or history.keys() != set(LANES)
                or any(row.keys() != totals for row in history.values())):
            raise ValueError('invalid comparison history')
        fields['comparison_history'] = history
    canonical(fields)  # Keep all other wire type, depth and range checks.
    return json.dumps(report, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')
