"""Trusted monotonic spans, all-case accounting, and closed aggregate projections."""

from dataclasses import dataclass, field
from fractions import Fraction

from .oracles import Check, DEADLINE_NS, LANES, VARIANTS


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
            # Legacy spans with billed retries represented one initial turn.
            # Without retry time every call is an ordinary turn.
            turns = min(1, self.calls) if self.retries_ns else self.calls
            object.__setattr__(self, 'turns', turns)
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
        'vu_per_min_ratio': _ratio(60_000_000_000 * success, occupied),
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


def comparison(split, direct, fresh):
    a, b = (Fraction(*m['vu_per_min_ratio']) for m in (direct, fresh))
    delta = b - a
    return {
        'schema': 'lab/useful-work/1.0.0', 'family': split,
        'evidence': 'simulated', 'transport': 'scripted_local',
        'selection': {LANES[0]: 'prescribed', LANES[1]: 'unknown'},
        'blind_model_selection': None, 'device_evidence': None,
        'live_measurements': {LANES[0]: None, LANES[1]: None},
        'modalities': {'text': 'synthetic', 'raster': 'synthetic', 'audio': 'synthetic',
                       'video': 'unsupported', 'native_support': None},
        LANES[0]: direct, LANES[1]: fresh,
        'fresh_minus_direct_vu_per_min_ratio': [delta.numerator, delta.denominator],
    }
