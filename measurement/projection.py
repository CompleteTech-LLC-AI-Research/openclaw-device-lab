"""Allowlist projection. Never serialize an event, context, proof or user string."""

from dataclasses import dataclass
from fractions import Fraction
import re

from .schema import PLAN, SHA, canonical, digest, require


_SCOPE = ('release_id', 'build_id', 'plan_id', 'plan_digest', 'registry_id')


@dataclass(frozen=True, slots=True)
class Review:
    """Trusted host input, NOT deserialized from journal events or model arguments.

    Only the independent verifier can supply a current, checked approval snapshot.
    This package does not authenticate signatures or produce such snapshots.
    """

    tip: str
    release_id: str
    build_id: str
    plan_id: str
    plan_digest: str
    registry_id: str
    confirmations: frozenset[str]
    revoked: frozenset[str]

    def __post_init__(self):
        require(type(self.confirmations) is frozenset and type(self.revoked) is frozenset,
                'immutable review sets required')
        require(type(self.plan_id) is str and re.fullmatch(PLAN, self.plan_id), 'bad plan')
        for h in (self.tip, self.release_id, self.build_id, self.plan_digest,
                  self.registry_id, *self.confirmations, *self.revoked):
            require(type(h) is str and re.fullmatch(SHA, h), 'bad review commitment')
        require(self.release_id != self.build_id, 'release/build collision')


def _eligible(attempt, review, blocked):
    if blocked or review is None or attempt.stage != 'closed':
        return False
    c, data = attempt.context, attempt.data
    if any(c[key] != getattr(review, key) for key in _SCOPE):
        return False
    if attempt.confirmation_hash not in review.confirmations:
        return False
    after, grade = data['after'], data['grade']
    result = after['result']
    if not (after['origin'] == 'measured_here' and after['outcome'] == 'completed'
            and result and data['next_decision']['choice'] == 'retain'
            and data['authority']['status'] == 'granted'
            and data['restoration']['status'] == 'match' and 'recovery' not in data
            and data['confirmation']['status'] == 'confirmed'
            and grade['verdict'] == 'pass' and grade['verified_positive']
            and grade['negative_failures'] == 0 and grade['uncertainty']
            and result['readback'] and c['requested'] == data['action']['resolved']
            == result['observed']):
        return False
    r = result['resources']
    return (r['engine_ns'] is not None and r['operator_ns'] is not None
            and all(r[k] is not None and r[k] <= limit for k, limit in c['budget'].items()))


def _cohort(c, grade):
    # Do not compare different baselines, workloads, budgets or rubrics.
    fields = (*_SCOPE, 'lane', 'device_group', 'controller_sha256', 'environment_sha256',
              'model', 'inputs', 'seeds', 'budget')
    return digest({**{k: c[k] for k in fields}, 'rubric': grade['rubric']})


def _frontier(points):
    """Maximize exact verified units/minute and minimize peak bytes; retain ties."""
    keep = []
    for group in points.values():
        for index, rate, peak in group:
            if not any(r >= rate and p <= peak and (r > rate or p < peak)
                       for _, r, p in group):
                keep.append(index)
    return sorted(keep)


def render(history, tip, missing, review):
    require(review is None or type(review) is Review, 'expected trusted review snapshot')
    if history.realm != 'live' or review is None or review.tip != tip:
        review = None
    rows, points = [], {}
    for index, attempt in enumerate(history.attempts.values(), 1):
        d = attempt.data
        after, grade = d.get('after', {}), d.get('grade', {})
        resources = (after.get('result') or {}).get('resources', {})
        uncertainty = grade.get('uncertainty') or {}
        absent, revoked = bool(missing & attempt.raw), history.revoked(attempt)
        if review is not None:
            revoked |= not review.revoked.isdisjoint(attempt.raw | attempt.commitments)
        eligible = _eligible(attempt, review, absent or revoked)
        count, occupied = grade.get('verified_positive'), resources.get('occupied_ns')
        rate = None
        if count is not None and occupied is not None:
            rate = Fraction(60_000_000_000 * count, occupied)
        if eligible:
            group = _cohort(attempt.context, grade)
            points.setdefault(group, []).append((index, rate, resources['peak_bytes']))
        # Only closed enums, flags and numbers. Never spread nested private data here.
        rows.append({
            'ordinal': index, 'stage': attempt.stage, 'attempt_ns': attempt.elapsed_ns,
            'origin': after.get('origin', 'unknown'), 'outcome': after.get('outcome'),
            'decision': d.get('decision', {}).get('choice'), 'action_recorded': 'action' in d,
            'authority': d.get('authority', {}).get('status'),
            'restoration': d.get('restoration', {}).get('status'),
            'recovered_abort': 'recovery' in d, 'next_decision': d.get('next_decision', {}).get('choice'),
            'grade': grade.get('verdict'), 'corrections': attempt.corrections,
            'reported_confirmation': d.get('confirmation', {}).get('status'),
            'missing_raw': absent, 'revoked': revoked, 'eligible': eligible,
            'occupied_ns': occupied, 'peak_bytes': resources.get('peak_bytes'),
            'verified_positive': count, 'negative_failures': grade.get('negative_failures'),
            'samples': uncertainty.get('samples'), 'relative_ppm': uncertainty.get('relative_ppm'),
            'vu_per_min_ratio': None if rate is None else [rate.numerator, rate.denominator],
        })
    return canonical({'schema': 'lab/experiment-export/1.0.0', 'realm': history.realm,
                      'history': rows, 'confirmed_frontier': _frontier(points)}) + b'\n'
