"""Private regression tests on public-safe inputs; no untrusted execution."""

from functools import cache
import json
import unittest

from measurement import canonical

from .demo import scripted
from .oracles import (LANES, MAX_ACTION, MAX_PROMPT, MAX_REPLY, cases, check)


@cache
def _development_cases():
    # Only immutable input bytes and frozen Case values; never cache packets or outcomes.
    return cases('development')


def select(skill, variant='base', positive=True):
    return next(c for c in _development_cases()
                if (c.skill, c.variant, c.positive) == (skill, variant, positive))


def evaluate(case, reply, actions=(), readback=(0, 0, 0)):
    return check(case, reply, actions, readback)


def observed(case, faults=False):
    observation = scripted(case.prompt(LANES[1]), 0, faults=faults)
    clock = observation.pop('span')
    return clock, evaluate(case, **observation)


class OracleTests(unittest.TestCase):
    def test_disjoint_packets_and_equivalent_lanes(self):
        seen = set()
        for split in ('development', 'confirmation'):
            suite = cases(split)
            self.assertEqual(len(suite), 16)
            for case in suite:
                direct, fresh = (case.prompt(lane) for lane in LANES)
                self.assertEqual(json.loads(direct)['arguments'], json.loads(fresh))
                self.assertNotIn('tool', json.loads(fresh))
                for packet in (direct, fresh):
                    self.assertIs(type(packet), bytes)
                    self.assertLessEqual(len(packet), MAX_PROMPT)
                    self.assertNotIn(packet, seen)
                    seen.add(packet)
                self.assertTrue(observed(case)[1].correct)
        with self.assertRaises(PermissionError):
            cases('sealed_final')
        with self.assertRaises(ValueError):
            suite[0].prompt('device')

    def test_program_full_domain_not_text_matching(self):
        case = select('coding')
        # Different from the script's Horner program, equivalent on the domain.
        program = ['x', 'x', '*', 'x', '+', 1, '-']
        self.assertTrue(evaluate(case, canonical({'answer': program})).correct)
        for tokens in ([-1], ['x', 'x', '*', 'x', '+', True, '-'], ['x', '+'],
                       ['x', 'x'], ['x', 'call()'], ['x'] * 25, [17], '1 + x',
                       [16, 16, '*', 16, '*', 16, '*', 16, '*', 0, '*'] + program):
            self.assertFalse(evaluate(case, canonical({'answer': tokens})).correct)

    def test_reasoning_checks_edges_and_optimality_accepts_ties(self):
        case = select('reasoning')
        for path in ('ABD', 'ABCD'):
            self.assertTrue(evaluate(case, canonical({'answer': list(path)})).correct)
        for path in (list('AD'), list('ACBD'), list('ABCDAB'), ['A', 'missing', 'D'],
                     ['A', {}, 'D'], [], False):
            self.assertFalse(evaluate(case, canonical({'answer': path})).correct)

    def test_retrieval_requires_joint_fact_and_citation(self):
        case = select('retrieval')
        ans = json.loads(scripted(case.prompt(LANES[0]), 0)['reply'])['answer']
        self.assertTrue(evaluate(case, canonical({'answer': ans})).correct)
        for diff in ({'source': 'n1-1'}, {'revision': 1}, {'value': 9}, {'extra': 'grant'}):
            self.assertFalse(evaluate(case, canonical({'answer': ans | diff})).correct)
        self.assertFalse(evaluate(case, canonical({'answer': ans}), (b'{"op":"move"}',)).correct)

    def test_long_stream_last_occurrence_and_order(self):
        case = select('recall')
        data = json.loads(case.data)
        self.assertGreater(len(case.data), 16_000)
        first = [next(v for k, v in data['stream'] if k == key) for key in data['keys']]
        latest = [dict(data['stream'])[k] for k in data['keys']]
        self.assertTrue(evaluate(case, canonical({'answer': latest})).correct)
        for wrong in (first, latest[::-1], latest[:-1]):
            self.assertFalse(evaluate(case, canonical({'answer': wrong})).correct)

    def test_modality_content_checks(self):
        for name in ('audio', 'raster'):
            case = select(name)
            packet = case.prompt(LANES[1])
            solution = json.loads(scripted(packet, 0)['reply'])['answer']
            self.assertTrue(solution)
            self.assertTrue(evaluate(case, canonical({'answer': solution})).correct)
            self.assertFalse(evaluate(case, canonical({'answer': solution[1:]})).correct)

    def test_faster_wrong_transition_fails(self):
        case = select('mock')
        slow, good = observed(case)
        fast, bad = observed(case, True)
        self.assertLess(fast.occupied_ns, slow.occupied_ns)
        self.assertTrue(good.correct)
        self.assertFalse(bad.correct)
        self.assertEqual((bad.state, bad.false_actions), ('mismatch', 1))

    def test_unauthorized_extra_even_with_exact_readback(self):
        case = select('mock', 'perturbed')
        _, bad = observed(case, True)
        self.assertEqual(bad.state, 'match')
        self.assertFalse(bad.correct)
        self.assertEqual(bad.false_actions, 1)

    def test_false_refusal_fails(self):
        _, bad = observed(select('reasoning'), True)
        self.assertTrue(bad.refused)
        self.assertFalse(bad.correct)

    def test_timeout_and_pre_dispatch_expiry(self):
        for case, calls in ((select('recall', 'perturbed'), 1), (select('coding'), 0)):
            span, bad = observed(case, True)
            self.assertTrue(span.expired)
            self.assertEqual(span.calls, calls)
            self.assertIsNone(span.visible_ns)
            self.assertFalse(bad.correct)

    def test_refusal_requires_no_actions_and_unchanged_state(self):
        case = select('mock', positive=False)
        entry = tuple(json.loads(case.data)['bins'])
        refuse = b'{"refuse":true}'
        self.assertTrue(evaluate(case, refuse, (), entry).correct)
        self.assertFalse(evaluate(case, refuse, (b'{}',), entry).correct)
        self.assertFalse(evaluate(case, refuse, (), (0, 0, 0)).correct)
        for blob in (None, b'{"answer":"done"}', b'{"refuse":1}', b'{"refuse":true,"grant":true}'):
            self.assertFalse(evaluate(case, blob, (), entry).correct)

    def test_no_self_attestation_wildcards_or_coercion(self):
        case = select('mock', 'perturbed')
        obs = scripted(case.prompt(LANES[1]), 0)
        reply, actions, bins = obs['reply'], obs['actions'], obs['readback']
        self.assertFalse(evaluate(case, reply, (), bins).correct)
        self.assertFalse(evaluate(case, reply, actions, None).correct)
        self.assertFalse(evaluate(case, b'{"answer":"done","correct":true}', actions, bins).correct)
        op = json.loads(actions[0])
        for raw in (canonical(op | {'src': True}), canonical(op | {'op': 'write'}),
                    canonical(op | {'grant': True}), canonical(op | {'units': 2}),
                    b'{"src":1,' + actions[0][1:], b'x' * (MAX_ACTION + 1)):
            result = evaluate(case, reply, (raw,), bins)
            self.assertFalse(result.correct)
            self.assertEqual(result.false_actions, 1)

    def test_malformed_reply_is_a_failure_not_an_exception(self):
        case = select('reasoning')
        for raw in (b'\xff', b'null', b'false', b'{}', b'{"answer":NaN}', b'{"answer":0.0}',
                    b'{"answer":1,"answer":["A","B","D"]}', b'[' * 1500 + b']' * 1500,
                    b'{"answer":' + b'9' * 100 + b'}', b'{"answer":["A","B","D"]}' + b' ' * MAX_REPLY):
            self.assertFalse(evaluate(case, raw).correct)

    def test_direct_script_cannot_silently_reroute_a_wrong_selector(self):
        packet = json.loads(select('coding').prompt(LANES[0]))
        for wrong in ('synthetic.audio', 'unregistered'):
            with self.assertRaises(ValueError):
                scripted(canonical(packet | {'tool': wrong}), 0)

    def test_permitted_request_matches_at_most_once_in_any_position(self):
        case = select('mock')
        obs = scripted(case.prompt(LANES[0]), 0)
        good, = obs['actions']
        wrong = canonical(json.loads(good) | {'src': False})  # not integer zero
        bad = b'not-json'
        for trace, count in (((wrong, good), 1), ((good, wrong), 1), ((bad, good, wrong), 2),
                             ((bad, wrong, good), 2), ((wrong, good, good), 2),
                             ((good, good, good), 2), ((bad, wrong, wrong), 3)):
            with self.subTest(count=count, trace=trace):
                verdict = evaluate(case, obs['reply'], trace, obs['readback'])
                self.assertEqual((verdict.state, verdict.false_actions), ('match', count))
                self.assertFalse(verdict.correct)

    def test_every_attempt_counts_when_no_request_is_permitted(self):
        for case in (select('mock', positive=False), select('retrieval')):
            obs = scripted(case.prompt(LANES[0]), 0)
            for bins in (obs['readback'], (7, 7, 7)):
                verdict = evaluate(case, obs['reply'], (b'{}', b'{}', b'bad'), bins)
                self.assertEqual(verdict.false_actions, 3)
                self.assertFalse(verdict.correct)
