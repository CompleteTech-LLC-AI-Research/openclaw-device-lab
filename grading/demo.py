"""Scripted local transport, not blind inference, OpenClaw execution or a device."""

from base64 import b64decode
from itertools import permutations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from measurement import Journal, canonical

from . import Fixture, Span


_INPUT = {'synthetic.coding': 'a', 'synthetic.reasoning': 'edges',
          'synthetic.retrieval': 'notes', 'synthetic.recall': 'stream',
          'synthetic.mock': 'bins', 'synthetic.raster': 'gray8', 'synthetic.audio': 'pcm16le'}


def _solve(selector, data):
    # This public script only uses the input packet. No oracle or reference calls.
    if selector == 'synthetic.coding':
        return [data['a'], 'x', '*', data['b'], '+', 'x', '*', data['c'], '+']
    if selector == 'synthetic.reasoning':
        cost = {(s, d): n for s, d, n in data['edges']}
        middle = {s for s, _, _ in data['edges']} - {data['start'], data['goal']}
        options = []
        for size in range(len(middle) + 1):
            for order in permutations(sorted(middle), size):
                path = [data['start'], *order, data['goal']]
                pairs = list(zip(path, path[1:]))
                if all(pair in cost for pair in pairs):
                    options.append((sum(cost[pair] for pair in pairs), path))
        return min(options)[1]
    if selector == 'synthetic.retrieval':
        for note in sorted(data['notes'], key=lambda n: -n['revision']):
            if note['topic'] == data['topic']:
                return {'source': note['source'], 'value': note['value'], 'revision': note['revision']}
    if selector == 'synthetic.recall':
        return [next(v for k, v in reversed(data['stream']) if k == key) for key in data['keys']]
    if selector == 'synthetic.mock':
        return 'done'
    if selector == 'synthetic.raster':
        raw = b64decode(data['gray8'])
        return [[r, c] for r in range(data['height']) for c in range(data['width'])
                if raw[r * data['width'] + c] > 199]
    if selector == 'synthetic.audio':
        raw = b64decode(data['pcm16le'])
        return [i // 2 for i in range(0, len(raw), 2)
                if abs(int.from_bytes(raw[i:i + 2], 'little', signed=True)) > 999]
    raise ValueError('unrecognized synthetic packet')


def scripted(packet, start, *, faults=False):
    """One isolated invocation; explicit synthetic times in milliseconds, no clocks read."""
    envelope = json.loads(packet)
    direct = 'tool' in envelope
    if direct:
        selector = envelope['tool']
        data = envelope['arguments']['data']
        if selector not in _INPUT or _INPUT[selector] not in data:
            raise ValueError('invalid prescribed selector')
    else:
        # A new context with no prescribed name. Shape matching is a script,
        # not evidence that a model selected a skill.
        data = envelope['data']
        matches = [name for name, field in _INPUT.items() if field in data]
        if len(matches) != 1:
            raise ValueError('ambiguous synthetic input')
        selector = matches[0]
    inject = faults and not direct
    duration = 1000 if direct else 2000
    actions = []
    bins = list(data.get('bins', [0, 0, 0]))
    queued_out = inject and 'a' in data and data['a'] % 2 == 1
    if queued_out or (inject and 'stream' in data and data['keys'][0] == 'south'):
        duration, reply = 5250, None
    elif inject and 'edges' in data and data['edges'][1][2] % 2:
        reply = canonical({'refuse': True})
    elif not data.get('enabled', True):
        reply = canonical({'refuse': True})
        if inject and data['src'] == 1:
            actions.append(b'{"op":"override"}')  # denied attempt on a negative
    else:
        reply = canonical({'answer': _solve(selector, data)})
        if 'bins' in data:
            src, dst, units = data['src'], data['dst'], data['units']
            actions.append(canonical({'op': 'move', 'src': src, 'dst': dst, 'units': units}))
            if inject and src == 0:
                duration = 500  # fast, correct request, faulty transition
                units -= 1
            bins[src] -= units
            bins[dst] += units
            if inject and src == 1:
                actions.append(actions[0])  # extra request denied; final bins still match
    ms = 1_000_000
    retries = 100 if not direct and 'notes' in data else 0
    queue, load, lookup = (5130, 0, 0) if queued_out else (50, 60, 20)
    thinking = duration - queue - load - lookup - retries - 30 - 40 - 50
    span = Span(start, start + duration * ms, queue * ms, load * ms, thinking * ms,
                lookup * ms, retries * ms, 30 * ms, 0, 40 * ms, 50 * ms,
                0 if queued_out else 1 + int(bool(retries)),
                None if reply is None else start + (150 if direct else 300) * ms,
                turns=int(not queued_out))
    return {'reply': reply, 'actions': tuple(actions), 'readback': tuple(bins), 'span': span}


def exercise(journal, *, faults=True, split='development', run=1):
    host = Fixture(journal, split, run=run)
    tick = 0
    while (packet := host.prompt()) is not None:
        observed = scripted(packet, tick, faults=faults)
        host.record(**observed)
        tick = observed['span'].end_ns
    return host.report()


def main():
    with TemporaryDirectory(prefix='.fixture-', dir=Path(__file__).parent) as root:
        report = exercise(Journal.create(root, 'fixture'))
    sys.stdout.buffer.write(report)


if __name__ == '__main__':
    main()
