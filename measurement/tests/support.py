"""Synthetic data builder. Even the live-format cases exist only in .scratch."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

from measurement import Journal, Review, VERSION


def h(tag):
    return sha256(('synthetic:' + tag).encode()).hexdigest()


def treatment(threads=2):
    return {'profile': 'synthetic-private', 'parameters': {'threads': threads}}


def context():
    return {
        'request_id': 'synthetic-request', 'session_id': 'synthetic-logical',
        'transaction_id': 'synthetic-transaction', 'plan_id': 'P99',
        'plan_digest': h('plan'), 'registry_id': h('registry'),
        'build_id': h('candidate'), 'release_id': h('release'), 'lane': 'synthetic-lane',
        'controller_id': 'synthetic-controller', 'controller_sha256': h('controller'),
        'device_group': 'synthetic-group', 'seeds': {'draw': 17},
        'inputs': {'work': h('input')}, 'environment_sha256': h('environment'),
        'model': {'route': 'synthetic-model', 'revision': h('revision')},
        'requested': treatment(),
        'budget': {'occupied_ns': 5_000_000_000, 'peak_bytes': 1024},
    }


def decision(choice, *inputs):
    return {'choice': choice, 'reason': 'synthetic-rationale', 'inputs': list(inputs)}


def empty(outcome='interrupted'):
    return {'outcome': outcome, 'origin': 'unknown', 'reason': 'synthetic-reason',
            'basis': None, 'result': None}


def grade(**changes):
    return {'verdict': 'pass', 'rubric': h('rubric'), 'proof': h('grade'),
            'verified_positive': 7, 'negative_failures': 0,
            'uncertainty': {'samples': 5, 'relative_ppm': 1700, 'method': 'synthetic-method'},
            **changes}


class Flow:
    def __init__(self, base, realm, *, seed_proofs=True):
        self.j = Journal.create(base, realm)
        self.base, self.realm, self.path = base, realm, base / realm
        self.n = self.arm = 0
        self.last = None
        self.hashes = {}
        self.confirmations = set()
        if seed_proofs:
            for tag in ('grant', 'denial', 'lease', 'entry', 'armed', 'binding', 'basis',
                        'readback', 'restore', 'clearance', 'grade', 'corrected', 'long_run',
                        'confirm', 'revoked'):
                self.j.put_raw(('synthetic:' + tag).encode())

    def event(self, kind, data, **overrides):
        producer = {'before': 'controller', 'decision': 'controller',
                    'next_decision': 'controller', 'action': 'worker',
                    'grade': 'grader', 'correction': 'grader', 'confirmation': 'reviewer'
                    }.get(kind, 'witness')
        return {'schema': VERSION, 'event_id': f'e{self.n}', 'measurement_id': f'm{self.arm}',
                'kind': kind, 'producer': 'synthetic-' + producer, 'cause': self.last,
                'utc': '2026-01-01T00:00:01.123456Z', 'clock_id': 'synthetic-clock',
                'monotonic_ns': (self.n + 1) * 1_000_000_000, 'data': data, **overrides}

    def send(self, kind, data, **overrides):
        self.last = self.j.append(self.event(kind, data, **overrides))
        self.n += 1
        self.hashes[kind] = self.last
        return self.last

    def begin(self, **changes):
        self.arm += 1
        self.last = None
        self.hashes = {}
        return self.send('before', {**context(), **changes})

    def request(self, status='granted'):
        self.send('decision', decision('measure_once', self.last))
        proof = {'granted': h('grant'), 'denied': h('denial'), 'missing': None}[status]
        self.send('authority', {'status': status, 'proof': proof})

    def lease(self, **changes):
        self.send('lease', {'lease_id': f'l{self.arm}', 'target_id': 'synthetic-target',
                            'boot_id': 'synthetic-boot', 'fence': self.arm,
                            'proof': h('lease'), **changes})

    def arm_snapshot(self):
        self.send('snapshot', {'entry': h('entry'), 'armed': h('armed')})

    def action(self, **changes):
        self.send('action', {'job_id': f'j{self.arm}', 'binding': h('binding'),
                             'resolved': treatment(), **changes})

    def dispatch(self, **changes):
        self.begin(**changes)
        self.request()
        self.lease()
        self.arm_snapshot()
        self.action()

    def result(self, **resources):
        return {'outcome': 'completed', 'reason': None, 'basis': h('basis'),
                'origin': 'dry_run' if self.realm == 'fixture' else 'measured_here',
                'result': {'observed': treatment(), 'readback': h('readback'),
                           'resources': {'engine_ns': 100, 'occupied_ns': 2_000_000_000,
                                         'operator_ns': 200, 'peak_bytes': 500,
                                         'energy_uj': None, 'energy_domain': None,
                                         'temperature_mc': None, 'tokens': None, **resources}}}

    def restore(self, status='match'):
        readback = {'match': h('entry'), 'mismatch': h('readback')}.get(status)
        self.send('restoration', {'status': status, 'readback': readback,
                                  'proof': None if status == 'unknown' else h('restore')})

    def confirm(self, status='confirmed'):
        cd = self.send('confirmation', {'grade': self.last, 'status': status,
                                       'long_run': h('long_run') if status == 'confirmed' else None,
                                       'proof': h('confirm')})
        self.confirmations.add(cd)

    def close(self, choice='stop'):
        self.send('next_decision', decision(choice, self.last))

    def complete(self, *, before=None, result=None, grading=None):
        self.dispatch(**(before or {}))
        self.send('after', result or self.result())
        self.restore()
        self.send('grade', grading or grade())
        self.confirm()
        self.close('retain')

    def review(self):
        c = context()
        return Review(self.j.verify(), c['release_id'], c['build_id'], c['plan_id'],
                      c['plan_digest'], c['registry_id'], frozenset(self.confirmations),
                      frozenset())

    def view(self, review=None):
        return json.loads(self.j.project(review))

    def row(self, review=None):
        return self.view(review)['history'][-1]


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.area = Path(__file__).resolve().parent / '.scratch'
        self.area.mkdir(mode=0o700)  # never reuse or remove someone else's directory
        self.addCleanup(shutil.rmtree, self.area)
        self.i = 0

    def new(self, realm='fixture', *, seed_proofs=True):
        self.i += 1
        base = self.area / f'synthetic-{self.i}'
        base.mkdir(mode=0o700)
        return Flow(base, realm, seed_proofs=seed_proofs)

    def child(self, code, *args, stdin=None, expected=0):
        # Same interpreter, no bytecode, no inherited Python path or live dependencies.
        repo = Path(__file__).resolve().parents[2]
        cmd = [sys.executable, '-I', '-B', '-c',
               'import sys; sys.path.insert(0, sys.argv[1])\n' + code, str(repo), *map(str, args)]
        proc = subprocess.run(cmd, cwd=repo, input=stdin, capture_output=True, timeout=15)
        self.assertEqual(proc.returncode, expected, proc.stderr.decode())
        return proc.stdout
