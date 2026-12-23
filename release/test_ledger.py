"""Only fabricated metadata, always in a disposable owner-only directory."""
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import Hold, decode, encode, load, save, sha
from ledger import journal, number

HERE = Path(__file__).resolve().parent
WHEN = '2001-01-01T00:00:00Z'


def h(tag):
    return sha(str(tag).encode())


def request(tag, kind='turn', parent=None):
    reviewer = kind == 'review'
    return dict(kind=kind, parentOC=parent, actor='reviewer' if reviewer else 'writer',
                model='other' if reviewer else 'synthetic', plan='Z91' if reviewer else 'Z90',
                utc=WHEN, effort='fixture', prompt_sha256=h(tag), source_sha256=h('source' + tag),
                scope='sample', lease='none', base_revision=None, paths=[], seconds=10,
                concurrency=1, remainingUSD=1, privateReference='sample-' + tag)


def outcome(tag, *, empty=False, reviewer=False):
    n = dict(sessionId=tag, session_key=tag, runId=tag, model='other' if reviewer else 'synthetic',
             effort='fixture', start=WHEN, end=WHEN, requestCount=1, history_sha256=h(tag + ':history'),
             response_sha256=h(tag + ':response'), terminalStop='stop', client_sha256=h(tag + ':cli'),
             finalLFomitted=True, costType='unknown')
    if empty:
        n.update(model=None, effort=None, requestCount=0, history_sha256=None, response_sha256=None,
                 finalLFomitted=None, terminalStop='fixture refusal')
    return dict(native=n, reportedUSD=None, tools=0)


def register():
    rows = []
    for i, tag in enumerate(('first', 'no-event', 'open'), 1):
        row = request(tag)
        del row['kind']
        row['id'] = number(i)
        if i < 3:
            row.update(outcome(tag, empty=i == 2))
        else:
            row['status'] = 'reserved'
        rows.append(row)
    return dict(source='synthetic', prerequisites={}, current=rows[-1]['id'], records=rows)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / 'events'
        self.data = register()
        self.pin = save(self.root / 'projection', self.data)
        with journal(self.db, create=True) as log:
            log.migrate(self.data, self.pin)
            self.head = log.head

    def append(self, op, body):
        with journal(self.db, head=self.head, write=True) as log:
            result = log.append(op, body)
            self.head = log.head
        return result

    def test_two_independent_connections_race_one_stale_then_retry(self):
        start = threading.Barrier(2)

        def writer(tag):
            start.wait(5)
            try:
                with journal(self.db, head=self.head, write=True) as log:
                    ref = log.append('reserve', request(tag))
                    return tag, ref, log.head
            except Hold as e:
                self.assertIn('stale', str(e))
                return tag, None, None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(writer, ('left', 'right')))
        [(loser, _, _)] = [r for r in results if not r[1]]
        [(_, first, self.head)] = [r for r in results if r[1]]
        second = self.append('reserve', request(loser))
        self.assertEqual((first, second), (number(4), number(5)))
        with journal(self.db, head=self.head) as log:
            self.assertEqual(len(log.records), len(set(log.records)))
            self.assertEqual(len(log.records), 5)
            self.assertEqual(len(log.refs), 5)

    def test_process_death_after_reservation_does_not_recycle(self):
        script = '''import os, sys
from ledger import journal
from test_ledger import request
with journal(sys.argv[1], head=sys.argv[2], write=True) as log:
    log.append('reserve', request('crash'))
print(log.head, flush=True)
os._exit(73)'''
        p = subprocess.run([sys.executable, '-BEs', '-c', script, self.db, self.head],
                           cwd=HERE, capture_output=True, timeout=10)
        self.assertEqual(p.returncode, 73)
        self.head = p.stdout.decode().strip()
        self.append('interrupt', dict(id=number(4), value=dict(utc=WHEN, evidence_sha256=h('stop'))))
        self.assertEqual(self.append('reserve', request('after')), number(5))
        with journal(self.db, head=self.head) as log:
            row = log.index()['entries'][3]
            self.assertEqual((row['state'], row['prompt']), ('interrupted', 'unknown'))
            self.assertNotIn('native', log.records[number(4)])

    def test_missing_record_rejected_and_missing_outcome_unknown(self):
        self.data['records'].pop(1)
        with self.assertRaises(Hold), journal(self.root / 'gap', create=True) as log:
            log.migrate(self.data, self.pin)
        with journal(self.db, head=self.head) as log:
            self.assertEqual(log.index()['entries'][-1]['prompt'], 'unknown')
            with self.assertRaises(Hold):
                log.compare(self.data, self.pin)
        with self.assertRaises(Hold):
            self.append('outcome', dict(id=number(8), value=outcome('missing')))

    def test_no_event_never_becomes_prompt_and_lf_metadata_survives(self):
        with journal(self.db, head=self.head) as log:
            log.compare(self.data, self.pin)
            n = log.imported['records'][0]['native']
            self.assertTrue(n['finalLFomitted'])
            self.assertNotEqual(n['history_sha256'], log.imported['records'][0]['prompt_sha256'])
            self.assertEqual(log.index()['entries'][1]['prompt'], 'no-gateway-event')
            public = encode(log.index())
            self.assertIn(b'PENDING', public)
            for field in (b'first', b'OC-', b'model', b'session', b'utc', b'sha256', b'private'):
                self.assertNotIn(field, public)
        bad = outcome('bad', empty=True)
        bad['native']['history_sha256'] = h('forbidden')
        with self.assertRaises(Hold):
            self.append('outcome', dict(id=number(3), value=bad))

    def test_child_review_rejection_correction_and_decision_are_distinct(self):
        child = self.append('reserve', request('child', 'child', number(3)))
        self.append('outcome', dict(id=child, value=outcome('child')))
        review = self.append('reserve', request('check', 'review', child))
        self.append('outcome', dict(id=review, value=outcome('check', reviewer=True)))
        v = dict(target=child, digest=h('child:response'), review=review, reviewDigest=h('check:response'),
                 verdict='CHANGES REQUIRED', appliesTo='Z90', operatorChecks='synthetic', time=WHEN)
        with self.assertRaises(Hold):
            self.append('decision', dict(id=review, value=v | {'digest': h('other')}))
        self.append('decision', dict(id=review, value=v))
        fix = self.append('reserve', request('fix', 'correction', review))
        self.assertEqual([child, review, fix], list(map(number, (4, 5, 6))))
        with self.assertRaises(Hold):
            self.append('decision', dict(id=review, value=v | {'verdict': 'ACCEPT'}))
        with journal(self.db, head=self.head) as log:
            self.assertEqual(log.records[review]['verdict'], v)
            log.compare(self.data, self.pin)

    def test_duplicate_or_switched_outcome_and_invalid_parent(self):
        for tag in ('first', 'switched'):
            body = outcome(tag)
            if tag == 'switched':
                body['native']['model'] = 'wrong'
            with self.assertRaises(Hold):
                self.append('outcome', dict(id=number(3), value=body))
        for req in (request('x', 'review', number(3)), request('y', 'child', number(8)),
                    request('open'), request('z') | {'body': 'not permitted'}):
            with self.assertRaises(Hold):
                self.append('reserve', req)
        self.append('outcome', dict(id=number(3), value=outcome('done')))
        with self.assertRaises(Hold):
            self.append('outcome', dict(id=number(3), value=outcome('again')))

    def test_checkpoint_and_append_only_guards(self):
        with journal(self.db, head=self.head, write=True) as log:
            for sql in ('UPDATE events SET body=body', 'DELETE FROM events'):
                with self.assertRaises(sqlite3.IntegrityError):
                    log.db.execute(sql)
        with self.assertRaises(Hold), journal(self.db, head=h('stale')):
            pass
        with self.assertRaises(FileExistsError), journal(self.db, create=True):
            pass
        # Simulate a storage owner bypassing the SQL guard. Replay must still fail.
        db = sqlite3.connect(self.db)
        try:
            db.executescript("DROP TRIGGER immutable; UPDATE events SET hash='bad' WHERE seq=1;")
        finally:
            db.close()
        with self.assertRaises(Hold), journal(self.db, head=self.head):
            pass

    def test_strict_json_pins_and_storage(self):
        for raw in (b'{"a":1,"a":2}', b'NaN', b'1e900'):
            with self.assertRaises(Hold):
                decode(raw)
        with self.assertRaises(Hold):
            load(self.root / 'projection', h('wrong'))
        with self.assertRaises(FileExistsError):
            save(self.root / 'projection', {})
        (self.root / 'link').symlink_to(self.db)
        with self.assertRaises(Hold), journal(self.root / 'link', head=self.head):
            pass
        (self.root / '.git').mkdir()
        with self.assertRaises(Hold):
            save(self.root / 'no', {})

    def test_cli_reserve_append_verify_export(self):
        def run(*args):
            return decode(subprocess.check_output([sys.executable, '-BEs', 'ledger.py', '--db',
                          self.db, *args], cwd=HERE, timeout=10))
        req = self.root / 'request'
        pin = save(req, request('cli'))
        first = run('reserve', '--input', req, '--pin', pin, '--head', self.head)
        pin = save(self.root / 'result', dict(id=first['allocation'], value=outcome('cli')))
        end = run('outcome', '--input', self.root / 'result', '--pin', pin, '--head', first['head'])
        self.assertEqual(run('verify', '--input', self.root / 'projection', '--pin', self.pin,
                             '--head', end['head'])['allocations'], 4)
        out = self.root / 'preview'
        index = run('index', '--out', out, '--head', end['head'])
        self.assertEqual(len(load(out, index['pending_sha256'])['entries']), 4)
