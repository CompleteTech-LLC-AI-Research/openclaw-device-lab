"""One local operator journal. A reservation commits before any dispatch."""
import argparse
import os
import re
import sqlite3
import stat
from contextlib import contextmanager

from common import (cli, decode, digest, encode, fields, load, now, private, require,
                    save, sha, text, utc)

BASE = ('plan parentOC actor utc model effort prompt_sha256 source_sha256 scope lease '
        'base_revision paths seconds concurrency remainingUSD privateReference')
NATIVE = ('sessionId session_key runId model effort start end requestCount history_sha256 '
          'response_sha256 terminalStop client_sha256 finalLFomitted costType')
RESULT = 'native reportedUSD tools'
ZERO = '0' * 64
SCHEMA = '''
CREATE TABLE events(seq INTEGER PRIMARY KEY, op TEXT NOT NULL, ref INTEGER NOT NULL,
 body TEXT NOT NULL, previous TEXT NOT NULL, hash TEXT NOT NULL UNIQUE) STRICT;
CREATE UNIQUE INDEX allocations ON events(ref) WHERE op='reserve';
CREATE TRIGGER immutable BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT,'immutable'); END;
CREATE TRIGGER permanent BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT,'permanent'); END;
'''


def number(i):
    return f'OC-{i:03d}'


def money(v):
    return type(v) in (int, float) and v >= 0


def complete(rec):
    return 'native' in rec and rec['native']['terminalStop'] == 'stop'


def kind(rec, records):
    if 'kind' in rec:
        return rec['kind']
    if rec['actor'] == 'reviewer':
        return 'review'
    parent = records.get(rec['parentOC'], {})
    if parent.get('verdict', {}).get('verdict') == 'CHANGES REQUIRED':
        return 'correction'
    return 'turn'


def reservation(rec, records):
    fields(rec, 'id ' + BASE, 'kind')
    require(rec['id'] == number(len(records) + 1), 'allocation gap or reuse')
    require(all(text(rec[k]) for k in 'actor model effort scope lease privateReference'.split()))
    require(text(rec['plan']) and re.fullmatch('[A-Z][0-9]{2}[A-Z]?', rec['plan']))
    require(all(digest(rec[k]) for k in ('prompt_sha256', 'source_sha256')))
    require(rec['base_revision'] is None or text(rec['base_revision']))
    require(type(rec['paths']) is list and all(map(text, rec['paths'])))
    require(type(rec['seconds']) is int and rec['seconds'] >= 0 and
            type(rec['concurrency']) is int and rec['concurrency'] > 0 and money(rec['remainingUSD']))
    when = utc(rec['utc'])
    require(when <= now() and (not records or when >= utc(next(reversed(records.values()))['utc'])))
    parent = records.get(rec['parentOC'])
    require(rec['parentOC'] is None or parent is not None, 'missing parent')
    k = kind(rec, records)
    require(k in ('turn', 'review', 'correction', 'child') and (k == 'turn' or parent))
    require((rec['actor'] == 'reviewer') == (k == 'review'))
    if k in ('review', 'correction'):
        require(complete(parent) and utc(parent['native']['end']) <= when, 'missing target')
    if k == 'review':
        require(parent['actor'] != rec['actor'] and parent['model'] != rec['model'], 'self-review')
    if k == 'correction':
        require(parent.get('verdict', {}).get('verdict') == 'CHANGES REQUIRED')


def result(rec, body, seen):
    fields(body, RESULT)
    require('native' not in rec, 'duplicate outcome')
    n = body['native']
    fields(n, NATIVE)
    require(utc(rec['utc']) <= utc(n['start']) <= utc(n['end']) <= now())
    require(body['reportedUSD'] is None or money(body['reportedUSD']))
    require(type(body['tools']) is int and body['tools'] >= 0)
    require(all(text(n[k]) for k in ('sessionId', 'session_key', 'runId', 'terminalStop', 'costType')))
    require(n['runId'] not in seen and digest(n['client_sha256']), 'invalid or repeated native run')
    require(type(n['requestCount']) is int and n['requestCount'] >= 0)
    if n['requestCount'] == 0:
        require(n['terminalStop'] != 'stop' and all(n[k] is None for k in
                ('history_sha256', 'response_sha256', 'model', 'effort', 'finalLFomitted')),
                'no event cannot have a prompt or response')
    else:
        require(n['model'] == rec['model'] and n['effort'] == rec['effort'], 'model route mismatch')
        require(digest(n['history_sha256']) and type(n['finalLFomitted']) is bool)
        require(digest(n['response_sha256']) or (n['terminalStop'] != 'stop' and n['response_sha256'] is None))
    seen.add(n['runId'])
    rec.update(body)


def decision(rec, v, records):
    fields(v, 'target digest review reviewDigest verdict appliesTo operatorChecks time')
    require(kind(rec, records) == 'review' and complete(rec) and 'verdict' not in rec)
    target = records[rec['parentOC']]
    root = target
    while kind(root, records) == 'correction':
        root = records[records[root['parentOC']]['parentOC']]
    require(v['review'] == rec['id'] and v['target'] == target['id'] and
            v['digest'] == target['native']['response_sha256'] and
            v['reviewDigest'] == rec['native']['response_sha256'] and v['appliesTo'] == root['plan'],
            'review not bound to exact response')
    require(v['verdict'] in ('ACCEPT', 'CHANGES REQUIRED', 'REJECT', 'HOLD') and
            text(v['operatorChecks']) and utc(rec['native']['end']) <= utc(v['time']) <= now())
    rec['verdict'] = v


class Journal:
    def __init__(self, db):
        self.db = db
        self.head = ZERO
        self.seq = 0
        self.records = {}
        self.seen = set()
        self.refs = set()
        self.meta = None
        self.imported = None
        for row in db.execute('SELECT seq,op,ref,body,previous,hash FROM events ORDER BY seq'):
            seq, op, ref, raw, previous, checksum = row
            value = decode(raw.encode())
            require(seq == self.seq + 1 and previous == self.head and raw == encode(value).decode())
            self.apply(op, ref, value, write=False)
            require(self.head == checksum, 'broken event chain')

    def apply(self, op, ref, value, *, write=True):
        if op == 'source':
            require(self.seq == ref == 0)
            fields(value, 'pin source prerequisites current')
            require(digest(value['pin']) and text(value['source']) and type(value['prerequisites']) is dict)
            self.meta = value
        elif op == 'reserve':
            require(self.meta and ref == len(self.records) + 1)
            reservation(value, self.records)
            require(value['privateReference'] not in self.refs, 'duplicate private reference')
            self.refs.add(value['privateReference'])
            self.records[number(ref)] = dict(value)
        elif op == 'seal':
            require(self.imported is None and ref == len(self.records) and value == {})
            self.imported = self.projection()
        else:
            require(number(ref) in self.records, 'missing reservation')
            rec = self.records[number(ref)]
            if op == 'outcome':
                result(rec, value, self.seen)
            elif op == 'decision':
                decision(rec, value, self.records)
            else:
                require(op == 'interrupt' and 'native' not in rec and 'interruption' not in rec)
                fields(value, 'utc evidence_sha256')
                require(digest(value['evidence_sha256']) and utc(rec['utc']) <= utc(value['utc']) <= now())
                rec['interruption'] = value
        self.seq += 1
        checksum = sha(encode([self.seq, op, ref, value, self.head]))
        if write:
            self.db.execute('INSERT INTO events VALUES (?,?,?,?,?,?)',
                            (self.seq, op, ref, encode(value).decode(), self.head, checksum))
        self.head = checksum

    def projection(self):
        require(self.meta and self.records and self.meta['current'] == number(len(self.records)))
        rows = [dict(r) for r in self.records.values()]
        for rec in rows:
            if 'native' not in rec:
                rec['status'] = 'reserved'
        for plan, v in self.meta['prerequisites'].items():
            require(v == self.records[v['review']].get('verdict') and v['appliesTo'] == plan and
                    v['verdict'] == 'ACCEPT', 'unbound prerequisite')
        return {k: v for k, v in self.meta.items() if k != 'pin'} | {'records': rows}

    def migrate(self, data, pin):
        fields(data, 'source prerequisites current records')
        require(type(data['records']) is list)
        self.apply('source', 0, {k: v for k, v in data.items() if k != 'records'} | {'pin': pin})
        for i, row in enumerate(data['records'], 1):
            base = {k: row[k] for k in ('id ' + BASE).split()}
            self.apply('reserve', i, base)
            if 'native' in row:
                self.apply('outcome', i, {k: row[k] for k in RESULT.split()})
                if 'verdict' in row:
                    self.apply('decision', i, row['verdict'])
        self.apply('seal', len(self.records), {})
        self.compare(data, pin)

    def compare(self, data, pin):
        require(self.meta['pin'] == pin and encode(self.imported) == encode(data), 'projection mismatch')

    def append(self, op, payload):
        if op == 'reserve':
            fields(payload, BASE + ' kind')
            i = len(self.records) + 1
            self.apply(op, i, payload | {'id': number(i)})
        else:
            fields(payload, 'id value')
            require(payload['id'] in self.records, 'unknown reservation')
            i = int(payload['id'][3:])
            self.apply(op, i, payload['value'])
        return number(i)

    def index(self):
        entries = []
        for pos, rec in enumerate(self.records.values(), 1):
            n = rec.get('native')
            if n is None:
                state = 'interrupted' if 'interruption' in rec else 'reserved'
                evidence = 'unknown'
            elif not n['requestCount']:
                state, evidence = 'abandoned', 'no-gateway-event'
            else:
                state = 'completed' if complete(rec) else 'failed'
                evidence = 'recorded'
            entries.append(dict(position=pos, kind=kind(rec, self.records), state=state, prompt=evidence))
        return {'publication': 'PENDING INDEPENDENT REVIEW', 'entries': entries}


@contextmanager
def journal(path, *, head=None, create=False, write=False):
    path = private(path, write=True)
    if create:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600))
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and not st.st_mode & 0o077 and
            st.st_uid == os.getuid() and (create or digest(head)), 'unsafe ledger or missing checkpoint')
    mode = 'rw' if create or write else 'ro'
    db = sqlite3.connect(path.as_uri() + '?mode=' + mode, uri=True, timeout=10, isolation_level=None)
    try:
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA synchronous=FULL')
        if create:
            db.executescript('BEGIN IMMEDIATE;\n' + SCHEMA)
        else:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
        require(db.execute('PRAGMA integrity_check').fetchall() == [('ok',)], 'database integrity')
        log = Journal(db)
        require(create or (log.imported and log.head == head), 'stale or missing checkpoint')
        yield log
        require(log.imported, 'unsealed migration')
        db.commit()
    finally:
        db.close()  # rollback uncommitted changes even on interruption


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', required=True)
    actions = parser.add_subparsers(dest='op', required=True)
    for op in ('import', 'verify', 'index', 'reserve', 'outcome', 'decision', 'interrupt'):
        sub = actions.add_parser(op)
        if op != 'import':
            sub.add_argument('--head', required=True)
        if op == 'index':
            sub.add_argument('--out', required=True)
        else:
            sub.add_argument('--input', required=True)
            sub.add_argument('--pin', required=True)
    args = parser.parse_args()
    op = args.op
    data = None if op == 'index' else load(args.input, args.pin)
    report = {}
    with journal(args.db, create=op == 'import', write=op not in ('verify', 'index'),
                 head=getattr(args, 'head', None)) as log:
        if op == 'import':
            log.migrate(data, args.pin)
        elif op == 'verify':
            log.compare(data, args.pin)
        elif op == 'index':
            report['pending_sha256'] = save(args.out, log.index())
        else:
            report['allocation'] = log.append(op, data)
        report.update(head=log.head, events=log.seq, allocations=len(log.records))
    return report


if __name__ == '__main__':
    cli(main)
