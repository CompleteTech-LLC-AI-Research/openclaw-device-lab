"""Synthetic filesystem faults, actual process exits, and cold replay."""

from dataclasses import asdict
import errno
from hashlib import sha256
import json
import os
from unittest.mock import patch

from measurement import (IntegrityError, Interrupted, Invalid, Journal, SCHEMA_DIGEST,
                         canonical, digest)
from measurement import journal as storage
from .support import Synthetic, context, decision, empty, grade, h, treatment


_REBUILD = '''
from measurement import Journal
j = Journal(sys.argv[2], 'fixture')
j.verify(expected_tip=sys.argv[3])
sys.stdout.buffer.write(j.project())
'''

# Exit without Python cleanup after a durable prepare, a real partial line, or a
# complete fsynced line before the final checkpoint. No background processes.
_CRASH = '''
import json, os
from measurement import Journal, journal
stage = sys.argv[3]
write = journal._append_bytes
def interrupt(root, blob):
    if stage == 'partial':
        write(root, blob[:len(blob)//2])
    elif stage == 'synced':
        write(root, blob)
    elif stage != 'prepared':
        raise ValueError(stage)
    os._exit(73)
journal._append_bytes = interrupt
Journal(sys.argv[2], 'fixture').append(json.load(sys.stdin))
'''

# Stop only the fixture writer, after replacement and before syncing the raw name.
_EXIT_AFTER_RAW_RENAME = '''
import os
from measurement import Journal, journal
j = Journal(sys.argv[2], 'fixture')
def interrupt(directory):
    assert directory == j._root / 'raw' and (directory / sys.argv[3]).is_file()
    os._exit(74)
journal._sync_dir = interrupt
j.put_raw(sys.stdin.buffer.read())
'''

_RETRY_RAW = '''
import os
from measurement import Journal
j = Journal(sys.argv[2], 'fixture')
fsync = os.fsync
synced = []
def track(fd):
    fsync(fd)
    synced.append(os.path.samestat(os.fstat(fd), (j._root / 'raw').stat()))
os.fsync = track
key = j.put_raw(sys.stdin.buffer.read())
assert synced == [True]
sys.stdout.write(key)
'''

_REBUILD_REVIEWED = '''
import json
from measurement import Journal, Review
payload = json.load(sys.stdin)
for name in ('confirmations', 'revoked'):
    payload[name] = frozenset(payload[name])
review = Review(**payload)
j = Journal(sys.argv[2], 'live')
j.verify(expected_tip=review.tip)
sys.stdout.buffer.write(j.project(review))
'''


def files(path):
    return {str(p.relative_to(path)): sha256(p.read_bytes()).hexdigest()
            for p in path.rglob('*') if p.is_file()}


class DurabilityTests(Synthetic):
    def test_deterministic_two_pass_and_clean_interpreters(self):
        rebuilt = []
        for _ in range(2):
            f = self.new()
            f.complete()
            f.send('correction', {'supersedes': f.hashes['grade'], 'reason': 'synthetic',
                                  'grade': grade(verified_positive=3, proof=h('corrected'))})
            f.close('hold')
            f.begin()
            f.request('denied')
            f.send('after', empty('denied'))
            f.close()
            snapshot = files(f.path)
            a = f.j.project()
            b = Journal(f.base, 'fixture').project()
            cold = self.child(_REBUILD, f.base, f.last)
            self.assertEqual(a, b)
            self.assertEqual(a, cold)
            self.assertEqual(files(f.path), snapshot)
            self.assertEqual(json.loads(cold)['history'][0]['verified_positive'], 3)
            self.assertEqual(json.loads(cold)['history'][1]['outcome'], 'denied')
            rebuilt.append(cold)
        self.assertEqual(*rebuilt)
        print('Synthetic cold projection:', len(rebuilt[0]), 'bytes, sha256',
              sha256(rebuilt[0]).hexdigest())

    def test_record_hashes_tip_and_private_permissions(self):
        f = self.new()
        f.complete()
        prev = None
        for i, rec in enumerate(f.j.records(), 1):
            self.assertEqual(rec['seq'], i)
            self.assertEqual(rec['schema_sha256'], SCHEMA_DIGEST)
            self.assertEqual(rec['payload_sha256'], digest(rec['event']['data']))
            if prev is not None:
                self.assertEqual(rec['previous'], prev)
            prev = rec.pop('digest')
            self.assertEqual(digest(rec), prev)
        self.assertEqual(f.j.verify(), prev)
        log, anchor = f.path / 'events.jsonl', f.path / 'tip.json'
        self.assertNotEqual(log.stat().st_ino, anchor.stat().st_ino)
        tip = json.loads(anchor.read_bytes())['body']
        self.assertEqual((tip['digest'], tip['size'], tip['pending']),
                         (prev, log.stat().st_size, None))
        self.assertNotIn(b'synthetic:basis', log.read_bytes())
        for p in [f.path, *f.path.rglob('*')]:
            self.assertEqual(p.stat().st_mode & 0o077, 0)

    def test_fractured_or_reordered_log_never_self_heals(self):
        f = self.new()
        f.begin()
        f.request()
        p = f.path / 'events.jsonl'
        lines = p.read_bytes().splitlines(keepends=True)
        whole = b''.join(lines)
        for broken in (whole[:-1], b''.join(lines[:-1]), b''.join(reversed(lines)),
                       whole + lines[-1], whole + b'?', whole.replace(b'synthetic', b'Synthetic', 1),
                       whole.replace(b'{', b'{"seq":1,', 1)):
            p.write_bytes(broken)
            with self.assertRaises(IntegrityError):
                f.j.verify()
            with self.assertRaises(IntegrityError):
                f.j.recover()
            with self.assertRaises(IntegrityError):
                f.j.project()
            self.assertEqual(p.read_bytes(), broken)
        p.write_bytes(whole)
        self.assertEqual(f.j.verify(), f.last)

    def test_rehashed_log_does_not_override_independent_tip(self):
        f = self.new()
        f.begin()
        p = f.path / 'events.jsonl'
        r = json.loads(p.read_bytes())
        r['event']['data']['lane'] = 'synthetic-xxxx'
        r['payload_sha256'] = digest(r['event']['data'])
        del r['digest']
        r['digest'] = digest(r)
        self.assertEqual(len(canonical(r)) + 1, p.stat().st_size)
        p.write_bytes(canonical(r) + b'\n')
        with self.assertRaises(IntegrityError):
            f.j.verify()

    def test_external_pin_detects_whole_snapshot_rollback(self):
        f = self.new()
        first = f.begin()
        snapshot = {p: p.read_bytes() for p in (f.path / 'tip.json', f.path / 'events.jsonl')}
        f.request()
        for p, blob in snapshot.items():
            p.write_bytes(blob)
        self.assertEqual(f.j.verify(), first)
        with self.assertRaises(IntegrityError):
            f.j.verify(expected_tip=f.last)

    def test_missing_or_corrupt_tip_cannot_reset(self):
        f = self.new()
        f.begin()
        tip = f.path / 'tip.json'
        tip.write_bytes(tip.read_bytes()[:-2])
        with self.assertRaises(IntegrityError):
            f.j.verify()
        tip.unlink()
        with self.assertRaises(IntegrityError):
            f.j.append(f.event('decision', decision('abstain')))
        with self.assertRaises(IntegrityError):
            f.j.recover()
        with self.assertRaises(FileExistsError):
            Journal.create(f.base, 'fixture')
        self.assertFalse(tip.exists())

    def test_raw_corruption_not_overwritten_or_exported(self):
        f = self.new('live')
        f.complete()
        review = f.review()
        raw = f.path / 'raw' / h('readback')
        raw.write_bytes(b'synthetic:tamper')
        with self.assertRaises(IntegrityError):
            f.j.verify()
        with self.assertRaises(IntegrityError):
            f.j.project(review)
        with self.assertRaises(IntegrityError):
            f.j.put_raw(b'synthetic:readback')
        self.assertEqual(raw.read_bytes(), b'synthetic:tamper')

    def test_raw_retry_requires_directory_sync(self):
        f = self.new()
        raw = f.path / 'raw'
        blob, obj = b'synthetic:retry', raw / h('retry')
        fsync = os.fsync
        attempts = 0

        def fail_twice(fd):
            nonlocal attempts
            if os.path.samestat(os.fstat(fd), raw.stat()):
                self.assertEqual(obj.read_bytes(), blob)  # Rename already visible.
                attempts += 1
                if attempts <= 2:
                    raise OSError('synthetic raw directory sync failure')
            fsync(fd)

        with patch.object(os, 'fsync', fail_twice):
            with self.assertRaisesRegex(OSError, 'raw directory sync failure'):
                f.j.put_raw(blob)
            original = obj.stat()
            with self.assertRaisesRegex(OSError, 'raw directory sync failure'):
                Journal(f.base, f.realm).put_raw(blob)
            self.assertEqual(Journal(f.base, f.realm).put_raw(blob), obj.name)
        self.assertEqual(attempts, 3)
        self.assertTrue(os.path.samestat(original, obj.stat()))

    def test_realm_binding_aliases_and_isolation(self):
        f = self.new()
        f.complete()
        other = Journal.create(f.base, 'live')
        self.assertEqual(other.records(), ())
        self.assertNotEqual(other.verify(), f.j.verify())
        for name in ('events.jsonl', 'tip.json'):
            (f.base / 'live' / name).write_bytes((f.path / name).read_bytes())
        with self.assertRaises(IntegrityError):
            other.verify()
        with self.assertRaises(Invalid):
            Journal(f.base, '../live')
        alias = self.area / 'alias'
        alias.symlink_to(f.base, target_is_directory=True)
        with self.assertRaises(Invalid):
            Journal(alias, 'fixture')
        link = f.base / 'link'
        link.hardlink_to(f.path / 'events.jsonl')
        with self.assertRaises(IntegrityError):
            f.j.verify()
        link.unlink()
        self.assertEqual(f.last, f.j.verify())

    def test_lock_excludes_a_second_writer(self):
        f = self.new()
        with f.j._locked():
            with self.assertRaises(BlockingIOError):
                Journal(f.base, 'fixture').append(f.event('before', context()))
        self.assertEqual(f.j.records(), ())
        f.begin()
        self.assertEqual(f.j.verify(), f.last)

    def crash(self, stage):
        f = self.new()
        f.begin()
        f.request()
        f.lease()
        f.arm_snapshot()
        action = f.event('action', {'job_id': 'synthetic-job', 'binding': h('binding'),
                                    'resolved': treatment()})
        self.child(_CRASH, f.base, stage, stdin=canonical(action), expected=73)
        return f, action

    def test_process_exit_at_three_write_boundaries(self):
        for stage in ('prepared', 'partial', 'synced'):
            with self.subTest(stage=stage):
                f, action = self.crash(stage)
                j = Journal(f.base, 'fixture')
                written = (f.path / 'events.jsonl').read_bytes()
                with self.assertRaises(Interrupted):
                    j.verify()
                with self.assertRaises(Interrupted):
                    j.append(action)
                with self.assertRaises(Interrupted):
                    j.project()
                tip = j.recover()
                self.assertTrue((f.path / 'events.jsonl').read_bytes().startswith(written))
                self.assertEqual(j.verify(), tip)
                self.assertEqual(j.recover(), tip)
                self.assertEqual(j.append(action), tip)
                self.assertEqual(len(j.records()), 6)
                self.assertEqual(f.row()['stage'], 'dispatched')
                self.assertIsNone(f.row()['outcome'])
                self.assertIsNone(f.row()['occupied_ns'])

    def test_interrupted_late_grant_revokes_on_cold_replay(self):
        f = self.new()
        f.complete()
        f.begin()
        f.send('decision', decision('measure_once'))
        f.send('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
        event = f.event('authority', {'status': 'granted', 'proof': h('grant')})
        self.child(_CRASH, f.base, 'partial', stdin=canonical(event), expected=73)
        j = Journal(f.base, f.realm)
        with self.assertRaises(Interrupted):
            j.project()
        tip = j.recover()
        self.assertEqual(j.append(event), tip)
        cold = self.child(_REBUILD, f.base, tip)
        self.assertEqual(cold, j.project())
        self.assertEqual([r['revoked'] for r in json.loads(cold)['history']], [True, True])

    def test_another_interruption_during_recovery(self):
        f, action = self.crash('partial')
        original = storage._append_bytes

        def stop_again(root, blob):
            original(root, blob[:7])
            raise OSError('synthetic interruption')

        with patch.object(storage, '_append_bytes', stop_again), self.assertRaises(OSError):
            f.j.recover()
        with self.assertRaises(Interrupted):
            f.j.verify()
        self.assertEqual(f.j.recover(), f.j.append(action))
        self.assertEqual(len(f.j.records()), 6)

    def test_recovery_refuses_an_unrelated_partial_suffix(self):
        f, _ = self.crash('partial')
        path = f.path / 'events.jsonl'
        with path.open('ab') as out:
            out.write(b'!')
        snapshot = files(f.path)
        with self.assertRaises(IntegrityError) as err:
            f.j.recover()
        self.assertNotIsInstance(err.exception, Interrupted)
        self.assertEqual(snapshot, files(f.path))

    def test_failed_checkpoint_sync_boundaries(self):
        # Prepare file, prepare rename, log, final file, final rename.
        fsync = os.fsync
        for boundary in range(1, 6):
            f = self.new()
            event = f.event('before', context())
            calls = 0

            def fail_once(fd):
                nonlocal calls
                calls += 1
                if calls == boundary:
                    raise OSError('synthetic sync error')
                fsync(fd)

            with self.subTest(boundary=boundary):
                with patch.object(os, 'fsync', fail_once), self.assertRaises(OSError):
                    f.j.append(event)
                f.j.recover()
                tip = f.j.append(event)
                self.assertEqual(f.j.verify(), tip)
                self.assertEqual(len(f.j.records()), 1)

    def test_short_writes_and_lost_acknowledgement(self):
        f = self.new()
        event = f.event('before', context())
        real_write = os.write
        with patch.object(os, 'write', lambda fd, data: real_write(fd, data[:17])):
            first = f.j.append(event)
        snapshot = files(f.path)
        self.assertEqual(Journal(f.base, f.realm).append(event), first)
        self.assertEqual(files(f.path), snapshot)

    def test_append_requires_raw_directory_sync_before_prepare(self):
        f = self.new()
        f.begin()
        f.send('decision', decision('measure_once'))
        raw = f.path / 'raw'
        blob, key = b'synthetic:unsynced', h('unsynced')
        event = f.event('authority', {'status': 'granted', 'proof': key})
        # The new object is visible, but neither the log nor the tip may change yet.
        visible = {**files(f.path), 'raw/' + key: key}
        fsync = os.fsync
        attempts = 0

        def fail_twice(fd):
            nonlocal attempts
            if os.path.samestat(os.fstat(fd), raw.stat()):
                self.assertEqual(files(f.path), visible)
                attempts += 1
                if attempts <= 2:
                    raise OSError(errno.EIO, 'synthetic raw directory sync failure')
            fsync(fd)

        with patch.object(os, 'fsync', fail_twice):
            with self.assertRaisesRegex(OSError, 'raw directory sync failure'):
                f.j.put_raw(blob)
            self.assertEqual(files(f.path), visible)
            # Reopen with the known hash, deliberately skipping the put_raw retry.
            j = Journal(f.base, f.realm)
            with self.assertRaisesRegex(OSError, 'raw directory sync failure'):
                j.append(event)
            self.assertEqual(files(f.path), visible)
            self.assertEqual(j.verify(), f.last)
            tip = j.append(event)  # Only after a real raw directory fsync succeeds.
        self.assertEqual(attempts, 3)
        self.assertEqual(j.verify(), tip)
        self.assertEqual(j.records()[-1]['event'], event)

    def test_exit_after_raw_rename_before_dir_sync_then_cold_retry(self):
        f = self.new()
        blob, key = b'synthetic:exited', h('exited')
        self.child(_EXIT_AFTER_RAW_RENAME, f.base, key, stdin=blob, expected=74)
        snapshot = files(f.path)
        obj = f.path / 'raw' / key
        self.assertEqual(obj.read_bytes(), blob)
        original = obj.stat()
        self.assertEqual(self.child(_RETRY_RAW, f.base, stdin=blob), key.encode())
        self.assertTrue(os.path.samestat(original, obj.stat()))
        self.assertEqual(files(f.path), snapshot)

    def test_same_producer_in_hash_consistent_synthetic_history(self):
        for pending in (True, False):
            f = self.new()
            f.begin()
            f.request()
            f.lease()
            f.arm_snapshot()
            issuer = next(r['event']['producer'] for r in f.j.records()
                          if r['event']['kind'] == 'authority')
            action = {'job_id': 'j1', 'binding': h('binding'), 'resolved': treatment()}
            event = f.event('action', action, producer=issuer)
            # Emulate an older writer in this fixture, with valid hashes and tip.
            with f.j._locked() as root:
                cursor, _, _ = storage._load(root, f.realm)
                record = storage._record(cursor, event)
                storage._store_tip(root, {**cursor, 'pending': record})
                if not pending:
                    line = canonical(record) + b'\n'
                    storage._append_bytes(root, line)
                    storage._store_tip(root, storage._advance(cursor, record, len(line)))
            snapshot = files(f.path)
            for read in (f.j.verify, f.j.recover, f.j.project):
                with self.subTest(pending=pending, operation=read.__name__):
                    with self.assertRaises(IntegrityError) as err:
                        read()
                    cause = err.exception.__cause__
                    self.assertIsInstance(cause, Invalid)
                    self.assertIn('distinct producers', str(cause))
                    self.assertEqual(files(f.path), snapshot)

    def test_reviewed_cold_projection_preserves_only_different_proof(self):
        outputs = []
        grant = ('authority', {'status': 'granted', 'proof': h('grant')})
        revoke = ('revoke', {'reason': 'withdrawn', 'proof': h('revoked')})
        for first, second in ((grant, revoke), (revoke, grant)):
            f = self.new('live')  # Synthetic positive control in the test scratch area.
            f.complete()
            f.begin()
            f.send('decision', decision('measure_once'))
            other = f.j.put_raw(b'synthetic:distinct')
            f.send('authority', {'status': 'granted', 'proof': other})
            f.lease()
            f.arm_snapshot()
            f.action()
            f.send('after', f.result())
            f.restore()
            f.send('grade', grade())
            f.confirm()
            f.close('retain')

            f.begin()
            f.send('decision', decision('measure_once'))
            f.send(*first)
            self.assertEqual(f.view(f.review())['confirmed_frontier'], [1, 2])
            f.send(*second)
            f.send('after', empty('no_run'))
            f.close()
            f.begin()
            f.request('missing')
            f.send('after', empty('no_run'))
            f.close()

            review = f.review()
            payload = asdict(review)
            for name in ('confirmations', 'revoked'):
                payload[name] = sorted(payload[name])
            snapshot = files(f.path)
            warm = f.j.project(review)
            cold = self.child(_REBUILD_REVIEWED, f.base, stdin=canonical(payload))
            self.assertEqual(files(f.path), snapshot)
            self.assertEqual(cold, warm)
            view = json.loads(cold)
            self.assertEqual(view['confirmed_frontier'], [2])
            self.assertEqual([row['revoked'] for row in view['history']],
                             [True, False, True, False])
            outputs.append(cold)
        self.assertEqual(*outputs)
        print('Synthetic reviewed projection, both orders:', len(outputs[0]), 'bytes, sha256',
              sha256(outputs[0]).hexdigest())
