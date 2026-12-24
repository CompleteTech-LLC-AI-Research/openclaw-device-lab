"""Index operations run only against disposable new repositories."""
import io
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import control
from common import Hold, decode, encode, now, save, sha
from control import BRANCH, HOOKS, Repo, checked_paths, message, scan


class Staging(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = Repo(self.root)
        url = 'https://github.com/synthetic-example/fixture.git'
        self.repo.git('init', '-b', 'main', '--template=')
        self.repo.git('remote', 'add', 'origin', url)
        self.doc = self.root / 'README.md'
        self.doc.write_bytes(b'synthetic fixture\n')
        self.doc.chmod(0o644)
        self.intent = dict(recorded='2000-01-01T00:00:00Z', parent=None,
                           paths=[self.doc.name], recheck=dict(destination=dict(clone_url=url)))
        self.pin = sha(encode(self.intent))
        self.manifest = self.repo.snapshot(self.intent, self.pin)

    def test_clean_index_exact_bytes_no_secrets(self):
        self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        self.assertEqual(self.repo.git('ls-files', '-z'), b'README.md\0')
        staged = self.repo.git('show', ':README.md')
        self.assertEqual(staged, b'synthetic fixture\n')
        self.assertEqual(self.manifest['files'][0]['sha256'], sha(staged))
        scan(self.doc.name, staged)
        with self.assertRaises(Hold):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)

    def test_tainted_blob_hidden_behind_clean_worktree(self):
        clean = self.doc.read_bytes()
        self.doc.write_bytes(b'gh' + b'p_' + b'X' * 36)
        with self.assertRaisesRegex(Hold, 'sensitive'):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        self.assertEqual(self.repo.git('ls-files'), b'')
        self.repo.git('add', '--', self.doc.name)
        self.doc.write_bytes(clean)
        with self.assertRaisesRegex(Hold, 'sensitive'):
            self.repo.check(self.intent, self.pin, self.manifest)

    def test_extra_staged_and_unexpected_worktree_path(self):
        extra = self.root / 'extra'
        extra.write_text('sample')
        self.repo.git('add', '--', 'extra')
        with self.assertRaises(Hold):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        with self.assertRaises(Hold):
            self.repo.index(self.manifest)

    def test_destination_drift_stops_staging(self):
        self.repo.git('config', '--add', 'remote.origin.pushurl', 'https://example.invalid/other.git')
        with self.assertRaises(Hold):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        self.assertFalse(self.repo.git('ls-files'))

    def test_byte_drift_and_signing_setting(self):
        self.doc.write_bytes(b'changed\n')
        with self.assertRaises(Hold):
            self.repo.check(self.intent, self.pin, self.manifest, stage=True)
        self.repo.git('config', 'commit.gpgsign', 'false')
        with self.assertRaises(Hold):
            self.repo.signing()
        self.repo.git('config', 'commit.gpgsign', 'true')
        self.repo.signing()  # configuration only, no identity, signing or hooks


class Content(unittest.TestCase):
    def test_license_is_protected_successor_metadata(self):
        self.assertEqual(checked_paths(['LICENSE'], successor=True), ['LICENSE'])
        self.assertNotIn('LICENSE', control.CONTROLS)
        with self.assertRaises(Hold):
            checked_paths(['LICENSE'])
        for name in ('license', 'LICENSE.txt', 'LICENSE/other', 'LICENSES', 'LICENSE.key'):
            with self.assertRaises(Hold):
                checked_paths([name], successor=True)

    def test_denied_paths_and_binary(self):
        for name in ('../README.md', ':(glob)*', '.env', 'release/private.py', 'release/prompts.py',
                     'release/data.py', 'release/auth.py', 'release/weights.py', 'release/policies.py',
                     'release/transcripts.py', 'release/engines.py', 'release/cache.py', 'release/keys.py'):
            with self.assertRaises(Hold):
                checked_paths([name])
        with self.assertRaises(Hold):
            scan('README.md', b'\0')
        with self.assertRaises(Hold):
            scan('README.md', b'api_' + b'key=' + b'X' * 32)

    def test_message(self):
        message(b'build(release): add offline checks\n\nSynthetic description.\n')
        for bad in (b'', b'update', b'fix: ', b'feat: title\nbody', b'feat: ' + b'x' * 80):
            with self.assertRaises(Hold):
                message(bad)


# Unsigned disposable commits. Only verifier success is simulated, for the
# exact synthetic repository and selected object IDs in a fixture-local PATH.
SOURCE_ROOT = Path(__file__).resolve().parents[1]
BASELINE = ['.gitattributes', '.gitignore', 'README.md', *HOOKS] + [
    'release/' + f for f in ('common.py', 'control.py', 'evidence.py', 'ledger.py', 'routes.py',
                             'OPERATIONS.md', 'test_control.py', 'test_ledger.py', 'test_routes.py')]
OLDER = {
    'release/control.py': (b'import subprocess, sys\n'
                           b'if subprocess.check_output(["git", "for-each-ref"]):\n'
                           b'    sys.exit("HOLD: requires unborn main")\n'),
    'release/hooks/pre-commit': b'#!/bin/sh\nset -eu\nexec python3.13 -BEs release/control.py index\n',
    'release/hooks/commit-msg': b'#!/bin/sh\nset -eu\nexec python3.13 -BEs release/control.py message "$1"\n',
}
WIDER = ['grading/rubric.py', 'measurement/tests/test_clock.py', 'openclaw/adapter.py']


class OfflineGate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-')
        self.addCleanup(tmp.cleanup)
        self.lab = Path(tmp.name)
        self.root = self.lab / 'repo'
        self.root.mkdir()
        self.repo = Repo(self.root)
        self.git = self.repo.git
        self.tools = self.lab / 'bin'
        self.tools.mkdir()
        self.real_git = shutil.which('git')
        env = dict(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL='',
                   GIT_AUTHOR_NAME='Synthetic', GIT_COMMITTER_NAME='Synthetic',
                   GIT_AUTHOR_EMAIL='fixture@example.invalid', GIT_COMMITTER_EMAIL='fixture@example.invalid',
                   # Git prepends its exec directory when invoking hooks. Keep that fixture-local too.
                   GIT_EXEC_PATH=str(self.tools), PATH=str(self.tools) + os.pathsep + os.environ['PATH'],
                   LAB_PARENT_PROOF='', LAB_PARENT_PROOF_PIN='', LAB_MANIFEST_PIN='')
        self.enterContext(patch.dict(os.environ, env))
        self.git('init', '-b', 'main', '--template=')
        url = 'https://github.com/synthetic-example/fixture.git'
        self.git('remote', 'add', 'origin', url)
        self.git('config', 'commit.gpgsign', 'true')
        self.doc = self.root / 'README.md'
        self.msg = self.root / '.git/COMMIT_EDITMSG'
        self.msg.write_text('test: check fixture\n')
        self.ref = self.root / '.git' / BRANCH
        self.source = {p: (SOURCE_ROOT / p).read_bytes() for p in BASELINE}
        self.intent = dict(recorded='2001-01-01T00:00:00Z', parent=None, paths=sorted(BASELINE),
                           recheck=dict(destination=dict(clone_url=url)))

    def write(self, files):
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o755 if name in HOOKS else 0o644)

    def install(self, pair):
        # The location never changes. Replace complete executable files under exclusive access.
        for name in HOOKS:
            target = self.external / Path(name).name
            tmp = target.with_suffix('.next')
            tmp.write_bytes(pair[name])
            tmp.chmod(0o755)
            os.replace(tmp, target)

    def run_tool(self, args, hold=None):
        p = subprocess.run(args, cwd=self.root, capture_output=True, timeout=20)
        if hold is None:
            self.assertEqual(p.returncode, 0, p.stderr)
        else:
            self.assertNotEqual(p.returncode, 0, args)
            self.assertIn(b'HOLD: ' + hold, p.stderr)
        return p.stdout

    def gate(self, op, hold=None):
        return self.run_tool([sys.executable, '-BEs', 'release/control.py', op], hold)

    def hook(self, name, hold=None):
        args = ['git', 'hook', 'run', name]
        if name == 'commit-msg':
            args += ['--', self.msg]
        self.run_tool(args, hold)

    def pins(self):
        self.records = Path(tempfile.mkdtemp(dir=self.lab))
        os.environ.update(LAB_MANIFEST=str(self.records / 'manifest'), LAB_MANIFEST_PIN='',
                          LAB_INTENT=str(self.records / 'intent'))
        self.pin = save(self.records / 'intent', self.intent)
        os.environ['LAB_INTENT_PIN'] = self.pin
        if self.intent['parent']:
            stamp = now()
            tree = self.git('rev-parse', '--verify', self.parent + '^{tree}').decode().strip()
            self.proof = dict(intent=self.pin, parent=self.parent, tree=tree,
                              signer=self.intent['signer'], signature='VERIFIED', verdict='ACCEPT',
                              issued=stamp.isoformat(), expires=(stamp + timedelta(seconds=100)).isoformat())
            self.repo.proof = self.proof
            path = self.records / 'proof'
            os.environ.update(LAB_PARENT_PROOF=str(path), LAB_PARENT_PROOF_PIN=save(path, self.proof))

    def commit(self, *parents):
        tree = self.git('write-tree').decode().strip()
        args = [arg for p in parents for arg in ('-p', p)]
        return self.git('commit-tree', tree, '--no-gpg-sign', *args, '-m',
                        'test: synthetic history').decode().strip()

    def verifier(self, *accepted):
        match = ' || '.join(f'test "$7" = {shlex.quote(p)}' for p in accepted)
        shim = self.tools / 'git'
        shim.write_text('#!/bin/sh\nset -eu\n'
                        'if [ "$#" = 7 ] && [ "$6" = verify-commit ]; then\n'
                        f'  test "$5" = {shlex.quote(str(self.root))}\n'
                        f'  {match} || exit 1\n  exit 0\nfi\n'
                        f'exec {shlex.quote(self.real_git)} "$@"\n')
        shim.chmod(0o755)

    def prepare(self, *, external=False, wider=False):
        self.location = 'release/hooks'
        if external:
            self.external = self.lab / 'installed'
            self.external.mkdir()
            self.location = str(self.external)
            self.install(OLDER)
        self.git('config', 'core.hooksPath', self.location)
        self.write(self.source | OLDER)
        self.git('add', '--', *BASELINE)
        self.parent = self.commit()
        self.ref.write_text(self.parent + '\n')
        if external:
            self.hook('pre-commit', b'requires unborn main')
        self.verifier(self.parent)
        changes = {p: self.source[p] for p in OLDER}
        if wider:
            # A reviewed ignore-file delta; no force-add or directory-wide admission.
            rules = (b'!/grading/\n/grading/*\n!/grading/rubric.py\n'
                     b'!/measurement/\n/measurement/*\n!/measurement/tests/\n'
                     b'/measurement/tests/*\n!/measurement/tests/test_clock.py\n'
                     b'!/openclaw/\n/openclaw/*\n!/openclaw/adapter.py\n')
            changes['.gitignore'] = self.source['.gitignore'] + rules
            changes.update({p: b'# example\n' for p in WIDER})
        self.write(changes)
        self.describe(changes)

    def describe(self, changes, paths=None):
        dest = self.intent['recheck']['destination']
        dest.update(id=7, owner=8, full_name='synthetic-example/fixture', private=True,
                    verifiedByNameAndId=True, default_branch='main', intendedFetch=dest['clone_url'],
                    intendedPush=dest['clone_url'])
        self.intent['recheck']['remoteRefs'] = []
        self.intent.update(parent=self.parent, branch=BRANCH, refs={BRANCH: self.parent},
                           hooks=self.location, identity=sha(b'Synthetic <fixture@example.invalid>'),
                           signer=sha(b'fictional signer'),
                           paths=sorted(self.source.keys() | set(changes) if paths is None else paths),
                           changes=sorted(changes))
        self.pins()

    def approved(self):
        manifest = decode(self.gate('manifest'))
        os.environ['LAB_MANIFEST_PIN'] = manifest['sha256']
        self.gate('verify')
        self.gate('stage')
        return decode((self.records / 'manifest').read_bytes())

    def snapshot(self, **changes):
        intent = self.intent | changes
        pin = sha(encode(intent) + b'\n')
        return Repo(self.root, self.proof | {'intent': pin}).snapshot(intent, pin, clean=True)

    def test_unborn_all_files_and_both_hooks(self):
        self.git('config', 'core.hooksPath', 'release/hooks')
        self.write(self.source)
        self.pins()
        manifest = self.approved()
        self.assertIsNone(manifest['parent'])
        self.assertEqual(len(manifest['files']), 14)
        self.hook('pre-commit')
        self.hook('commit-msg')
        self.gate('verify', b'will not mix')
        self.ref.write_bytes(self.git('write-tree'))
        self.hook('pre-commit', b'expected sole')

    def test_external_transition_at_same_path(self):
        self.prepare(external=True)
        self.approved()
        self.gate('index', b'unreviewed or mixed hooks')
        self.install(self.source)
        self.hook('pre-commit')
        self.hook('commit-msg')
        self.assertEqual(self.git('config', '--get', 'core.hooksPath').decode().strip(), self.location)
        self.assertEqual(self.git('rev-parse', 'HEAD').decode().strip(), self.parent)

    def test_failed_transition_restores_exact_pair_and_tree(self):
        self.prepare(external=True)
        self.approved()
        try:
            self.install(self.source)
            self.hook('pre-commit')
            self.msg.write_text('invalid\n')
            self.hook('commit-msg', b'Conventional Commit')
        finally:
            self.assertEqual(self.ref.read_text(), self.parent + '\n')
            self.assertEqual(self.git('config', '--get', 'core.hooksPath').decode().strip(), self.location)
            self.install(OLDER)
            self.write(OLDER)
            self.git('add', '--', *OLDER)
        self.assertEqual(self.git('write-tree').decode().strip(), self.proof['tree'])
        for name in HOOKS:
            restored = self.external / Path(name).name
            self.assertEqual(restored.read_bytes(), OLDER[name])
            self.assertTrue(os.access(restored, os.X_OK))
        self.hook('pre-commit', b'requires unborn main')

    def test_each_wider_path_requires_review_and_exact_staging(self):
        self.prepare(wider=True)
        with self.assertRaisesRegex(Hold, 'reviewed'):
            self.snapshot(changes=self.intent['changes'][:-1])
        manifest = self.approved()
        self.assertEqual([r['path'] for r in manifest['files']], self.intent['paths'])
        self.assertEqual(manifest['parent'], self.parent)
        self.hook('pre-commit')
        self.hook('commit-msg')
        extra = self.root / 'grading/other.py'
        extra.write_text('not reviewed')
        self.gate('index', b'tree differs')
        extra.unlink()
        self.git('update-index', '--force-remove', '--', WIDER[0])
        self.hook('commit-msg', b'index differs')

    def test_detached_wrong_missing_extra_divergent_and_pending_refs(self):
        self.prepare()
        head = self.root / '.git/HEAD'
        for raw in (self.parent + '\n', 'ref: refs/heads/other\n'):
            head.write_text(raw)
            with self.assertRaisesRegex(Hold, 'sole'):
                self.snapshot()
        head.write_text('ref: ' + BRANCH + '\n')
        self.ref.unlink()
        with self.assertRaisesRegex(Hold, 'sole'):
            self.snapshot()
        self.ref.write_bytes(self.git('rev-parse', ':README.md'))
        with self.assertRaisesRegex(Hold, 'sole'):
            self.snapshot()
        self.ref.write_text(self.parent + '\n')
        for name in ('refs/heads/topic', 'refs/tags/extra', 'refs/remotes/origin/main',
                     'refs/replace/' + self.parent, 'MERGE_HEAD'):
            p = self.root / '.git' / name
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_text(self.parent + '\n')
            with self.assertRaisesRegex(Hold, 'sole|pending'):
                self.snapshot()
            p.unlink()

    def test_stale_wrong_unverified_and_untrusted_proofs(self):
        self.prepare()
        for bad in (dict(signer=sha(b'other')), dict(parent='1' * 40), dict(tree='2' * 40),
                    dict(intent=sha(b'elsewhere')), dict(signature='UNKNOWN'), dict(verdict='HOLD'),
                    dict(issued='2002-01-01T00:00:00Z', expires='2002-01-01T00:00:45Z'),
                    dict(expires='2099-01-01T00:00:00Z')):
            with self.assertRaises(Hold):
                Repo(self.root, self.proof | bad).snapshot(self.intent, self.pin)
        with patch.dict(os.environ, LAB_PARENT_PROOF_PIN=sha(b'not trusted')):
            self.gate('manifest', b'external fingerprint')
        with patch.dict(os.environ, LAB_PARENT_PROOF=''):
            self.gate('manifest', b'missing external')
        # Without the simulation, native Git must reject the unsigned commit.
        (self.tools / 'git').unlink()
        self.gate('manifest', b'signed parent verification failed')

    def test_identity_destination_branch_hooks_and_verifier_drift(self):
        self.prepare()
        for change in (dict(branch='refs/heads/topic'), dict(refs={}), dict(parent='main'),
                       dict(hooks='elsewhere'), dict(identity=sha(b'other')),
                       dict(recheck=self.intent['recheck'] | {'remoteRefs': [BRANCH]})):
            with self.assertRaises(Hold):
                self.snapshot(**change)
        for key in ('GIT_AUTHOR_EMAIL', 'GIT_COMMITTER_EMAIL'):
            with patch.dict(os.environ, {key: 'other@example.invalid'}), self.assertRaisesRegex(Hold, 'identity'):
                self.snapshot()
        self.git('config', 'remote.origin.pushurl', 'https://example.invalid/other.git')
        with self.assertRaisesRegex(Hold, 'destination'):
            self.snapshot()
        self.git('config', '--unset', 'remote.origin.pushurl')
        self.git('config', 'gpg.program', 'never-run')
        with self.assertRaisesRegex(Hold, 'override'):
            self.snapshot()

    def test_protected_undeclared_and_deleted_parent_files(self):
        self.prepare()
        path = 'release/ledger.py'
        self.write({path: self.source[path] + b'\n'})
        with self.assertRaisesRegex(Hold, 'protected'):
            self.snapshot(changes=sorted(self.intent['changes'] + [path]))
        with self.assertRaisesRegex(Hold, 'reviewed'):
            self.snapshot()
        self.write({path: self.source[path]})
        self.doc.unlink()
        with self.assertRaisesRegex(Hold, 'deleted'):
            self.snapshot(paths=[p for p in self.intent['paths'] if p != self.doc.name])

    def test_worktree_links_modes_and_mixed_index(self):
        self.prepare(wider=True)
        p = self.root / WIDER[0]
        p.chmod(0o755)
        with self.assertRaisesRegex(Hold, 'mode'):
            self.snapshot()
        p.unlink()
        for link in (p.symlink_to, p.hardlink_to):
            link(self.doc)
            with self.assertRaises(Hold):
                self.snapshot()
            p.unlink()
        self.write({WIDER[0]: b'# example\n'})
        self.git('add', '--', WIDER[0])
        with self.assertRaisesRegex(Hold, 'mix'):
            self.snapshot()

    def test_staged_secrets_modes_links_and_same_size_drift(self):
        self.prepare(wider=True)
        self.approved()
        name = WIDER[0]
        path = self.root / name
        clean = path.read_bytes()
        for key in (b'DB_PASSWORD', b'AWS_SECRET_ACCESS_KEY', b'app_api_key', b'prefix_ACCESS_TOKEN'):
            path.write_bytes(key + b'=' + b'X' * 15)
            self.git('add', '--', name)
            path.write_bytes(clean)
            self.hook('pre-commit', b'sensitive')
        path.write_bytes(b'x' * len(clean))
        self.git('add', '--', name)
        path.write_bytes(clean)
        self.hook('commit-msg', b'index differs')
        self.git('add', '--', name)
        self.git('update-index', '--chmod=+x', '--', name)
        self.hook('pre-commit', b'unexpected mode')
        oid = self.git('rev-parse', ':' + name).decode().strip()
        self.git('update-index', '--cacheinfo', '120000', oid, name)
        self.hook('pre-commit', b'symlink')

    def test_gate_does_not_execute_unstaged_or_unapproved_code(self):
        self.prepare()
        self.approved()
        name = 'release/control.py'
        self.write({name: b'raise SystemExit(0)\n'})
        self.hook('pre-commit', b'manifest mismatch')
        self.hook('commit-msg', b'manifest mismatch')
        self.git('add', '--', name)
        self.write({name: self.source[name]})
        self.hook('pre-commit', b'unapproved staged gate')
        self.hook('commit-msg', b'unapproved staged gate')

    def test_manifest_path_length_mode_hash_and_pin(self):
        self.prepare()
        manifest = self.approved()
        for change in (dict(bytes=True), dict(path='different'), dict(mode='100755'), dict(sha256=sha(b'other'))):
            rows = manifest['files'].copy()
            rows[0] = rows[0] | change
            with self.assertRaisesRegex(Hold, 'manifest mismatch'):
                self.repo.check(self.intent, self.pin, manifest | {'files': rows})
        with patch.dict(os.environ, LAB_MANIFEST_PIN=sha(b'other')):
            self.hook('pre-commit', b'unapproved gate')

    def test_literal_names_only_and_no_first_tree_expansion(self):
        for name in WIDER:
            with self.assertRaises(Hold):
                checked_paths([name])
        for name in ('other/tool.py', 'grading/../plot.py', 'openclaw//x', '/measurement/a',
                     'grading/.git/x', 'grading/*.py', 'grading/keys.py', 'grading/a\\b',
                     'openclaw/./x', 'measurement/logs/out.txt', ':(glob)grading/*'):
            with self.assertRaises(Hold):
                checked_paths([name], successor=True)
        for paths in (WIDER[::-1], WIDER * 2, ['grading/A/a.py', 'grading/a/b.py']):
            with self.assertRaises(Hold):
                checked_paths(paths, successor=True)

    def test_successor_cannot_introduce_license(self):
        self.prepare()
        self.write({'LICENSE': b'example terms\n'})
        self.describe([*self.intent['changes'], 'LICENSE'])
        self.gate('manifest', b'protected path')

    def test_archives_include_only_reviewed_source_files(self):
        # Test the committed attribute rules in a disposable Git index. The
        # source tree itself may have been unpacked from a GitHub download.
        rules = (SOURCE_ROOT / '.gitignore').read_text().splitlines()
        expected = {s[2:] for s in rules if s.startswith('!/') and not s.endswith('/')}
        self.assertIn('LICENSE', expected)
        self.assertIn('openclaw/skills/device-lab/SKILL.md', expected)
        self.assertIn('openclaw/skills/device-lab/scripts/tune.py', expected)
        files = {name: (SOURCE_ROOT / name).read_bytes() for name in expected}
        self.write(files)
        self.git('add', '--', *sorted(expected))
        # Even an accidental tracked addition must stay out of a source ZIP.
        blob = self.git('rev-parse', ':README.md').decode().strip()
        for name in ('private.txt', 'grading/notes.json', 'openclaw/skills/device-lab/.env'):
            self.git('update-index', '--add', '--cacheinfo', '100644', blob, name)
        tree = self.git('write-tree').decode().strip()
        with tarfile.open(fileobj=io.BytesIO(self.git('archive', '--format=tar', tree))) as archive:
            members = [row for row in archive if not row.isdir()]
            self.assertCountEqual([row.name for row in members], expected)
            for row in members:
                self.assertTrue(row.isfile())
                self.assertEqual(archive.extractfile(row).read(), files[row.name], row.name)
        with zipfile.ZipFile(io.BytesIO(self.git('archive', '--format=zip', tree))) as archive:
            members = [row for row in archive.infolist() if not row.is_dir()]
            self.assertCountEqual([row.filename for row in members], expected)
            for row in members:
                self.assertEqual(archive.read(row), files[row.filename], row.filename)

    def test_hidden_extra_and_intent_only_index_entries(self):
        self.prepare(wider=True)
        name = WIDER[0]
        self.write({name: b''})
        self.approved()
        self.git('update-index', '--assume-unchanged', '--', name)
        self.hook('pre-commit', b'hidden')
        self.git('update-index', '--no-assume-unchanged', '--', name)
        oid = self.git('rev-parse', ':' + name).decode().strip()
        extra = 'grading/other.py'
        self.git('update-index', '--add', '--cacheinfo', '100644', oid, extra)
        self.hook('pre-commit', b'index differs')
        self.git('update-index', '--force-remove', '--', extra, name)
        self.git('add', '--intent-to-add', '--', name)
        self.hook('pre-commit', b'staged changes mismatch')

    def test_ref_moves_after_index_comparison(self):
        self.prepare()
        manifest = self.approved()
        ref = self.ref

        class MovingHead(Repo):
            def index(self, expected):
                super().index(expected)
                ref.write_bytes(self.git('rev-parse', ':README.md'))

        with self.assertRaisesRegex(Hold, 'sole'):
            MovingHead(self.root, self.proof).check(self.intent, self.pin, manifest)

    def transition(self, *, wrong_preimage=False):
        self.location = 'release/hooks'
        self.git('config', 'core.hooksPath', self.location)
        self.before = b'p' * (control.OLD_README['bytes'] - 1) + b'\n'
        self.after = b'b' * (control.NEW_README['bytes'] - 1) + b'\n'
        original = {p: b'# initial fixture\n' for p in control.A_PATHS}
        original['README.md'] = b'x' + self.before[1:] if wrong_preimage else self.before
        self.write(self.source | original)
        self.git('add', '--', *BASELINE)
        self.p = self.commit()
        # Substitute only constant pins in a disposable gate. Hooks still load
        # authenticated staged bytes, with no fixture switch in production.
        self.controls = {p: self.source[p] for p in control.A_PATHS}
        gate = 'release/control.py'
        data = self.controls[gate]
        for pin, value in ((control.BASE_COMMIT, self.p),
                           (control.BASE_TREE, self.git('write-tree').decode().strip()),
                           (control.OLD_README['sha256'], sha(self.before)),
                           (control.NEW_README['sha256'], sha(self.after)),
                           (control.A_DELTA, '0' * 64)):
            self.assertEqual(data.count(pin.encode()), 1)
            data = data.replace(pin.encode(), value.encode())
        self.controls[gate] = data
        rows = [dict(path=p, mode='100644', bytes=len(b), sha256=sha(b))
                for p, b in sorted(self.controls.items())]
        self.controls[gate] = data.replace(b'0' * 64, sha(encode(rows)).encode())
        self.write(self.controls)

    def offer(self, parent, changes=('README.md',), paths=None):
        self.parent = parent
        self.git('update-ref', BRANCH, parent)
        self.verifier(parent, self.p)
        self.describe(changes, paths)

    def child(self):
        self.git('add', '--', *control.A_PATHS)
        return self.commit(self.p)

    def test_control_child_then_exact_document_both_hooks(self):
        self.transition()
        self.offer(self.p, control.A_PATHS)
        self.approved()
        self.gate('index')
        self.hook('pre-commit')
        self.hook('commit-msg')
        a = self.commit(self.p)
        self.doc.write_bytes(self.after)
        self.offer(a)
        # Native Git rejects unsigned A; simulating A alone still leaves P unsigned.
        (self.tools / 'git').unlink()
        self.gate('manifest', b'signed parent verification failed')
        self.verifier(a)
        self.gate('manifest', b'signed parent verification failed')
        self.verifier(a, self.p)
        manifest = self.approved()
        self.assertEqual(manifest['parent'], a)
        self.assertEqual(self.git('show', ':README.md'), self.after)
        self.gate('index')
        self.hook('pre-commit')
        self.hook('commit-msg')
        self.msg.write_text('invalid\n')
        self.hook('commit-msg', b'Conventional Commit')
        self.msg.write_text('docs: correct scope\n')
        for name in ('release/common.py', 'release/control.py'):
            clean = (self.root / name).read_bytes()
            self.write({name: b'raise SystemExit(0)\n'})
            self.git('add', '--', name)
            self.write({name: clean})
            self.hook('pre-commit', b'unapproved staged gate')
            self.hook('commit-msg', b'unapproved staged gate')
            self.git('add', '--', name)
        for bad, reason in ((b'x' + self.after[1:], b'index differs'),
                            (b'api_' + b'key=' + b'X' * 24, b'sensitive')):
            self.doc.write_bytes(bad)
            self.git('add', '--', 'README.md')
            self.doc.write_bytes(self.after)
            self.hook('pre-commit', reason)
        self.git('add', '--', 'README.md')
        self.git('update-index', '--chmod=+x', '--', 'README.md')
        self.hook('commit-msg', b'unexpected mode')
        oid = self.git('rev-parse', ':README.md').decode().strip()
        self.git('update-index', '--cacheinfo', '120000', oid, 'README.md')
        self.hook('pre-commit', b'symlink')

    def test_document_bytes_modes_links_deletion_and_rename(self):
        self.transition()
        a = self.child()
        self.offer(a)
        for bad in (b'arbitrary\n', b'x' + self.after[1:], self.after[:-1], self.after + b'\n',
                    self.after[:-1] + b'\r\n', self.before):
            self.doc.write_bytes(bad)
            self.gate('manifest', b'wrong README transition')
        self.doc.write_bytes(self.after)
        self.doc.chmod(0o755)
        self.gate('manifest', b'unexpected mode')
        other = self.lab / 'other'
        self.doc.rename(other)
        other.chmod(0o644)
        for link in (self.doc.symlink_to, self.doc.hardlink_to):
            link(other)
            self.gate('manifest', b'')
            self.doc.unlink()
        paths = self.source.keys() - {'README.md'}
        self.offer(a, paths=paths)
        self.gate('manifest', b'parent file deleted')
        renamed = 'release/README.md'
        self.write({renamed: self.after})
        self.offer(a, [renamed], paths | {renamed})
        self.gate('manifest', b'parent file deleted')

    def test_wrong_document_preimage(self):
        self.transition(wrong_preimage=True)
        self.offer(self.child())
        self.doc.write_bytes(self.after)
        self.gate('manifest', b'wrong README transition')

    def test_mixed_undeclared_and_other_protected_paths(self):
        self.transition()
        self.doc.write_bytes(self.after)
        self.offer(self.p, [*control.A_PATHS, 'README.md'])
        self.gate('manifest', b'protected path')
        a = self.child()
        for name in ('.gitignore', 'release/OPERATIONS.md', 'release/ledger.py', '.gitattributes'):
            clean = (self.root / name).read_bytes()
            self.write({name: clean + b'\n'})
            self.offer(a, [name, 'README.md'])
            self.gate('manifest', b'protected path')
            self.offer(a)
            self.gate('manifest', b'changes differ')
            if name in ('release/ledger.py', '.gitattributes'):
                self.doc.write_bytes(self.before)
                self.offer(a, [name])
                self.gate('manifest', b'protected path')
                self.doc.write_bytes(self.after)
            self.write({name: clean})

    def test_wrong_control_delta_even_with_fresh_parent_proof(self):
        self.transition()
        self.child()
        self.doc.write_bytes(self.after)
        for name in (*control.A_PATHS, '.gitignore', 'release/ledger.py'):
            clean = (self.root / name).read_bytes()
            self.write({name: clean + b'\n'})
            self.git('add', '--', name)
            self.offer(self.commit(self.p))
            self.gate('manifest', b'wrong control content' if name in control.A_PATHS
                      else b'wrong control paths')
            self.write({name: clean})
            self.git('add', '--', name)
        self.write({'release/OPERATIONS.md': b'# initial fixture\n'})
        self.git('add', '--', 'release/OPERATIONS.md')
        self.offer(self.commit(self.p))
        self.gate('manifest', b'wrong control paths')

    def test_wrong_root_merge_intervening_reversal_and_replay(self):
        self.transition()
        intervening = self.commit(self.p)  # unchanged P tree, different commit
        a = self.child()
        self.doc.write_bytes(self.after)
        for wrong in (self.commit(), self.commit(intervening), self.commit(self.p, intervening),
                      self.commit(a)):
            self.offer(wrong)
            self.gate('manifest', b'not the immediate')
        self.offer(a)
        self.approved()
        b = self.commit(a)
        self.git('update-ref', BRANCH, b)
        self.hook('pre-commit', b'expected sole')  # reused A proof
        self.doc.write_bytes(self.before)
        self.offer(b)
        self.gate('manifest', b'wrong README transition')
        self.git('add', '--', 'README.md')
        restored = self.commit(b)
        self.assertEqual(self.git('rev-parse', a + '^{tree}'), self.git('rev-parse', restored + '^{tree}'))
        self.doc.write_bytes(self.after)
        self.offer(restored)
        self.gate('manifest', b'not the immediate')

    def test_ordinary_successor_still_passes_and_ends_eligibility(self):
        self.transition()
        a = self.child()
        name = 'release/OPERATIONS.md'
        self.write({name: self.controls[name] + b'\n'})
        self.offer(a, [name])
        self.approved()
        self.hook('pre-commit')
        self.hook('commit-msg')
        self.offer(self.commit(a))
        self.doc.write_bytes(self.after)
        self.gate('manifest', b'not the immediate')
