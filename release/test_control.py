"""Index operations run only against disposable new repositories."""
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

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


# A tree-only fixture, NOT a commit or signature. Only the external verification
# response is simulated, in a temporary PATH scoped to the exact fixture and oid.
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
                   LAB_MANIFEST=str(self.lab / 'manifest'), LAB_INTENT=str(self.lab / 'intent'),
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
        self.pin = save(self.lab / 'intent', self.intent)
        os.environ['LAB_INTENT_PIN'] = self.pin
        if self.intent['parent']:
            stamp = now()
            self.proof = dict(intent=self.pin, parent=self.parent, tree=self.parent,
                              signer=self.intent['signer'], signature='VERIFIED', verdict='ACCEPT',
                              issued=stamp.isoformat(), expires=(stamp + timedelta(seconds=100)).isoformat())
            self.repo.proof = self.proof
            path = self.lab / 'proof'
            os.environ.update(LAB_PARENT_PROOF=str(path), LAB_PARENT_PROOF_PIN=save(path, self.proof))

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
        self.parent = self.git('write-tree').decode().strip()
        self.ref.write_text(self.parent + '\n')
        if external:
            self.hook('pre-commit', b'requires unborn main')
        shim = self.tools / 'git'
        shim.write_text('#!/bin/sh\nset -eu\n'
                        'if [ "$#" = 7 ] && [ "$6" = verify-commit ]; then\n'
                        f'  test "$5" = {shlex.quote(str(self.root))}\n'
                        f'  test "$7" = {self.parent}\n  exit 0\nfi\n'
                        f'exec {shlex.quote(self.real_git)} "$@"\n')
        shim.chmod(0o755)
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
        dest = self.intent['recheck']['destination']
        dest.update(id=7, owner=8, full_name='synthetic-example/fixture', private=True,
                    verifiedByNameAndId=True, default_branch='main', intendedFetch=dest['clone_url'],
                    intendedPush=dest['clone_url'])
        self.intent['recheck']['remoteRefs'] = []
        self.intent.update(parent=self.parent, branch=BRANCH, refs={BRANCH: self.parent},
                           hooks=self.location, identity=sha(b'Synthetic <fixture@example.invalid>'),
                           signer=sha(b'fictional signer'), paths=sorted(self.source.keys() | changes.keys()),
                           changes=sorted(changes))
        self.pins()

    def approved(self):
        manifest = decode(self.gate('manifest'))
        os.environ['LAB_MANIFEST_PIN'] = manifest['sha256']
        self.gate('verify')
        self.gate('stage')
        return decode((self.lab / 'manifest').read_bytes())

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
        self.assertEqual(self.git('write-tree').decode().strip(), self.parent)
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
        # Without the simulation, native Git must reject the tree, not attempt signing.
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
