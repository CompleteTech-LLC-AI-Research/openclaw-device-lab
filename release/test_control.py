"""Index operations run only against disposable new repositories."""
import os
import tempfile
import unittest
from pathlib import Path

from common import Hold, encode, sha
from control import Repo, checked_paths, message, scan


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
