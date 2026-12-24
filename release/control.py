"""Offline unborn and signed-parent gates. No commit, signing, hook installation, push or packaging."""
import argparse
import os
import re
import stat
import subprocess
from pathlib import Path

from common import cli, digest, encode, fields, load, now, raw_file, require, save, sha, text, utc

FORBIDDEN = re.compile(
    r'(?i)(?:^|[./_-])(?:auth|credentials?|secrets?|private|prompts?|promptkits?|transcripts?|'
    r'holdouts?|polic(?:y|ies)|data(?:sets?)?|weights?|engines?|caches?|__pycache__|node_modules|'
    r'env|venv|keys?|token|register|sessions?|logs?|dist|build|models?)(?:$|[./_-])')
SENSITIVE = re.compile(
    r'(?i)-----BEGIN [^-\n]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-(?:proj-)?|xox[baprs]-)'
    r'[a-z\d_-]{12,}|(?:AKIA|ASIA)[A-Z\d]{16}|https?://[^\s/]+:[^\s/]+@|'
    r'\b(?:bearer|basic)\s+[A-Za-z\d._~+/=-]{12,}|'
    r'''(?:\b|(?<=_))(?:passw(?:or)?d|api[_-]?key|access[_-]?(?:token|key(?:[_-]?id)?)|'''
    r'''secret(?:[_-]?(?:access[_-]?)?key)?|client[_-]?secret|authorization)\b["']?'''
    r'''\s*[:=]\s*["']?[^\s"',;]+|\bOC-\d{3,}\b|'''
    r'''["'](?:sessionId|session_key|runId|privateReference|prompt_body|raw_prompt)["']\s*:\s*["']''')
SUBJECT = re.compile(r'(?:build|chore|ci|docs|feat|fix|perf|refactor|revert|style|test)'
                     r'(?:\([a-z0-9][a-z0-9./_-]*\))?!?: \S(?:.*\S)?')


def scan(name, data):
    require(not FORBIDDEN.search(name) and len(data) <= 512 << 10 and b'\0' not in data,
            'excluded path or non-source blob')
    content = data.decode('utf-8')
    require(not SENSITIVE.search(content), 'sensitive staged or source content')


def message(data):
    scan('message', data)
    lines = data.decode().splitlines()
    require(lines and len(lines[0]) <= 72 and SUBJECT.fullmatch(lines[0]) and
            (len(lines) < 2 or not lines[1].strip()), 'Conventional Commit header required')


BRANCH = 'refs/heads/main'
HOOKS = ('release/hooks/commit-msg', 'release/hooks/pre-commit')
CONTROLS = {'.gitignore', 'release/control.py', 'release/test_control.py',
            'release/OPERATIONS.md', *HOOKS}
SOURCE = re.compile(r'(?:measurement|grading|openclaw)/(?:[A-Za-z0-9_][A-Za-z0-9_-]*/)*'
                    r'[A-Za-z0-9_][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*')


# One content transition. These are source pins, not authorization or a future commit ID.
BASE_COMMIT = 'bb419465c2f3a22cc8d6b37cf4c3a75c07cec1bd'
BASE_TREE = '6f0b347b0c352730ff9001dec5ff09cecea8dbe1'
A_PATHS = ('release/OPERATIONS.md', 'release/control.py', 'release/test_control.py')
A_DELTA = '77f5c5fa31721cad4c8b55675a4eb9a9282c852062eacd0c599be0c911410d87'
OLD_README = dict(path='README.md', mode='100644', bytes=867,
                  sha256='c6231bc0be8abf5fa531f72ed1d96f9b699799b113b605fc0f4f9cd8695d0306')
NEW_README = dict(path='README.md', mode='100644', bytes=2307,
                  sha256='111010cd87e289abf57b48bc2817f5c26e4de4b19fbbbce8b99f8d127349caad')


def checked_paths(paths, *, successor=False):
    require(type(paths) is list and paths and all(type(s) is str for s in paths))
    require(paths == sorted(set(paths)), 'need sorted unique paths')
    spelling = {}
    for name in paths:
        require(name in ('.gitignore', '.gitattributes', 'README.md', *HOOKS) or
                re.fullmatch(r'release/[A-Za-z][A-Za-z0-9_]*\.(?:md|py)', name) or
                (successor and (name == 'LICENSE' or SOURCE.fullmatch(name))), 'unsafe literal path')
        require(not FORBIDDEN.search(name), 'excluded path')
        for part in (Path(name), *Path(name).parents):
            require(spelling.setdefault(str(part).casefold(), part) == part, 'case collision')
    return paths


def entry(name, data, mode):
    scan(name, data)
    require(mode == ('100755' if name in HOOKS else '100644'), 'unexpected mode')
    return dict(path=name, bytes=len(data), sha256=sha(data), mode=mode)


def current(proof):
    issued, expires = utc(proof['issued']), utc(proof['expires'])
    require(issued <= now() < expires and (expires - issued).total_seconds() <= 120,
            'stale parent verification')


class Repo:
    def __init__(self, root, proof=None):
        self.root = Path(root).absolute()
        self.proof = proof

    def git(self, *args):
        proc = subprocess.run(['git', '--no-optional-locks', '--no-replace-objects',
                               '--literal-pathspecs', '-C', self.root, *args], capture_output=True,
                              env=dict(os.environ, GIT_ALLOW_PROTOCOL='', GIT_NO_LAZY_FETCH='1'))
        require(proc.returncode == 0, 'signed parent verification failed' if args[0] == 'verify-commit'
                else 'Git check failed')
        require(args[0] != 'for-each-ref' or not proc.stderr, 'unreadable refs')
        return proc.stdout

    def refs(self, parent):
        expected = f'{BRANCH} {parent} \n'.encode() if parent else b''
        require(raw_file(self.root / '.git/HEAD') == f'ref: {BRANCH}\n'.encode() and
                self.git('symbolic-ref', '--no-recurse', 'HEAD') == (BRANCH + '\n').encode() and
                self.git('for-each-ref', '--format=%(refname) %(objectname) %(symref)') == expected,
                'expected sole approved main ref or unborn main')
        if parent:
            require(self.git('rev-parse', '--verify', 'HEAD') == (parent + '\n').encode(),
                    'parent changed')
        require(not any(os.path.lexists(self.root / '.git' / p) for p in (
            'MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'REBASE_HEAD', 'AUTO_MERGE',
            'BISECT_START', 'rebase-apply', 'rebase-merge', 'sequencer', 'index.lock', 'HEAD.lock')),
            'pending Git operation')

    def isolated(self, expected, parent=None):
        g = self.root / '.git'
        require(self.root.resolve() == self.root and g.resolve() == g and g.is_dir())
        require(not any(os.path.lexists(p / '.git') for p in self.root.parents))
        require(not any(os.path.lexists(g / p) for p in ('objects/info/alternates', 'info/grafts',
                    'objects/info/http-alternates', 'commondir', 'worktrees', 'shallow')))
        require(not any(os.environ.get(k) for k in ('GIT_ALTERNATE_OBJECT_DIRECTORIES',
                    'GIT_OBJECT_DIRECTORY', 'GIT_COMMON_DIR', 'GIT_NAMESPACE', 'GIT_GRAFT_FILE',
                    'GIT_SHALLOW_FILE', 'GIT_REPLACE_REF_BASE')))
        index = Path(os.environ.get('GIT_INDEX_FILE', g / 'index')).absolute()
        require(index == g / 'index' and not index.is_symlink(), 'redirected Git index')
        require(not any((g / p).is_symlink() for p in ('objects', 'refs', 'refs/heads', BRANCH,
                                                       'config', 'HEAD', 'packed-refs')))
        require(self.git('rev-parse', '--show-toplevel', '--absolute-git-dir', '--path-format=absolute',
                         '--git-common-dir', '--is-bare-repository').decode().splitlines() ==
                [str(self.root), str(g), str(g), 'false'])
        self.refs(parent)
        require(re.fullmatch(r'https://github\.com/[\w.-]+/[\w.-]+\.git', expected))
        require(self.git('remote') == b'origin\n')
        for opts in ((), ('--push',)):
            require(self.git('remote', 'get-url', *opts, '--all', 'origin').decode().splitlines() == [expected],
                    'destination mismatch')
        require(not any(k.startswith(('filter.', 'url.')) or k in ('core.fsmonitor', 'core.attributesfile',
                        'core.sparsecheckout', 'extensions.partialclone', 'remote.origin.promisor')
                        for k in self.git('config', '--name-only', '--list').decode().lower().splitlines()))

    def successor(self, intent, pin):
        fields(intent, 'recorded parent paths changes branch refs identity signer hooks recheck')
        parent, proof = intent['parent'], self.proof
        require(text(parent) and re.fullmatch('[0-9a-f]{40}|[0-9a-f]{64}', parent) and
                intent['branch'] == BRANCH and intent['refs'] == {BRANCH: parent}, 'unexpected base')
        fields(intent['recheck'], 'destination remoteRefs')
        dest = intent['recheck']['destination']
        fields(dest, 'id owner full_name private verifiedByNameAndId default_branch clone_url '
                     'intendedFetch intendedPush')
        require(all(type(dest[k]) is int and dest[k] > 0 for k in ('id', 'owner')) and
                dest['verifiedByNameAndId'] is dest['private'] is True and
                dest['default_branch'] == 'main' and intent['recheck']['remoteRefs'] == [] and
                dest['intendedFetch'] == dest['intendedPush'] == dest['clone_url'] ==
                'https://github.com/' + dest['full_name'] + '.git', 'unverified destination')
        fields(proof, 'intent parent tree signer signature verdict issued expires')
        require(digest(pin) and proof['intent'] == pin and proof['parent'] == parent and
                digest(intent['signer']) and proof['signer'] == intent['signer'] and
                proof['signature'] == 'VERIFIED' and proof['verdict'] == 'ACCEPT' and
                utc(intent['recorded']) <= utc(proof['issued']), 'parent not approved')
        current(proof)
        self.isolated(dest['clone_url'], parent)
        self.signing()
        for role in ('AUTHOR', 'COMMITTER'):
            ident = self.git('var', 'GIT_' + role + '_IDENT').rstrip(b'\n').rsplit(b' ', 2)
            require(len(ident) == 3 and sha(ident[0]) == intent['identity'], 'identity mismatch')
        # Trust the external, offline signer check, never a repository-supplied verifier.
        local = self.git('config', '--local', '--includes', '--name-only', '--list').lower().splitlines()
        require(not any(k.startswith(b'gpg.') and k.endswith(b'program') for k in local),
                'local signature verifier override')
        self.git('verify-commit', parent)
        require(self.git('rev-parse', '--verify', parent + '^{tree}') ==
                (proof['tree'] + '\n').encode(), 'unapproved parent tree')
        return self.blobs(parent)

    def hooks(self, location, *trees):
        require(text(location) and self.git('config', '--path', '--get', 'core.hooksPath') ==
                (location + '\n').encode(), 'hook location changed')
        directory = self.root / location
        require(directory.resolve() == directory and directory.is_dir(), 'unsafe hook directory')
        installed = []
        for name in HOOKS:
            path = directory / Path(name).name
            require(os.access(path, os.X_OK) and stat.S_IMODE(path.lstat().st_mode) in (0o700, 0o755),
                    'inactive or unsafe hook')
            installed.append(entry(name, raw_file(path), '100755'))
        require(any(installed == [row for row in rows if row['path'] in HOOKS] for rows in trees),
                'unreviewed or mixed hooks')

    def readme_transition(self, parent, old, rows):
        # successor() already verified the signed, externally pinned parent and tree.
        require(old.get('README.md') == OLD_README and NEW_README in rows,
                'wrong README transition')
        require(self.git('cat-file', '-t', parent) == b'commit\n' and
                self.git('rev-list', '--parents', '-1', parent, '--') ==
                f'{parent} {BASE_COMMIT}\n'.encode(), 'not the immediate control successor')
        self.git('verify-commit', BASE_COMMIT)
        require(self.git('rev-parse', '--verify', BASE_COMMIT + '^{tree}') ==
                (BASE_TREE + '\n').encode(), 'wrong control base tree')
        delta = self.git('diff-tree', '-r', '--no-commit-id', '--no-renames', '--no-ext-diff',
                         '--no-textconv', '--name-status', '-z', BASE_COMMIT, parent, '--')
        require(delta == b''.join(b'M\0' + p.encode() + b'\0' for p in A_PATHS),
                'wrong control paths')
        # Bind all three modified entries, including this module. Zero only the
        # embedded digest in its own input; the real manifest is never normalized.
        gate = 'release/control.py'
        data = self.git('cat-file', 'blob', parent + ':' + gate)
        pin = A_DELTA.encode()
        require(data.count(pin) == 1 and sha(data) == old[gate]['sha256'], 'wrong control source')
        masked = entry(gate, data.replace(pin, b'0' * 64), old[gate]['mode'])
        require(sha(encode([masked if p == gate else old[p] for p in A_PATHS])) == A_DELTA,
                'wrong control content')

    def snapshot(self, intent, pin, *, clean=False):
        parent = intent['parent']
        require(utc(intent['recorded']) <= now())
        if parent is None:
            require(self.proof is None and 'changes' not in intent, 'ambiguous first tree')
            self.isolated(intent['recheck']['destination']['clone_url'])
            base = []
        else:
            base = self.successor(intent, pin)
        paths = checked_paths(intent['paths'], successor=parent is not None)
        if clean:
            require(self.blobs() == base, 'will not mix index changes')
        dirs = {str(p) for name in paths for p in Path(name).parents if str(p) != '.'}
        actual = set()
        for folder, subdirs, files in os.walk(self.root, onerror=self.walk_error):
            if Path(folder) == self.root:
                subdirs.remove('.git')
            for d in subdirs:
                p = Path(folder, d)
                require(not p.is_symlink() and str(p.relative_to(self.root)) in dirs, 'unexpected directory')
            actual.update(str(Path(folder, name).relative_to(self.root)) for name in files)
        require(actual == set(paths), 'tree differs from prospective paths')
        rows = []
        for name in paths:
            path = self.root / name
            mode = stat.S_IMODE(path.lstat().st_mode)
            require(mode in (0o644, 0o755))
            rows.append(entry(name, raw_file(path), f'100{mode:o}'))
        if parent is not None:
            old = {row['path']: row for row in base}
            require(old and old.keys() <= set(paths), 'parent file deleted')
            changes = checked_paths(intent['changes'], successor=True)
            if changes == ['README.md']:
                self.readme_transition(parent, old, rows)
            else:
                require(all(p in CONTROLS or SOURCE.fullmatch(p) for p in changes), 'protected path')
            require(changes == [r['path'] for r in rows if old.get(r['path']) != r],
                    'changes differ from reviewed files')
            # Until the staged gate runs, a separate installation may still have the old pair.
            self.hooks(intent['hooks'], base, rows)
            current(self.proof)
        self.refs(parent)
        return dict(version=1, parent=parent, intent=pin, files=rows)

    @staticmethod
    def walk_error(e):
        raise e

    def blobs(self, parent=None):
        data = (self.git('ls-tree', '-rz', '--full-tree', parent) if parent else
                self.git('ls-files', '--stage', '-v', '-z'))
        rows = []
        for raw in data.split(b'\0'):
            if not raw:
                continue
            info, path = raw.split(b'\t', 1)
            if parent:
                mode, kind, oid = info.decode().split()
                require(kind == 'blob', 'non-blob parent entry')
            else:
                tag, mode, oid, stage = info.decode().split()
                require(tag == 'H' and stage == '0', 'hidden or conflicted index entry')
            require(mode in ('100644', '100755'), 'symlink or gitlink')
            require(int(self.git('cat-file', '-s', oid)) <= 512 << 10)
            rows.append(entry(path.decode(), self.git('cat-file', 'blob', oid), mode))
        if rows:
            checked_paths([row['path'] for row in rows], successor=parent is not None or self.proof is not None)
        return rows

    def index(self, manifest):
        require(encode(self.blobs()) == encode(manifest['files']), 'index differs from approved manifest')

    def check(self, intent, pin, manifest, *, stage=False):
        require(encode(self.snapshot(intent, pin, clean=stage)) == encode(manifest), 'manifest mismatch')
        parent = intent['parent']
        changes = intent['changes'] if parent else intent['paths']
        if stage:
            self.git('add', '--', *changes)
        self.index(manifest)
        # The index listing alone cannot distinguish intent-to-add from an empty blob.
        delta = self.git('diff', '--cached', '--ita-invisible-in-index', '--no-renames', '--no-ext-diff',
                         '--no-textconv', '--name-only', '-z', *([parent] if parent else []), '--')
        require(delta == b''.join(p.encode() + b'\0' for p in changes), 'staged changes mismatch')
        if parent:
            require(not self.git('ls-files', '--cached', '--ignored', '--exclude-standard', '-z'),
                    'ignored staged path')
            if not stage:
                self.hooks(intent['hooks'], manifest['files'])
            current(self.proof)
        self.refs(parent)

    def signing(self):
        require(self.git('config', '--bool', '--get', 'commit.gpgSign') == b'true\n',
                'signed commits must be enabled')


def main(root=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='op', required=True)
    sub.add_parser('message').add_argument('file')
    for op in ('manifest', 'verify', 'stage', 'index'):
        cmd = sub.add_parser(op)
        if op == 'index':
            cmd.add_argument('--message-file')
        for key in ('intent', 'intent_pin', 'manifest', 'manifest_pin', 'parent_proof', 'parent_proof_pin'):
            if op == 'manifest' and key == 'manifest_pin':
                continue
            cmd.add_argument('--' + key.replace('_', '-'), default=os.getenv('LAB_' + key.upper()))
    a = p.parse_args()
    if a.op == 'message':
        message(raw_file(a.file))
        return {'message': 'valid'}
    intent = load(a.intent, a.intent_pin)
    proof = None
    if intent['parent'] is not None or a.parent_proof or a.parent_proof_pin:
        require(a.parent_proof and a.parent_proof_pin, 'missing external parent check')
        proof = load(a.parent_proof, a.parent_proof_pin)
    repo = Repo(root or Path(__file__).resolve().parents[1], proof)
    if a.op == 'manifest':
        snapshot = repo.snapshot(intent, a.intent_pin, clean=True)
        return dict(paths=len(snapshot['files']), sha256=save(a.manifest, snapshot))
    manifest = load(a.manifest, a.manifest_pin)
    if a.op == 'verify':
        require(encode(repo.snapshot(intent, a.intent_pin, clean=True)) == encode(manifest), 'tree drift')
    else:
        repo.signing()
        repo.check(intent, a.intent_pin, manifest, stage=a.op == 'stage')
        if a.op == 'index' and a.message_file is not None:
            message(raw_file(a.message_file))
    return dict(paths=len(manifest['files']), operation=a.op)


if __name__ == '__main__':
    cli(main)
