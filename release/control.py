"""First-tree controls. No commit, signing, hook installation, push or packaging."""
import argparse
import os
import re
import stat
import subprocess
from pathlib import Path

from common import cli, encode, load, now, raw_file, require, save, sha, utc

FORBIDDEN = re.compile(
    r'(?i)(?:^|[./_-])(?:auth|credentials?|secrets?|private|prompts?|promptkits?|transcripts?|'
    r'holdouts?|polic(?:y|ies)|data(?:sets?)?|weights?|engines?|caches?|__pycache__|node_modules|'
    r'env|venv|keys?|token|register|sessions?|logs?|dist|build|models?)(?:$|[./_-])')
SENSITIVE = re.compile(
    r'(?i)-----BEGIN [^-\n]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|sk-(?:proj-)?|xox[baprs]-)'
    r'[a-z\d_-]{12,}|(?:AKIA|ASIA)[A-Z\d]{16}|https?://[^\s/]+:[^\s/]+@|'
    r'\b(?:bearer|basic)\s+[A-Za-z\d._~+/=-]{12,}|'
    r'''\b(?:passw(?:or)?d|api[_-]?key|access[_-]?token|secret|client[_-]?secret|authorization)\b["']?'''
    r'''\s*[:=]\s*["']?[a-z\d+/_.=-]{6,}|\bOC-\d{3,}\b|'''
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


def checked_paths(paths):
    require(type(paths) is list and paths and all(type(s) is str for s in paths))
    require(paths == sorted(set(paths)) and len(set(p.casefold() for p in paths)) == len(paths))
    for name in paths:
        require(name in ('.gitignore', '.gitattributes', 'README.md',
                         'release/hooks/commit-msg', 'release/hooks/pre-commit') or
                re.fullmatch(r'release/[A-Za-z][A-Za-z0-9_]*\.(?:md|py)', name), 'unsafe literal path')
        require(not FORBIDDEN.search(name), 'excluded path')
    return paths


def entry(name, data, mode):
    scan(name, data)
    require(mode == ('100755' if name.startswith('release/hooks/') else '100644'), 'unexpected mode')
    return dict(path=name, bytes=len(data), sha256=sha(data), mode=mode)


class Repo:
    def __init__(self, root):
        self.root = Path(root).absolute()

    def git(self, *args):
        return subprocess.check_output(['git', '--no-optional-locks', '--literal-pathspecs',
                                        '-C', self.root, *args], stderr=subprocess.PIPE)

    def isolated(self, expected):
        g = self.root / '.git'
        require(self.root.resolve() == self.root and g.resolve() == g and g.is_dir())
        require(not any(os.path.lexists(p / '.git') for p in self.root.parents))
        require(not any(os.path.lexists(g / p) for p in ('objects/info/alternates',
                    'objects/info/http-alternates', 'commondir', 'worktrees', 'shallow')))
        require(not any(os.environ.get(k) for k in ('GIT_ALTERNATE_OBJECT_DIRECTORIES',
                    'GIT_OBJECT_DIRECTORY', 'GIT_COMMON_DIR')))
        index = Path(os.environ.get('GIT_INDEX_FILE', g / 'index')).absolute()
        require(index == g / 'index' and not index.is_symlink(), 'redirected Git index')
        require(not any(p.is_symlink() for p in (g / 'objects', g / 'refs', g / 'config', g / 'HEAD')))
        require(self.git('rev-parse', '--show-toplevel', '--absolute-git-dir', '--path-format=absolute',
                         '--git-common-dir', '--is-bare-repository').decode().splitlines() ==
                [str(self.root), str(g), str(g), 'false'])
        require(self.git('symbolic-ref', 'HEAD') == b'refs/heads/main\n' and not self.git('for-each-ref'),
                'requires unborn main')
        require(re.fullmatch(r'https://github\.com/[\w.-]+/[\w.-]+\.git', expected))
        require(self.git('remote') == b'origin\n')
        for opts in ((), ('--push',)):
            require(self.git('remote', 'get-url', *opts, '--all', 'origin').decode().splitlines() == [expected],
                    'destination mismatch')
        require(not any(k.startswith(('filter.', 'url.')) or k in ('core.fsmonitor', 'core.attributesfile')
                        for k in self.git('config', '--name-only', '--list').decode().lower().splitlines()))

    def snapshot(self, intent, pin):
        require(intent['parent'] is None and utc(intent['recorded']) <= now())
        self.isolated(intent['recheck']['destination']['clone_url'])
        paths = checked_paths(intent['paths'])
        dirs = {str(p) for name in paths for p in Path(name).parents if str(p) != '.'}
        actual = set()
        for base, subdirs, files in os.walk(self.root, onerror=self.walk_error):
            if Path(base) == self.root:
                subdirs.remove('.git')
            for d in subdirs:
                p = Path(base, d)
                require(not p.is_symlink() and str(p.relative_to(self.root)) in dirs, 'unexpected directory')
            actual.update(str(Path(base, name).relative_to(self.root)) for name in files)
        require(actual == set(paths), 'tree differs from prospective paths')
        rows = []
        for name in paths:
            path = self.root / name
            mode = stat.S_IMODE(path.lstat().st_mode)
            require(mode in (0o644, 0o755))
            rows.append(entry(name, raw_file(path), f'100{mode:o}'))
        return dict(version=1, parent=None, intent=pin, files=rows)

    @staticmethod
    def walk_error(e):
        raise e

    def index(self, manifest):
        rows = []
        for raw in self.git('ls-files', '--stage', '-z').split(b'\0'):
            if not raw:
                continue
            info, path = raw.split(b'\t', 1)
            mode, oid, stage = info.decode().split()
            require(stage == '0' and mode in ('100644', '100755'), 'conflict, symlink or gitlink')
            require(int(self.git('cat-file', '-s', oid)) <= 512 << 10)
            rows.append(entry(path.decode(), self.git('cat-file', 'blob', oid), mode))
        require(encode(rows) == encode(manifest['files']), 'index differs from approved manifest')

    def check(self, intent, pin, manifest, *, stage=False):
        require(encode(self.snapshot(intent, pin)) == encode(manifest), 'manifest mismatch')
        if stage:
            require(not self.git('ls-files', '-z'), 'will not mix staged changes')
            self.git('add', '--', *intent['paths'])
        self.index(manifest)

    def signing(self):
        require(self.git('config', '--bool', '--get', 'commit.gpgSign') == b'true\n',
                'signed commits must be enabled')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='op', required=True)
    sub.add_parser('message').add_argument('file')
    for op in ('manifest', 'verify', 'stage', 'index'):
        cmd = sub.add_parser(op)
        for key in ('intent', 'intent_pin', 'manifest', 'manifest_pin'):
            if op == 'manifest' and key == 'manifest_pin':
                continue
            cmd.add_argument('--' + key.replace('_', '-'), default=os.getenv('LAB_' + key.upper()))
    a = p.parse_args()
    if a.op == 'message':
        message(raw_file(a.file))
        return {'message': 'valid'}
    repo = Repo(Path(__file__).resolve().parents[1])
    intent = load(a.intent, a.intent_pin)
    if a.op == 'manifest':
        require(not repo.git('ls-files', '-z'), 'unexpected index')
        snapshot = repo.snapshot(intent, a.intent_pin)
        return dict(paths=len(snapshot['files']), sha256=save(a.manifest, snapshot))
    manifest = load(a.manifest, a.manifest_pin)
    if a.op == 'verify':
        require(not repo.git('ls-files', '-z') and
                encode(repo.snapshot(intent, a.intent_pin)) == encode(manifest), 'first-tree drift')
    else:
        repo.signing()
        repo.check(intent, a.intent_pin, manifest, stage=a.op == 'stage')
    return dict(paths=len(manifest['files']), operation=a.op)


if __name__ == '__main__':
    cli(main)
