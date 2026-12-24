"""Bounded autonomous local inference search and offline decision replay."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import Invalid, canonical, digest, require, vu_rate
import profiles
import search
import system_tuning as system

SCHEMA = 'device-lab/tuning/1'
FILES = ('core', 'search', 'model', 'kernels', 'system_tuning', 'worker', 'tune',
         'profiles', 'engines', 'gguf_adapter')
GOOD_STOPS = ('trial_limit', 'plateau', 'space_exhausted')
MAX_LOG = 32 * 1024 * 1024


def build_digest():
    root = Path(__file__).resolve().parent
    paths = [root / (name + '.py') for name in FILES]
    require(all(p.is_file() and not p.is_symlink() for p in paths), 'incomplete_install')
    return digest({p.name: sha256(p.read_bytes()).hexdigest() for p in paths})


def emit(data):
    sys.stdout.buffer.write(canonical(data) + b'\n')
    sys.stdout.buffer.flush()


class Evidence:
    """One stdout JSONL stream. A separately retained tip detects substitution."""
    def __init__(self):
        self.seq = 0
        self.tip = '0' * 64

    def add(self, kind, data):
        body = dict(seq=self.seq, prior=self.tip, kind=kind, data=data)
        self.tip = digest(body)
        self.seq += 1
        return {**body, 'sha256': self.tip}

    def send(self, kind, data):
        emit(self.add(kind, data))


def summary(report):
    rows = []
    for trial in report['trials']:
        changes = {k: v for k, v in trial['candidate'].items() if trial['before'][k] != v}
        pairs = {}
        for sample in trial['samples']:
            if sample['status'] == 'ok':
                key = (sample['split'], sample['seed'])
                pairs.setdefault(key, {})[sample['lane']] = sample['result']
        measured = []
        for (split, seed), pair in pairs.items():
            a, b = pair.get('incumbent'), pair.get('candidate')
            if not a or not b or (a['case_digest'], a['total']) != (b['case_digest'], b['total']):
                continue
            measured.append(dict(split=split, seed=seed, cases=a['total'],
                                 control_ns=a['elapsed_ns'], candidate_ns=b['elapsed_ns'],
                                 control_peak_bytes=a['peak_bytes'], candidate_peak_bytes=b['peak_bytes'],
                                 saved_basis_points=(a['elapsed_ns'] - b['elapsed_ns']) * 10_000
                                 // a['elapsed_ns']))
        rows.append(dict(trial=trial['number'], change=changes, decision=trial['decision'],
                         reason=trial['reason'], pairs=measured))
    base = report['baseline']
    rate = None
    if any(e.get('decision') == 'baseline' for e in report['events']):
        rate = vu_rate(base['correct'], base['elapsed_ns'])
    return dict(stop=report['stop'], trials=rows, elapsed_ns=report['elapsed_ns'],
                baseline_correct_per_min_ratio=rate,
                recommendation=report['incumbent'] if report['stop'] in GOOD_STOPS else None,
                deployed=False)


def replay(stream, expected_tip):
    chain = Evidence()
    header = report = None
    events = []
    remaining = MAX_LOG
    while raw := stream.readline(remaining + 1):
        remaining -= len(raw)
        require(remaining >= 0 and report is None, 'invalid_log')
        line = json.loads(raw)
        require(type(line) is dict and type(line.get('data')) is dict, 'invalid_log')
        data, kind = line['data'], line['kind']
        require(canonical(chain.add(kind, data)) + b'\n' == raw, 'invalid_chain')
        if chain.seq == 1:
            require(kind == 'plan' and data['schema'] == SCHEMA, 'invalid_plan')
            header = data
        elif kind == 'event':
            events.append(data)
        elif kind == 'outcome':
            report = data
        else:
            raise Invalid('invalid_record')
    require(header is not None, 'empty_log')
    if expected_tip is not None:
        require(expected_tip == chain.tip, 'tip_mismatch')
    if report is None:
        emit(dict(status='incomplete_hold', records=chain.seq, tip=chain.tip,
                  last_event=events[-1]['kind'] if events else None,
                  recommendation=None, deployed=False))
        return 3
    report['events'] = events
    require(canonical(report['plan']) == canonical(header['plan']) and
            search.verify_report(report), 'replay_failed')
    try:
        matches = build_digest() == header['build']
    except (Invalid, OSError):
        matches = False
    result = summary(report)
    if not matches:
        result['recommendation'] = None
    emit(dict(status='replayed' if matches else 'installation_hold', tip=chain.tip,
              schema=SCHEMA, workload=header['workload'], matches_install=matches, **result))
    return 0 if matches and report['stop'] in GOOD_STOPS else 3


def campaign(args):
    require(sys.platform == 'linux' and os.geteuid() != 0, 'unprivileged_linux_required')
    profile = profiles.read(sys.stdin.buffer, args.manifest_sha256)
    base, space = profiles.plan(profile, cuda=args.cuda)
    defaults, controls = system.control_space()
    base.update(defaults)
    space.update(controls)
    if args.axes is not None:
        axes = args.axes.split(',')
        require(len(set(axes)) == len(axes) and set(axes) <= space.keys(), 'invalid_axes')
        space = {k: choices if k in axes else [base[k]] for k, choices in space.items()}
    plan = dict(base=base, space=space, max_trials=0 if args.action == 'baseline' else args.trials,
                seconds=args.seconds, plateau=args.plateau, min_gain_pct=args.gain_pct,
                max_peak_bytes=args.peak_mib * 1024 * 1024)
    search.validate_plan(**plan)
    missing = []
    if profile is not None:
        missing = [n for n in range(1, plan['max_trials'] + 1)
                   if f'confirm-{n}' not in profile['cases']]
        if missing and args.action == 'run':
            print('Missing confirmation groups for planned trials. Use plan to inspect.',
                  file=sys.stderr)
            return 2
    build = build_digest()
    state = digest(system.parent_state())
    header = dict(schema=SCHEMA, build=build, workload=profiles.name(profile),
                  manifest_sha256=args.manifest_sha256, binding=digest(profile),
                  missing_confirmations=missing, runtimes=profiles.versions(profile),
                  controls=state, python=list(sys.version_info[:3]), cuda_requested=args.cuda,
                  utc=datetime.now(timezone.utc).isoformat(), plan=plan)
    if args.action == 'plan':
        emit(header)
        return 0
    evidence = Evidence()
    evidence.send('plan', header)

    def unchanged():
        try:
            return (build_digest() == build and digest(system.parent_state()) == state
                    and profiles.versions(profile) == header['runtimes'])
        except (Invalid, OSError):
            return False

    def runner(config, split, seed, timeout_s):
        require(unchanged(), 'drift')
        payload = dict(controls=state, build=build, config=config, split=split,
                       seed=seed, cuda=args.cuda, profile=profile, binding=header['binding'],
                       runtimes=header['runtimes'])
        result = system.run_worker(payload, min(300, timeout_s))
        if not unchanged():
            return {'error': 'control_drift', 'restored': False}
        return result

    report = search.search(**plan, runner=runner, on_event=lambda e: evidence.send('event', e))
    if not unchanged():
        evidence.send('event', {'kind': 'drift_hold'})
        return 3
    # Emit events once. Replay restores them before independently walking every arm.
    del report['events']
    evidence.send('outcome', report)
    return 0 if report['stop'] in GOOD_STOPS else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest='action', required=True)
    verify = sub.add_parser('verify', allow_abbrev=False, help='replay stdin without invoking a worker')
    verify.add_argument('--tip', help='optional independent final record SHA-256')
    for action in ('plan', 'baseline', 'run'):
        p = sub.add_parser(action, allow_abbrev=False)
        if action != 'baseline':
            p.add_argument('--trials', type=int, default=12)
            p.add_argument('--plateau', type=int, default=10)
            p.add_argument('--gain-pct', type=int, default=5)
            p.add_argument('--axes', help='comma-separated subset of plan fields')
            p.add_argument('--cuda', action='store_true', help='include optional CUDA kernel candidates')
        else:
            p.set_defaults(trials=0, plateau=1, gain_pct=5, axes=None, cuda=False)
        p.add_argument('--seconds', type=int, default=60)
        p.add_argument('--manifest-sha256', metavar='PIN',
                       help='read private ONNX or GGUF manifest from stdin with a trusted SHA-256 pin')
        p.add_argument('--peak-mib', type=int, default=512, help='per-worker peak RSS rejection limit')
    args = parser.parse_args()
    try:
        if args.action == 'verify':
            return replay(sys.stdin.buffer, args.tip)
        return campaign(args)
    except KeyboardInterrupt:
        print('Interrupted. Retain the partial evidence and verify cleanup.', file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        print('Request or evidence refused. Check the skill instructions and input.', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
