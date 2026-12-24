"""Bounded, in-memory coordinate search over a caller-provided runner.

The runner is responsible for enforcing its timeout and for producing truthful
measurements. This module does not grant authority or persist any settings.
"""
import copy
import json
import re
import time

COHORT_POLICY = 'run/1'


def _wire(value):
    def check(v):
        if v is None or type(v) in (str, bool, int):
            return
        if type(v) is list:
            for item in v:
                check(item)
            return
        if type(v) is dict and all(type(k) is str for k in v):
            for item in v.values():
                check(item)
            return
        raise ValueError('non_json_value')
    check(value)
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def _integer(v, lo, hi):
    if type(v) is not int or not lo <= v <= hi:
        raise ValueError('invalid_limit')


def _config(v):
    if type(v) is not dict or not v or len(v) > 16:
        raise ValueError('invalid_config')
    _wire(v)
    if any(type(k) is not str or not k or len(k) > 64 or type(x) not in (str, int, bool)
           or (type(x) is str and len(x) > 128) for k, x in v.items()):
        raise ValueError('invalid_config')


def validate_plan(base, space, max_trials, seconds, plateau, min_gain_pct, max_peak_bytes,
                  strategy='classic', cohort_policy=COHORT_POLICY):
    if cohort_policy != COHORT_POLICY:
        raise ValueError('invalid_cohort_policy')
    _config(base)
    if type(space) is not dict or not space or set(space) != set(base):
        raise ValueError('invalid_space')
    for key, values in space.items():
        if type(values) is not list or not 1 <= len(values) <= 32:
            raise ValueError('invalid_space')
        if any(type(v) is not type(base[key]) for v in values):
            raise ValueError('invalid_space')
        for v in values:
            _config({key: v})
        if len({_wire(v) for v in values}) != len(values) or base[key] not in values:
            raise ValueError('invalid_space')
    _integer(max_trials, 0, 128)
    _integer(seconds, 1, 3600)
    _integer(plateau, 1, 128)
    _integer(min_gain_pct, 1, 100)
    _integer(max_peak_bytes, 1, 2**63-1)
    if strategy not in ('classic', 'coverage') or type(strategy) is not str:
        raise ValueError('invalid_strategy')


def _result(result, config, peak):
    if type(result) is not dict:
        return 'quarantine'
    if result.get('restored') is not True:
        return 'quarantine'
    if 'error' in result:
        if (set(result) in ({'error', 'restored'}, {'error', 'restored', 'elapsed_ns'})
                and type(result['error']) is str
                and re.fullmatch(r'[a-z][a-z0-9_]{0,63}', result['error'])
                and ('elapsed_ns' not in result or
                     (type(result['elapsed_ns']) is int and 0 < result['elapsed_ns'] <= 2**63-1))):
            return 'runner_error'
        return 'invalid_result'
    if set(result) != {'elapsed_ns', 'correct', 'total', 'peak_bytes', 'effective',
                       'case_digest', 'restored', 'details'}:
        return 'invalid_result'
    for key in ('elapsed_ns', 'correct', 'total', 'peak_bytes'):
        if type(result[key]) is not int or not 0 <= result[key] <= 2**63-1:
            return 'invalid_result'
    if result['elapsed_ns'] == 0 or result['peak_bytes'] == 0 or result['total'] == 0 or result['correct'] > result['total']:
        return 'invalid_result'
    if type(result['effective']) is not dict or _wire(result['effective']) != _wire(config):
        return 'effective_mismatch'
    if type(result['case_digest']) is not str or not re.fullmatch(r'[0-9a-f]{64}', result['case_digest']):
        return 'invalid_result'
    if type(result['details']) is not dict:
        return 'invalid_result'
    try:
        _wire(result['details'])
    except (ValueError, RecursionError):
        return 'invalid_result'
    if result['correct'] != result['total']:
        return 'quality_failed'
    if result['peak_bytes'] > peak:
        return 'peak_limit'
    return 'ok'


def search(base, space, runner, *, max_trials=8, seconds=60, plateau=6,
           min_gain_pct=5, max_peak_bytes=8 * 1024 * 1024,
           clock=time.monotonic_ns, on_event=None, strategy='classic',
           cohort_policy=COHORT_POLICY):
    return _search(base, space, runner, max_trials=max_trials, seconds=seconds,
                   plateau=plateau, min_gain_pct=min_gain_pct, max_peak_bytes=max_peak_bytes,
                   clock=clock, on_event=on_event, strategy=strategy,
                   cohort_policy=cohort_policy, legacy_coverage=False)


def _search(base, space, runner, *, max_trials, seconds, plateau, min_gain_pct,
            max_peak_bytes, clock, legacy_coverage, on_event=None, strategy='classic',
            cohort_policy=COHORT_POLICY):
    validate_plan(base, space, max_trials, seconds, plateau, min_gain_pct, max_peak_bytes,
                  strategy, cohort_policy)
    if not callable(runner) or not callable(clock) or (on_event is not None and not callable(on_event)):
        raise ValueError('invalid_callback')
    base, space = copy.deepcopy(base), copy.deepcopy(space)
    plan = dict(base=base, space=space, max_trials=max_trials, seconds=seconds,
                plateau=plateau, min_gain_pct=min_gain_pct, max_peak_bytes=max_peak_bytes)
    if strategy != 'classic':
        plan['strategy'] = strategy
    run_scoped = strategy == 'coverage' and not legacy_coverage
    if run_scoped:
        plan['cohort_policy'] = cohort_policy
    trace, events, trials = [], [], []
    def now():
        n = clock()
        if type(n) is not int or n < 0 or (trace and n < trace[-1]):
            raise ValueError('invalid_clock')
        trace.append(n)
        return n
    start = now()
    deadline = start + seconds * 1_000_000_000
    def event(e):
        events.append(copy.deepcopy(e))
        if on_event is not None:
            on_event(copy.deepcopy(e))
    def arm(config, split, seed, trial, lane):
        remaining = deadline - now()
        if remaining <= 0:
            return None, 'budget_exhausted'
        request = dict(config=copy.deepcopy(config), split=split, seed=seed, trial=trial, lane=lane)
        event(dict(kind='before', **request))
        remaining = deadline - now()
        if remaining <= 0:
            event(dict(kind='after', **request, result=None, status='budget_exhausted'))
            return None, 'budget_exhausted'
        try:
            result = runner(copy.deepcopy(config), split, seed, remaining / 1_000_000_000)
            try:
                _wire(result)
                result = copy.deepcopy(result)
            except (ValueError, RecursionError):
                result = {'error': 'invalid_runner_output', 'restored': False}
        except Exception:
            result = {'error': 'runner_exception', 'restored': False}
        status = _result(result, config, max_peak_bytes)
        event(dict(kind='after', **request, result=copy.deepcopy(result), status=status))
        if now() >= deadline and status != 'quarantine':
            return result, 'budget_exhausted'
        return result, status
    def decide(trial, decision, reason):
        event(dict(kind='decision', trial=trial, decision=decision, reason=reason,
                   incumbent=copy.deepcopy(incumbent)))
    incumbent = copy.deepcopy(base)
    baseline, status = arm(base, 'baseline', 17, 0, 'baseline')
    stop = None
    decide(0, 'baseline' if status == 'ok' else 'stop', status)
    if status != 'ok':
        stop = status
    # Stable across JSON serialization and independent of the input mapping order.
    priority = {'engine': 0, 'variant': 1, 'model': 1, 'quantization': 2,
                'precision': 2, 'context': 3, 'memory': 4, 'affinity': 6,
                'scheduler': 6, 'nice_delta': 6, 'address_mib': 6}
    if strategy == 'coverage':
        priority.update(vm_swappiness=6, sched_autogroup_enabled=6, affinity=7,
                        scheduler=7, nice_delta=7, address_mib=7)
    axes = sorted(space, key=lambda key: (priority.get(key, 5), key))
    axis_cursor = 0
    tried = set()
    misses = 0
    consumed_confirms = set()
    dev_digests = set()
    visited = {_wire(base)}
    counts = {key: 0 for key in axes}
    attempted = {key: [] for key in axes}
    while stop is None and len(trials) < max_trials and misses < plateau:
        candidate = None
        for offset in range(len(axes)):
            idx = (axis_cursor + offset) % len(axes)
            axis = axes[idx]
            for value in space[axis]:
                proposed = dict(incumbent)
                proposed[axis] = value
                key = (_wire(incumbent), _wire(proposed))
                eligible = (_wire(proposed) not in visited if strategy == 'coverage'
                            else key not in tried)
                if _wire(proposed) != _wire(incumbent) and eligible:
                    candidate = proposed
                    tried.add(key)
                    selected_axis = axis
                    counts[axis] += 1
                    axis_cursor = (idx + 1) % len(axes)
                    break
            if candidate is not None:
                break
        if candidate is None:
            stop = 'space_exhausted'
            break
        number = len(trials) + 1
        trial = dict(number=number, before=copy.deepcopy(incumbent), candidate=copy.deepcopy(candidate),
                     samples=[], decision=None, reason=None, after=None)
        trials.append(trial)
        reason = None
        gains = []
        if not run_scoped:
            dev_digests.clear()  # Historical replay checked development within each trial.
        failed_lane = None
        current_confirm = set()
        for split, seed, order in [('dev', 17, ('incumbent', 'candidate')),
                                   ('dev', 29, ('candidate', 'incumbent')),
                                   ('dev', 43, ('incumbent', 'candidate')),
                                   ('confirm-' + str(number), 101, ('candidate', 'incumbent'))]:
            pair = {}
            for lane in order:
                result, status = arm(incumbent if lane == 'incumbent' else candidate,
                                     split, seed, number, lane)
                trial['samples'].append(dict(split=split, seed=seed, lane=lane,
                                             result=result, status=status))
                if strategy == 'coverage' and lane == 'candidate' and result is not None:
                    visited.add(_wire(candidate))
                    value = candidate[selected_axis]
                    if _wire(value) not in {_wire(v) for v in attempted[selected_axis]}:
                        attempted[selected_axis].append(value)
                if status != 'ok':
                    # A failed arm can still expose cases. Preserve the original
                    # failure, including quarantine, while retiring its digest.
                    if (strategy == 'coverage' and (run_scoped or split != 'dev')
                            and type(result) is dict and
                            type(result.get('case_digest')) is str and
                            re.fullmatch(r'[0-9a-f]{64}', result['case_digest'])):
                        seen = dev_digests if split == 'dev' else consumed_confirms
                        seen.add(result['case_digest'])
                    reason = status
                    failed_lane = lane
                    break
                digest = result['case_digest']
                if split == 'dev':
                    # Record both arms even when the pair later fails to match.
                    dev_digests.add(digest)
                    if run_scoped and digest in consumed_confirms:
                        reason = 'confirmation_not_fresh'
                        break
                else:
                    if digest not in current_confirm:
                        fresh = (digest not in consumed_confirms and digest not in dev_digests
                                 and (baseline is None or digest != baseline.get('case_digest')))
                        consumed_confirms.add(digest)
                        current_confirm.add(digest)
                        if not fresh:
                            reason = 'confirmation_not_fresh'
                            break
                pair[lane] = result
            if reason:
                break
            a, b = pair['incumbent'], pair['candidate']
            if a['case_digest'] != b['case_digest'] or a['total'] != b['total']:
                reason = 'cohort_mismatch'
                break
            gains.append(b['elapsed_ns'] * 100 <= a['elapsed_ns'] * (100 - min_gain_pct))
            if strategy == 'coverage' and split == 'dev' and not gains[-1]:
                reason = 'insufficient_gain'
                break
            if split == 'dev' and len(gains) == 3 and not all(gains):
                reason = 'insufficient_gain'
                break
            if split.startswith('confirm-') and not gains[-1]:
                reason = 'insufficient_gain'
                break
        if reason is None:
            incumbent = copy.deepcopy(candidate)
            misses = 0
            decision, reason = 'promote', 'confirmed_gain'
        else:
            misses += 1
            decision = 'reject'
            if reason in ('quarantine', 'budget_exhausted') or failed_lane == 'incumbent':
                stop = reason if reason in ('quarantine', 'budget_exhausted') else 'incumbent_' + reason
                decision = 'stop'
        trial.update(decision=decision, reason=reason, after=copy.deepcopy(incumbent))
        decide(number, decision, reason)
    if stop is None:
        stop = 'plateau' if misses >= plateau else 'trial_limit'
    end = now()
    report = dict(plan=plan, incumbent=incumbent, baseline=baseline, trials=trials,
                  stop=stop, elapsed_ns=end-start, events=events, clock_trace=trace)
    if strategy == 'coverage':
        report['coverage'] = {}
        for axis in axes:
            seen = {_wire(v) for v in attempted[axis]}
            deferred = [dict(value=v, reason=stop) for v in space[axis]
                        if _wire(v) != _wire(base[axis]) and _wire(v) not in seen]
            report['coverage'][axis] = dict(fixed=len(space[axis]) == 1,
                                             candidate_count=counts[axis],
                                             attempted=attempted[axis], deferred=deferred)
    _wire(report)
    return report


def verify_report(report, *, allow_legacy=False):
    """Replay recorded results. Legacy coverage can only be used for archival checks."""
    try:
        _wire(report)
        if type(report) is not dict or type(report['plan']) is not dict:
            return False
        plan = copy.deepcopy(report['plan'])
        ticks = iter(report['clock_trace'])
        calls = iter(e for e in report['events'] if e.get('kind') == 'after' and e.get('result') is not None)
        def replay_clock():
            return next(ticks)
        def replay_runner(config, split, seed, timeout_s):
            call = next(calls)
            if (call['config'], call['split'], call['seed']) != (config, split, seed):
                raise ValueError('replay_request_mismatch')
            return copy.deepcopy(call['result'])
        legacy = plan.get('strategy') == 'coverage' and 'cohort_policy' not in plan
        if legacy and not allow_legacy:
            return False
        rebuilt = _search(plan.pop('base'), plan.pop('space'), replay_runner,
                          clock=replay_clock, legacy_coverage=legacy, **plan)
        return _wire(rebuilt) == _wire(report)
    except (Exception, RecursionError):
        return False
