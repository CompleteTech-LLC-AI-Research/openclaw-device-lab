"""Offline evidence checks, never a dispatcher, signer or source of authority."""
import argparse
from datetime import UTC, datetime

from common import (cli, decode, digest, encode, fields, load, now, private, raw_file,
                    require, sha, text, utc)

# Semantic adapters, not plan numbers. Bindings and human-reviewed route text are
# supplied separately and pinned together. Never execute or parse policy prose.
SIMPLE = {
    'identity': 'distinct-identity administrator-receipts writers-fenced',
    'runtime': 'policy-delta profile-grant effective-runtime',
    'enrollment': 'installation-grant enrolled signed-worker independent-status',
    'provision': 'provision-grant cache-staged independent-readback closed',
    'baselineCheck': 'one-use-grant exact-baseline non-consuming-check',
    'baseline': 'one-time-request baseline-only',
    'operation': 'named-operation fresh-grant fenced-lease independent-recheck',
    'package': 'package-scope',
    'installation': 'isolated-install',
    'branch': 'selected-inputs exact-artifact-review',
}
SPECIAL = {'combine', 'promotion', 'retention', 'platform', 'certificate', 'readiness', 'execution'}
STAGES = ('pre', 'certify', 'ready', 'execute', 'post')
EARLIEST = datetime.min.replace(tzinfo=UTC)


def labels(items):
    require(type(items) is list and all(text(s) and '/' not in s for s in items)
            and len(set(items)) == len(items), 'invalid label list')
    return items


class Routes:
    def __init__(self, raw, bindings):
        fields(raw, 'version conditions actionGates scopedGates classAssignments equivalentRequests dispatch milestones')
        fields(bindings, 'roles pluginTasks pluginAction production bootClass')
        require(type(raw['version']) is int and raw['version'] == 2)
        self.roles = bindings['roles']
        require(type(self.roles) is dict and self.roles.keys() == SIMPLE.keys() | SPECIAL)
        self.role = {v: k for k, v in self.roles.items()}
        require(len(self.role) == len(self.roles))
        self.plugin_tasks = labels(bindings['pluginTasks'])
        self.plugin_action = bindings['pluginAction']
        self.production = bindings['production']
        self.boot = bindings['bootClass']
        self.graph = {}
        for row in raw['dispatch']:
            fields(row, 'id requires')
            key = row['id']
            require(text(key) and '/' not in key and key not in self.graph)
            self.graph[key] = labels(row['requires'])
        self.conditions = raw['conditions']
        self.classes = raw['classAssignments']
        self.alias = raw['equivalentRequests']
        self.actions, self.scopes = raw['actionGates'], raw['scopedGates']
        self.milestones = raw['milestones']
        for table in (self.conditions, self.classes, self.alias, self.actions, self.scopes, self.milestones):
            require(type(table) is dict)
            labels(list(table))
        classes = set(labels(list(self.classes.values())))
        require(self.boot in self.classes and not classes.intersection(self.role))
        require(self.conditions.keys() == self.role.keys() | classes and
                self.conditions.keys() <= self.graph.keys(), 'unbound conditional route')
        for k, v in self.conditions.items():
            if k == self.roles['combine']:
                fields(v, 'minimumDistinct verifiedClasses scope')
                require(text(v['scope']) and set(labels(v['verifiedClasses'])) == classes and
                        type(v['minimumDistinct']) is int and 2 <= v['minimumDistinct'] <= len(classes))
                self.minimum = v['minimumDistinct']
            elif k == self.roles['promotion']:
                fields(v, 'sourceAny scope')
                self.sources = labels(v['sourceAny'])
                require(text(v['scope']) and self.sources and set(self.sources) <= self.graph.keys())
            else:
                require(text(v))
        for k, task in self.alias.items():
            require(task not in self.alias and self.graph[k] == self.graph[task])
        require(self.production in self.scopes and self.plugin_action in self.actions and
                self.plugin_tasks and set(self.plugin_tasks) <= self.graph.keys())
        self.producer = {}
        for k, spec in self.actions.items():
            fields(spec, 'scopes tasks preEvidence postEvidence')
            require(set(labels(spec['scopes'])) <= self.scopes.keys())
            require(set(labels(spec['tasks'])) <= self.graph.keys())
            labels(spec['preEvidence'])
            for tag in labels(spec['postEvidence']):
                self.producer.setdefault(tag, set()).add(k)
        for spec in self.scopes.values():
            fields(spec, 'name parents tasks evidence limit')
            require(text(spec['name']) and text(spec['limit']) and
                    set(labels(spec['parents'])) <= self.scopes.keys() and
                    set(labels(spec['tasks'])) <= self.graph.keys())
            labels(spec['evidence'])
        for spec in self.milestones.values():
            fields(spec, 'gate requiredForCertificate')
            require(spec['gate'] in self.scopes and
                    set(labels(spec['requiredForCertificate'])) <= self.graph.keys())
        ordered(self.graph, self.graph)
        ordered({k: v['parents'] for k, v in self.scopes.items()}, self.scopes)


def ordered(graph, roots):
    """Topological closure; no dependency levels or implied numeric order."""
    done, active = {}, set()

    def visit(k):
        require(k in graph and k not in active, 'missing route or cycle')
        if k not in done:
            active.add(k)
            for parent in graph[k]:
                visit(parent)
            active.remove(k)
            done[k] = None

    for root in roots:
        visit(root)
    return list(done)


class Proofs:
    """Receipt bytes are untrusted. An independent, current operator catalog pins
    each admissible proof (including the verifier, exact subject and outcome).
    The caller cannot add an approval by putting it in the evidence bundle.
    """
    def __init__(self, selection, catalog, presented, at):
        fields(catalog, 'selection routes bindings receipts')
        self.binding = sha(encode(selection))
        require(catalog['selection'] == self.binding and type(catalog['receipts']) is dict
                and type(presented) is dict, 'wrong subject or superseded selection')
        self.pins = catalog['receipts']
        self.data = presented
        self.at = at
        self.used = {}
        self.authority = {}

    def need(self, key, verdict='PASS', after=EARLIEST):
        p = self.data.get(key)
        require(p is not None and self.pins.get(key) == sha(encode(p)), 'missing or unverified receipt')
        fields(p, 'key binding issuer reviewer evidence review verdict issued expires')
        require(p['key'] == key and p['binding'] == self.binding and p['verdict'] == verdict,
                'wrong branch or non-passing decision')
        require(text(p['issuer']) and text(p['reviewer']) and p['issuer'] != p['reviewer'] and
                digest(p['evidence']) and digest(p['review']) and p['evidence'] != p['review'],
                'independent evidence required')
        issued = utc(p['issued'])
        require(after <= issued <= self.at < utc(p['expires']), 'stale, premature or expired evidence')
        if 'lease' in key or 'grant' in key:
            require(self.authority.setdefault(p['evidence'], key) == key, 'authority cannot transfer')
        self.used[key] = issued
        return issued


class Gate:
    def __init__(self, routes, selection, proofs):
        fields(selection, 'kind name candidate release artifact attempt previous variant classes devices source')
        self.r, self.s, self.p = routes, selection, proofs
        require(proofs.binding == sha(encode(selection)))
        require(all(digest(selection[k]) for k in ('candidate', 'artifact', 'attempt')))
        require(selection['release'] is None or (digest(selection['release']) and
                selection['release'] != selection['candidate']))
        require(selection['previous'] is None or (digest(selection['previous']) and
                selection['previous'] != selection['attempt']))
        require(selection['variant'] in ('base', 'plugin', 'reboot'))
        self.devices = labels(selection['devices'])
        self.classes = labels(selection['classes'])
        require(all(map(digest, self.devices)) and set(self.classes) <= routes.classes.keys())
        require(selection['source'] is None or selection['source'] in routes.sources)
        self.name = selection['name']
        self.active, self.done = set(), {}

    def checks(self, prefix, names, after=EARLIEST):
        return max(self.p.need(prefix + '/' + tag, after=after) for tag in names.split())

    def condition(self, task, start):
        r, s = self.r, self.s
        role = r.role.get(task)
        prefix = 'check/' + task
        if task not in r.conditions:
            return start
        if role in SIMPLE:
            if role in ('package', 'installation') and s['variant'] == 'plugin':
                start = max(start, *(self.task(k) for k in r.plugin_tasks))
                start = self.p.need(prefix + '/plugin-specific', after=start)
            if role in ('enrollment', 'provision', 'baselineCheck', 'baseline', 'operation'):
                require(self.devices and s['release'], 'missing active device binding')
            if role == 'operation':
                return max(self.checks(prefix + '/' + d, SIMPLE[role], start) for d in self.devices)
            return self.checks(prefix, SIMPLE[role], start)
        require(role not in ('certificate', 'readiness', 'execution'), 'use the named stage')
        require(self.devices and s['release'], 'missing live subject')
        if role == 'platform':
            require(len(self.devices) >= 2)
            needs = 'enrolled independent-platform-proof'
        else:
            require(self.classes, 'no advertised class')
            if role == 'combine':
                require(len(self.classes) >= r.minimum, 'insufficient distinct classes')
                start = max(start, *(self.task(r.classes[c]) for c in self.classes))
                needs = 'actual-compatible-treatments sustained-proof fresh-grant fenced-lease'
            elif role == 'promotion':
                require(s['source'] in r.sources, 'no matching source')
                start = max(start, self.task(s['source']))
                needs = 'actual-matching-source fresh-confirmation scientific-decision verified-promotion'
            elif role == 'retention':
                if s['variant'] == 'reboot':
                    require(r.boot in self.classes)
                    start = max(start, self.task(r.classes[r.boot]))
                needs = 'signed-winner verified-winner matching-readback'
            else:
                require(task in [r.classes[c] for c in self.classes], 'class outside selected claims')
                needs = ('class-controls actual-treatment independent-readback recovery-reserve '
                         'operation-recheck fresh-grant fenced-lease')
                if task == r.classes[r.boot]:
                    needs += ' boot-inverse'
        return max(self.checks(prefix + '/' + d, needs, start) for d in self.devices)

    def task(self, task):
        if task in self.done:
            return self.done[task]
        require(task in self.r.graph and task not in self.active, 'missing or cyclic task')
        self.active.add(task)
        start = max((self.task(t) for t in self.r.graph[task]), default=EARLIEST)
        rule = self.r.alias.get(task, task)
        start = self.condition(rule, start)
        end = self.p.need('task/' + task, 'ACCEPT', start)
        self.active.remove(task)
        self.done[task] = end
        return end

    def evidence(self, tags):
        for tag in tags:
            producers = self.r.producer.get(tag, set())
            if producers:
                require(len(producers) == 1 and self.name not in producers, 'circular postcondition')
                self.p.need('post/' + next(iter(producers)) + '/' + tag)
            else:
                self.p.need('evidence/' + tag)

    def scope(self, scope):
        require(scope in self.r.scopes, 'unknown scope')
        spec = self.r.scopes[scope]
        for parent in spec['parents']:
            self.scope(parent)
        for task in spec['tasks']:
            self.task(task)
        self.evidence(spec['evidence'])
        if scope == self.r.production:
            require(self.classes and self.devices, 'empty production claim')
            for c in self.classes:
                self.task(self.r.classes[c])
            if len(self.devices) > 1:
                self.task(self.r.roles['platform'])

    def stage(self, role):
        task = self.r.roles[role]
        for parent in self.r.graph[task]:
            if parent not in self.done:
                self.task(parent)
        cutoff = max(self.p.used.values(), default=EARLIEST)
        self.done[task] = self.p.need('task/' + task, 'ACCEPT', cutoff)
        self.p.need('decision/' + role, 'PASS', self.done[task])

    def check(self, stage):
        r, name, kind = self.r, self.name, self.s['kind']
        require(not self.p.used and stage in STAGES and text(name))
        if kind == 'task':
            require(stage == 'pre')
            self.task(name)  # accepted evidence, not permission to run it
            return
        if kind == 'action':
            require(name in r.actions)
            spec = r.actions[name]
            if name == r.plugin_action:
                require(self.s['variant'] == 'plugin')
            for scope in spec['scopes']:
                self.scope(scope)
            for task in spec['tasks']:
                self.task(task)
            self.evidence(spec['preEvidence'])
        else:
            require(kind in ('scope', 'milestone') and stage in ('pre', 'certify'))
            if kind == 'milestone':
                cert = r.milestones[name]
                self.scope(cert['gate'])
                for task in cert['requiredForCertificate']:
                    if task != r.roles['certificate']:
                        self.task(task)
            else:
                self.scope(name)
        if stage == 'pre':
            return
        self.stage('certificate')
        if stage == 'certify':
            return
        self.stage('readiness')
        if stage == 'ready':
            return
        if self.s['previous'] is not None:
            self.p.need('previous/reconciled')
        grant = self.p.need('action/explicit-grant', after=max(self.p.used.values()))
        if stage == 'execute':
            return
        attempt = self.p.need('action/attempt', after=grant)
        for tag in spec['postEvidence']:
            self.p.need('post/' + name + '/' + tag, after=attempt)
        self.stage('execution')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('routes', 'bindings', 'catalog', 'pin', 'bundle'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    args = parser.parse_args()
    catalog = load(args.catalog, args.pin)
    routes = Routes(load(args.routes, catalog['routes']), load(args.bindings, catalog['bindings']))
    bundle = decode(raw_file(private(args.bundle)))
    fields(bundle, 'selection receipts')
    proofs = Proofs(bundle['selection'], catalog, bundle['receipts'], now())
    Gate(routes, bundle['selection'], proofs).check(args.stage)
    return dict(stage=args.stage, matched=len(proofs.used), authority='NONE')


if __name__ == '__main__':
    cli(main)
