"""Fictional graph, receipts and operator pins. No deployment or authority."""
import copy
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from common import Hold, decode, encode, save, sha, utc
from routes import Gate, Proofs, Routes, SIMPLE, SPECIAL

WHEN = '2001-01-01T00:00:00Z'
UNTIL = '2099-01-01T00:00:00Z'


def h(tag):
    return sha(tag.encode())


def scope(tasks, evidence, parents=()):
    return dict(name='sample', limit='sample', parents=list(parents), tasks=tasks, evidence=evidence)


def action(tasks, pre, post):
    return dict(scopes=[], tasks=tasks, preEvidence=pre, postEvidence=post)


def fixture():
    roles = {k: 'mock-' + k for k in sorted(SIMPLE.keys() | SPECIAL)}
    bindings = dict(roles=roles, pluginTasks=['extra'], pluginAction='extension',
                    production='claims', bootClass='restart')
    graph = {v: [] for v in roles.values()}
    graph.update(root=[], middle=['root'], portable=['middle', roles['branch'], roles['installation']],
                 extra=[], worker=[], movie=[], ballot=[], sample=[], other=[],
                 cold=[roles['operation']], hot=[roles['operation']], alias=['middle'])
    graph['regular'] = ['middle']
    graph[roles['installation']] = [roles['package']]
    graph[roles['retention']] = [roles['promotion']]
    graph[roles['readiness']] = [roles['certificate']]
    graph[roles['execution']] = [roles['readiness']]
    conditions = {k: 'sample' for k in [*roles.values(), 'cold', 'hot']}
    conditions[roles['combine']] = dict(minimumDistinct=2, verifiedClasses=['hot', 'cold'], scope='sample')
    conditions[roles['promotion']] = dict(sourceAny=['sample', 'hot', 'cold'], scope='sample')
    raw = dict(version=2, dispatch=[dict(id=k, requires=v) for k, v in graph.items()],
               conditions=conditions, classAssignments={'restart': 'cold', 'speed': 'hot'},
               equivalentRequests={'alias': 'regular'},
               scopedGates={'portable-only': scope(['portable'], ['clean']),
                            'contest': scope(['movie'], ['visible']),
                            'bonus': scope([], ['filed'], ['contest']),
                            'claims': scope([roles['combine'], roles['retention']], ['observed'])},
               actionGates={'extension': action([roles['installation']], [], ['listed']),
                            'upload': action(['movie'], ['rights'], ['visible']),
                            'survey': action(['ballot'], ['eligible'], ['filed'])},
               milestones={'sample': dict(gate='portable-only',
                                          requiredForCertificate=['other', roles['certificate']])})
    return raw, bindings


class Checker(unittest.TestCase):
    def setUp(self):
        self.raw, self.bindings = fixture()
        self.roles = self.bindings['roles']
        self.select('scope', 'portable-only')

    def select(self, kind, name, **kwargs):
        self.s = dict(kind=kind, name=name, candidate=h('candidate'), release=None,
                      artifact=h('artifact'), attempt=h('attempt'), previous=None, variant='base',
                      classes=[], devices=[], source=None) | kwargs
        self.data = {}
        self.catalog = dict(routes=sha(encode(self.raw)), bindings=sha(encode(self.bindings)),
                            selection=sha(encode(self.s)), receipts={})

    def add(self, *keys, **overrides):
        for k in keys:
            p = dict(key=k, binding=self.catalog['selection'], issuer='synthetic', reviewer='separate',
                     evidence=h(k), review=h('review:' + k), verdict='ACCEPT' if k.startswith('task/')
                     else 'PASS', issued=WHEN, expires=UNTIL) | overrides
            self.data[k] = p
            self.catalog['receipts'][k] = sha(encode(p))

    def tasks(self, *tasks):
        self.add(*('task/' + t for t in tasks))

    def checks(self, task, tags):
        self.add(*('check/' + task + '/' + tag for tag in tags.split()))

    def simple(self, role):
        self.tasks(self.roles[role])
        self.checks(self.roles[role], SIMPLE[role])

    def check(self, stage='pre'):
        p = Proofs(self.s, self.catalog, self.data, utc('2002-01-01T00:00:00Z'))
        Gate(Routes(self.raw, self.bindings), self.s, p).check(stage)
        return p.used

    def held(self, stage='pre', reason=None):
        with self.assertRaisesRegex(Hold, reason or '.'):
            self.check(stage)

    def portable(self):
        self.tasks('root', 'middle', 'portable')
        for k in ('branch', 'package', 'installation'):
            self.simple(k)
        self.add('evidence/clean')

    def test_skill_does_not_require_video_or_worker(self):
        self.portable()
        self.add('task/worker', verdict='EXCLUDED')
        used = self.check()
        self.assertNotIn('task/worker', used)
        self.assertNotIn('task/movie', used)
        self.held('ready')

    def test_transitive_parent_omission_or_rejection(self):
        self.portable()
        del self.data['task/root']
        self.held()
        for verdict in ('COMPLETE', 'REJECT', 'EXCLUDED', True):
            self.add('task/root', verdict=verdict)
            self.held()
        self.add('task/root', issued='2001-02-01T00:00:00Z')
        self.held(reason='stale')

    def test_exact_artifact_review_and_independence(self):
        self.portable()
        tag = 'check/' + self.roles['branch'] + '/exact-artifact-review'
        for bad in (dict(binding=h('elsewhere')), dict(reviewer='synthetic'), dict(expires=WHEN)):
            self.add(tag, **bad)
            self.held()
        self.add(tag)
        for field in ('artifact', 'candidate', 'release', 'attempt'):
            saved = self.s[field]
            self.s[field] = h('substitution')
            self.held()
            self.s[field] = saved

    def test_competition_needs_upload_receipt_not_report(self):
        self.select('scope', 'contest')
        self.tasks('movie')
        self.add('evidence/visible')
        self.held()
        self.add('post/upload/visible')
        self.check()

    def test_scoped_parent_not_inherited_from_child(self):
        self.select('scope', 'bonus')
        self.add('post/survey/filed')
        self.held()
        self.tasks('movie')
        self.add('post/upload/visible')
        self.check()

    def phase(self, name):
        self.tasks(self.roles[name])
        self.add('decision/' + name)

    def test_survey_cannot_require_its_own_future_receipt(self):
        self.select('action', 'survey')
        self.tasks('ballot')
        self.add('evidence/eligible')
        self.check()
        self.raw['actionGates']['survey']['preEvidence'].append('filed')
        self.add('post/survey/filed')
        self.held(reason='circular')

    def test_attempted_survey_pre_execute_and_post_are_separate(self):
        self.select('action', 'survey', previous=h('previous'))
        self.tasks('ballot')
        self.add('evidence/eligible')
        self.check()
        self.held('certify')
        self.phase('certificate')
        self.check('certify')
        self.tasks(self.roles['readiness'])
        self.held('ready')
        self.add('decision/readiness', verdict='COMPLETE')
        self.held('ready')
        self.phase('readiness')
        self.check('ready')
        self.held('execute')
        self.add('action/explicit-grant')
        self.held('execute')
        self.add('previous/reconciled')
        self.check('execute')
        self.add('action/attempt')
        self.phase('execution')
        self.held('post')
        self.add('post/survey/filed')
        self.check('post')

    def test_milestone_and_optional_extension_isolation(self):
        self.select('milestone', 'sample')
        self.portable()
        self.held()
        self.tasks('other')
        self.check()
        self.phase('certificate')
        self.check('certify')
        self.select('action', 'extension', variant='plugin')
        self.simple('installation')
        self.simple('package')
        self.held()
        self.tasks('extra')
        for role in ('installation', 'package'):
            self.checks(self.roles[role], 'plugin-specific')
        self.check()

    def live(self, task, classes=None, **kw):
        self.select('task', task, classes=classes or ['restart'], devices=[h('unit')],
                    release=h('active'), **kw)

    def device(self, task, tags):
        self.tasks(task)
        self.checks(task + '/' + h('unit'), tags)

    def treatment(self, task):
        self.device(self.roles['operation'], SIMPLE['operation'])
        self.device(task, 'class-controls actual-treatment independent-readback recovery-reserve '
                          'operation-recheck fresh-grant fenced-lease')

    def test_missing_boot_inverse(self):
        self.live('cold')
        self.treatment('cold')
        self.held()
        self.device('cold', 'boot-inverse')
        self.check()

    def test_forged_expired_or_reused_lease(self):
        self.live('hot', ['speed'])
        self.treatment('hot')
        key = 'check/hot/' + h('unit') + '/fenced-lease'
        self.check()
        self.data[key] = True
        self.held()
        self.add(key)
        self.data[key]['evidence'] = h('not in catalog')
        self.held(reason='unverified')
        self.add(key, expires=WHEN)
        self.held(reason='expired')
        self.add(key, evidence=h('check/' + self.roles['operation'] + '/' + h('unit') + '/fenced-lease'))
        self.held(reason='transfer')

    def test_retained_claim_without_verified_winner_and_reboot(self):
        self.live(self.roles['retention'], source='sample', variant='reboot')
        self.tasks('sample')
        self.device(self.roles['promotion'], 'actual-matching-source fresh-confirmation scientific-decision verified-promotion')
        self.device(self.roles['retention'], 'signed-winner matching-readback')
        self.held()
        self.treatment('cold')
        self.device('cold', 'boot-inverse')
        self.held()
        self.device(self.roles['retention'], 'verified-winner')
        self.check()
        del self.data['task/sample']
        self.held()

    def test_combination_needs_distinct_actual_classes(self):
        self.live(self.roles['combine'], ['speed'])
        self.held(reason='distinct')
        self.live(self.roles['combine'], ['speed', 'speed'])
        self.held()
        self.live(self.roles['combine'], ['speed', 'restart'])
        self.treatment('hot')
        self.treatment('cold')
        self.device('cold', 'boot-inverse')
        self.device(self.roles['combine'], 'actual-compatible-treatments sustained-proof fresh-grant fenced-lease')
        self.check()
        del self.data['task/hot']
        self.held()

    def test_production_per_device_per_class_no_order_between_siblings(self):
        self.select('scope', 'claims', classes=['speed', 'restart'], devices=[h('unit'), h('second')],
                    release=h('live'), source='sample')
        self.add('evidence/observed')
        self.tasks('sample')
        for device in self.s['devices']:
            for task, checks in (
                (self.roles['operation'], SIMPLE['operation']),
                (self.roles['combine'], 'actual-compatible-treatments sustained-proof fresh-grant fenced-lease'),
                (self.roles['promotion'], 'actual-matching-source fresh-confirmation scientific-decision verified-promotion'),
                (self.roles['retention'], 'signed-winner verified-winner matching-readback'),
                (self.roles['platform'], 'enrolled independent-platform-proof')):
                self.tasks(task)
                self.checks(task + '/' + device, checks)
            for task in ('hot', 'cold'):
                self.tasks(task)
                self.checks(task + '/' + device, 'class-controls actual-treatment independent-readback '
                            'recovery-reserve operation-recheck fresh-grant fenced-lease')
            self.checks('cold/' + device, 'boot-inverse')
        # Later evidence on one sibling cannot invalidate an earlier, independent one.
        self.add('task/' + self.roles['combine'], issued='2001-05-01T00:00:00Z')
        self.check()
        del self.data['check/cold/' + h('second') + '/boot-inverse']
        self.held()

    def test_platform_requires_additional_independent_enrollment(self):
        task = self.roles['platform']
        self.live(task)
        self.held()
        self.select('task', task, devices=[h('unit'), h('other')], release=h('live'))
        self.device(task, 'enrolled independent-platform-proof')
        self.held()
        self.checks(task + '/' + h('other'), 'enrolled independent-platform-proof')
        self.check()

    def test_every_simple_rule_blocks_incomplete_evidence(self):
        for role, needed in SIMPLE.items():
            with self.subTest(role=role):
                task = self.roles[role]
                self.live(task)
                if role == 'installation':
                    self.simple('package')
                self.tasks(task)
                self.held()
                if role == 'operation':
                    self.device(task, needed)
                else:
                    self.simple(role)
                self.check()

    def test_alias_unknown_rule_direct_stage_and_cycle(self):
        self.select('task', 'alias')
        self.tasks('alias', 'middle')
        self.held()
        self.tasks('root')
        self.check()
        self.select('task', self.roles['certificate'])
        self.phase('certificate')
        self.held(reason='named stage')
        for mutation in ('unknown', 'cycle', 'duplicate'):
            raw = copy.deepcopy(self.raw)
            if mutation == 'unknown':
                raw['conditions']['other'] = 'new condition'
            elif mutation == 'cycle':
                raw['dispatch'][0]['requires'] = [raw['dispatch'][0]['id']]
            else:
                raw['dispatch'].append(raw['dispatch'][0])
            with self.assertRaises(Hold):
                Routes(raw, self.bindings)

    def test_cli_cross_checks_inputs_against_separate_catalog(self):
        self.portable()
        with tempfile.TemporaryDirectory(dir=os.environ['LAB_SCRATCH'], prefix='fixture-') as tmp:
            directory = Path(tmp)
            self.catalog['routes'] = save(directory / 'graph', self.raw)
            self.catalog['bindings'] = save(directory / 'adapter', self.bindings)
            pin = save(directory / 'catalog', self.catalog)
            save(directory / 'bundle', dict(selection=self.s, receipts=self.data))
            command = [sys.executable, '-BEs', Path(__file__).with_name('routes.py'),
                       '--routes', directory / 'graph', '--bindings', directory / 'adapter',
                       '--catalog', directory / 'catalog', '--bundle', directory / 'bundle',
                       '--stage', 'pre', '--pin', pin]
            self.assertEqual(decode(subprocess.check_output(command))['authority'], 'NONE')
            command[-1] = h('untrusted')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
