"""Reproduce the original blank-candidate prerequisite audit, not a delivery check."""
import argparse
from pathlib import Path

from common import cli, encode, fields, load, now, require, utc
from ledger import complete, journal, kind
from routes import Routes, ordered


def identity(dest, ready, intent, turn, accepted):
    require(ready == intent['recheck'] and ready['oc'] == turn['id'] == intent['oc'] and
            ready['scope'] == intent['scope'] and ready['emptyLocal'] is True)
    current, old, local = dest['current'], dest['preserved'], dest['local']
    require(encode(current) == encode(ready['destination']) and
            old['id'] == ready['original'] != current['id'] and
            old['full_name'] == current['full_name'] + '-2' and
            old['private'] is True and old['verifiedByNameAndId'] is True)
    require(dest['orgID'] == intent['owner'] and type(intent['owner']) is int and
            current['full_name'].split('/')[0] == dest['organization'] and
            type(current['id']) is int and current['verifiedByNameAndId'] is True and
            current['private'] is True and current['visibility'] == 'private' and
            current['permissions']['admin'] is True and current['default_branch'] == 'main')
    require(all(current[k] is False for k in ('archived', 'disabled', 'fork')) and
            all(type(current[k]) is int and current[k] == 0 for k in (
                'size', 'branches', 'tags', 'remoteRefCount', 'keys', 'hooks', 'rulesets', 'forks',
                'actions/workflows', 'actions/runs?status=queued', 'actions/runs?status=in_progress')))
    require(current['matchingRefs'] == 'Git Repository is empty.' and
            current['clone_url'] == current['intendedFetch'] == current['intendedPush'] ==
            'https://github.com/' + current['full_name'] + '.git')
    require(local['ownerMatches'] is True and local['existingEntries'] == 0 and
            'absent' in local['gitdir'] and 'No local origin' in local['remoteResolution'])
    seen, started = utc(ready['observed']), utc(intent['recorded'])
    require(accepted <= utc(dest['start']) <= utc(dest['end']) <= seen <= started <= now()
            and (started - seen).total_seconds() <= 120, 'invalid first-write recheck')


def bootstrap(routes, data, intent):
    records = {r['id']: r for r in data['records']}
    turn = records[data['current']]
    require(turn['id'] == intent['oc'] and turn['plan'] == intent['plan'] and
            turn.get('status') == 'reserved' and intent['parent'] is None and
            turn['model'] == intent['model'] and turn['remainingUSD'] > 0 and
            turn['concurrency'] == 1 and utc(turn['utc']) <= utc(intent['recorded']))
    graph, accepted = routes.graph, data['prerequisites']
    tasks = ordered(graph, graph[turn['plan']])
    require(set(tasks) == accepted.keys() and set(tasks) & routes.conditions.keys() ==
            {routes.roles['identity']}, 'wrong bootstrap closure')
    previous, latest, reviewers = None, {}, set()
    for row in data['records']:
        require(row['plan'] in graph and row['base_revision'] is None)
        if previous:
            require(utc(previous['native']['end']) <= utc(row['utc']))
        if row is not turn:
            require(not row['paths'] and row['scope'] == data['records'][0]['scope'])
        if row.get('verdict'):
            v = row['verdict']
            latest[v['appliesTo']] = v
            reviewers.add((row['actor'], row['model'], row['effort']))
        else:
            require(all(row[k] == turn[k] for k in ('actor', 'model', 'effort')))
        previous = row
    require(len(reviewers) == 1 and next(iter(reviewers))[1] != turn['model'])
    for plan in tasks:
        v = accepted[plan]
        require(latest.get(plan) == v and v['verdict'] == 'ACCEPT' and v['appliesTo'] == plan)
        target = records[v['target']]
        require(complete(target) and utc(v['time']) <= utc(turn['utc']))
        while kind(target, records) == 'correction':
            rejected = records[target['parentOC']]
            require(rejected['verdict']['verdict'] == 'CHANGES REQUIRED' and
                    rejected['verdict']['appliesTo'] == plan)
            target = records[rejected['parentOC']]
        require(target['plan'] == plan and complete(target))
        for parent in graph[plan]:
            require(utc(accepted[parent]['time']) <= utc(target['utc']), 'late parent acceptance')
    return len(tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('db', 'head', 'handoff', 'intent', 'pin', 'bindings', 'bindings-pin'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    root = Path(args.handoff)
    intent = load(args.intent, args.pin)
    hashes = load(root / 'metadata-hashes.json', intent['metadata'])
    fields(hashes, 'register.json routes.json destination.json')
    require(hashes == intent['inputs'])
    entries = {k: load(root / k, pin) for k, pin in hashes.items()}
    ready = load(root / 'ready.json', intent['ready'])
    routes = Routes(entries['routes.json'], load(args.bindings, args.bindings_pin))
    data = entries['register.json']
    with journal(args.db, head=args.head) as log:
        log.compare(data, hashes['register.json'])
        require(len(log.records) == len(data['records']) and 'native' not in log.records[data['current']],
                'bootstrap is historical only')
        count = bootstrap(routes, data, intent)
        v = data['prerequisites'][routes.roles['identity']]
        identity(entries['destination.json'], ready, intent, data['records'][-1], utc(v['time']))
        return dict(dependencies=count, routes=len(routes.graph), conditions=len(routes.conditions),
                    candidate='unborn', current='reserved', authority='NONE')


if __name__ == '__main__':
    cli(main)
