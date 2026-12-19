"""Run a scripted compact-05 demo or regenerate its offline controls."""

import argparse
from hashlib import sha256
import json

import local_elements
from pipeline_engine import Engine
import scale_pilot
import short_screen
import transfer_router

FIXTURE = scale_pilot.pilot.ROOT / 'fixtures' / 'compact-05-control-manifest.json'
SOURCE_HASH = '628a2a9ab78849ee95966e17f3650b5c77a50e4f742a0a7f6c44e94519d4f1a8'
GOLD_HASH = '543da2d9abac005549511a199f176c599b9e2e9c866b330c67f4ec53d2098bc6'
PLAN_HASHES = (
    'ad6fe707fafe6bfec046d795e64f523a1222991882a66c896d599e4c0babc618',
    'd07c87937174bedab63f2d0c2a0d114faf2215433edfe3157ce969f5ea21724d',
)
EXECUTION_HASHES = (
    '4bb99fdea8b327c1619d5c17c18067f555e465ca9012969e6e641816a424069d',
    'ebeb37192f64d54b157917f463947038b4d5f3540b1d57707bbdb1fdfe477bff',
)


def verify(value, expected, name):
    """value is a JSON value, expected is a SHA-256 hex string, and name
    is the label for mismatch diagnostics. Return None or raise ValueError.
    """
    canonical = json.dumps(value, sort_keys=True, separators=(',', ':'))
    if sha256(canonical.encode('ascii')).hexdigest() != expected:
        raise ValueError(f'Frozen compact-05 reference differs: {name}')


def install(snapshots):
    """snapshots maps Path objects to JSON values. Verify existing snapshots
    and create only missing files. Return None.
    """
    for path, value in snapshots.items():
        if path.exists():
            previous = json.loads(path.read_bytes())
            if isinstance(value, dict) and 'initial_request' in value:
                previous = {key: previous.get(key) for key in value}
            if previous != value:
                raise ValueError(f'Existing reference differs: {path}')
    for path, value in snapshots.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', encoding='utf-8') as output:
                json.dump(value, output, ensure_ascii=False)


def bootstrap():
    """Regenerate verified references for the original runner. Takes no
    parameters and returns None. Existing files must match and are never
    replaced. Generated descriptors contain only status and initial request.
    """
    _, sources = scale_pilot.build()
    gold = scale_pilot.partition(sources)
    verify(sources, SOURCE_HASH, 'sources')
    verify(gold, GOLD_HASH, 'gold')

    corpus = local_elements.local.OUT
    control = transfer_router.CONTROL
    manifest = json.loads(FIXTURE.read_bytes())
    snapshots = {corpus / 'manifest.json': manifest}
    for directory in (corpus, control):
        snapshots[directory / 'sources.json'] = sources
        snapshots[directory / 'gold.json'] = gold
    inherited = json.loads(FIXTURE.with_name('compact-05-inherited-requests.json').read_bytes())
    install({short_screen.hints.ROOT / name: contents for name, contents in inherited.items()})
    model = local_elements.MODEL
    tag = model.replace(':', '_')
    for target in (False, True):
        index = int(target)
        plan = local_elements.planning_request(target, plan_only_text=True)
        execution = local_elements.payload(model, target)
        verify(plan, PLAN_HASHES[index], f'plan request {index}')
        verify(execution, EXECUTION_HASHES[index], f'execution request {index}')
        snapshots[control / f'task-plan-{index}.json'] = dict(
            status='planned', initial_request=plan,
        )
        snapshots[control / f'task-{tag}-1-{index}.json'] = dict(
            status='done', initial_request=execution,
        )

    install(snapshots)
    print(f'Verified {len(sources):,} synthetic IDs and both local control requests per question.')


def replay(cards):
    """cards is an ordered list of synthetic workstation dicts with string
    id, name and user, list-of-string hardware, and newline-delimited or
    list-of-string software titles. Return a JSON dict with initial error,
    title inspection totals, observed matches and submitted station count.
    """
    engine = Engine(cards, array_mode=True, inspect_progress=True,
                    compact_pages=True, require_title_inspection=True)
    pattern = dict(op='query', dataset='all', steps=[
        dict(op='filter', field='software', test='contains', value='Avast'),
    ])
    try:
        engine.execute(pattern)
    except ValueError as error:
        feedback = engine.error_result(pattern, error)['error']
        if 'inspect individual software titles' not in feedback:
            raise
    else:
        raise RuntimeError('Expected the title-inspection gate to reject the first filter')

    titles = engine.execute(dict(op='query', dataset='all', steps=[
        dict(op='distinct', fields=['software']),
    ]))
    matches = []
    offset = 0
    while offset is not None:
        page = engine.execute(dict(op='inspect', dataset=titles['dataset'],
                                   offset=offset, fields=['software']))
        matches.extend(row['software'] for row in page['rows'] if 'Avast' in row['software'])
        offset = page['next_offset']

    antivirus = 'Avast Free Antivirus'
    if antivirus not in matches:
        raise ValueError(f'Example product is absent from the inspected titles: {antivirus}')
    filtered = engine.execute(dict(op='query', dataset='all', steps=[
        dict(op='filter', field='software', test='in', value=[antivirus]),
    ]))
    submitted = engine.execute(dict(op='submit', dataset=filtered['dataset']))
    return dict(stations=len(cards), initial_error=feedback, titles=titles['count'],
                titles_reviewed=page['reviewed'], observed_matches=matches,
                submitted=submitted['count'])


def main():
    """Print scripted replay results or create verified controls. Return None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', default='replay', choices=('replay', 'bootstrap'))
    args = parser.parse_args()
    if args.mode == 'bootstrap':
        bootstrap()
    else:
        cards, _ = scale_pilot.build()
        print(json.dumps(replay(cards), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
