"""Run the four 100k tasks once, evaluating each locally from independent labels."""
import argparse
import json
import os
from pathlib import Path

import native_pilot as pilot
from scale_cards import build, SEED
from scale_report import report

OUT = pilot.ROOT / 'runs' / 'scale-100k-01'
MANAGER = 'Symantec Endpoint Protection Manager'


def partition(sources):
    """sources maps synthetic station ID strings to template ID strings.
    Return a dict with lists of station IDs under with, without and neutral.
    """
    reference = json.loads((pilot.ROOT/'data/labels.json').read_text())
    groups = {'with': [], 'without': [], 'neutral': []}
    for station, source in sources.items():
        products = set(reference[source]['counted_antiviruses'])
        group = 'with' if products - {MANAGER} else 'neutral' if products else 'without'
        groups[group].append(station)
    if [len(groups[k]) for k in ('with','without','neutral')] != [50000,48750,1250]:
        raise ValueError('Unexpected reference totals')
    return groups


def prepare(folder):
    """folder is a Path to this run. Save local reference and return ordered synthetic card dicts."""
    cards, sources = build()
    if len(cards)!=100000 or set(sources)!={row['id'] for row in cards}:
        raise ValueError('Station identity mismatch')
    gold=partition(sources)
    manifest=dict(seed=SEED, stations=len(cards), templates=80, per_profile=1250,
        distinct_software_sets=len({tuple(sorted(c["software"].splitlines())) for c in cards}),
        models=pilot.MODELS, turns=pilot.SCALE_TURNS, tool_calls=pilot.SCALE_OPS,
        page=20, prompt_addition=pilot.CRITIQUE, questions=list(pilot.QUESTIONS),
        tools=[t['name'] for t in pilot.TOOLS], groups={k:len(v) for k,v in gold.items()})
    folder.mkdir(parents=True,exist_ok=True)
    for name, data in [('manifest',manifest),('sources',sources),('gold',gold)]:
        path=folder/(name+'.json')
        if path.exists():
            if json.loads(path.read_text())!=data:
                raise ValueError('Run metadata changed: '+name)
        else:
            pilot.save(path,data)
    print(manifest,flush=True)
    return cards


def main():
    """CLI. Default prepares data offline. Only --live submits unfinished new jobs."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    cards=prepare(OUT)
    if args.live:
        keys={pilot.providers.KEYS[p] for p in pilot.MODELS}
        for key,val in pilot.read_credentials(pilot.ROOT/'.env',keys,optional=True).items():
            os.environ.setdefault(key,val)
    for provider,model in pilot.MODELS.items():
        for target in (False,True):
            path=OUT/f'task-{model}-1-{int(target)}.json'
            print(model,pilot.QUESTIONS[int(target)],'existing' if path.exists() else 'new',flush=True)
            if not args.live or path.exists():
                continue
            if not os.environ.get(pilot.providers.KEYS[provider]):
                print('Missing credential',provider)
                continue
            task=pilot.run_task(path,provider,1,target,cards,scale=True)
            print(task['status'],task.get('error',''),flush=True)
            report(OUT)


if __name__=='__main__':
    main()
