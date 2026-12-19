"""Paired pilot on the exact synthetic snapshot used by the regex experiment."""
import argparse
import json
import os

import native_pilot as pilot
import scale_pilot as control
from pipeline_schema import TOOLS
from pipeline_report import report

OUT = pilot.ROOT / 'runs' / 'pipeline-100k-01'
ARRAY_OUT = OUT.with_name(OUT.name + '-array')


def prepare():
    """Return the ordered synthetic inventory list after checking local reference equality."""
    cards,sources=control.build()
    if len(cards)!=100000 or {c['id'] for c in cards}!=set(sources):
        raise ValueError('Unexpected inventory')
    gold=control.partition(sources)
    ARRAY_OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((control.OUT/'manifest.json').read_text())
    if (manifest['seed']!=control.SEED or manifest['models']!=pilot.MODELS or
        manifest['questions']!=list(pilot.QUESTIONS) or manifest['turns']!=pilot.SCALE_TURNS or
        manifest['tool_calls']!=pilot.SCALE_OPS or manifest['prompt_addition']!=pilot.CRITIQUE):
        raise ValueError('Control settings changed')
    manifest.update(tools=[spec['name'] for spec in TOOLS],max_steps=12,control=control.OUT.name,software_type='array')
    for name,value in [('sources',sources),('gold',gold),('manifest',manifest)]:
        path=ARRAY_OUT/(name+'.json')
        if name!='manifest' and json.loads((control.OUT/path.name).read_text())!=value:
            raise ValueError('Control snapshot mismatch')
        if path.exists():
            if json.loads(path.read_text())!=value:
                raise ValueError('Saved settings differ')
        else:
            pilot.save(path,value)
    print(manifest,flush=True)
    return cards


def main():
    """Read CLI. Prepare offline by default. --live starts only previously unseen sessions."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    cards=prepare()
    if args.live:
        keys={pilot.providers.KEYS[p] for p in pilot.MODELS}
        for key,value in pilot.read_credentials(pilot.ROOT/'.env',keys,optional=True).items():
            os.environ.setdefault(key,value)
    for provider,model in pilot.MODELS.items():
        for target in (False,True):
            path=ARRAY_OUT/f'task-{model}-1-{int(target)}.json'
            print(model,pilot.QUESTIONS[int(target)],'existing' if path.exists() else 'new',flush=True)
            if not args.live or path.exists():
                continue
            if not os.environ.get(pilot.providers.KEYS[provider]):
                print('Missing credential',provider)
                continue
            task=pilot.run_task(path,provider,1,target,cards,scale=True,pipeline=True)
            print(task['status'],task.get('error',''),flush=True)
            report(ARRAY_OUT)


if __name__=='__main__':
    main()
