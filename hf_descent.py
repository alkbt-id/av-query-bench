"""Compare smaller Qwen Instruct checkpoints using the frozen query tool hint."""
import argparse
import fcntl
import json
import os

import hf_hint as hints
import hf_pipeline as hf
from ollama_pipeline_report import report
from pipeline_schema import legacy_request

MODELS = {'235':'Qwen/Qwen3-235B-A22B-Instruct-2507:deepinfra',
          '80':'Qwen/Qwen3-Next-80B-A3B-Instruct:deepinfra'}
OUTPUT = {MODELS['235']:0.55, MODELS['80']:1.10}
INPUT = 0.09
CONTEXT, MAXIMUM = 262144, 16384


def payload(model, target, variant='tool'):
    """model (str) pinned HF ID, target (bool) selects with/without AV, variant (str)
    selects the prompt for offline comparisons. Live execution always uses tool.
    Return a fresh provider request dict without unsupported thinking switches.
    """
    if model not in OUTPUT:
        raise ValueError('Unexpected model')
    if variant == 'base':
        body = hf.payload(hf.MODEL, target)
    else:
        hint = {'tool':hints.TOOL_HINT,'strong':hints.HINTS['strong']}[variant]
        body = hints.payload(hf.MODEL, target, hint)
    body.update(model=model, max_tokens=MAXIMUM)
    body.pop('reasoning', None)
    body.pop('reasoning_effort', None)
    return body


class Session(hf.Session):
    """One non-thinking HF task with a per-route token reserve."""
    def __init__(self, model, remaining):
        """model (str) is the selected route and remaining (float) is uncommitted USD."""
        super().__init__()
        self.model = model
        self.context, self.maximum = CONTEXT, MAXIMUM
        self.input_rate, self.output_rate = INPUT, OUTPUT[model]
        self.cap = min(hints.QUESTION, remaining)


def read(path):
    """Return the JSON object stored at path (Path)."""
    return json.loads(path.read_text())


def run(live):
    """live (bool) enables paid inference. Return None. Caller holds the shared lock if live."""
    ref = hints.ROOT/'tool-resume'
    manifest = read(ref/'manifest.json')
    cards, sources = hf.local.control.build()
    gold = hf.local.control.partition(sources)
    if (len(cards)!=100000 or read(ref/'sources.json')!=sources or read(ref/'gold.json')!=gold or
        manifest['turns']!=hf.local.pilot.SCALE_TURNS or manifest['tool_calls']!=hf.local.pilot.SCALE_OPS):
        raise ValueError('Reference changed')
    prior = 0.05 + sum(read(p)['reserved_or_spent_usd'] for p in hf.OUT.glob('task-*.json'))
    budget = min(hints.TOTAL, hints.GLOBAL_USD-prior)
    print('HF USD remaining', hints.GLOBAL_USD-prior-hints.charged(), 'hint series',budget-hints.charged(), flush=True)
    for model in MODELS.values():
        for target in (False, True):
            original = read(ref/f'task-qwen397-1-{int(target)}.json')['initial_request']
            body = legacy_request(payload(model,target))
            if any(body[k]!=original[k] for k in ('messages','tools','seed','temperature')):
                raise ValueError('Prompt drift')
    if live:
        key = hf.providers.KEYS['hf']
        if not os.getenv(key):
            os.environ.update(hf.local.pilot.read_credentials(hf.local.pilot.ROOT/'.env',{key},optional=True))
        if not os.getenv(key):
            raise SystemExit('HF credential absent')
    for size, model in MODELS.items():
        details = dict(parameter_size=size+'B',active='22B' if size=='235' else '3B',
                       runner='deepinfra',quantization_level='FP8',context_length=CONTEXT,
                       max_completion_tokens=MAXIMUM,reasoning='non-thinking only')
        folder = hints.ROOT/('descent-'+size+'-tool-array')
        config = {k:v for k,v in manifest.items() if not k.startswith('replay')}
        config.update(models=[dict(model=model,details=details)],control=ref.name,software_type='array',
                      usd_per_million=dict(input=INPUT,output=OUTPUT[model]))
        print(model, details, hints.TOOL_HINT, flush=True)
        if not live:
            continue
        folder.mkdir(exist_ok=True)
        for name,obj in [('manifest',config),('sources',sources),('gold',gold)]:
            path = folder/(name+'.json')
            if path.exists():
                if read(path)!=obj:
                    raise ValueError('Saved snapshot differs')
            else:
                hf.local.pilot.save(path,obj)
        for target in (False, True):
            path = folder/f'task-qwen{size}-1-{int(target)}.json'
            if path.exists():
                continue
            session = Session(model, budget-hints.charged())
            if session.cap < (CONTEXT*INPUT+MAXIMUM*OUTPUT[model])/1e6:
                raise SystemExit('Insufficient shared budget')
            print(model, hf.local.pilot.QUESTIONS[int(target)], flush=True)
            task = hf.local.run_task(path,model,details,target,cards,payload_factory=payload,session=session)
            print(task['status'],task.get('error',''),session.spent, flush=True)
            report(folder)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    if parser.parse_args().live:
        with (hints.ROOT/'budget.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            run(True)
    else:
        run(False)
