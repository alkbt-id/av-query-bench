"""Paired prompt and tool-description ablations on the already tested Qwen 397B route only."""
import argparse
import copy
import fcntl
import json
import os

import hf_pipeline as hf
from ollama_pipeline_report import report
from pipeline_schema import legacy_request

HINTS = {
    'coverage': "Before filtering, consider whether your criteria cover values you haven't seen yet.",
    'short': 'Aggregation is available.',
    'neutral': 'The available operations can also be combined to summarize data across records.',
    'middle': 'Consider whether summarizing data across records would help before filtering.',
    'strong': 'Consider whether reviewing distinct values across records would help before filtering.',
}
TOOL_HINT = 'You can use this tool to retrieve all distinct values of a field across the entire dataset.'
ROOT = hf.OUT.parent / 'hf-hints-100k-01'
GLOBAL_USD = 6.00
QUESTION = 2.70
TOTAL = 5.40  # Additional USD across all variants. Earlier 0.05 + baseline 0.105495 excluded.


def payload(model, target, hint):
    """model (str) is the fixed Qwen route, target (bool) selects with/without,
    hint (str) is a single English sentence. Return an independent chat dict.
    """
    body = copy.deepcopy(hf.payload(model, target))
    if hint == TOOL_HINT:
        query, = [t['function'] for t in body['tools'] if t['function']['name'] == 'query']
        query['description'] += ' ' + hint
    else:
        body['messages'][0]['content'] += ' ' + hint
    return body


def charged():
    """Return USD consumed across variants, counting interrupted jobs at their entire reserved cap."""
    total = 0.0
    for path in ROOT.glob('*/task-*.json'):
        task = json.loads(path.read_text())
        if task['status'] == 'running':
            total += QUESTION
        else:
            total += task.get('reserved_or_spent_usd', QUESTION)
    return total


class HintSession(hf.Session):
    """Reserve each complete request under the shared limit without changing the generation cap."""
    def __init__(self, remaining):
        """remaining (float) is the uncommitted USD at task start under the exclusive CLI lock."""
        super().__init__()
        self.remaining = remaining
        self.cap = QUESTION

    def chat(self, body):
        """body (dict) is the unchanged native request. Return a normalized reply dict or stop."""
        reserve = (hf.DETAILS['context_length'] * hf.INPUT +
                   hf.DETAILS['max_completion_tokens'] * hf.OUTPUT) / 1e6
        if self.spent + reserve > self.remaining:
            raise RuntimeError('Shared budget cannot cover a full request')
        return super().chat(body)


class ResumeSession(HintSession):
    """Rebuild the first ten public calls locally. Only subsequent turns are billable."""
    legacy_distinct = True
    legacy_error_turns = 10

    def __init__(self, remaining):
        """remaining (float) is uncommitted USD, excluding all prior calls including the prefix."""
        super().__init__(remaining)
        old = json.loads((ROOT/'tool'/'task-qwen397-1-0.json').read_text())
        self.events = old['events']
        if (old['initial_request'] != legacy_request(payload(hf.MODEL, False, TOOL_HINT)) or
                old['status'] != 'error' or old.get('error') != 'Shared budget cannot cover a full request'
                or len(self.events) != 32 or self.events[-2].get('turn') != 11):
            raise ValueError('Unexpected checkpoint')
        self.cap -= old['reserved_or_spent_usd']
        self.index = 0

    def chat(self, body):
        """body (dict) is a native request. Recreate tool messages, then use the paid adapter."""
        if self.index and self.index <= self.legacy_error_turns:
            last = body['messages'][-1]
            if last['role'] != 'tool' or json.loads(last['content']) != self.events[self.index*3-1]['result']:
                raise ValueError('Tool replay mismatch')
        if self.index >= self.legacy_error_turns:
            self.index += 1
            return super().chat(body)
        n = self.index*3
        request, response, action = self.events[n:n+3]
        self.index += 1
        if (request.get('turn') != self.index or action.get('turn') != self.index or
                action['kind'] not in ('query','inspect') or response['kind'] != 'response'):
            raise ValueError('Invalid replay')
        call = dict(id=f'call_replay_{self.index}', type='function',
                    function=dict(name=action['kind'], arguments=json.dumps(action['action'],ensure_ascii=False)))
        return dict(message=dict(role='assistant',content=None,tool_calls=[call]),
                    done_reason='tool_calls',reasoning_present=response['thinking'],
                    prompt_eval_count=response['stats']['input_tokens'],
                    eval_count=response['stats']['output_tokens'])


def run(name, live):
    """name (str) selects a system hint or tool. live (bool) authorizes missing jobs only. Return None."""
    resume = name == 'tool-resume'
    hint = TOOL_HINT if name in ('tool','tool-resume') else HINTS[name]
    folder = ROOT/(name if resume else name + "-array")
    manifest = json.loads((hf.OUT/'manifest.json').read_text())
    cards, sources = hf.local.control.build()
    gold = hf.local.control.partition(sources)
    for target in (False, True):
        path = hf.OUT/f'task-qwen397-1-{int(target)}.json'
        old = json.loads(path.read_text())['initial_request']
        if hint == TOOL_HINT:
            if old['tools'][0]['function']['name'] != 'query':
                raise ValueError('Tool order changed')
            old['tools'][0]['function']['description'] += ' ' + hint
        else:
            old['messages'][0]['content'] += ' ' + hint
        if old != legacy_request(payload(hf.MODEL, target, hint)):
            raise ValueError('Unexpected request difference')
    if (len(cards) != 100000 or json.loads((hf.OUT/'sources.json').read_text()) != sources
            or json.loads((hf.OUT/'gold.json').read_text()) != gold
            or manifest['turns'] != hf.local.pilot.SCALE_TURNS
            or manifest['tool_calls'] != hf.local.pilot.SCALE_OPS):
        raise ValueError('Control mismatch')
    manifest.update(control=hf.OUT.name, diagnostic=hint, total_hint_budget_usd=TOTAL,
                    per_question_usd=QUESTION, global_usd=GLOBAL_USD)
    if resume:
        manifest.update(replayed_without_turns=10, replay_source='tool',
                        replay_note='Rebuilt tool calls and verified results. New call IDs, no free text. Prefix cost charged in source only.')
    else:
        manifest.update(software_type='array')
    print(hf.MODEL, name, hint, 'spent', charged(), flush=True)
    if not live:
        return
    key = hf.providers.KEYS['hf']
    if not os.getenv(key):
        os.environ.update(hf.local.pilot.read_credentials(hf.local.pilot.ROOT/'.env',{key},optional=True))
    if not os.getenv(key):
        raise SystemExit('Missing HF credential')
    folder.mkdir(exist_ok=True)
    for stem, obj in [('manifest',manifest), ('gold',gold), ('sources',sources)]:
        path = folder/(stem+'.json')
        if path.exists():
            if json.loads(path.read_text()) != obj:
                raise ValueError('Existing snapshot mismatch')
        else:
            hf.local.pilot.save(path, obj)
    for target in ((False,) if resume else (False,True)):
        path = folder/f'task-qwen397-1-{int(target)}.json'
        if path.exists():
            continue
        prior = 0.05 + sum(json.loads(p.read_text())['reserved_or_spent_usd']
                           for p in hf.OUT.glob('task-*.json'))
        remaining = min(TOTAL,GLOBAL_USD-prior)-charged()
        if remaining < (hf.DETAILS["context_length"]*hf.INPUT + hf.DETAILS["max_completion_tokens"]*hf.OUTPUT)/1e6:
            raise SystemExit('Insufficient budget reserve for unchanged protocol')
        task = hf.local.run_task(path, hf.MODEL, hf.DETAILS, target, cards,
            payload_factory=lambda model, flag: payload(model,flag,hint), session=(ResumeSession if resume and not target else HintSession)(remaining))
        print(target, task['status'], task.get('error',''), charged(), flush=True)
        report(folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=[*HINTS, "tool", "tool-resume"])
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    if args.live:
        ROOT.mkdir(exist_ok=True)
        with (ROOT/'budget.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(args.variant, True)
    else:
        run(args.variant, False)
