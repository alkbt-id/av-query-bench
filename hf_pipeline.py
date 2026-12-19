"""One isolated pair of HF DeepInfra queries on the frozen pipeline inventory."""
import argparse
import fcntl
import json
import os
import time

import ollama_pipeline as local
import providers
from pipeline_schema import legacy_request

MODEL = 'Qwen/Qwen3.5-397B-A17B:deepinfra'
OUT = local.OUT.parent / 'hf-pipeline-100k-01'
DETAILS = dict(parameter_size='397B', active='17B', quantization_level='FP8',
               runner='deepinfra', context_length=262144, max_completion_tokens=81920)
CAP = 0.90
INPUT, OUTPUT = 0.45, 3.00  # USD per million, no cache discount assumed


def payload(model, target):
    """model (str) is the fixed route, target (bool) selects with/without AV. Return chat dict."""
    if model != MODEL:
        raise ValueError('Unexpected route')
    body = providers.payload('hf', model, target)
    source = local.payload(model, target)
    body.update(messages=source['messages'], tools=source['tools'], max_tokens=81920)
    return body


class Session:
    """Single question. spent includes worst-case charges for ambiguous transport failures."""
    def __init__(self):
        self.spent = 0.0
        self.cap = CAP
        self.model = MODEL
        self.input_rate, self.output_rate = INPUT, OUTPUT
        self.context, self.maximum = DETAILS['context_length'], DETAILS['max_completion_tokens']

    def chat(self, body):
        """body (dict) holds ordered native messages. Return one response in the local loop format."""
        if body['model'] != self.model:
            raise ValueError('Unexpected route')
        limit = min(self.maximum, int(((self.cap-self.spent)*1e6-self.context*self.input_rate)/self.output_rate))
        if limit <= 0:
            raise RuntimeError('HF budget reserve exhausted')
        body['max_tokens'] = limit
        pending = []
        for msg in body['messages']:
            if msg['role'] == 'assistant':
                pending = [c['id'] for c in msg.get('tool_calls', [])]
            if msg['role'] == 'tool':
                msg.pop('tool_name', None)
                msg['tool_call_id'] = pending.pop(0)
        reserve = (self.context*self.input_rate + limit*self.output_rate)/1e6
        for attempt in range(3):
            self.spent += reserve
            try:
                raw = providers._request('hf', body)
                break
            except providers.RateLimited as exc:
                self.spent -= reserve
                if attempt == 2:
                    raise RuntimeError('HF rate limit after retries') from None
                time.sleep(exc.retry_after or 5*(2**attempt))
        usage = raw.get('usage') or {}
        inp, out = usage.get('prompt_tokens'), usage.get('completion_tokens')
        if type(inp) is int and type(out) is int and inp >= 0 and out >= 0:
            self.spent += (inp*self.input_rate + out*self.output_rate)/1e6 - reserve
        choice = raw['choices'][0]
        msg = choice['message']
        message = dict(role='assistant', content=msg.get('content'), tool_calls=msg.get('tool_calls') or [])
        return dict(message=message, done_reason=choice.get('finish_reason'),
                    prompt_eval_count=inp, eval_count=out,
                    reasoning_present=bool(msg.get('reasoning') or msg.get('reasoning_content')))


def main():
    """Verify local snapshot and execute only missing tasks when explicitly invoked with --live."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    ref = local.baseline.OUT
    cards, sources = local.control.build()
    gold = local.control.partition(sources)
    manifest = json.loads((ref/'manifest.json').read_text())
    original = json.loads((ref/'task-gpt-6-luna-1-0.json').read_text())['initial_request']
    legacy = legacy_request(payload(MODEL, False))
    if (manifest['questions'] != list(local.pilot.QUESTIONS) or
        legacy['messages'][0]['content'] != original['instructions'] or
        [dict(type='function', strict=False, **tool['function']) for tool in legacy['tools']] != original['tools'] or
        json.loads((ref/'gold.json').read_text()) != gold or
        json.loads((ref/'sources.json').read_text()) != sources):
        raise ValueError('Reference mismatch')
    manifest.update(provider='hf', models=[dict(model=MODEL, details=DETAILS)], control=ref.name, software_type='array',
                    per_question_usd=CAP, usd_per_million=dict(input=INPUT, output=OUTPUT))
    print(MODEL, manifest['questions'], CAP, flush=True)
    if not args.live:
        return
    import hf_hint as hints

    hints.ROOT.mkdir(exist_ok=True)
    with (hints.ROOT/'budget.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_array(cards, sources, gold, manifest, hints)


def run_array(cards, sources, gold, manifest, hints):
    """Run missing array tasks under the caller's shared HF budget lock.

    cards (list of dicts) is the ordered station inventory. sources (dict) maps
    station IDs to source labels. gold (dict) maps result categories to lists
    of station IDs. manifest (dict) describes the protocol and budget.
    hints (module) supplies the shared experiment root and spend ledger.
    Return None.
    """
    folder = hints.ROOT/(OUT.name + '-array')
    key = providers.KEYS['hf']
    if not os.getenv(key):
        os.environ.update(local.pilot.read_credentials(local.pilot.ROOT/'.env', {key}, optional=True))
    if not os.getenv(key):
        raise SystemExit('Missing HF credential')
    folder.mkdir(exist_ok=True)
    for name, obj in [('manifest',manifest), ('sources',sources), ('gold',gold)]:
        path = folder/(name+'.json')
        if path.exists():
            if json.loads(path.read_text()) != obj:
                raise ValueError('Existing snapshot mismatch')
        else:
            local.pilot.save(path,obj)
    for target in (False,True):
        path = folder/f'task-qwen397-1-{int(target)}.json'
        if path.exists():
            continue
        prior = 0.05 + sum(json.loads(p.read_text())['reserved_or_spent_usd']
                           for p in OUT.glob('task-*.json'))
        remaining = min(hints.TOTAL, hints.GLOBAL_USD - prior) - hints.charged()
        session = Session()
        session.cap = min(session.cap, remaining)
        if session.cap < (session.context * session.input_rate + session.maximum * session.output_rate) / 1e6:
            raise SystemExit('Insufficient budget reserve for unchanged protocol')
        task = local.run_task(path, MODEL, DETAILS, target, cards, payload_factory=payload, session=session)
        print(target, task['status'], task.get('error',''), session.spent, flush=True)
        local.report(folder)


if __name__ == '__main__':
    main()
