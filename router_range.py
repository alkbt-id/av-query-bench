"""OpenRouter Qwen screening. Planning only, no inventory execution."""
import argparse
import fcntl
import math
import os
from copy import deepcopy
from pathlib import Path

import providers
import range_plans as control
from launch import read_credentials
from plan_c import Session as Planner, read

SIZES = {
    122: ('qwen/qwen3.5-122b-a10b', 10, 262144, .26, 2.08),
    35: ('qwen/qwen3.5-35b-a3b', 3, 262144, .1625, 1.30),
    80: ('qwen/qwen3-next-80b-a3b-instruct', 3, 262144, .09, 1.10),
    30: ('qwen/qwen3-30b-a3b', 3, 40960, .12, .50),
}
SIZE = 122
MODEL, ACTIVE, CONTEXT, _prompt_rate, _completion_rate = SIZES[SIZE]
ROOT = Path(__file__).resolve().parent
LEDGER = ROOT / 'runs' / 'openrouter'
OUT = LEDGER / f'qwen35-{SIZE}b-range'
CAP, PAIR = 10.0, .50
PRICES = dict(prompt=_prompt_rate, completion=_completion_rate)
RESERVE = (CONTEXT * PRICES['prompt'] + 16384 * PRICES['completion']) / 1e6
KEY = 'OPEN_ROUTER_API_KEY'


def trial_folder(variant):
    """variant (str) names the trial. Return its Path in the shared ledger."""
    family = {30: 'qwen3', 80: 'qwen3-next'}.get(SIZE, 'qwen35')
    return LEDGER / f'{family}-{SIZE}b-{variant}'


def configure_size(size, route=None):
    """size (int) selects a model size. route is an optional tuple with model
    ID, active parameter billions, context tokens, and input/output USD per
    million tokens. When omitted, look up size in SIZES. Return None.
    """
    global SIZE, MODEL, ACTIVE, CONTEXT, PRICES, RESERVE, OUT
    MODEL, ACTIVE, CONTEXT, prompt_rate, completion_rate = SIZES[size] if route is None else route
    SIZE = size
    PRICES = dict(prompt=prompt_rate, completion=completion_rate)
    RESERVE = (CONTEXT * prompt_rate + 16384 * completion_rate) / 1e6
    OUT = trial_folder('range')


def request(target):
    """target (bool) selects the question with/without AV. Return a native request dict."""
    body = control.request(target)
    route = 'deepinfra/fp8' if SIZE in (30, 80, 235, 397) else 'alibaba'
    body['model'] = MODEL
    if SIZE in (80, 235):
        body.pop('reasoning', None)
    else:
        body['reasoning'] = dict(enabled=True, exclude=True)
    body['provider'] = dict(only=[route], allow_fallbacks=False,
                            require_parameters=True, max_price=PRICES.copy())
    return body


class Session(Planner):
    provider = 'openrouter'
    inspect_progress = True

    def __init__(self, remaining):
        """remaining (float) is uncommitted USD across both caps. Initialize and return None."""
        self.cap = min(remaining, PAIR)
        self.spent = 0.0
        self.model = MODEL

    def chat(self, body):
        """body (dict) contains messages, native tools and routing. Return normalized
        public reply, token counts and a boolean reasoning indicator.
        """
        if (body['model'] != MODEL or body['provider'] != request(False)['provider']
                or body['max_tokens'] != 16384 or self.spent + RESERVE > self.cap):
            raise RuntimeError('OpenRouter route or reserve check failed')
        wire = deepcopy(body)
        pending = []
        for msg in wire['messages']:
            if msg['role'] == 'assistant':
                pending = [c['id'] for c in msg.get('tool_calls', [])]
            elif msg['role'] == 'tool':
                msg.pop('tool_name', None)
                msg['tool_call_id'] = pending.pop(0)
        self.spent += RESERVE
        raw = providers._request('openrouter', wire)
        usage = raw.get('usage') or {}
        cost = usage.get('cost')
        if type(cost) in (float, int) and math.isfinite(cost) and cost >= 0:
            self.spent += cost - RESERVE
            if cost > RESERVE:
                raise RuntimeError('OpenRouter cost exceeded expected ceiling')
        choice = raw['choices'][0]
        msg = choice['message']
        details = usage.get('completion_tokens_details') or {}
        return dict(message=dict(role='assistant',content=msg.get('content'),tool_calls=msg.get('tool_calls') or []),
                    done_reason=choice.get('finish_reason'),prompt_eval_count=usage.get('prompt_tokens'),
                    eval_count=usage.get('completion_tokens'),reasoning_present=bool(details.get('reasoning_tokens')))


def remaining(folder=None):
    """folder (Path or None) selects the pair ledger. None selects the range run.
    Return the lower of global and per-pair remaining USD (float).
    """
    if folder is None:
        folder = OUT
    total = pair = 0.0
    for path in LEDGER.glob('*/task-*.json'):
        t = read(path)
        cost = PAIR if t['status']=='running' else t.get('reserved_or_spent_usd', PAIR)
        total += cost
        if path.parent == folder:
            pair += cost
    return min(CAP-total, PAIR-pair)


def credentials():
    """Load only the OpenRouter token from environment or local dotenv. Return None."""
    for p in [ROOT/'.env', ROOT.parent/'.env']:
        if not os.getenv(KEY):
            os.environ.update(read_credentials(p, {KEY}, optional=True))
    if not os.getenv(KEY):
        raise SystemExit('Missing OpenRouter credential')


def run(live):
    """live (bool) authorizes two missing public plans under the caller's lock. Return None."""
    OUT.mkdir(parents=True, exist_ok=True)
    for target in (False, True):
        path = OUT/f'prompt-{int(target)}.json'
        if path.exists() and read(path) != request(target):
            raise ValueError('Changed request')
        if not path.exists():
            control.base.hf.local.pilot.save(path, request(target))
    print(MODEL, 'two plans', PRICES, 'available USD', remaining(), flush=True)
    if live:
        credentials()
        for target in (False, True):
            if (OUT/f'task-plan-{int(target)}.json').exists():
                continue
            limit = remaining()
            if limit < RESERVE:
                raise SystemExit('Insufficient OpenRouter reserve')
            control.collect(target, request(target), limit, folder=OUT,
                            provider='openrouter', session=Session(limit))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, choices=sorted(SIZES), default=122)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    configure_size(args.size)
    LEDGER.mkdir(exist_ok=True)
    with (LEDGER/'budget.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(args.live)
