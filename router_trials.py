"""Collect public plans and replay reviewed OpenRouter Qwen trial pairs."""
import argparse
import fcntl
import hashlib
import json

import router_range as r
from pipeline_schema import array_request, element_request
from plan_c import EXECUTE
from trial_prompts import PROMPTS as prompts

base = r.control.base
TARGETS = (False, True)
ELEMENT_VARIANTS = {f"elements-{name}": name for name in ("observed-pages", "observed", "each", "compact")}


def model_details():
    """Return catalog metadata for the OpenRouter model selected in this process."""
    quantization, runner = ('FP8', 'DeepInfra/OpenRouter') if r.SIZE in (30, 80) else (
        'unknown', 'Alibaba/OpenRouter',
    )
    return dict(parameter_size=f'{r.SIZE}B', active=f'{r.ACTIVE}B',
                quantization_level=quantization, runner=runner,
                context_length=r.CONTEXT, max_completion_tokens=16384)


ARRAY_VARIANTS = {f"arrays-{name}": name for name in ELEMENT_VARIANTS.values()}
VARIANT_PROMPTS = ELEMENT_VARIANTS | ARRAY_VARIANTS


def request(variant, target):
    """variant (str) selects a trial suffix. target (bool) selects with AV
    when true and without AV otherwise. Return the native planning request dict.
    """
    body = r.request(target)
    system = body['messages'][0]
    prefix, marker, _ = system['content'].partition('Plan briefly.')
    if not marker:
        raise ValueError('Missing planning suffix boundary')
    system['content'] = prefix + prompts[VARIANT_PROMPTS.get(variant, variant)]
    if variant in ARRAY_VARIANTS:
        return array_request(body)
    return element_request(body) if variant in ELEMENT_VARIANTS else body


def verify_or_store(path, value, *, create):
    """path (Path) is a snapshot and value is JSON data. create (bool) allows
    creation of an absent snapshot. Verify saved content exactly and return None.
    """
    if path.exists():
        if r.read(path) != value:
            raise ValueError(f'Changed snapshot: {path.name}')
    elif create:
        base.hf.local.pilot.save(path, value)
    else:
        raise ValueError(f'Missing snapshot: {path.name}')


def approved(folder, requests, digests):
    """folder (Path) contains both plan journals. requests (dict[bool, dict])
    holds their exact planning requests. digests (sequence[str]) contains
    two SHA-256 values ordered without AV, then with AV. Return dict[bool, str]
    mapping each question to its reviewed public plan text.
    """
    plans = {}
    for target, digest in zip(TARGETS, digests):
        path = folder / f'task-plan-{int(target)}.json'
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Plan changed since review: {path.name}')
        task = json.loads(data)
        plan = task.get('plan')
        if (task['status'] != 'planned' or task['initial_request'] != requests[target]
                or task['target'] is not target or task['provider'] != 'openrouter'
                or task['model'] != r.MODEL or not isinstance(plan, str) or not plan.strip()):
            raise ValueError(f'Missing matching public plan: {path.name}')
        if any(event['kind'] == 'failure' and event.get('message') == 'Missing plan or premature tool call'
               for event in task['events']):
            raise ValueError(f'Planning prompt changed during retry: {path.name}')
        plans[target] = plan
    return plans


class Planning(r.Session):
    """Collect a public plan using only the exact snapshotted request."""

    def chat(self, body):
        """body (dict) is the native planning request. Return the normalized
        public reply dict, or raise RuntimeError for a changed prompt or tool call.
        """
        if body['messages'][-1]['content'] == 'Return the plan only as text.':
            raise RuntimeError('Planning retry would change the approved prompt')
        reply = super().chat(body)
        if reply['message'].get('tool_calls'):
            raise RuntimeError('Premature tool call during planning')
        return reply


class Continuation(r.Session):
    """Use the approved public plan without issuing a planning call."""

    def __init__(self, remaining, plan, *, whole_arrays, array_mode=False):
        """remaining (float) is available USD. plan (str) is the approved
        public plan text for this question. whole_arrays (bool) compares complete
        arrays in distinct operations. array_mode (bool) filters array elements
        without exposing explicit expansion. Initialize the session.
        """
        super().__init__(remaining)
        self.plan = plan
        self.whole_arrays = whole_arrays
        self.array_mode = array_mode

    def prepare_plan(self, body, task, event):
        """body (dict) is the mutable native request, task (dict) the journal,
        and event (callable) the checkpoint writer. Restore the plan in place.
        """
        task['plan'] = self.plan
        body.pop('tool_choice')
        body['messages'].extend([dict(role='assistant', content=self.plan),
                                 dict(role='user', content=EXECUTE)])
        event('plan', turn=0, replay=True)


def inventory(variant, digests):
    """variant (str) identifies the trial. digests (sequence[str]) contains the
    two approved SHA-256 values, without AV then with AV. Return manifest dict,
    ordered station card list, source dict keyed by station ID, and gold dict.
    """
    local = base.hf.local
    config = r.read(base.OUT/'manifest.json')
    cards, sources = local.control.build()
    gold = local.control.partition(sources)
    if (len(cards) != 100000 or sources != r.read(base.OUT/'sources.json')
            or gold != r.read(base.OUT/'gold.json')
            or config['questions'] != list(local.pilot.QUESTIONS)
            or config['turns'] != local.pilot.SCALE_TURNS
            or config['tool_calls'] != local.pilot.SCALE_OPS
            or config['execution_instruction'] != EXECUTE):
        raise ValueError('Frozen inventory or protocol changed')
    for field in ('per_question_usd', 'total_hint_budget_usd', 'global_usd'):
        config.pop(field, None)
    config.update(provider='openrouter', control=base.OUT.name, diagnostic=variant,
                  software_type='array', plan_instruction=prompts[VARIANT_PROMPTS.get(variant, variant)],
                  models=[dict(model=r.MODEL, details=model_details())],
                  reviewed_plans=list(digests), usd_per_million=r.PRICES,
                  pair_budget_usd=r.PAIR, global_budget_usd=r.CAP)
    if variant in VARIANT_PROMPTS:
        config['distinct_array_mode'] = 'elements'
    if variant in ARRAY_VARIANTS:
        config['array_mode'] = True
        system = request(variant, False)['messages'][0]['content']
        base_system = array_request(r.request(False))['messages'][0]['content']
        prefix = base_system.partition('Plan briefly.')[0]
        config['plan_instruction'] = system.removeprefix(prefix)
    return config, cards, sources, gold


def run(variant, live, digests=None):
    """variant (str) selects the registered prompt. live (bool) permits paid
    work under the CLI budget lock. digests (two SHA-256 strings or None)
    selects approved plan replay instead of planning. Return None.
    """
    folder = r.trial_folder(variant)
    requests = {target: request(variant, target) for target in TARGETS}
    if not live and digests is None:
        folder.mkdir(exist_ok=True)
    for target, body in requests.items():
        verify_or_store(folder/f'prompt-{int(target)}.json', body,
                        create=not live and digests is None)
    print(r.MODEL, variant, 'execution' if digests is not None else 'planning',
          'available USD', r.remaining(folder), flush=True)
    if digests is None:
        if live:
            collect(folder, requests)
        return

    plans = approved(folder, requests, digests)
    config, cards, sources, gold = inventory(variant, digests)
    if not live:
        for name, value in [('manifest', config), ('sources', sources), ('gold', gold)]:
            path = folder/f'{name}.json'
            if path.exists():
                verify_or_store(path, value, create=False)
        return
    for name, value in [('manifest', config), ('sources', sources), ('gold', gold)]:
        verify_or_store(folder/f'{name}.json', value, create=True)
    for target in TARGETS:
        path = folder/f'task-qwen{r.SIZE}-1-{int(target)}.json'
        if path.exists():
            continue
        limit = r.remaining(folder)
        if limit < r.RESERVE:
            raise SystemExit('Insufficient OpenRouter reserve')
        r.credentials()
        result = base.hf.local.run_task(
            path, r.MODEL, model_details(), target, cards,
            payload_factory=lambda model, flag: request(variant, flag),
            session=Continuation(limit, plans[target], whole_arrays=variant not in VARIANT_PROMPTS,
                                 array_mode=variant in ARRAY_VARIANTS),
            screen=base.stop_reason,
        )
        print(target, result['status'], result['reserved_or_spent_usd'], flush=True)
        base.report(folder)


def collect(folder, requests):
    """folder (Path) stores public plan journals. requests (dict[bool, dict])
    contains both native requests ordered without AV, then with AV. Return None.
    """
    for target, body in requests.items():
        if (folder/f'task-plan-{int(target)}.json').exists():
            continue
        limit = r.remaining(folder)
        if limit < r.RESERVE:
            raise SystemExit('Insufficient OpenRouter reserve')
        r.credentials()
        r.control.collect(target, body, limit, folder=folder,
                          provider='openrouter', session=Planning(limit))


def main():
    """Parse CLI arguments and execute the selected trial under the budget lock."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=sorted(prompts.keys() | VARIANT_PROMPTS.keys()))
    parser.add_argument('--size', type=int, choices=sorted(r.SIZES), default=122)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--execute', nargs=2, metavar=('SHA0', 'SHA1'))
    args = parser.parse_args()
    r.configure_size(args.size)
    r.LEDGER.mkdir(parents=True, exist_ok=True)
    with (r.LEDGER/'budget.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.variant, args.live, args.execute)


if __name__ == '__main__':
    main()
