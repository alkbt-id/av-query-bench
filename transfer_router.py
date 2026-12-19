"""Transfer the completed local array trial protocol to selected OpenRouter routes."""

import argparse
import fcntl
import time

import local_elements as local_trial
import router_range as r
from router_trials import TARGETS, approved, verify_or_store
from short_screen import stop_reason


EXTRA_ROUTES = {
    235: ('qwen/qwen3-235b-a22b-2507', 22, 262144, .09, .55),
    397: ('qwen/qwen3.5-397b-a17b', 17, 262144, .45, 3.00),
}
SIZES = (30, 80, 122, 235, 397)
CONTROL = local_trial.OUT.with_name(local_trial.OUT.name + '-plan-text')


def request(target, *, planning):
    """target (bool) selects with AV when true, without AV otherwise.
    planning (bool) selects the tool-free planning phase. Return the native
    OpenRouter request dict with local control messages and execution tools.
    """
    body = r.request(target)
    body.pop('tool_choice')
    if planning:
        original = local_trial.planning_request(target, plan_only_text=True)
        path = CONTROL/f'task-plan-{int(target)}.json'
        expected_status = 'planned'
        body.pop('tools')
    else:
        original = local_trial.payload(local_trial.MODEL, target)
        tag = local_trial.MODEL.replace(':', '_')
        path = CONTROL/f'task-{tag}-1-{int(target)}.json'
        expected_status = 'done'
        body['tools'] = original['tools']
    saved = r.read(path)
    if saved['status'] != expected_status or saved['initial_request'] != original:
        raise ValueError(f'Local control request differs: {path.name}')
    body['messages'] = original['messages']
    return body


class Planning(r.Session):
    """Collect a public plan with the exact frozen tool-free request."""

    def prepare_plan(self, body, task, event):
        """body (dict) is the planning request. task (dict) is its journal.
        event (callable) saves public checkpoint events. Return None.
        """
        if 'tools' in body or 'tool_choice' in body:
            raise RuntimeError('Planning request must be tool-free')
        event('request', turn=0, stage='plan')
        start = time.monotonic()
        reply = self.chat(body)
        reason = reply['done_reason']
        event('response', stage='plan', seconds=time.monotonic()-start, reason=reason,
              stats=dict(input_tokens=reply['prompt_eval_count'],
                         output_tokens=reply['eval_count']))
        message = reply['message']
        plan = message.get('content')
        if reason != 'stop' or message.get('tool_calls') or not isinstance(plan, str) or not plan.strip():
            raise RuntimeError('Expected a complete public plan without tool calls')
        task['plan'] = plan.strip()
        event('plan', turn=0)


class Continuation(r.Session):
    """Replay the reviewed plan with the same array engine as the local control."""

    array_mode = True
    whole_arrays = False
    prepare_plan = local_trial.Session.prepare_plan

    def __init__(self, remaining, plan):
        """remaining (float) is the available USD. plan (str) is the reviewed
        public plan for the current target. Initialize the session.
        """
        super().__init__(remaining)
        self.plan = plan


def inventory(digests):
    """digests (two SHA-256 strings) are the reviewed plan journals, without AV
    then with AV. Return the manifest dict, ordered station cards, station source
    mapping and gold dataset mapping.
    """
    config, cards, sources, gold = local_trial.prepare()
    if sources != r.read(CONTROL/'sources.json') or gold != r.read(CONTROL/'gold.json'):
        raise ValueError('Local control inventory changed')
    route = r.request(False)['provider']['only'][0]
    config.update(
        provider='openrouter', control=CONTROL.name, diagnostic='transfer-01',
        array_mode=True, distinct_array_mode='elements', inspect_progress=True,
        planning_instruction=local_trial.PLANNING_INSTRUCTION, planning_tools=False,
        execution_instruction=local_trial.EXECUTE, reviewed_plans=list(digests),
        pair_budget_usd=r.PAIR, global_budget_usd=r.CAP, usd_per_million=r.PRICES,
        models=[dict(model=r.MODEL, details=dict(
            parameter_size=f'{r.SIZE}B', active=f'{r.ACTIVE}B', context_length=r.CONTEXT,
            max_completion_tokens=16384, quantization_level='FP8' if route == 'deepinfra/fp8' else 'unknown',
            runner=f'{route}/OpenRouter',
        ))],
    )
    return config, cards, sources, gold


def job_limit(folder):
    """folder (Path) identifies this trial's pair. Return available USD (float)
    under both caps, raising SystemExit if there is insufficient reserve.
    """
    limit = r.remaining(folder)
    if limit < r.RESERVE:
        raise SystemExit('Insufficient OpenRouter reserve')
    return limit


def run(live, digests=None):
    """live (bool) permits OpenRouter calls under the caller's lock. digests is
    None for planning, or two reviewed SHA-256 journals for replay. Return None.
    """
    folder = r.trial_folder('transfer-01')
    planning = {target: request(target, planning=True) for target in TARGETS}
    execution = {target: request(target, planning=False) for target in TARGETS}
    create_prompts = not live and digests is None
    if create_prompts:
        folder.mkdir(exist_ok=True)
    for target in TARGETS:
        verify_or_store(folder/f'prompt-{int(target)}.json', planning[target], create=create_prompts)
        verify_or_store(folder/f'execution-prompt-{int(target)}.json', execution[target], create=create_prompts)
    print(r.MODEL, 'transfer-01', 'execution' if digests is not None else 'planning',
          'available USD', r.remaining(folder), flush=True)
    if digests is None:
        if live:
            for target in TARGETS:
                if (folder/f'task-plan-{int(target)}.json').exists():
                    continue
                limit = job_limit(folder)
                r.credentials()
                r.control.collect(target, planning[target], limit, folder=folder,
                                  provider='openrouter', session=Planning(limit))
        return

    plans = approved(folder, planning, digests)
    config, cards, sources, gold = inventory(digests)
    for name, data in [('manifest', config), ('sources', sources), ('gold', gold)]:
        path = folder/f'{name}.json'
        if live or path.exists():
            verify_or_store(path, data, create=live)
    if not live:
        return
    details = config['models'][0]['details']
    for target in TARGETS:
        path = folder/f'task-qwen{r.SIZE}-1-{int(target)}.json'
        if path.exists():
            continue
        limit = job_limit(folder)
        r.credentials()
        task = local_trial.local.run_task(
            path, r.MODEL, details, target, cards,
            payload_factory=lambda model, flag: request(flag, planning=False),
            session=Continuation(limit, plans[target]), screen=stop_reason,
        )
        print(target, task['status'], task['reserved_or_spent_usd'], flush=True)
        local_trial.local.report(folder)


def main():
    """Parse arguments and serialize access to the shared OpenRouter ledger."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, required=True, choices=SIZES)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--execute', nargs=2, metavar=('SHA0', 'SHA1'))
    args = parser.parse_args()
    r.configure_size(args.size, EXTRA_ROUTES.get(args.size))
    r.LEDGER.mkdir(parents=True, exist_ok=True)
    with (r.LEDGER/'budget.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.live, args.execute)


if __name__ == '__main__':
    main()
