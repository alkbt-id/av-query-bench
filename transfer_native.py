"""Transfer the frozen local array benchmark to existing native cloud routes."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
import time

import local_elements as local
import native_pilot as pilot
import providers
from ollama_pipeline import NATIVE_CALL_REMINDER
from pipeline_engine import Engine
from plan_c import EXECUTE
from short_screen import stop_reason

MODELS = {
    'claude-haiku-5-5': 'anthropic',
    'gpt-6-luna': 'openai',
}
ROOT = pilot.ROOT / 'runs' / 'transfer-01'
COMPACT_PAGES = False
TARGETS = (False, True)


def request(model, target, *, planning):
    """model (str) is a registered route. target (bool) selects with AV.
    planning (bool) omits all tools. Return the provider-native request dict.
    """
    provider = MODELS[model]
    reference = (local.planning_request(target, plan_only_text=True) if planning
                 else local.payload(local.MODEL, target))
    system, question = reference['messages']
    body = providers.payload(provider, model, target)
    if provider == 'anthropic':
        body.update(system=system['content'], messages=[question])
    else:
        body.update(instructions=system['content'], input=[question])
    if planning:
        body.pop('tools')
    else:
        schemas = [tool['function'] for tool in reference['tools']]
        if provider == 'anthropic':
            body['tools'] = [dict(name=s['name'], description=s['description'],
                                  input_schema=s['parameters']) for s in schemas]
        else:
            body['tools'] = [dict(type='function', strict=False, **s) for s in schemas]
    return body


def public_plan(raw, provider):
    """raw (dict) is one provider response. provider (str) selects its schema.
    Return only the completed public text plan as a nonempty string.
    """
    if provider == 'anthropic':
        if raw.get('stop_reason') != 'end_turn':
            raise ValueError('Expected a complete text plan')
        blocks = raw['content']
    else:
        if raw.get('status') != 'completed':
            raise ValueError('Expected a complete text plan')
        blocks = [part for item in raw['output'] if item['type'] == 'message'
                  for part in item['content']]
        if any(b['type'] == 'function_call' for b in raw['output']):
            raise ValueError('Unexpected planning tool call')
    plan = '\n'.join(b['text'] for b in blocks if b['type'] in ('text', 'output_text')).strip()
    if not plan or any(b['type'] == 'tool_use' for b in blocks):
        raise ValueError('Missing public text plan')
    return plan


def exchange(body, provider, turn, event):
    """body (dict) is the native request. provider (str) is its route. turn
    (int) is the benchmark turn. event (callable) writes a public checkpoint.
    Return the raw response dictionary to the in-memory conversation only.
    """
    event('request', turn=turn)
    started = time.monotonic()
    raw = providers._request(provider, body)
    usage = providers._usage(raw.get('usage') or {})
    event('response', turn=turn, seconds=time.monotonic()-started, stats=usage,
          reason=raw.get('stop_reason', raw.get('status')))
    return raw


def replay(body, provider, plan, digest, cards, task, event, *, compact_pages, corrective=False):
    """body (dict) is the mutable native request, provider (str) its route,
    plan and digest (str) are the approved public text and file hash, cards
    (list[dict]) is ordered synthetic station data, task (dict) is the journal,
    and event (callable) checkpoints it. compact_pages (bool) enables the
    compact inspection contract. corrective (bool) enables inspection feedback
    and counts missing calls as turns. Update the terminal status in place.
    """
    claude = provider == 'anthropic'
    conversation = body['messages' if claude else 'input']
    conversation.extend([dict(role='assistant', content=plan),
                         dict(role='user', content=EXECUTE)])
    task.update(plan=plan, approved_plan_sha256=digest)
    event('plan', turn=0, replay=True)
    db = Engine(cards, array_mode=True, inspect_progress=True, compact_pages=compact_pages,
                require_title_inspection=corrective)
    operations = 0
    turn = 1
    retry_transport = True
    retry_format = True

    while turn <= pilot.SCALE_TURNS:
        try:
            raw = exchange(body, provider, turn, event)
        except RuntimeError as exc:
            event('failure', turn=turn, message=str(exc))
            if not retry_transport or not any(
                    reason in str(exc) for reason in ('transport error', 'HTTP 5', 'HTTP 429')):
                raise
            retry_transport = False
            time.sleep(3)
            continue
        if raw.get('stop_reason') == 'max_tokens' or raw.get('status') == 'incomplete':
            task.update(status='context_full')
            return
        blocks = raw['content' if claude else 'output']
        calls = [b for b in blocks if b['type'] == ('tool_use' if claude else 'function_call')]
        if not calls:
            event('failure', turn=turn, message='No native call')
            if corrective:
                turn += 1
                conversation.append(dict(role='user', content=NATIVE_CALL_REMINDER))
                continue
            if not retry_format:
                raise ValueError('No native call')
            retry_format = False
            conversation.append(dict(role='user', content='Use a native tool call.'))
            continue
        results = []
        for call in calls:
            if operations >= pilot.SCALE_OPS:
                break
            operations += 1
            name = call.get('name')
            args = None
            action = None
            try:
                args = call['input'] if claude else json.loads(call['arguments'])
                if not isinstance(args, dict) or 'op' in args or name not in ('query', 'inspect', 'submit'):
                    raise ValueError('Invalid native call')
                action = dict(args, op=name)
                result = db.execute(action)
            except (ValueError, TypeError, KeyError, TimeoutError) as exc:
                result = db.error_result(action, exc)
            event(name if name in ('query', 'inspect', 'submit') else 'unsupported',
                  turn=turn, action=args if isinstance(args, dict) else {}, result=result)
            if db.submitted is not None:
                task.update(status='done', selected=sorted(db.submitted))
                return
            reason = stop_reason(task['events'])
            if reason:
                task.update(status='interrupted', stop_reason=reason)
                event('interrupted', turn=turn, reason=reason)
                return
            content = json.dumps(result, ensure_ascii=False)
            if claude:
                results.append(dict(type='tool_result', tool_use_id=call['id'], content=content,
                                    is_error='error' in result))
            else:
                results.append(dict(type='function_call_output', call_id=call['call_id'], output=content))
        if operations >= pilot.SCALE_OPS:
            task.update(status='limit', limit_reason='tool_calls')
            return
        if claude:
            conversation.extend([dict(role='assistant', content=blocks),
                                 dict(role='user', content=results)])
        else:
            conversation.extend(blocks + results)
        turn += 1
    task.update(status='limit', limit_reason='turns')


def run_task(path, provider, target, body, *, execution=None, compact_pages=None, corrective=False):
    """path (Path) is a new journal, provider (str) is its route, target (bool)
    selects with AV, body (dict) is the native request, execution is None or
    the (approved text, SHA-256 hex, ordered station cards) tuple. compact_pages
    (bool or None) overrides the module setting for this task. corrective (bool)
    enables inspection feedback and counts missing native calls as execution turns.
    Return the terminal status string.
    """
    task = dict(provider=provider, model=body['model'], target=target,
                mode='plan' if execution is None else 1,
                initial_request=copy.deepcopy(body), events=[], status='running', selected=None)
    with path.open('x') as file:
        json.dump(task, file)

    def event(kind, **fields):
        task['events'].append(dict(kind=kind, **fields))
        pilot.save(path, task)

    try:
        if execution is None:
            task.update(plan=public_plan(exchange(body, provider, 0, event), provider), status='planned')
        else:
            replay(body, provider, *execution, task, event,
                   compact_pages=COMPACT_PAGES if compact_pages is None else compact_pages,
                   corrective=corrective)
    except KeyboardInterrupt:
        task.update(status='interrupted', stop_reason='SIGINT')
        raise
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        task.update(status='error', error=str(exc)[:180] if isinstance(exc, RuntimeError)
                    else type(exc).__name__)
    finally:
        pilot.save(path, task)
    return task['status']


def approved(folder, model, digests):
    """folder (Path) holds the pair of planning journals. model (str) is the
    route. digests (sequence[str]) are two file hashes ordered without, with AV.
    Return the two matching public text plans in that order.
    """
    plans = []
    for target, digest in zip(TARGETS, digests):
        raw = (folder / f'task-plan-{int(target)}.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f'Plan hash mismatch for target {target}')
        task = json.loads(raw)
        plan = task.get('plan')
        if (task['status'] != 'planned' or task['target'] is not target
                or task['provider'] != MODELS[model] or task['model'] != model
                or task['initial_request'] != request(model, target, planning=True)
                or not isinstance(plan, str) or not plan.strip()):
            raise ValueError(f'Invalid approved plan for target {target}')
        plans.append(plan)
    return plans


def run(model, live, digests):
    """model (str) selects the route, live (bool) permits inference, digests
    (two SHA-256 strings or None) selects replay. Return None.
    """
    provider = MODELS[model]
    folder = ROOT / f'{provider}-{model}'
    plans = approved(folder, model, digests) if digests else None
    manifest, cards, sources, gold = local.prepare()
    manifest.update(provider=provider, models=[dict(model=model)], diagnostic='native-transfer',
                    execution_instruction=EXECUTE, distinct_array_mode='elements',
                    array_mode=True, inspect_progress=True)
    snapshots = {'manifest.json': manifest, 'sources.json': sources, 'gold.json': gold}
    for target in TARGETS:
        for planning, label in ((True, 'plan'), (False, 'execute')):
            snapshots[f'request-{label}-{int(target)}.json'] = request(model, target, planning=planning)
    folder.mkdir(parents=True, exist_ok=True)
    for filename, value in snapshots.items():
        path = folder / filename
        if path.exists():
            if local.read(path) != value:
                raise ValueError(f'Snapshot mismatch: {filename}')
        elif live:
            raise ValueError(f'Dry preflight missing: {filename}')
        else:
            pilot.save(path, value)

    print(model, 'execution' if digests else 'planning', flush=True)
    if not live:
        return
    jobs = []
    for target in TARGETS:
        filename = f'task-{model}-1-{int(target)}.json' if plans else f'task-plan-{int(target)}.json'
        path = folder / filename
        if not path.exists():
            jobs.append((target, path))
    key = providers.KEYS[provider]
    if jobs and not os.getenv(key):
        os.environ.update(pilot.read_credentials(pilot.ROOT / '.env', {key}, optional=True))
    if jobs and not os.getenv(key):
        raise SystemExit(f'Missing {key}')
    if digests:
        approval = folder / 'approved-plans.json'
        if approval.exists():
            if local.read(approval) != list(digests):
                raise ValueError('Previously approved pair differs')
        else:
            pilot.save(approval, list(digests))
    for target, path in jobs:
        execution = (plans[int(target)], digests[int(target)], cards) if plans else None
        status = run_task(path, provider, target, request(model, target, planning=plans is None),
                          execution=execution)
        print(target, status, flush=True)


def main():
    """Parse model, live gate, and ordered optional approval hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--execute', nargs=2, metavar=('SHA0', 'SHA1'))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'budget.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args.model, args.live, args.execute)


if __name__ == '__main__':
    main()
