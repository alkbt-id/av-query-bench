"""Local-only paired pipeline benchmark. No inference unless --live is passed."""
import argparse
import copy
import json
import re
import time

import native_pilot as pilot
import pipeline_pilot as baseline
import providers
import scale_pilot as control
from bench import size_key
from ollama_pipeline_report import report
from pipeline_engine import Engine
from pipeline_schema import TOOLS, legacy_request, ARRAY_INVENTORY, TEXT_INVENTORY

OUT = pilot.ROOT/'runs'/'ollama-pipeline-100k-01'
NATIVE_CALL_REMINDER = ('Use a native tool call to continue with query or inspect, '
                        'or call submit with your final selection.')

ARRAY_OUT = OUT.with_name(OUT.name + '-array')


def payload(model, target):
    """model (str) is a local tag, target (bool) selects with/without AV. Return a chat request dict."""
    body = providers.payload('ollama', model, target)
    body.update(keep_alive='5m', tools=[dict(type='function', function=s) for s in TOOLS])
    instructions = pilot.INSTRUCTIONS.replace(TEXT_INVENTORY, ARRAY_INVENTORY, 1)
    body['messages'][0]['content'] = instructions.replace('You have at most 8 turns.',
        f'There are 100,000 stations. You have at most {pilot.SCALE_TURNS} turns and '
        f'{pilot.SCALE_OPS} tool calls in total, including calls made in parallel.') + pilot.CRITIQUE
    return body


def run_task(path, model, details, target, cards, *, payload_factory=payload, session=None, screen=None,
             corrective=False):
    """path (Path) is a new checkpoint, model (str) a local tag, details (dict) its metadata.
    target (bool) selects with/without AV. cards is an ordered list of synthetic station dicts.
    payload_factory (callable) maps the model tag and target flag to a fresh request dict.
    session (optional hosted adapter) provides chat and tracks spending per question.
    session.provider (str) identifies the backend when supplied and defaults to HF.
    screen (optional callable) maps the event list to a stop reason or None.
    corrective (bool) enables inspection feedback and counts missing calls as turns.
    Return a task dict with public events and a sorted list of selected IDs or None.
    """
    body = payload_factory(model, target)
    legacy = getattr(session, 'legacy_distinct', False) is True
    if legacy:
        body = legacy_request(body)
    db = Engine(cards, legacy_distinct=legacy,
                inspect_progress=getattr(session, 'inspect_progress', False) is True,
                whole_arrays=getattr(session, 'whole_arrays', False) is True,
                array_mode=getattr(session, 'array_mode', False) is True,
                compact_pages=getattr(session, 'compact_pages', False) is True,
                require_title_inspection=corrective)
    provider = 'ollama' if session is None else getattr(session, 'provider', 'hf')
    if provider == 'openrouter':
        reasoning = body.get('reasoning') or {}
        think_requested = reasoning.get('enabled', bool(reasoning.get('effort')))
    else:
        think_requested = body.get('think', bool(body.get('reasoning') or body.get('reasoning_effort')))
    task = dict(provider=provider, model=model, details=details, target=target, mode=1,
                initial_request=copy.deepcopy(body), think_requested=think_requested,
                events=[], status='running', selected=None)
    with path.open('x') as f:
        json.dump(task, f)

    def event(kind, **fields):
        """kind (str) names the event, fields are JSON metadata. Save the checkpoint, return None."""
        if session is not None:
            task['reserved_or_spent_usd'] = session.spent
        task['events'].append(dict(kind=kind, **fields))
        pilot.save(path, task)

    legacy_error_turns = getattr(session, 'legacy_error_turns', 0)
    retry_format = True
    retry_transport = True
    turns = operations = 0
    try:
        if session is not None and hasattr(session, 'prepare_plan'):
            session.prepare_plan(body, task, event)
        while turns < pilot.SCALE_TURNS and operations < pilot.SCALE_OPS:
            event('request', turn=turns+1)
            start = time.monotonic()
            try:
                raw = providers._request('ollama', body) if session is None else session.chat(body)
            except providers.ThinkingUnsupported:
                if not body.pop('think', None):
                    raise
                task['think_requested'] = False
                event('failure', message='Thinking unsupported')
                continue
            except providers.ToolsUnsupported:
                task.update(status='unsupported', error='Native tools unsupported')
                return task
            except RuntimeError as exc:
                event('failure', message=str(exc))
                if not retry_transport or not any(x in str(exc) for x in ('transport error','HTTP 5','HTTP 429')):
                    raise
                retry_transport = False
                time.sleep(3)
                continue
            message = raw.get('message') or {}
            reason = raw.get('done_reason')
            event('response', seconds=time.monotonic()-start, reason=reason,
                  thinking=bool(raw.get('reasoning_present') or message.get('thinking')),
                  stats=dict(input_tokens=raw.get('prompt_eval_count'), output_tokens=raw.get('eval_count')))
            if reason in ('length','context_full'):
                task.update(status='context_full')
                return task
            calls = message.get('tool_calls') or []
            if not calls:
                event('failure', message='No native call')
                if corrective:
                    turns += 1
                    body['messages'].append(dict(role='user', content=NATIVE_CALL_REMINDER))
                    continue
                if not retry_format:
                    raise RuntimeError('No native call')
                retry_format = False
                body['messages'].append(dict(role='user', content='Use a native tool call.'))
                continue
            turns += 1
            body['messages'].append(message)
            for call in calls:
                if operations >= pilot.SCALE_OPS:
                    break
                operations += 1
                fn = call.get('function') or {}
                name = fn.get('name')
                args = fn.get('arguments')
                if name not in ('query','inspect','submit'):
                    name = 'unsupported'
                action = None
                try:
                    if isinstance(args, str):
                        args = json.loads(args)
                    if not isinstance(args, dict) or 'op' in args or name == 'unsupported':
                        raise ValueError('Invalid call')
                    action = dict(args, op=name)
                    result = db.execute(action)
                except (ValueError, KeyError, TypeError, TimeoutError) as exc:
                    if corrective or turns > legacy_error_turns:
                        result = db.error_result(action, exc)
                    else:
                        result = {'error': str(exc)[:200] or 'Invalid operation'}
                event(name, turn=turns, action=args if isinstance(args, dict) else {}, result=result)
                if db.submitted is not None:
                    task.update(status='done', selected=sorted(db.submitted))
                    return task
                if screen is not None:
                    reason = screen(task['events'])
                    if reason:
                        task.update(status='interrupted', stop_reason=reason)
                        event('interrupted', turn=turns, reason=reason)
                        return task
                body['messages'].append(dict(role='tool', tool_name=name,
                                              content=json.dumps(result, ensure_ascii=False)))
        task.update(status='limit', limit_reason='tool_calls' if operations >= pilot.SCALE_OPS else 'turns')
    except Exception as exc:
        task.update(status='error', error=str(exc)[:180] if isinstance(exc, RuntimeError) else type(exc).__name__)
    finally:
        if session is not None:
            task['reserved_or_spent_usd'] = session.spent
        pilot.save(path, task)
    return task


def prepare():
    """Check the hosted reference and local model sizes. Return models, ordered cards and gold dict."""
    def key(row):
        """row (dict) contains model and details. Return numeric parameter count."""
        return size_key(('ollama', row['model'], row['details']))
    models = sorted((r for r in providers.discover(with_counts=True)
                     if 20e9 <= key(r) < float('inf')), key=key)
    if not models:
        raise RuntimeError('No eligible local models')
    cards, sources = control.build()
    gold = control.partition(sources)
    manifest = json.loads((baseline.OUT/'manifest.json').read_text())
    ref = json.loads((baseline.OUT/'task-gpt-6-luna-1-0.json').read_text())['initial_request']
    local = legacy_request(payload(models[0]['model'], False))
    if (local['messages'][0]['content'] != ref['instructions'] or
        [dict(type='function', strict=False, **s['function']) for s in local['tools']] != ref['tools'] or
        list(pilot.QUESTIONS) != manifest['questions'] or len(cards) != 100000):
        raise ValueError('Protocol changed')
    manifest.update(models=models, control=baseline.OUT.name, software_type='array')
    ARRAY_OUT.mkdir(exist_ok=True)
    for name, value in [('gold',gold), ('sources',sources), ('manifest',manifest)]:
        path = ARRAY_OUT/(name+'.json')
        if name != 'manifest' and json.loads((baseline.OUT/path.name).read_text()) != value:
            raise ValueError('Reference changed')
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError('Local snapshot changed')
        else:
            pilot.save(path, value)
    return models, cards, gold


def main():
    """Print the queue or execute fresh tasks one at a time. Existing journals remain untouched."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    models, cards, gold = prepare()
    for i, row in enumerate(models, 1):
        model = row['model']
        tag = re.sub(r'[^a-zA-Z0-9_.-]', '_', model)
        exact = 0
        print(f'[{i}/{len(models)}] {model}', end=' ', flush=True)
        for target in (False, True):
            path = ARRAY_OUT/f'task-{tag}-1-{int(target)}.json'
            print('с' if target else 'без', end=' ', flush=True)
            if path.exists():
                task = json.loads(path.read_text())
            elif args.live:
                task = run_task(path, model, row['details'], target, cards)
            else:
                continue
            if task['status'] == 'done':
                errors = len((set(task['selected']) - set(gold['neutral'])) ^
                             set(gold['with' if target else 'without']))
                exact += int(errors == 0)
                print(f'ошибок={errors}', end=' ', flush=True)
            else:
                print(task['status'], task.get('error',''), end=' ', flush=True)
            if args.live:
                try:
                    report(ARRAY_OUT)
                except Exception as exc:
                    print('Report error', type(exc).__name__, flush=True)
        print(f'точно {exact}/2' if args.live else 'dry run', flush=True)


if __name__ == '__main__':
    main()
