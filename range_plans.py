"""Compare the two public plans before permitting any inventory action."""
import argparse
import fcntl
import os
from copy import deepcopy
import short_screen as base

ROOT = base.hints.ROOT
OUT = ROOT / 'plan-c-235-range-array'
RULE = 'Before filtering, establish the full range of values in the relevant fields. A sample is insufficient.'


def request(target):
    """target (bool) chooses the question with or without AV. Return a fresh HF request dict."""
    body = base.request(base.MODEL, target)
    system = body['messages'][0]
    phrase = 'Explore the dataset before filtering.'
    if system['content'].count(phrase) != 1 or body['tool_choice'] != 'none':
        raise ValueError('Wrong planning protocol')
    system['content'] = system['content'].replace(phrase, RULE)
    if body != base.read(OUT/f'prompt-{int(target)}.json'):
        raise ValueError('Saved request differs')
    return body


def collect(target, body, remaining, *, folder=OUT, provider='hf', session=None):
    """target (bool) selects one question. body is its native request dict.
    remaining (float) is the available USD under the shared lock. folder (Path)
    stores journals, provider (str) identifies the route, session is an optional
    budgeted adapter providing prepare_plan and spent. Return None.
    """
    path = folder/f'task-plan-{int(target)}.json'
    if path.exists():
        return
    if remaining < .04:
        raise SystemExit('Insufficient reserve')
    if session is None:
        session = base.Session(base.MODEL, remaining)
    task = dict(provider=provider, model=body['model'], target=target, mode='plan',
                status='running', initial_request=deepcopy(body), events=[])
    with path.open('x') as out:
        import json
        json.dump(task, out)

    def event(kind, **data):
        """kind is an event name string, data its JSON properties. Save and return None."""
        task['events'].append(dict(kind=kind, **data))
        task['reserved_or_spent_usd'] = session.spent
        base.hf.local.pilot.save(path, task)

    try:
        session.prepare_plan(body, task, event)
        task['status'] = 'planned'
    except RuntimeError as exc:
        task.update(status='error', error=str(exc)[:180])
    finally:
        task['reserved_or_spent_usd'] = session.spent
        base.hf.local.pilot.save(path, task)
    print(target,task['status'],session.spent,flush=True)


def run(live):
    """live (bool) allows just two plans under the CLI budget lock. Return None."""
    jobs = [(t, request(t)) for t in (False, True)]
    prior = .05 + sum(base.read(p)['reserved_or_spent_usd'] for p in base.hf.OUT.glob('task-*.json'))
    cap = min(base.hints.TOTAL, base.hints.GLOBAL_USD-prior)
    print(base.MODEL, RULE, cap-base.hints.charged(), flush=True)
    if not live:
        return
    key = base.hf.providers.KEYS['hf']
    pilot = base.hf.local.pilot
    if not os.getenv(key):
        os.environ.update(pilot.read_credentials(pilot.ROOT/'.env',{key},optional=True))
    if not os.getenv(key):
        raise SystemExit('Missing HF credential')
    for target, body in jobs:
        collect(target, body, cap-base.hints.charged())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true')
    if parser.parse_args().live:
        with (ROOT/'budget.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(True)
    else:
        run(False)
