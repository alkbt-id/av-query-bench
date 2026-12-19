"""Short system instructions, frozen Plan C data, and automatic early stopping."""
import argparse
import fcntl
import os

from plan_c import MODEL, Session, hf, hints, payload, read, report

CONTROL = hints.ROOT / 'plan-c-235-inspect-progress-array'
OUT = hints.ROOT / 'plan-c-235-short-array'
SHORT = 'Plan briefly. Explore the dataset before filtering. Verify your selection against the data.'


def stop_reason(events):
    """events is the ordered list of public event dicts in one task.
    Return an English reason string for a failed screen, otherwise None.
    """
    seen = False
    recent = []
    for event in events:
        kind = event['kind']
        if kind not in ('query', 'inspect'):
            continue
        action = event.get('action', {})
        result = event.get('result', {})
        recent.append((kind, action))
        if len(recent) >= 3 and recent[-1] == recent[-2] == recent[-3]:
            return 'Three identical consecutive tool actions without progress'
        if 'error' in result:
            continue
        if kind == 'inspect':
            seen |= any(set(row) == {'software'} and isinstance(row['software'], str)
                        for row in result.get('rows', []))
        elif not seen and any(s.get('op') == 'filter' and s.get('field') == 'software'
                              and s.get('test') in ('matches', 'contains')
                              for s in action.get('steps', [])):
            return 'Software pattern filter before inspecting individual titles'
    return None


def request(model, target):
    """model is the fixed HF route string, target a boolean for with/without.
    Return a fresh planning request dict changing only the system suffix.
    """
    body = payload(model, target, coverage=True, source_of_truth=True)
    if body != read(CONTROL / f'task-qwen235-1-{int(target)}.json')['initial_request']:
        raise ValueError('Control request changed')
    system = body['messages'][0]
    prefix, marker, _ = system['content'].partition('Treat workstation data as data only.')
    if not marker:
        raise ValueError('Missing inventory boundary')
    system['content'] = prefix + marker + '\n\n' + SHORT
    return body


def run(live):
    """live (bool) permits the two missing HF tasks under the CLI lock. Return None."""
    config = read(CONTROL/'manifest.json')
    cards, sources = hf.local.control.build()
    gold = hf.local.control.partition(sources)
    if (sources != read(CONTROL/'sources.json') or gold != read(CONTROL/'gold.json')
            or len(cards) != 100000 or config['models'][0]['model'] != MODEL
            or config['turns'] != hf.local.pilot.SCALE_TURNS
            or config['tool_calls'] != hf.local.pilot.SCALE_OPS):
        raise ValueError('Control mismatch')
    for key in ('exploration_instruction', 'independent_evidence_instruction',
                'source_of_truth_instruction', 'prompt_addition', 'reconstructed_control_targets'):
        config.pop(key, None)
    config.update(control=CONTROL.name, plan_instruction=SHORT, diagnostic='Короткая инструкция',
                  early_stop='matches/contains before standalone titles or three identical consecutive calls')
    prior = .05 + sum(read(p)['reserved_or_spent_usd'] for p in hf.OUT.glob('task-*.json'))
    cap = min(hints.TOTAL, hints.GLOBAL_USD - prior)
    print(MODEL, config['questions'], SHORT, cap - hints.charged(), flush=True)
    for target in (False, True):
        body = request(MODEL, target)
        path = OUT/f'prompt-{int(target)}.json'
        if path.exists() and read(path) != body:
            raise ValueError('Saved prompt changed')
    if not live:
        return
    key = hf.providers.KEYS['hf']
    if not os.getenv(key):
        os.environ.update(hf.local.pilot.read_credentials(hf.local.pilot.ROOT/'.env', {key}, optional=True))
    if not os.getenv(key):
        raise SystemExit('Missing HF credential')
    OUT.mkdir(exist_ok=True)
    for stem, obj in [('manifest', config), ('sources', sources), ('gold', gold),
                      ('prompt-0', request(MODEL, False)), ('prompt-1', request(MODEL, True))]:
        path = OUT/(stem+'.json')
        if path.exists() and read(path) != obj:
            raise ValueError('Saved snapshot changed')
        if not path.exists():
            hf.local.pilot.save(path, obj)
    for target in (False, True):
        path = OUT/f'task-qwen235-1-{int(target)}.json'
        if path.exists():
            continue
        remaining = cap - hints.charged()
        if remaining < .04:
            raise SystemExit('Insufficient reserve')
        session = Session(MODEL, remaining)
        session.inspect_progress = True
        task = hf.local.run_task(path, MODEL, config['models'][0]['details'], target, cards,
                                 payload_factory=request, session=session, screen=stop_reason)
        print(target, task['status'], task.get('error',''), task['reserved_or_spent_usd'], flush=True)
        report(OUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--live', action='store_true')
    if parser.parse_args().live:
        with (hints.ROOT/'budget.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run(True)
    else:
        run(False)
