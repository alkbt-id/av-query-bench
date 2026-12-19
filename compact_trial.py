"""Run compact-page inventory trials with independently reviewed public plans."""

import argparse
import fcntl
import hashlib
import json
import os

import compact_guidance
import compact_prompt
import local_elements as local
import router_range as router
import transfer_native as native
import transfer_router as transfer
from router_trials import TARGETS, verify_or_store
from short_screen import stop_reason


NATIVE_MODELS = {'haiku': 'claude-haiku-5-5', 'luna': 'gpt-6-luna'}
ROUTES = ('27', *(str(size) for size in transfer.SIZES), *NATIVE_MODELS)
CORRECTIVE_SERIES = 'compact-05'
SERIES = ('compact-01', 'compact-02', 'compact-03', 'compact-04', CORRECTIVE_SERIES)


class LocalSession(local.Session):
    """Replay a local plan using compact inspection pages."""

    compact_pages = True


class RouterSession(transfer.Continuation):
    """Replay an OpenRouter plan using compact inspection pages."""

    compact_pages = True


def model_and_provider(route):
    """route (str) is a CLI label. Return the model ID and provider strings."""
    if route == '27':
        return local.MODEL, 'ollama'
    if route in NATIVE_MODELS:
        model = NATIVE_MODELS[route]
        return model, native.MODELS[model]
    return router.MODEL, 'openrouter'


def request(model, provider, target, *, planning, guided=False):
    """model and provider (str) identify the route, target (bool) selects with
    AV when true, planning (bool) selects a tool-free request, and guided
    (bool) enables the catalog-construction hint. Return a
    provider-native request dict with the compact prompt adaptation.
    """
    if provider == 'openrouter':
        base = transfer.request(target, planning=planning)
    elif provider == 'ollama':
        base = (local.planning_request(target, plan_only_text=True) if planning
                else local.payload(model, target))
    else:
        base = native.request(model, target, planning=planning)
    return (compact_guidance if guided else compact_prompt).adapt(base)


def approvals(folder, provider, requests, digests):
    """folder (Path) stores both plan journals. provider (str) identifies the
    journal route. requests (dict[bool, dict])
    gives the immutable planning bodies. digests (sequence[str]) gives both
    SHA-256 values in target order, without AV then with AV.
    Return the approved public plan strings keyed by target.
    """
    plans = {}
    for target, digest in zip(TARGETS, digests):
        path = folder/f'task-plan-{int(target)}.json'
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Plan changed since review: {path.name}')
        task = json.loads(data)
        plan = task.get('plan')
        if (task.get('status') != 'planned' or task.get('target') is not target
                or task.get('provider') != provider or task.get('model') != requests[target]['model']
                or task.get('initial_request') != requests[target]
                or not isinstance(plan, str) or not plan.strip()):
            raise ValueError(f'Missing matching public plan: {path.name}')
        plans[target] = plan
    return plans


def run(route, series, folder, live, digests, *, guided=False):
    """route and series (str) select one experiment. folder (Path) contains
    the immutable snapshots and journals. live (bool) allows provider calls
    under the caller's lock. digests is None for planning or a pair of
    approved plan hash strings, in without-AV then with-AV order. guided
    (bool) enables the catalog-construction hint for legacy guided series.
    Return None.
    """
    model, provider = model_and_provider(route)
    manifest, cards, sources, gold = local.prepare()
    if sources != local.read(transfer.CONTROL/'sources.json') or gold != local.read(transfer.CONTROL/'gold.json'):
        raise ValueError('Frozen control inventory changed')
    details = manifest['models'][0]['details'] if provider == 'ollama' else {}
    if provider == 'openrouter':
        context = router.CONTEXT
        endpoint = router.request(False)['provider']['only'][0]
        details = dict(parameter_size=f'{router.SIZE}B', active=f'{router.ACTIVE}B',
                       context_length=context, max_completion_tokens=16384,
                       runner=f'{endpoint}/OpenRouter',
                       quantization_level='unknown' if endpoint == 'alibaba' else 'FP8')
        manifest.update(pair_budget_usd=router.PAIR, global_budget_usd=router.CAP,
                        usd_per_million=router.PRICES)
    manifest.update(provider=provider, control=transfer.CONTROL.name, diagnostic=series,
                    models=[dict(model=model, details=details)], compact_pages=True,
                    array_mode=True, distinct_array_mode='elements', inspect_progress=True,
                    execution_instruction=local.EXECUTE)
    corrective = series == CORRECTIVE_SERIES
    if corrective:
        manifest['corrective'] = True
    guided = guided or corrective
    mode = {'corrective': True} if corrective else {}
    planning = {target: request(model, provider, target, planning=True, guided=guided)
                for target in TARGETS}
    execution = {target: request(model, provider, target, planning=False, guided=guided)
                 for target in TARGETS}
    snapshots = {'manifest': manifest, 'sources': sources, 'gold': gold}
    for target in TARGETS:
        snapshots[f'prompt-{int(target)}'] = planning[target]
        snapshots[f'execution-prompt-{int(target)}'] = execution[target]
    for name, value in snapshots.items():
        verify_or_store(folder/f'{name}.json', value, create=not live and digests is None)

    plans = approvals(folder, provider, planning, digests) if digests is not None else None
    if plans is not None:
        approval = folder/'approved-plans.json'
        if live or approval.exists():
            verify_or_store(approval, list(digests), create=live)
    print(model, series, 'planning' if plans is None else 'execution', flush=True)
    if not live:
        return

    tag = model.replace(':', '_').replace('/', '_')
    for target in TARGETS:
        path = folder/(f'task-plan-{int(target)}.json' if plans is None else f'task-{tag}-1-{int(target)}.json')
        if path.exists():
            continue
        if provider == 'openrouter':
            limit = transfer.job_limit(folder)
            router.credentials()
            if plans is None:
                router.control.collect(target, planning[target], limit, folder=folder,
                                       provider=provider, session=transfer.Planning(limit))
                continue
            session = RouterSession(limit, plans[target])
        elif provider == 'ollama':
            if model not in {record['model'] for record in local.local.providers.discover()}:
                raise RuntimeError(f'Local model is unavailable: {model}')
            if plans is None:
                print(target, local.collect(path, target, planning[target])['status'], flush=True)
                continue
            session = LocalSession(plans[target])
        else:
            key = native.providers.KEYS[provider]
            if not os.getenv(key):
                os.environ.update(native.pilot.read_credentials(native.pilot.ROOT/'.env', {key}, optional=True))
            if not os.getenv(key):
                raise SystemExit(f'Missing {key}')
            replay = None if plans is None else (plans[target], digests[int(target)], cards)
            status = native.run_task(path, provider, target,
                                     planning[target] if plans is None else execution[target],
                                     execution=replay, compact_pages=True, **mode)
            print(target, status, flush=True)
            continue
        task = local.local.run_task(path, model, details, target, cards,
                                    payload_factory=lambda model, flag: execution[flag],
                                    session=session, screen=stop_reason, **mode)
        print(target, task['status'], task['reserved_or_spent_usd'], flush=True)
        local.local.report(folder)


def main(*, guided=False):
    """guided (bool) enables guidance for legacy guided series. Parse the
    route, series, live gate and ordered plan hashes. Return None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('route', choices=ROUTES)
    parser.add_argument('--series', choices=SERIES, default='compact-01')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--execute', nargs=2, metavar=('SHA0', 'SHA1'))
    args = parser.parse_args()
    if args.series in ('compact-01', 'compact-03') and args.route not in ('27', '80'):
        parser.error(f'{args.series} supports only 27 and 80')
    if args.route == '27':
        folder = local.local.OUT.parent/f'ollama-{args.series}'
        lock_path = folder/'trial.lock'
    elif args.route in NATIVE_MODELS:
        model, provider = model_and_provider(args.route)
        folder = native.ROOT.parent/args.series/f'{provider}-{model}'
        lock_path = native.ROOT/'budget.lock'
    else:
        size = int(args.route)
        router.configure_size(size, transfer.EXTRA_ROUTES.get(size))
        folder = router.trial_folder(args.series)
        lock_path = router.LEDGER/'budget.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not args.live and args.execute is None:
            folder.mkdir(parents=True, exist_ok=True)
        run(args.route, args.series, folder, args.live, args.execute, guided=guided)


if __name__ == '__main__':
    main()
