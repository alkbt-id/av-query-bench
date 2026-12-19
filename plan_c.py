"""Experiment C. A public plan before native tool execution on the frozen 100k snapshot."""
import argparse
import fcntl
import os
import time
from datetime import datetime, timezone

import hf_descent as d
from hf_descent import hf, hints, read
from ollama_pipeline_report import report
from pipeline_schema import legacy_request, text_request

MODEL = d.MODELS['235']
REF = hints.ROOT/'descent-235-tool'
OUT = hints.ROOT/'plan-c-235'
COVERAGE_OUT = hints.ROOT/'plan-c-235-coverage'
PLAN = """Before executing any operations, formulate a plan.

Your plan must explain:
- What information is needed to answer the question.
- How you will obtain that information from the available data.
- How you will ensure that relevant records are not overlooked.
- How you will verify the correctness and completeness of the result.

Do not assume that your prior knowledge covers all possible
values present in the dataset."""
EXPLORE = 'First, perform exploratory data analysis.'
COVERAGE = """First, explore the data. Before deciding which records to include
or exclude, establish what values relevant to the question occur
across the entire dataset. A sample alone cannot establish coverage.
Explain how you verified coverage. If you cannot verify it, say so."""
GROUNDED = """Ground your filtering criteria in the data you are querying.
Before applying them, verify that they cover the relevant values
present in this dataset and exclude unrelated ones."""
INDEPENDENT = """Check both sides of your selection.
What did you include by mistake? What did you leave out?
Use the data to check both."""
SOURCE_OF_TRUTH = """The dataset is the sole source of truth about what it contains.
Use prior knowledge to interpret observed values, never as evidence
that a value is present or absent."""
EXECUTE = 'Now execute your plan using the available tools. You may revise it as needed. Finish by calling submit.'


def payload(model,target,explore=False,coverage=False,grounded=False,independent=False,source_of_truth=False):
    """model (str) must be the 235B route. target (bool) selects with/without AV.
    coverage (bool) selects the full coverage instruction instead of EDA. explore (bool) adds one general EDA instruction.
    grounded (bool) appends the grounding instruction. independent (bool) appends
    the independent-evidence instruction. source_of_truth (bool) adds that instruction
    and the dataset source-of-truth instruction. Return a planning request dict with native tools.
    """
    if model != MODEL:
        raise ValueError('Unexpected route')
    body = d.payload(model,target,'base')
    body['messages'][0]['content'] += '\n\n'+PLAN
    if explore and coverage:
        raise ValueError('Choose one instruction')
    if explore or coverage:
        body['messages'][0]['content'] += '\n\n'+(COVERAGE if coverage else EXPLORE)
    if grounded:
        body['messages'][0]['content'] += '\n\n'+GROUNDED
    if independent or source_of_truth:
        body['messages'][0]['content'] += '\n\n'+INDEPENDENT
    if source_of_truth:
        body['messages'][0]['content'] += '\n\n'+SOURCE_OF_TRUTH
    body['tool_choice'] = 'none'
    return body


class Session(d.Session):
    def prepare_plan(self,body,task,event):
        """body (dict) is the mutable chat request, task (dict) its journal,
        event (callable) checkpoints public actions. Append the public plan and
        execution instruction in place, without dispatching any tool. Return None.
        """
        task['started_utc'] = datetime.now(timezone.utc).isoformat()
        for attempt in range(2):
            event('request',turn=0,stage='plan')
            start=time.monotonic()
            try:
                raw=self.chat(body)
            except RuntimeError as exc:
                event('failure',stage='plan',message=str(exc))
                if attempt or not any(x in str(exc) for x in ('transport error','HTTP 5')):
                    raise
                time.sleep(3)
                continue
            event('response',stage='plan',seconds=time.monotonic()-start,reason=raw['done_reason'],
                  stats=dict(input_tokens=raw['prompt_eval_count'],output_tokens=raw['eval_count']))
            if raw['done_reason']=='length':
                raise RuntimeError('Planning output truncated')
            msg=raw['message']
            plan=msg.get('content')
            if raw['done_reason']=='stop' and isinstance(plan,str) and plan.strip():
                task['plan']=plan.strip()
                body.pop('tool_choice')
                body['messages'].extend([dict(role='assistant',content=task['plan']),
                                         dict(role='user',content=EXECUTE)])
                event('plan',turn=0)
                return
            event('failure',stage='plan',message='Missing plan or premature tool call')
            body['messages'].append(dict(role='user',content='Return the plan only as text.'))
        raise RuntimeError('No plan returned')


def run_task(path,target,cards,remaining,explore=False,coverage=False,feedback=False,grounded=False,independent=False,source_of_truth=False,inspect_progress=False):
    """path (Path) is a new journal, target (bool) selects the question, cards (list
    of dicts) is the synthetic inventory, remaining (float) the available USD.
    explore (bool) adds EDA. coverage (bool) uses the coverage prompt.
    feedback (bool) uses the coverage prompt for the actionable-error
    experiment. grounded (bool) appends the grounding instruction. independent (bool) appends
    the independent-evidence instruction. source_of_truth (bool) adds the independent-evidence
    and dataset source-of-truth instructions. inspect_progress (bool) enables
    inspection progress in the session. Return the task dict with plan, ordered events,
    budget and sorted submitted IDs or None.
    """
    details=read(REF/'manifest.json')['models'][0]['details']
    session = Session(MODEL,remaining)
    if inspect_progress:
        session.inspect_progress = True
    return hf.local.run_task(path,MODEL,details,target,cards,
                             payload_factory=lambda m,t: payload(m,t,explore,coverage or feedback,grounded,independent,source_of_truth),
                             session=session)


def run(live,explore=False,coverage=False,feedback=False,distinct_fields=False,grounded=False,independent=False,source_of_truth=False,inspect_progress=False,retry_source=False,inspect_positive=False):
    """live (bool) allows paid jobs under the shared lock. explore (bool) adds
    EDA. coverage (bool) uses the coverage prompt. feedback (bool) runs the
    actionable-error experiment with that same prompt. distinct_fields (bool)
    compares the new schema with the saved feedback run. grounded (bool) compares against the saved distinct-fields
    run with the grounding instruction added. independent (bool) compares
    against the same control with the independent-evidence instruction added.
    source_of_truth (bool) adds the dataset source-of-truth instruction to the independent run.
    inspect_progress (bool) adds inspection feedback to that run. retry_source
    (bool) repeats only the failed positive source-of-truth task in a separate
    directory, retaining the original ledger entry. inspect_positive (bool)
    runs only the missing positive progress task after an interrupted negative.
    Return None.
    """
    if sum((explore,coverage,feedback,distinct_fields,grounded,independent,source_of_truth,inspect_progress,retry_source,inspect_positive)) > 1:
        raise ValueError('Choose one mode')
    inspect_progress = inspect_progress or inspect_positive
    source_of_truth = source_of_truth or inspect_progress or retry_source
    feedback = feedback or distinct_fields or grounded or independent or source_of_truth
    folder=hints.ROOT/'plan-c-235-eda' if explore else OUT
    if coverage:
        folder=COVERAGE_OUT
    if feedback:
        folder=hints.ROOT/'plan-c-235-coverage-feedback'
    if distinct_fields:
        folder=hints.ROOT/'plan-c-235-distinct-fields'
    if grounded:
        folder=hints.ROOT/'plan-c-235-grounded'
    if independent:
        folder=hints.ROOT/'plan-c-235-independent'
    if source_of_truth:
        folder=hints.ROOT/'plan-c-235-source-of-truth'
    if inspect_progress:
        folder=hints.ROOT/'plan-c-235-inspect-progress'
    folder = folder.with_name(folder.name + '-array')
    source_array = hints.ROOT/'plan-c-235-source-of-truth-array'
    independent_array = hints.ROOT/'plan-c-235-independent-array'
    reconstructed_targets = []
    reconstructed_source_targets = []
    config=read(REF/'manifest.json')
    cards,sources=hf.local.control.build()
    gold=hf.local.control.partition(sources)
    if (len(cards)!=100000 or read(REF/'gold.json')!=gold or read(REF/'sources.json')!=sources
        or config['models'][0]['model']!=MODEL or config['turns']!=hf.local.pilot.SCALE_TURNS
        or config['tool_calls']!=hf.local.pilot.SCALE_OPS):
        raise ValueError('Frozen inventory or settings mismatch')
    for target in (False,True):
        original=read(REF/f'task-qwen235-1-{int(target)}.json')['initial_request']
        if original!=legacy_request(d.payload(MODEL,target,'tool')):
            raise ValueError('Comparator changed')
        if explore:
            expected=read(OUT/f'task-qwen235-1-{int(target)}.json')['initial_request']
            expected['messages'][0]['content'] += '\n\n'+EXPLORE
            if expected != legacy_request(payload(MODEL,target,True)):
                raise ValueError('EDA request differs from C')
        if coverage:
            expected=read(hints.ROOT/'plan-c-235-eda'/f'task-qwen235-1-{int(target)}.json')['initial_request']
            system=expected['messages'][0]
            if not system['content'].endswith(EXPLORE):
                raise ValueError('Unexpected EDA prompt')
            system['content']=system['content'][:-len(EXPLORE)]+COVERAGE
            if expected != legacy_request(payload(MODEL,target,coverage=True)):
                raise ValueError('Unexpected request change')
        if feedback:
            control=hints.ROOT/'plan-c-235-coverage-feedback' if distinct_fields else COVERAGE_OUT
            if grounded or independent or source_of_truth:
                control=hints.ROOT/'plan-c-235-distinct-fields'
            expected=read(control/f'task-qwen235-1-{int(target)}.json')['initial_request']
            if grounded:
                expected['messages'][0]['content'] += '\n\n'+GROUNDED
            if independent or source_of_truth:
                expected['messages'][0]['content'] += '\n\n'+INDEPENDENT
            candidate=payload(MODEL,target,coverage=True,grounded=grounded,independent=independent or source_of_truth)
            archived = text_request(candidate) if grounded or independent or source_of_truth else legacy_request(candidate)
            if expected != archived:
                raise ValueError('Feedback request differs from coverage control')
        if source_of_truth:
            filename = f'task-qwen235-1-{int(target)}.json'
            text_path = hints.ROOT/'plan-c-235-independent'/filename
            if text_path.exists() and read(text_path)['initial_request'] != text_request(candidate):
                raise ValueError('Saved independent text request differs from the current control')
            array_path = independent_array/filename
            if array_path.exists():
                if read(array_path)['initial_request'] != candidate:
                    raise ValueError('Saved independent array request differs from the current control')
            else:
                reconstructed_targets.append(target)
            candidate['messages'][0]['content'] += '\n\n'+SOURCE_OF_TRUTH
            if candidate != payload(MODEL,target,coverage=True,source_of_truth=True):
                raise ValueError('Source-of-truth request differs from the independent control')
            if inspect_progress:
                source_path = source_array/filename
                if source_path.exists():
                    if read(source_path)['initial_request'] != candidate:
                        raise ValueError('Saved source-of-truth request differs from the inspect-progress request')
                elif live:
                    raise ValueError(f'Inspect-progress requires the saved source-of-truth request for target={target}')
                else:
                    reconstructed_source_targets.append(target)
        if hints.TOOL_HINT in str(payload(MODEL,target,explore,coverage or feedback,grounded,independent,source_of_truth)):
            raise ValueError('Tool hint present')
    config.update(control=REF.name,diagnostic='C — отдельный план с проверкой полноты',
                  plan_instruction=PLAN,execution_instruction=EXECUTE,planning_turns=1,software_type='array')
    if explore:
        config.update(control=OUT.name,diagnostic='C + EDA',exploration_instruction=EXPLORE)
    if coverage:
        config.update(control='plan-c-235-eda',diagnostic='C + проверка охвата',exploration_instruction=COVERAGE)
    if feedback:
        config.update(control=COVERAGE_OUT.name,diagnostic='C + проверка охвата и подсказки при ошибках',
                      exploration_instruction=COVERAGE,error_feedback='actionable')
    if distinct_fields or grounded or independent or source_of_truth:
        config.update(control=control.name,diagnostic="C + обязательные поля distinct",distinct_fields=True)
    if grounded:
        config.update(diagnostic="C + проверка критериев по данным",grounding_instruction=GROUNDED)
    if independent or source_of_truth:
        config.update(diagnostic="C + независимая проверка фильтра",independent_evidence_instruction=INDEPENDENT)
    if source_of_truth:
        # Keep provenance as it was on first launch. Newly available requests
        # were checked above and must not invalidate the saved run manifest.
        saved = folder/'manifest.json'
        if saved.exists():
            reconstructed_targets = read(saved)['reconstructed_control_targets']
        config.update(control=independent_array.name,diagnostic='C + данные как источник истины',
                      reconstructed_control_targets=reconstructed_targets,
                      source_of_truth_instruction=SOURCE_OF_TRUTH)
    if inspect_progress:
        config.update(control=source_array.name, diagnostic='C + обратная связь о ходе исследования',
                      inspect_progress=True, reconstructed_control_targets=reconstructed_source_targets)
    if retry_source:
        failed = read(folder/'task-qwen235-1-1.json')
        if (failed.get('status') != 'error' or failed.get('error') != 'hf transport error.'
                or failed.get('target') is not True or failed.get('model') != MODEL
                or failed['initial_request'] != payload(MODEL,True,coverage=True,source_of_truth=True)):
            raise ValueError('Expected the failed positive source-of-truth request')
        config.update(retry_of=folder.name,diagnostic='C + повтор после сетевой ошибки')
        folder=folder.with_name(folder.name+'-retry')
    if inspect_positive:
        stopped = read(folder/'task-qwen235-1-0.json')
        if (stopped['target'] is not False or stopped['status'] != 'interrupted'
                or stopped['model'] != MODEL or not config.get('inspect_progress')
                or (folder/'task-qwen235-1-1.json').exists()):
            raise ValueError('Expected stopped negative and missing positive inspect task')
    targets = (True,) if retry_source or inspect_positive else (False,True)
    prior=.05+sum(read(p)['reserved_or_spent_usd'] for p in hf.OUT.glob('task-*.json'))
    cap=min(hints.TOTAL,hints.GLOBAL_USD-prior)
    print(MODEL,[config['questions'][int(t)] for t in targets],cap-hints.charged(),PLAN,COVERAGE if coverage or feedback else EXPLORE if explore else "",GROUNDED if grounded else INDEPENDENT if independent or source_of_truth else "",
          SOURCE_OF_TRUTH if source_of_truth else "",EXECUTE,flush=True)
    if not live:
        return
    key=hf.providers.KEYS['hf']
    if not os.getenv(key):
        os.environ.update(hf.local.pilot.read_credentials(hf.local.pilot.ROOT/'.env',{key},optional=True))
    if not os.getenv(key):
        raise SystemExit('Missing HF credential')
    folder.mkdir(exist_ok=True)
    for name,obj in [('manifest',config),('sources',sources),('gold',gold)]:
        path=folder/(name+'.json')
        if path.exists():
            if read(path)!=obj:
                raise ValueError('Changed settings')
        else:
            hf.local.pilot.save(path,obj)
    for target in targets:
        path=folder/f'task-qwen235-1-{int(target)}.json'
        if path.exists():
            continue
        remaining=cap-hints.charged()
        if remaining<.04:
            raise SystemExit('Insufficient reserve')
        task=run_task(path,target,cards,remaining,explore,coverage,feedback,grounded,independent,source_of_truth,inspect_progress)
        print(target,task['status'],task.get('error',''),task['reserved_or_spent_usd'],flush=True)
        report(folder)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--eda',action='store_true')
    mode.add_argument('--coverage',action='store_true')
    mode.add_argument('--feedback',action='store_true')
    mode.add_argument('--distinct-fields',action='store_true')
    mode.add_argument('--grounded',action='store_true')
    mode.add_argument('--independent',action='store_true')
    mode.add_argument('--source-of-truth',action='store_true')
    mode.add_argument('--inspect-progress',action='store_true')
    mode.add_argument('--retry-source',action='store_true')
    mode.add_argument('--inspect-positive',action='store_true')
    args=parser.parse_args()
    if args.live:
        with (hints.ROOT/'budget.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            run(True,args.eda,args.coverage,args.feedback,args.distinct_fields,args.grounded,args.independent,args.source_of_truth,args.inspect_progress,args.retry_source,args.inspect_positive)
    else:
        run(False,args.eda,args.coverage,args.feedback,args.distinct_fields,args.grounded,args.independent,args.source_of_truth,args.inspect_progress,args.retry_source,args.inspect_positive)
