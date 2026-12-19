"""Проверка поиска антивирусов. Без --live выводит план без вызова моделей."""
import argparse
import json
import os
import re
from pathlib import Path
from datetime import datetime, timezone
import time

from check_query import check, reference
from common import ROOT, pretty, search_arguments, validate_response
from providers import RateLimited, CLOUD, KEYS, discover, payload, send, ThinkingUnsupported, ToolsUnsupported, json_request
from results import render
from progress import Progress

HF_SIZES = {
    'openai/gpt-oss-120b': '117B',
    'Qwen/Qwen3.5-397B-A17B': '397B',
    'deepseek-ai/DeepSeek-V3.2': '671B',
    'Qwen/Qwen3.8-2.4T-A95B': '2.4T',
}


def size_key(job):
    """job — тройка (провайдер str, тег str, метаданные dict).
    Возвращает число параметров для сортировки либо бесконечность для неизвестных.
    """
    provider,model,details=job
    count=details.get('parameter_count')
    if type(count) is int and count>0:
        return count
    for value in (details.get('parameter_size'),model if provider in ('ollama','hf') else ''):
        match=re.search(r'(?<![\w.])(\d+(?:\.\d+)?)\s*([KMBT])(?=$|[^a-z0-9])',str(value),re.I)
        if match:
            size=float(match[1])*1000**('KMBT'.index(match[2].upper())+1)
            if size>0:
                return size
    return float('inf')


def grade(row):
    """row — словарь одной попытки с query (dict), target (bool) и protocol (str).
    Возвращает копию с диагностикой и строгим результатом passed (bool).
    """
    query=row['query']
    diag=check(query,row['target']) if query else None
    return dict(row,diagnostic=diag,passed=bool(row['protocol']=='ok' and diag and diag['passed']))


def plan(providers):
    """providers — список строковых имён провайдеров. Возвращает список
    троек (провайдер str, модель str, метаданные dict) в порядке запуска.
    """
    jobs=[]
    if 'ollama' in providers:
        try:
            jobs.extend(('ollama',m['model'],m['details']) for m in discover(with_counts=True))
        except RuntimeError as exc:
            print('Ollama недоступна.',exc)
    for provider,models in CLOUD.items():
        if provider not in providers:
            continue
        if not os.environ.get(KEYS[provider],'').strip():
            print('Пропуск',provider,'без',KEYS[provider])
            continue
        for model in models:
            size=HF_SIZES.get(model.split(':')[0]) if provider=='hf' else None
            jobs.append((provider,model,{'parameter_size':size} if size else {}))
    return sorted(jobs,key=size_key)


def send_with_backoff(provider,body,progress=None):
    """provider — имя API str, body — тело dict, progress — Progress или None.
    Возвращает нормализованный ответ. Повторы только при явном HTTP 429.
    """
    for attempt in range(5):
        try:
            return send(provider,body)
        except RateLimited as error:
            if attempt==4:
                raise
            wait=max(error.retry_after or 0, 15*2**attempt)
            label=f'429 · пауза {wait:.0f} с · повтор {attempt+1}/4'
            if progress is None:
                print(label,flush=True)
            else:
                progress.notice=label
            try:
                time.sleep(wait)
            finally:
                if progress is not None:
                    progress.notice=''


def collect(jobs,rounds,folder):
    """jobs — список троек plan, rounds — число раундов (int), folder — Path.
    Возвращает список попыток в порядке вызовов. Сохраняет прогресс после каждого ответа.
    """
    rows=[]
    for index,(provider,model,details) in enumerate(jobs,1):
        progress=Progress(index,len(jobs),model,rounds)
        thinking=True
        native=True
        for i in range(1,rounds+1):
            for target in (False,True):
                failed=False
                stop_model=False
                body=payload(provider,model,target)
                finish=progress.waiting(i,target)
                start=time.monotonic()
                try:
                    while True:
                        request=dict(body) if native else json_request(body)
                        if not thinking:
                            request.pop('think',None)
                        try:
                            response=send_with_backoff(provider,request,progress)
                            break
                        except ThinkingUnsupported:
                            if provider!='ollama' or not thinking:
                                raise
                            thinking=False
                            progress.prefix+=' · без think'
                        except ToolsUnsupported:
                            if provider!='ollama' or not native:
                                raise
                            native=False
                            progress.prefix+=' · JSON'
                    protocol=validate_response(response,require_thinking=thinking)
                except RuntimeError as exc:
                    code=re.search(r'HTTP [0-9]{3}\b(?: · (?:нет рассуждений|нет поддержки tools))?',str(exc))
                    reason=code.group() if code else 'Ошибка API'
                    response={}
                    protocol='api_error'
                    failed=True
                    stop_model=not isinstance(exc,RateLimited)
                finally:
                    finish()
                row=grade(dict(provider=provider,model=model,details=details,round=i,target=target,
                    tool_mode='native' if native else 'json',
                    reasoning_mode='requested' if thinking else 'disabled',
                    protocol=protocol,query=search_arguments(dict(response=response)),
                    usage=response.get('usage',{}),seconds=round(time.monotonic()-start,3)))
                if failed:
                    row['error']=reason
                progress.record(row)
                rows.append(row)
                (folder/'results.tmp').write_text(pretty(rows),encoding='utf-8')
                (folder/'results.tmp').replace(folder/'results.json')
                if stop_model:
                    break
            if stop_model:
                break
        progress.finish()
    return rows


def main(argv=None):
    """argv — список строк CLI или None для аргументов процесса. Возвращает int код завершения."""
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--live',action='store_true',help='вызвать модели, включая платные API с ключами')
    mode.add_argument('--replay',type=Path,help='перепроверить JSON без сети и моделей')
    mode.add_argument('--list',action='store_true',help='показать очередь без вызова моделей')
    parser.add_argument('--providers',choices=['ollama',*CLOUD],nargs='+',default=['ollama',*CLOUD])
    parser.add_argument('--rounds',type=int,choices=range(1,6),default=5)
    parser.add_argument('--out',type=Path,help='новый каталог результатов')
    parser.add_argument('--retry-ollama',type=Path,help='только локальные модели с HTTP 400 в указанном каталоге')
    parser.add_argument('--ollama-model',help='только один установленный локальный тег, без облачных вызовов')
    args=parser.parse_args(argv)
    reference()
    if not args.replay:
        jobs=plan(['ollama'] if args.retry_ollama or args.ollama_model is not None else args.providers)
        if args.ollama_model is not None:
            jobs=[j for j in jobs if j[0]=='ollama' and j[1]==args.ollama_model]
        if args.retry_ollama:
            previous=json.loads((args.retry_ollama/'results.json').read_text(encoding='utf-8'))
            refused={r['model'] for r in previous if r['provider']=='ollama'
                     and r['protocol']=='api_error' and r.get('error','').startswith('HTTP 400')}
            jobs=[j for j in jobs if j[1] in refused]
        print(len(jobs),'моделей, до',2*args.rounds*len(jobs),'проверок')
        if args.list:
            for index,job in enumerate(jobs,1):
                count=size_key(job)
                label=f'{count/1e9:g}B' if count!=float('inf') else 'неизвестно'
                print(f'{index:2}  {job[0]:10}  {label:12}  {job[1]}')
            return 0
        if not args.live:
            for provider,model,_ in jobs:
                for target in (False,True):
                    print(pretty(payload(provider,model,target)))
            return 0
        if not jobs:
            parser.error('Нет доступных моделей')
    now=datetime.now(timezone.utc)
    folder=args.out or ROOT/'runs'/now.strftime('%Y-%m-%d_%H-%M-%S-%fZ')
    folder.mkdir(parents=True,exist_ok=False)
    print(folder.resolve(),flush=True)
    config=dict(started_utc=now.isoformat(),mode='replay' if args.replay else 'live')
    if args.replay:
        config['source']=args.replay.name
    else:
        config.update(rounds=args.rounds,ollama_retry_without_think=True,ollama_json_fallback=True,requests=[
            dict(provider=p,body=payload(p,m,t)) for p,m,_ in jobs for t in (False,True)])
        config['json_fallback_requests']=[json_request(r['body']) for r in config['requests']
                                          if r['provider']=='ollama']
    (folder/'parameters.json').write_text(pretty(config)+'\n',encoding='utf-8')
    if args.replay:
        rows=[grade(row) for row in json.loads(args.replay.read_text(encoding='utf-8'))]
    else:
        rows=collect(jobs,args.rounds,folder)
    (folder/'results.json').write_text(pretty(rows)+'\n',encoding='utf-8')
    render(rows,folder/'index.html')
    errors=sum(row['protocol']=='api_error' for row in rows)
    print('Принято',sum(row['passed'] for row in rows),'из',len(rows)-errors,'проверенных. Ошибок API',errors)
    return int(any(row['protocol']=='api_error' for row in rows))


if __name__=='__main__':
    raise SystemExit(main())
