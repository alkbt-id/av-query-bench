"""Заполнение недостающих раундов одной модели HF с сохранением исходного прогона."""
import argparse
import json
import os
import time
from pathlib import Path
from bench import grade, send_with_backoff
from common import ROOT, pretty, search_arguments, validate_response
from launch import read_credentials
from providers import CLOUD, KEYS, payload
from results import render


def main():
    """Читает каталог исходного запуска и модель из CLI. Возвращает код завершения int."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--model',choices=CLOUD['hf'],required=True)
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    model=args.model
    source=args.folder
    folder=source/('resume-'+model.split(':')[0].split('/')[-1])
    config=json.loads((source/'parameters.json').read_text())
    if config['mode']!='live' or config['rounds'] not in range(1,6):
        parser.error('Нужны параметры исходного запуска')
    path=folder/'results.json'
    rows=json.loads((path if path.exists() else source/'results.json').read_text())
    selected=[r for r in rows if r['provider']=='hf' and r['model']==model]
    old={(r['round'],r['target']):r for r in selected}
    if not old or len(old)!=len(selected):
        parser.error('Модель отсутствует или есть дубликаты')
    pending=[]
    for i in range(1,config['rounds']+1):
        for target in (False,True):
            row=old.get((i,target))
            if row and row['protocol']!='api_error':
                continue
            body=payload('hf',model,target)
            if config['requests'].count(dict(provider='hf',body=body))!=1:
                parser.error('Запрос отличается от исходного')
            pending.append((i,target,body))
            print(model,i,body['messages'][-1]['content'],flush=True)
    if not args.live or not pending:
        return 0
    key=KEYS['hf']
    if not os.environ.get(key):
        os.environ.update(read_credentials(ROOT/'.env',{key},optional=False))
    if not os.environ.get(key):
        parser.error('Нет ключа HF')
    folder.mkdir(exist_ok=True)
    (folder/'parameters.json').write_text(pretty(config))
    for i,target,body in pending:
        start=time.monotonic()
        try:
            response=send_with_backoff('hf',body)
        except RuntimeError as error:
            print(error,flush=True)
            return 1
        row=grade(dict(provider='hf',model=model,details=selected[0]['details'],
            round=i,target=target,tool_mode='native',reasoning_mode='requested',
            protocol=validate_response(response),query=search_arguments(dict(response=response)),
            usage=response.get('usage',{}),seconds=round(time.monotonic()-start,3)))
        previous=old.get((i,target))
        if previous:
            rows[rows.index(previous)]=row
        else:
            rows.insert(max(j for j,r in enumerate(rows) if r['provider']=='hf' and r['model']==model)+1,row)
        tmp=folder/'results.tmp'
        tmp.write_text(pretty(rows)+'\n')
        tmp.replace(path)
        print(i,target,row['protocol'],row['passed'],flush=True)
    render(rows,folder/'index.html')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
