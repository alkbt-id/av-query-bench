"""Офлайн-проверка аргументов search. Никаких вызовов моделей."""
import argparse
import json
import signal
import sys
from functools import lru_cache
from common import ROOT, pretty
from regex_evaluate import evaluate_matched


FOCUS = (
    "Yandex Browser", "Яндекс Браузер", "Яндекс 360", "Yandex 360",
    "Yandex Disk", "Яндекс Диск", "360 Browser", "Autodesk Fusion 360",
)


def handle_timeout(signum, frame):
    """signum — номер сигнала int, frame — кадр Python или None. Вызывает TimeoutError."""
    raise TimeoutError


@lru_cache(maxsize=1)
def reference():
    """Возвращает карточки, эталон ID, метки по ID, положительные и отрицательные множества имён."""
    data = ROOT / "data"
    inventory = json.loads((data / "inventory.json").read_text(encoding="utf-8"))
    cards = [{"name": card["id"], "software": card["software"]} for card in inventory]
    names = {card["name"] for card in cards}
    gold_data = json.loads((data / "gold.json").read_text(encoding="utf-8"))
    gold = {target: set(ids) for target, ids in gold_data.items()}
    if (len(names) != len(cards) or gold.keys() != {"with", "without"}
            or gold["with"] & gold["without"] or gold["with"] | gold["without"] != names):
        raise ValueError("Эталон должен разбивать уникальные ID станций на две группы")
    probes = json.loads((data / "av_probes.json").read_text(encoding="utf-8"))
    labels = json.loads((data / "labels.json").read_text(encoding="utf-8"))
    positive={p['software'] for p in probes if p['category']=='av'}
    negative={p['software'] for p in probes if p['category']=='other'} | set(FOCUS)
    for c in cards:
        names=set(c['software'].splitlines())
        av=set(labels[c['name']]['counted_antiviruses'])
        if not av <= names or bool(av)!=(c['name'] in gold['with']):
            raise ValueError('Несогласованная разметка '+c['name'])
        positive.update(av)
        negative.update(names-av)
    if positive & negative:
        raise ValueError('Противоречивые метки программ')
    return cards,gold,labels,positive,negative


def check(query:dict,target:bool)->dict:
    """query — аргументы search с field и pattern типа str, matched типа bool.
    target — bool, True для вопроса «с», False для «без», задаётся независимо от matched.
    Возвращает словарь с итогом passed, ошибками, отсортированными списками ID и
    программ, деталями ошибочных карточек и статусом обратной выборки inverse_ok.
    """
    cards,gold,labels,pos,neg=reference()
    result=dict(passed=False,inverse_ok=False,errors=[],extra_ids=[],missed_ids=[],
                false_products=[],missed_products=[],stations=[],positive=len(pos),negative=len(neg))
    if type(target)!=bool or not isinstance(query,dict) or query.get('field')!='software' or type(query.get('matched'))!=bool:
        result['errors'].append('Ожидаются field=software и логические matched и target')
        return result
    if query['matched']!=target:
        result['errors'].append('matched не соответствует вопросу')
    probes=[dict(name=s,software=s) for s in sorted(pos|neg)]
    expected=gold['with' if target else 'without']
    inverse=gold['without' if target else 'with']
    previous=signal.signal(signal.SIGALRM,handle_timeout)
    signal.alarm(2)
    try:
        actual=set(evaluate_matched(cards,query)['selected'])
        selected=set(evaluate_matched(probes,query)['selected'])
        classified=selected if target else (pos|neg)-selected
        flipped=dict(query,matched=not query['matched'])
        result.update(extra_ids=sorted(actual-expected),missed_ids=sorted(expected-actual),
                      false_products=sorted(classified-pos),missed_products=sorted(pos-classified),
                      inverse_ok=set(evaluate_matched(cards,flipped)['selected'])==inverse
                      and set(evaluate_matched(probes,flipped)['selected'])==(neg if target else pos))
        for c in cards:
            key=c['name']
            if key in actual^expected:
                names=set(c['software'].splitlines())
                result['stations'].append(dict(id=key,issue='extra' if key in actual else 'missed',
                    expected_av=labels[key]['counted_antiviruses'],classified_av=sorted(names&classified),
                    false_products=sorted(names&neg&classified),missed_products=sorted((names&pos)-classified)))
        if actual!=expected:
            result['errors'].append('Выборка станций отличается от эталона')
        if classified!=pos:
            result['errors'].append('Ошибки на отдельных названиях')
        if not result['inverse_ok']:
            result['errors'].append('Обратная выборка отличается от эталона')
    except TimeoutError:
        result['errors'].append('Превышено время проверки регулярного выражения')
    except (ValueError,OverflowError,RecursionError) as error:
        result['errors'].append(str(error))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous)
    result['passed']=not result['errors']
    return result


def main():
    """Берёт один JSON из stdin и цель из CLI. Возвращает 0 при успехе, 1 при ошибке."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target',choices=['with','without'])
    args=parser.parse_args()
    try:
        query=json.load(sys.stdin)
    except ValueError:
        query=None
    result=check(query,args.target=='with')
    print(pretty(result))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    sys.exit(main())
