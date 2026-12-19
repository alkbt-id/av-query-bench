"""Build a Markdown quality report from saved compact trial journals."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from compact_metrics import RUNS
from pipeline_report import _errors, _scores

SERIES = ("compact-04", "compact-05")


def measures(task, gold):
    """Return a tuple of seven Markdown cells in table order.

    task (dict) is one saved execution with a status string, a Boolean target
    (true for stations with antivirus), and selected (list of station IDs or
    None). gold (dict or None) stores ID lists under with, without and neutral.
    Return category, TP, FP, FN, precision, recall and F1, with dashes where
    scores are unavailable. Counts are integers and rates are formatted strings.
    """
    if task.get("status") != "done" or not isinstance(task.get("selected"), list):
        return ("Без отправки", *("—",) * 6)
    if gold is None:
        return ("Нет эталона", *("—",) * 6)
    errors = _errors(task, gold)
    tp, extra, missing = errors
    if not extra and not missing:
        category = "Точно"
    elif tp:
        category = "Частично"
    else:
        category = "Без совпадений"
    return (category, *_scores(errors)[:6])


def render(root, series):
    """Return the Russian Markdown report as a string with a final newline.

    root (Path) is the local runs directory, which can contain nested route
    directories with task journals and corresponding gold.json snapshots.
    series (str) is a supported campaign identifier from SERIES. Rows follow
    journal path order. Planning journals are excluded.
    """
    campaign = re.compile(rf"(?:^|[-_]){re.escape(series)}(?:$|[-_])")
    lines = [
        f"# Качество выборок {series}",
        "",
        "Каждая строка соответствует сохранённой попытке выполнения. Нейтральные станции исключены.",
        "TP — верно отобранные станции, FP — лишние, FN — пропущенные.",
        "Precision — доля верных среди отобранных, Recall — доля найденных среди эталонных.",
        "F1 — гармоническое среднее Precision и Recall.",
        "При нулевом знаменателе соответствующая метрика равна нулю.",
        "В строках без отправленной выборки метрики не рассчитываются.",
        "",
        "| Маршрут и модель | Вопрос | Статус журнала | Результат | TP | FP | FN | Precision | Recall | F1 | Журнал |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    counts = Counter()
    for path in sorted(root.rglob("task-*.json")):
        relative = path.relative_to(root)
        if path.name.startswith("task-plan-") or not any(
            campaign.search(part) for part in relative.parts[:-1]
        ):
            continue
        task = json.loads(path.read_bytes())
        if task.get("mode") != 1 or type(task.get("target")) is not bool:
            continue
        gold_path = path.with_name("gold.json")
        gold = json.loads(gold_path.read_bytes()) if gold_path.is_file() else None
        scores = measures(task, gold)
        counts[scores[0]] += 1
        cells = (
            f"{task['provider']}/{task['model']}",
            "С АВ" if task["target"] else "Без АВ",
            task["status"],
            *scores,
            f"`{relative.as_posix()}`",
        )
        lines.append("| " + " | ".join(str(cell).replace("|", r"\|") for cell in cells) + " |")
    if counts:
        categories = ("Точно", "Частично", "Без совпадений", "Без отправки", "Нет эталона")
        totals = ", ".join(f"{label.lower()} — {counts[label]}" for label in categories)
        lines.extend(("", f"Всего попыток — {sum(counts.values())}. Из них {totals}."))
    else:
        lines.extend(("", "Сохранённых попыток выполнения пока нет."))
    return "\n".join(lines) + "\n"


def main():
    """Print the report for a CLI series and optional local runs directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", choices=SERIES, required=True)
    parser.add_argument("--runs", type=Path, default=RUNS)
    args = parser.parse_args()
    print(render(args.runs, args.series), end="")


if __name__ == "__main__":
    main()
