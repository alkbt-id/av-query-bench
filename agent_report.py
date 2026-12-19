"""Offline Markdown report for the interactive workstation benchmark."""
import argparse
import json
import os
import re
import signal
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from check_query import handle_timeout, reference
from regex_evaluate import evaluate_matched

ROOT = Path(__file__).resolve().parent
MODES = {1: "Свободный", 2: "План", 3: "Оценка", 4: "План и оценка"}
OPS = {"search", "inspect", "count", "filter", "evaluate", "distinct", "combine", "submit", "plan"}
STATUS = {"running": "идёт", "done": "готово", "error": "ошибка", "limit": "лимит", "missing_plan": "нет плана"}


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _reference():
    return {key: set(ids) for key, ids in _json(ROOT / "data/gold.json").items()}


MANAGER = "Symantec Endpoint Protection Manager"


@lru_cache(maxsize=1)
def ignored_ids():
    """Return the set of station IDs whose sole counted product is Manager."""
    labels = _json(ROOT / "data/labels.json")
    return {station for station, label in labels.items()
            if set(label["counted_antiviruses"]) == {MANAGER}}


def neutral_notice():
    """Return the scoring rule for display in either report."""
    return (f"Станции только с {MANAGER} ({', '.join(sorted(ignored_ids()))}) "
            "исключены из метрик для обеих целей. Покрытие просмотра учитывает весь инвентарь.")


def selection_errors(selected, expected):
    """Compare iterables of selected and reference station IDs after removing neutral IDs.

    Return a tuple with TP count, set of false-positive IDs, and set of false-negative IDs.
    """
    actual = set(selected) - ignored_ids()
    expected = set(expected) - ignored_ids()
    return len(actual & expected), actual - expected, expected - actual


def _scores(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0
    return precision, recall, f1


def _archived_selection(row, cards):
    query = row.get("query")
    target = row.get("target")
    if (not isinstance(query, dict) or query.get("field") != "software"
            or type(target) is not bool or query.get("matched") is not target):
        return None
    previous = signal.signal(signal.SIGALRM, handle_timeout)
    signal.alarm(2)
    try:
        return evaluate_matched(cards, query)["selected"]
    except (ValueError, TimeoutError, OverflowError, RecursionError, re.error):
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


@lru_cache(maxsize=128)
def _archive(model):
    scores = []
    invalid = total = 0
    cards, gold, *_ = reference()
    for row in _json(ROOT / "docs/results.json"):
        if row.get("model") != model:
            continue
        total += 1
        selected = _archived_selection(row, cards)
        if selected is None:
            invalid += 1
        else:
            tp, fp, fn = selection_errors(selected, gold["with" if row["target"] else "without"])
            scores.append(_scores(tp, len(fp), len(fn))[2])
    return scores, invalid, total


def _summary(task):
    selected = task.get("selected")
    target = task.get("target")
    fp = fn = set()
    counts = scores = None
    if type(target) is bool and isinstance(selected, list):
        expected = _reference()["with" if target else "without"]
        tp, fp, fn = selection_errors(selected, expected)
        counts = tp, len(fp), len(fn)
        scores = _scores(*counts)

    path = []
    totals = Counter()
    seen = set()
    calls = 0
    station_ids = _reference()["with"] | _reference()["without"]
    for event in task.get("events", []):
        if event.get("kind") == "action":
            action = event.get("action") or {}
            op = str(action.get("op", ""))
            path.append(op if op in OPS else "?")
            result = event.get("result") or {}
            if op == "inspect":
                seen.update(row["id"] for row in result.get("rows", []) if row.get("id") in station_ids)
        elif event.get("kind") == "request":
            calls += 1
        elif event.get("kind") == "response":
            stats = event.get("stats") or {}
            for key in ("input_tokens", "output_tokens", "seconds"):
                if type(stats.get(key)) in (int, float):
                    totals[key] += stats[key]
    return scores, counts, fp, fn, path, totals, seen, calls


def _cell(value):
    return str(value).replace("\n", " ").replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def _decimal(value):
    return "—" if value is None else f"{value:.3f}"


def report(folder: Path, *, filename: str = "report.md") -> None:
    """Write filename (a str basename) atomically in folder, a Path of task snapshots.

    Each task records model/provider names, numeric mode, Boolean target (True
    selects stations with antivirus), status, selected station IDs or null,
    and an ordered list of events. Action events may expose station IDs and
    response events may expose input/output token counts and elapsed seconds.

    Returns None. Leaves all input files intact.
    """
    rows = []
    models = defaultdict(list)
    for path in sorted(folder.glob("task-*.json")):
        task = _json(path)
        details = _summary(task)
        rows.append((task, details))
        models[task["model"]].append((task, details))

    lines = [
        "# Интерактивный поиск антивирусов", "",
        "Среднее F1 рассчитано по задачам с выборкой. Пустая выборка получает F1 = 0."
        " В архиве отдельно указаны попытки без вычислимых метрик.", "",
        neutral_notice(), "",
        "| Модель | Провайдер | Задачи с F1 / всего | Точные | Среднее F1 | Архив F1 | Архив без F1 / всего |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model, items in sorted(models.items()):
        providers = ", ".join(sorted({task["provider"] for task, _ in items}))
        values = [details[0][2] for _, details in items if details[0] is not None]
        archive, invalid, total = _archive(model)
        lines.append(f"| {_cell(model)} | {_cell(providers)} | {len(values)} / {len(items)} | {values.count(1)} | "
                     f"{_decimal(mean(values) if values else None)} | "
                     f"{_decimal(mean(archive) if archive else None)} | {invalid} / {total} |")

    lines += [
        "", "## Задачи", "",
        "| Модель | Режим | Цель | Статус | Precision / Recall / F1 | TP / FP / FN | "
        "Вызовы | Токены вход / выход | с | Станции просмотрены | Путь | Лишние ID | Пропущенные ID |",
        "|---|---|---|---|---|---|---:|---|---:|---:|---|---|---|",
    ]
    for task, details in rows:
        scores, counts, fp, fn, path, totals, seen, calls = details
        target = {True: "с АВ", False: "без АВ"}.get(task.get("target"), "—")
        lines.append("| " + " | ".join([
            _cell(task["model"]), MODES.get(task.get("mode"), "—"), target,
            STATUS.get(task.get("status"), "—"),
            " / ".join(map(_decimal, scores)) if scores is not None else "—",
            " / ".join(map(str, counts)) if counts is not None else "—",
            str(calls), f"{totals.get('input_tokens', '—')} / {totals.get('output_tokens', '—')}",
            _decimal(totals.get("seconds")), str(len(seen)), " → ".join(path) or "—",
            _cell(", ".join(sorted(fp))) or "—", _cell(", ".join(sorted(fn))) or "—",
        ]) + " |")

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write("\n".join(lines) + "\n")
            output.close()
            os.replace(temporary, folder / filename)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Пересчитать офлайн-отчёт с нейтральной станцией.")
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "runs/agents-pilot-01",
                        help="Папка с файлами task-*.json")
    args = parser.parse_args()
    if not any(args.folder.glob("task-*.json")):
        parser.error(f"В папке {args.folder} отсутствуют файлы task-*.json")
    report(args.folder, filename="report-neutral.md")
