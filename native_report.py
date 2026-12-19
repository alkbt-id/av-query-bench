"""Build the offline Markdown report for the native tool-calling pilot."""

import argparse
import json
import os
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from agent_report import MODES, ROOT, STATUS, _scores, neutral_notice, selection_errors


TOOL_KINDS = {"search", "inspect", "combine", "count", "submit"}


def _json(path: Path):
    """Read and decode the JSON value in the UTF-8 file at path."""
    return json.loads(path.read_text(encoding="utf-8"))


def _cell(value):
    """Render a scalar value as literal text in a Markdown table cell."""
    return escape(str(value).replace("\r", " ").replace("\n", " ")).replace("|", "&#124;").replace("`", "&#96;")


def _decimal(value):
    """Format an optional metric value (float or None) for display."""
    return "—" if value is None else f"{value:.3f}"


def _summarize(task, gold):
    """Summarize a task snapshot against gold, a mapping from target keys to station ID lists.

    The task dict includes an optional list of selected station IDs and ordered
    request, response, and tool events. The returned dict contains the
    optional (TP, FP, FN) counts and (precision, recall, F1) scores, sets of
    extra and missed IDs, usage totals, and the tool events in trace order.
    """
    summary = {"scores": None, "counts": None, "fp": set(), "fn": set(),
               "requests": 0, "tools": [], "tokens": Counter(), "seen": set()}
    if isinstance(task.get("selected"), list) and type(task.get("target")) is bool:
        expected = gold["with" if task["target"] else "without"]
        tp, fp, fn = selection_errors(task["selected"], expected)
        summary.update(counts=(tp, len(fp), len(fn)), scores=_scores(tp, len(fp), len(fn)), fp=fp, fn=fn)

    for event in task.get("events", []):
        kind = event.get("kind")
        if kind == "request":
            summary["requests"] += 1
        elif kind == "response":
            stats = event.get("stats") or {}
            for key in ("input_tokens", "output_tokens"):
                if type(stats.get(key)) is int:
                    summary["tokens"][key] += stats[key]
        elif kind in TOOL_KINDS:
            summary["tools"].append(event)
            result = event.get("result")
            if kind in {"search", "inspect"} and isinstance(result, dict):
                summary["seen"].update(row["id"] for row in result.get("rows", [])
                                       if isinstance(row.get("id"), str) and "software" in row)
    return summary


def _pre(value):
    """Return the string value as literal preformatted HTML in Markdown."""
    return f"<pre>{escape(str(value))}</pre>"


def _details(path, task, summary, labels):
    """Render one task section from its Path, snapshot and computed summary.

    labels maps station IDs to reference labels with counted antivirus names.
    Returns a list of Markdown lines in display order.
    """
    target = {True: "с АВ", False: "без АВ"}.get(task.get("target"), "—")
    lines = ["", f"### {_cell(task['model'])} · {MODES.get(task.get('mode'), '—')} · {target}", "",
             f"`{_cell(path.name)}`", ""]
    if summary["scores"] is None:
        lines.append("Метрики и ошибки выборки появятся после получения ответа с ID.")
    else:
        lines.append("Лишние ID — " + (", ".join(map(_cell, sorted(summary["fp"]))) or "нет") + ".")
        lines.append("")
        lines.append("Пропущенные ID и учтённые антивирусы")
        lines.append("")
        for station in sorted(summary["fn"]):
            names = labels[station]["counted_antiviruses"]
            lines.append(f"- {_cell(station)} — {_cell(', '.join(names)) if names else 'нет АВ'}")
        if not summary["fn"]:
            lines.append("Нет пропусков.")
    plan = task.get("plan")
    if isinstance(plan, str) and plan.strip():
        lines += ["", "#### План", "", _pre(plan)]
    if summary["tools"]:
        lines += ["", "#### Вызовы инструментов"]
    for index, event in enumerate(summary["tools"], 1):
        action = event.get("action") or {}
        arguments = action.get("arguments", action)
        if not isinstance(arguments, dict):
            arguments = {}
        result = event.get("result") or {}
        lines += ["", f"**{index}. {event['kind']}**", "", _pre(json.dumps(arguments, ensure_ascii=False, indent=2))]
        if isinstance(arguments.get("pattern"), str):
            lines += ["", "Регулярное выражение", "", _pre(arguments["pattern"])]
        if isinstance(result, dict) and ("count" in result or "rows" in result):
            lines += ["", f"Набор {_cell(result.get('dataset', '—'))} · "
                      f"совпадений {_cell(result.get('count', '—'))} · "
                      f"строк на странице {len(result.get('rows', []))} · "
                      f"смещение {_cell(result.get('offset', '—'))} · "
                      f"следующее смещение {_cell(result.get('next_offset', '—'))}."]
        elif not result or event.get("error") or (isinstance(result, dict) and result.get("error")):
            lines += ["", "Ошибка вызова."]
    return lines


def report(folder: Path) -> None:
    """Write report.md atomically in folder, a Path containing task-*.json snapshots.

    Each task snapshot has string model/provider names, integer mode (1 free
    or 2 with a plan), Boolean target (true for stations with antivirus),
    string status, selected station ID list or null, an optional visible plan
    string, and an ordered list of events. Returns None.
    """
    gold = _json(ROOT / "data/gold.json")
    labels = _json(ROOT / "data/labels.json")
    rows = []
    models = defaultdict(list)
    for path in sorted(folder.glob("task-*.json")):
        task = _json(path)
        summary = _summarize(task, gold)
        rows.append((path, task, summary))
        models[task["model"]].append((task, summary))

    lines = ["# Пилот поиска антивирусов с вызовами инструментов", "", neutral_notice(), "",
             "Средние метрики рассчитаны по задачам с полученной выборкой. "
             "Точная выборка содержит все эталонные ID без лишних станций после исключения нейтральной станции.", "",
             "| Модель | Провайдер | С выборкой / всего | Точные | Средние Precision / Recall / F1 |",
             "|---|---|---:|---:|---|"]
    for model, items in sorted(models.items()):
        providers = ", ".join(sorted({task["provider"] for task, _ in items}))
        scored = [summary for _, summary in items if summary["scores"] is not None]
        exact = sum(not summary["fp"] and not summary["fn"] for summary in scored)
        averages = " / ".join(_decimal(mean(values)) for values in zip(*(s["scores"] for s in scored)))
        lines.append(f"| {_cell(model)} | {_cell(providers)} | {len(scored)} / {len(items)} | "
                     f"{exact} | {averages or '—'} |")

    lines += ["", "## Задачи", "",
              "| Модель | Режим | Цель | Статус | Precision / Recall / F1 | TP / FP / FN | Точно | "
              "Вызовы LLM | Вызовы инструментов | Токены вход / выход | Карточки с просмотренным ПО |",
              "|---|---|---|---|---|---|---|---:|---:|---|---:|"]
    for _, task, summary in rows:
        target = {True: "с АВ", False: "без АВ"}.get(task.get("target"), "—")
        tokens = summary["tokens"]
        scores = summary["scores"]
        lines.append("| " + " | ".join([
            _cell(task["model"]), MODES.get(task.get("mode"), "—"), target,
            STATUS.get(task.get("status"), "—"),
            " / ".join(map(_decimal, scores)) if scores is not None else "—",
            " / ".join(map(str, summary["counts"])) if scores is not None else "—",
            ("нет" if summary["fp"] or summary["fn"] else "да") if scores is not None else "—",
            str(summary["requests"]), str(len(summary["tools"])),
            f"{tokens.get('input_tokens', '—')} / {tokens.get('output_tokens', '—')}",
            str(len(summary["seen"])),
        ]) + " |")
    for path, task, summary in rows:
        lines.extend(_details(path, task, summary, labels))

    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write("\n".join(lines) + "\n")
            output.close()
            os.replace(temporary, folder / "report.md")
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Построить офлайн-отчёт по снимкам нативного пилота.")
    parser.add_argument("folder", type=Path, help="Папка со снимками task-*.json")
    args = parser.parse_args()
    if not any(args.folder.glob("task-*.json")):
        parser.error(f"В папке {args.folder} отсутствуют файлы task-*.json")
    report(args.folder)
