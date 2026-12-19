"""Print offline compact-05 progress against compact-04 from local journals."""

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path


RUNS = Path(__file__).resolve().parent / "runs"
ROUTES = (
    ("anthropic", "claude-haiku-5-5", "{series}/anthropic-claude-haiku-5-5"),
    ("openai", "gpt-6-luna", "{series}/openai-gpt-6-luna"),
    ("ollama", "qwen3.8:27b-q8_0", "ollama-{series}"),
    ("openrouter", "qwen/qwen3-30b-a3b", "openrouter/qwen3-30b-{series}"),
    ("openrouter", "qwen/qwen3-next-80b-a3b-instruct", "openrouter/qwen3-next-80b-{series}"),
    ("openrouter", "qwen/qwen3.5-122b-a10b", "openrouter/qwen35-122b-{series}"),
    ("openrouter", "qwen/qwen3-235b-a22b-2507", "openrouter/qwen35-235b-{series}"),
    ("openrouter", "qwen/qwen3.5-397b-a17b", "openrouter/qwen35-397b-{series}"),
)
STATUSES = {
    "planned": "план сохранён",
    "done": "завершено",
    "running": "running (журнал открыт)",
    "error": "ошибка",
    "interrupted": "прервано",
    "context_full": "лимит контекста",
    "limit": "лимит",
}


def read_task(path):
    """Read path (Path) as a saved task dict. Return an empty dict if absent."""
    try:
        return json.loads(path.read_bytes(), parse_float=Decimal)
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError:
        # Initial journals are created directly and can be read mid-write.
        return {"status": "unreadable"}


def status(task):
    """Return a display status for task (dict with an optional status string)."""
    if not task:
        return "нет журнала"
    if task.get("status") == "unreadable":
        return "журнал не читается"
    return STATUSES.get(task.get("status"), "неизвестный статус")


def submitted(task):
    """Return whether task (dict with status and selected IDs) saved a selection."""
    return task.get("status") == "done" and isinstance(task.get("selected"), list)


def error_counts(task):
    """Return missing-call and premature-pattern counts for execution task (dict).

    The task's events field is a list of event dicts in order. An empty journal
    yields two dashes. Existing journals yield a tuple of two integer counts.
    """
    if not task or task.get("status") == "unreadable":
        return ("—", "—")
    missing_calls = premature_patterns = 0
    for event in task.get("events", []):
        if event.get("kind") == "failure" and event.get("message") == "No native call":
            missing_calls += 1
        error = (event.get("result") or {}).get("error", "")
        if event.get("kind") == "query" and "inspect individual software titles before using" in error:
            premature_patterns += 1
    return missing_calls, premature_patterns


def cost_cell(task, totals):
    """Return a USD cell for one OpenRouter task dict and update totals (Counter).

    The counter tracks recorded USD, open journals, missing prices and absent
    journals. Its recorded USD includes only terminal journal values.
    """
    if not task:
        totals["absent"] += 1
        return "—"
    amount = task.get("reserved_or_spent_usd")
    if type(amount) is int:
        amount = Decimal(amount)
    priced = isinstance(amount, Decimal) and amount.is_finite() and amount >= 0
    if task.get("status") == "running":
        totals["running"] += 1
        return f"${amount:.8f} (текущая запись)" if priced else "running, нет суммы"
    if not priced:
        totals["unpriced"] += 1
        return "нет суммы"
    totals["usd"] += amount
    return f"${amount:.8f}"


def render(root):
    """Return Russian Markdown for root (Path), the parent of campaign directories.

    The table has one row per route and target, in route order, with the
    without-AV target followed by the with-AV target for each route.
    """
    lines = [
        "# Ход compact-05",
        "",
        "Отправка засчитана по сохранённому статусу `done` и списку выбранных ID.",
        "",
        "| Маршрут и модель | Вопрос | План | Выполнение | Без вызова | Шаблон до просмотра | Отправка 04 → 05 | USD план / выполнение | Каталог в runs |",
        "| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    plans, executions = Counter(), Counter()
    previous_count = current_count = 0
    total_missing = total_premature = 0
    for provider, model, folder in ROUTES:
        previous = folder.format(series="compact-04")
        current = folder.format(series="compact-05")
        tag = model.replace(":", "_").replace("/", "_")
        for target, label in enumerate(("Без АВ", "С АВ")):
            name = f"task-{tag}-1-{target}.json"
            plan = read_task(root / current / f"task-plan-{target}.json")
            task = read_task(root / current / name)
            old_task = read_task(root / previous / name)
            earlier, now = submitted(old_task), submitted(task)
            previous_count += earlier
            current_count += now
            sends = f'{"да" if earlier else "—"} → {"да" if now else "—"}'
            costs = "—"
            if provider == "openrouter":
                costs = f"{cost_cell(plan, plans)} / {cost_cell(task, executions)}"
            missing, premature = error_counts(task)
            if isinstance(missing, int):
                total_missing += missing
                total_premature += premature
            cells = (f"{provider}/{model}", label, status(plan), status(task),
                     missing, premature, sends, costs, f"`{current}/`")
            lines.append("| " + " | ".join(map(str, cells)) + " |")
    total = 2 * len(ROUTES)
    lines.extend(("", f"Отправки по двум вопросам для восьми маршрутов — "
                      f"compact-04 {previous_count}/{total}, compact-05 {current_count}/{total}.",
                  f"В журналах исполнения compact-05 ходов без вызова — {total_missing}, "
                  f"отклонённых шаблонов до просмотра ПО — {total_premature}.",
                  "",
                  "Суммы OpenRouter взяты из завершённых записей `reserved_or_spent_usd`. "
                  "Они могут включать резерв. Суммы из открытых журналов показаны в строках.",
                  ""))
    for label, totals in (("Планирование", plans), ("Выполнение", executions)):
        lines.append(f"- {label} — ${totals['usd']:.8f}, running — {totals['running']}, "
                     f"без суммы — {totals['unpriced']}, без журнала — {totals['absent']}.")
    return "\n".join(lines) + "\n"


def main():
    """Print the report to stdout for the optional --runs directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS, help="каталог сохранённых серий")
    args = parser.parse_args()
    print(render(args.runs), end="")


if __name__ == "__main__":
    main()
