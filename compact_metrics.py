"""Print compact-01 through compact-04 metrics from saved task journals only."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

from check_query import reference
from pipeline_report import _errors, _scores, _steps, _trace

RUNS = Path(__file__).resolve().parent / "runs"
CAMPAIGN = re.compile(r"(?:^|[-_])(compact-0[1-4])(?:$|[-_])")
NEUTRAL_TITLE = "Symantec Endpoint Protection Manager"


def task_paths(root):
    """Yield campaign names and task Paths under root, a local runs directory."""
    for path in sorted(root.rglob("task-*.json")):
        for component in path.relative_to(root).parts[:-1]:
            match = CAMPAIGN.search(component)
            if match:
                yield match[1], path
                break


def value_filters(task, antivirus):
    """Yield successful software membership filters with their title errors.

    task is a saved task dictionary with ordered tool events. antivirus is the
    set of exact positive software titles, with the neutral title excluded.
    Each result gives turn, dataset, negation, covered title count, sorted
    extras and sorted missing titles, in tool and query step order.
    """
    for event in task.get("events", []):
        result = event.get("result") or {}
        if event.get("kind") != "query" or "error" in result or "dataset" not in result:
            continue
        for step in _steps(event.get("action") or {}):
            if not isinstance(step, dict) or step.get("field") != "software" or step.get("test") != "in":
                continue
            value = step.get("value")
            if not isinstance(value, list) or not all(isinstance(title, str) for title in value):
                continue
            titles = set(value) - {NEUTRAL_TITLE}
            yield (event.get("turn", "—"), result["dataset"], bool(step.get("negate")),
                   len(titles & antivirus), sorted(titles - antivirus), sorted(antivirus - titles))


def coverage(task):
    """Return (names before first filter, all names, IDs with viewed software)."""
    _, _, _, _, names, stations, calls = _trace(task)
    first = next((event for event in calls if event["kind"] == "query" and any(
        isinstance(step, dict) and step.get("op") == "filter"
        for step in _steps(event.get("action") or {})
    )), None)
    events = task["events"]
    prefix = events if first is None else events[:events.index(first)]
    return len(_trace({"events": prefix})[4]), len(names), len(stations)


def emit(root):
    """Print a deterministic summary for root, an offline runs directory."""
    antivirus = reference()[3] - {NEUTRAL_TITLE}
    estimates = {f"compact-0{number}": Decimal(0) for number in range(1, 5)}
    unpriced = dict.fromkeys(estimates, 0)
    for campaign, path in sorted(task_paths(root)):
        task = json.loads(path.read_bytes())
        if type(task.get("target")) is not bool:
            continue
        target = "с АВ" if task["target"] else "без АВ"
        cost = task.get("reserved_or_spent_usd")
        if type(cost) in (int, float):
            usd = Decimal(str(cost))
            estimates[campaign] += usd
            price = f"${usd:.8f}"
        else:
            unpriced[campaign] += 1
            price = "—"
        label = f"{campaign} | {task['provider']}/{task['model']} | {target}"
        print(f"{label} | {task['status']} | учтено {price} | {path.relative_to(root)}")
        if task.get("mode") == "plan" or path.name.startswith("task-plan-"):
            if task.get("status") == "planned":
                print(f"  SHA-256 файла плана {sha256(path.read_bytes()).hexdigest()}")
            continue
        if task.get("mode") != 1:
            continue
        before, names, stations = coverage(task)
        print(f"  Названия до фильтра {before}/117, всего {names}/117 | ID с просмотренным ПО {stations}")
        digest = task.get("approved_plan_sha256") or task.get("plan_sha256")
        if digest is None:
            plan_path = path.parent / f"task-plan-{int(task['target'])}.json"
            if plan_path.is_file():
                digest = sha256(plan_path.read_bytes()).hexdigest()
        if digest is not None:
            print(f"  SHA-256 файла плана {digest}")
        gold = path.parent / "gold.json"
        if task["status"] == "done" and gold.exists():
            scores = _scores(_errors(task, json.loads(gold.read_bytes())))
            print(f"  TP/FP/FN {' / '.join(map(str, scores[:3]))} | F1 {scores[5]}")
        elif task["status"] == "done":
            print("  Метрики отсутствуют: рядом с заданием нет gold.json")
        for turn, dataset, negate, found, extra, missing in value_filters(task, antivirus):
            print(f"  IN ход {turn}, {dataset}, negate={negate}: {found}/{len(antivirus)}; "
                  f"лишние {', '.join(extra) or '—'}; пропуски {', '.join(missing) or '—'}")
    for campaign, subtotal in estimates.items():
        print(f"{campaign} | учтено ${subtotal:.8f} | задач без денежной оценки {unpriced[campaign]}")


def main():
    """Parse the optional runs location and print the saved-task summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS, help="каталог сохранённых серий")
    args = parser.parse_args()
    emit(args.runs)


if __name__ == "__main__":
    main()
