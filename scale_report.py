"""Render a scale benchmark report offline from local checkpoint snapshots."""

from collections import Counter
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile
import json

from native_report import TOOL_KINDS, _json, _pre

ROOT = Path(__file__).resolve().parent
MODELS = ("claude-haiku-5-5", "gpt-6-luna")
TARGETS = {False: "без АВ", True: "с АВ"}
USAGE = ("input_tokens", "output_tokens", "cache_creation_input_tokens",
         "cache_read_input_tokens")
ACTION_KEYS = {"dataset", "field", "pattern", "matched", "offset", "fields",
               "left", "right", "operation"}
RESULT_KEYS = {"dataset", "count", "offset", "total", "next_offset"}


def _literal(value):
    """Escape scalar text for display inside a Markdown table or sentence."""
    special = set('&<>|\x60[]*_~!\\{}')
    return "".join(f"&#{ord(char)};" if char in special else char
                   for char in str(value).replace("\r", " ").replace("\n", " "))


def _metrics(task, gold):
    """Return (TP, FP station ID set, FN station ID set) for a finished task.

    task is a native journal dict with a boolean target and selected ID array.
    gold maps each target and neutral to station ID arrays. Unfinished tasks return None.
    """
    if task.get("status") != "done" or not isinstance(task.get("selected"), list):
        return None
    neutral = set(gold.get("neutral", ()))
    expected = set(gold["with" if task["target"] else "without"]) - neutral
    actual = set(task["selected"]) - neutral
    return len(actual & expected), actual - expected, expected - actual


def _metric_cells(metrics):
    """Render TP/FP/FN, exact rational P/R/F1 and exact-match cells."""
    if metrics is None:
        return ["—"] * 7
    tp, extra, missed = metrics
    fp, fn = len(extra), len(missed)
    ratios = (Fraction(tp, tp + fp or 1), Fraction(tp, tp + fn or 1),
              Fraction(2 * tp, 2 * tp + fp + fn or 1))
    scores = [f"{float(ratio):.4f} ({ratio})" for ratio in ratios]
    return [str(tp), str(fp), str(fn), *scores, "да" if not fp and not fn else "нет"]


def _trace(task):
    """Read a journal dict and return request count, tool list, usage and two ID counters.

    The counters separately track all inspected rows and rows with software visible.
    """
    usage = Counter()
    inspected, software = Counter(), Counter()
    requests, tools = 0, []
    for event in task.get("events", []):
        kind = event.get("kind")
        if kind == "request":
            requests += 1
        elif kind == "response":
            for key in USAGE:
                count = (event.get("stats") or {}).get(key)
                if type(count) is int:
                    usage[key] += count
        elif kind in TOOL_KINDS or kind == "unsupported":
            tools.append(event)
            if kind == "inspect":
                for row in (event.get("result") or {}).get("rows", []):
                    station = row.get("id")
                    if isinstance(station, str):
                        inspected[station] += 1
                        if "software" in row:
                            software[station] += 1
    return requests, tools, usage, inspected, software


def _frequency(ids, sources, labels, field):
    """Return the top ten label frequencies among station IDs as literal text.

    sources maps expanded IDs to template IDs. labels maps template IDs to
    dictionaries with product and decoy arrays. field selects the array to count.
    """
    counts = Counter()
    for station in ids:
        counts.update(set(labels.get(sources.get(station), {}).get(field, ())))
    frequent = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:10]
    return ", ".join(f"{_literal(label)} ({count:,})" for label, count in frequent) or "—"


def _details(task, trace, metrics, sources, labels):
    """Render tool actions and error associations for a task with precomputed trace and metrics."""
    _, tools, _, inspected, software = trace
    lines = []
    for title, counts in (("Все поля", inspected), ("С полем software", software)):
        repeat_ids = sum(count > 1 for count in counts.values())
        repeated_rows = sum(counts.values()) - len(counts)
        lines.append(f"- {title} — {len(counts):,} уникальных станций, "
                     f"{repeat_ids:,} просмотрены повторно, {repeated_rows:,} повторных строк.")
    if metrics is not None:
        _, extra, missed = metrics
        av_misses, false_av = (missed, extra) if task["target"] else (extra, missed)
        products = _frequency(av_misses, sources, labels, "counted_antiviruses")
        decoys = _frequency(false_av, sources, labels, "decoys")
        with_decoy = sum(bool(labels.get(sources.get(station), {}).get("decoys"))
                         for station in false_av)
        neutral_labels = sum(station not in sources or sources[station] not in labels
                             for station in extra | missed)
        lines.extend((
            f"- Частые продукты на станциях с пропущенным АВ ({len(av_misses):,} станций) — {products}.",
            f"- Приманки встречались на {with_decoy:,} из {len(false_av):,} станций, ошибочно "
            f"отнесённых к классу с АВ. Частые совпадения — {decoys}.",
        ))
        if neutral_labels:
            lines.append(f"- Ошибки без исходной метки — {neutral_labels:,}.")
    if tools:
        actions = []
        for index, event in enumerate(tools, 1):
            action, result = event.get("action") or {}, event.get("result") or {}
            arguments = {key: action[key] for key in sorted(ACTION_KEYS & action.keys())}
            if isinstance(action.get("ids"), list):
                arguments["ids_count"] = len(action["ids"])
            outcome = {key: result[key] for key in sorted(RESULT_KEYS & result.keys())}
            if "rows" in result:
                outcome["rows_count"] = len(result["rows"])
            if "error" in result:
                outcome["error"] = True
            actions.append(f"{index}. {event['kind']} "
                           f"{json.dumps(arguments, ensure_ascii=False)} → "
                           f"{json.dumps(outcome, ensure_ascii=False)}")
        lines.extend(("", _pre("\n".join(actions))))
    return lines


def _baseline():
    """Return Markdown lines for available mode-1 baseline snapshots and matching successful retries."""
    folder = ROOT / "runs/native-five-01"
    gold = _json(ROOT / "data/gold.json")
    if "neutral" not in gold:
        from agent_report import ignored_ids
        gold["neutral"] = sorted(ignored_ids())
    lines = ["## База на 80 станциях", "",
             "Свободный режим. Сравнение описательное: подсказка о самопроверке и размер "
             "инвентаря различаются. Метрики повторов относятся к выбранной попытке.", "",
             "| Модель | Цель | Попытка | Статус | TP | FP | FN | P | R | F1 | Точно | Запросы | Вызовы | Токены вход / выход |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for model in MODELS:
        for target, title in TARGETS.items():
            path = folder / f"task-{model}-1-{int(target)}.json"
            if not path.is_file():
                continue
            task = _json(path)
            if task.get("mode") != 1 or task.get("target") is not target or task.get("model") != model:
                continue
            attempt = "первая"
            retry = folder / "retries" / path.name
            if task["status"] == "limit" and retry.is_file():
                candidate = _json(retry)
                identity = ("provider", "model", "mode", "target", "verify")
                if (all(task.get(key) == candidate.get(key) for key in identity)
                        and _metrics(candidate, gold) is not None):
                    task, attempt = candidate, "повтор"
            requests, tools, usage, _, _ = _trace(task)
            lines.append("| " + " | ".join([model, title, attempt, _literal(task["status"]),
                         *_metric_cells(_metrics(task, gold)), str(requests), str(len(tools)),
                         " / ".join(str(usage.get(key, "—")) for key in USAGE[:2])]) + " |")
    return lines


def report(folder: Path) -> None:
    """Atomically replace report.md in folder (Path) from local JSON files.

    folder contains target ID arrays in gold.json, an expanded-to-source ID
    mapping in sources.json, assumptions in manifest.json, and native task
    journals named task-*.json. Source product labels and baseline journals
    come from the benchmark directory. Returns None.
    """
    gold = _json(folder / "gold.json")
    manifest = _json(folder / "manifest.json")
    sources = _json(folder / "sources.json")
    labels = _json(ROOT / "data/labels.json")
    tasks = {}
    for path in sorted(folder.glob("task-*.json")):
        task = _json(path)
        if task.get("model") in MODELS and type(task.get("target")) is bool:
            tasks[task["model"], task["target"]] = task
    lines = ["# Масштабный тест поиска антивирусов", "",
             "Синтетический инвентарь построен из 80 шаблонов по 1 250 станций с вариациями инвентаря. "
             "Результаты относятся к этому набору и протоколу эксперимента.", "",
             f"Эталон — с АВ: {len(gold['with']):,}, без АВ: {len(gold['without']):,}, "
             f"нейтральных: {len(gold['neutral']):,}. Нейтральные станции исключены из метрик "
             "обеих целей и учитываются при подсчёте просмотров. Приманки показывают "
             "совместную встречаемость с ошибкой.", "",
             "## Параметры генерации и запуска", "", _pre(json.dumps(manifest, ensure_ascii=False, indent=2))]
    for model in MODELS:
        lines.extend(("", f"## {model}"))
        for target, title in TARGETS.items():
            lines.extend(("", f"### Станции {title}", ""))
            task = tasks.get((model, target))
            if task is None:
                lines.append("Журнал отсутствует.")
                continue
            trace = _trace(task)
            metrics = _metrics(task, gold)
            requests, tools, usage, _, _ = trace
            lines.extend((
                f"Статус — {_literal(task['status'])}. Запросов к API — {requests}, вызовов инструментов — {len(tools)}.",
                "Токены вход / выход / запись в кэш / чтение из кэша — "
                + " / ".join(str(usage.get(key, "—")) for key in USAGE) + ".", "",
                "| TP | FP | FN | P | R | F1 | Точно |",
                "|---:|---:|---:|---:|---:|---:|---|",
                "| " + " | ".join(_metric_cells(metrics)) + " |", "",
                *_details(task, trace, metrics, sources, labels)
            ))
    lines.extend(("", *_baseline()))
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write("\n".join(lines) + "\n")
            output.close()
            temporary.replace(folder / "report.md")
        finally:
            temporary.unlink(missing_ok=True)
