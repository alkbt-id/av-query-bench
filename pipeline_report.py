"""Render the local pipeline benchmark without network or third-party dependencies."""

from collections import Counter
import html
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
OPERATIONS = ("split", "expand", "select", "distinct")
TOOL_KINDS = {"query", "inspect", "submit", "search", "combine", "unsupported"}
ARGUMENTS = {"op", "dataset", "field", "fields", "pattern", "regex", "matched",
             "separator", "delimiter", "offset", "limit", "left", "right", "operation",
             "as", "alias", "name", "names", "columns", "test", "value", "negate"}
RESULT_KEYS = {"dataset", "count", "fields", "total", "next_offset", "reviewed", "remaining"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _text(value):
    special = set("&<>|\x60[]*_~!\\{}")
    return "".join(f"&#{ord(character)};" if character in special else character
                   for character in str(value).replace("\r", " ").replace("\n", " "))


def _tasks(folder):
    tasks = {}
    for path in sorted(folder.glob("task-*.json")):
        task = _read(path)
        if task.get("mode") == 1 and type(task.get("target")) is bool:
            tasks[(task["provider"], task["model"], task["target"])] = task
    return tasks


def _errors(task, gold):
    if task.get("status") != "done" or not isinstance(task.get("selected"), list):
        return None
    neutral = set(gold.get("neutral", []))
    expected = set(gold["with" if task["target"] else "without"]) - neutral
    selected = set(task["selected"]) - neutral
    return len(expected & selected), selected - expected, expected - selected


def _scores(errors):
    if errors is None:
        return ["—"] * 7
    tp, extra, missing = errors
    fp, fn = len(extra), len(missing)
    precision = tp / (tp + fp or 1)
    recall = tp / (tp + fn or 1)
    f1 = 2 * tp / (2 * tp + fp + fn or 1)
    return [tp, fp, fn, f"{precision:.4f}", f"{recall:.4f}", f"{f1:.4f}",
            "да" if not extra and not missing else "нет"]


def _trace(task):
    requests = 0
    usage = Counter()
    operations = Counter()
    attempted = Counter()
    scalars, stations = set(), set()
    calls = []
    for event in task.get("events", []):
        kind = event.get("kind")
        if kind == "request":
            requests += 1
        elif kind == "response":
            stats = event.get("stats") or {}
            for key in ("input_tokens", "output_tokens"):
                if type(stats.get(key)) is int:
                    usage[key] += stats[key]
        elif kind in TOOL_KINDS:
            calls.append(event)
            action, result = event.get("action") or {}, event.get("result") or {}
            if kind == "query":
                for step in _steps(action):
                    if isinstance(step, dict) and step.get("op") in OPERATIONS:
                        attempted[step["op"]] += 1
                        if "error" not in result and "dataset" in result:
                            operations[step["op"]] += 1
            elif kind == "inspect":
                for row in result.get("rows") or []:
                    if "id" in row and "software" in row:
                        stations.add(row["id"])
                    elif isinstance(row.get("software"), str):
                        scalars.add(row["software"])
    return requests, usage, operations, attempted, scalars, stations, calls


def _usage(usage):
    return " / ".join(str(usage.get(key, "—")) for key in ("input_tokens", "output_tokens"))


def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def _identity(key):
    provider, model, target = key
    return [_text(provider), _text(model), "с АВ" if target else "без АВ"]


def _frequencies(stations, sources, labels, field):
    counts = Counter()
    for station in stations:
        counts.update(set(labels.get(sources.get(station), {}).get(field, [])))
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{_text(label)} ({count})" for label, count in ordered[:10]) or "—"


def _argument(value):
    if isinstance(value, str):
        return value[:240] + ("…" if len(value) > 240 else "")
    if isinstance(value, list):
        return [_argument(item) for item in value[:8]] + (["…"] if len(value) > 8 else [])
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return "<объект>"


def _arguments(action):
    displayed = {key: _argument(action[key]) for key in sorted(ARGUMENTS & action.keys())}
    if isinstance(action.get("ids"), list):
        displayed["ids_count"] = len(action["ids"])
    return displayed


def _steps(action):
    steps = action.get("steps")
    return steps if isinstance(steps, list) else []


def _call(event, index):
    action, result = event.get("action") or {}, event.get("result") or {}
    kind = event["kind"]
    arguments = _arguments(action)
    if kind == "query":
        arguments.setdefault("dataset", "all")
        arguments["steps"] = [_arguments(step) if isinstance(step, dict) else "<шаг>"
                              for step in _steps(action)]
    outcome = {key: _argument(result[key]) for key in sorted(RESULT_KEYS & result.keys())}
    if "rows" in result:
        outcome["rows_count"] = len(result["rows"])
    if "error" in result:
        outcome["error"] = True
    args = json.dumps(arguments, ensure_ascii=False)
    summary = json.dumps(outcome, ensure_ascii=False)
    return f"{index}. Ход {event.get('turn', '—')} · {kind} {args} → {summary}"


def report(folder: Path) -> None:
    """Atomically write report.md from the run data directory.

    folder is a pathlib.Path containing gold.json (with/without/neutral
    arrays of station IDs), sources.json (station ID to source ID mapping),
    and task-*.json journals with native pilot events in execution order.
    Baseline journals and source product labels are read from ROOT.
    Returns None.
    """
    gold = _read(folder / "gold.json")
    sources = _read(folder / "sources.json")
    labels = _read(ROOT / "data/labels.json")
    tasks = _tasks(folder)
    array_mode = any("software is an array" in str(t.get("initial_request", {}).get("instructions",
                     t.get("initial_request", {}).get("system", ""))) for t in tasks.values())
    lines = ["# Поиск антивирусов с конвейером запросов", "",
             "**Формат software.** Адаптер передаёт массив названий сторонних приложений Windows." if array_mode else
             "**Формат software.** Поле хранится как текст и представляет список "
             "сторонних приложений, зарегистрированных в Windows: одно приложение на строку. "
             "Подсказки исходного и нового запусков описывают этот формат и приводят три "
             "примера — Firefox, Thunderbird и 7-Zip. Тест на непрозрачном тексте не проводился.", "",
             f"Эталон — с АВ {len(gold['with']):,}, без АВ {len(gold['without']):,}, "
             f"нейтральных {len(gold.get('neutral', [])):,}. "
             "Нейтральные станции исключены из расчёта метрик. Для цели «без АВ» "
             "дополнение берётся по станциям — из всех ID вычитаются ID станций с АВ.", "",
             "## Сводка по моделям и целям", ""]
    metrics_headers = ["TP", "FP", "FN", "Precision", "Recall", "F1", "Точно"]
    usage_headers = ["Запросы", "Вызовы", "Токены вход / выход"]
    rows, details = [], []
    for key, task in tasks.items():
        identity = _identity(key)
        requests, usage, operations, attempted, scalars, stations, calls = _trace(task)
        errors = _errors(task, gold)
        multiline = sum(len(value.splitlines()) > 1 for value in scalars)
        rows.append([*identity, _text(task["status"]), *_scores(errors),
                     requests, len(calls), _usage(usage), len(scalars) - multiline,
                     multiline, len(stations)])
        steps = ", ".join(f"{op} {operations[op]}/{attempted[op]}" for op in OPERATIONS)
        details.extend(("", f"### {' · '.join(identity)}", "",
                        f"- Шаги в успешных запросах / все попытки — {steps}."))
        request = task.get("initial_request", {})
        prompt = request.get("instructions") or request.get("system")
        if isinstance(prompt, str):
            details.extend(("", "<details><summary>Системная инструкция</summary>", "",
                            "<pre>" + html.escape(prompt) + "</pre>", "", "</details>"))
        if errors is not None:
            _, extra, missing = errors
            av_misses, false_av = (missing, extra) if task["target"] else (extra, missing)
            products = _frequencies(av_misses, sources, labels, "counted_antiviruses")
            decoys = _frequencies(false_av, sources, labels, "decoys")
            details.extend((f"- Продукты на станциях с пропущенным АВ ({len(av_misses):,}) — {products}.",
                            f"- Приманки на станциях, ошибочно отнесённых к классу с АВ "
                            f"({len(false_av):,}) — {decoys}."))
        if calls:
            trace = "\n".join(_call(event, index) for index, event in enumerate(calls, 1))
            details.extend(("", f"<pre>{html.escape(trace)}</pre>"))
    lines.extend(_table(["Провайдер", "Модель", "Цель", "Статус", *metrics_headers,
                         *usage_headers, "Однострочные значения ПО",
                         "Многострочные значения ПО", "Станции с ПО"], rows))
    lines.extend(("", "В столбце «Однострочные значения ПО» учтены уникальные "
                  "однострочные значения, которые модель увидела отдельно в строках без ID. "
                  "Названия внутри многострочных карточек не входят в этот подсчёт. "
                  "Столбец «Станции с ПО» учитывает уникальные ID в строках со столбцом software.",
                  "", "## Действия по задачам", *details))
    baseline = ROOT / "runs/scale-100k-01"
    lines.extend(("", "## Исходный запуск на 100 000 станций", "",
                  "Сопоставлены исходные журналы для тех же провайдеров, моделей и целей. "
                  "Для незавершённых попыток приведён статус, метрики отсутствуют.", ""))
    baseline_rows = []
    if (baseline / "gold.json").is_file():
        original_gold = _read(baseline / "gold.json")
        for key, task in _tasks(baseline).items():
            if key in tasks:
                requests, usage, _, _, _, stations, calls = _trace(task)
                baseline_rows.append([*_identity(key), _text(task["status"]),
                                      *_scores(_errors(task, original_gold)), requests,
                                      len(calls), _usage(usage), len(stations)])
    lines.extend(_table(["Провайдер", "Модель", "Цель", "Статус", *metrics_headers,
                         *usage_headers, "Станции с ПО"], baseline_rows)
                 if baseline_rows else ["Сопоставимые журналы отсутствуют."])
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write("\n".join(lines) + "\n")
            output.close()
            temporary.replace(folder / "report.md")
        finally:
            temporary.unlink(missing_ok=True)
