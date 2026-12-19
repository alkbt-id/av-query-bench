"""Write an offline comparison of Ollama and hosted pipeline benchmark journals."""

import html
from difflib import unified_diff
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from pipeline_report import (
    OPERATIONS, ROOT, _call, _errors, _frequencies, _read, _scores, _table,
    _tasks, _text, _trace, _usage,
)


MISSING = "—"
TARGETS = (False, True)
METRICS = ["TP", "FP", "FN", "Precision", "Recall", "F1", "Точно"]


def _size(details):
    count = details.get("parameter_count")
    if type(count) in (int, float):
        return count
    size = str(details.get("parameter_size", ""))
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([BMT])", size, re.IGNORECASE)
    if match:
        return float(match[1]) * {"M": 10**6, "B": 10**9, "T": 10**12}[match[2].upper()]
    return math.inf


def _submitted(task):
    selected = task.get("selected")
    return len(set(selected)) if isinstance(selected, list) else MISSING


def _inspection(calls):
    """Count pages from each 117-row dataset that presents only one-line software values."""
    datasets = {}
    for event in calls:
        if event["kind"] != "inspect":
            continue
        result = event.get("result") or {}
        if result.get("total") != 117:
            continue
        action = event.get("action") or {}
        rows = result.get("rows") or []
        dataset = result.get("dataset", action.get("dataset", "all"))
        values = datasets.setdefault(dataset, set())
        for row in rows:
            value = row.get("software")
            if "id" not in row and isinstance(value, str) and len(value.splitlines()) == 1:
                values.add(value)
    return max(map(len, datasets.values()), default=0)


def _task_row(target, task, gold):
    title = "с АВ" if target else "без АВ"
    if task is None:
        return [title, "нет журнала", *([MISSING] * 13)], None
    trace = _trace(task)
    requests, usage, _, _, scalars, stations, calls = trace
    values = sum(len(value.splitlines()) == 1 for value in scalars)
    row = [title, _text(task["status"]), *_scores(_errors(task, gold)), _submitted(task),
           values, len(stations), requests, len(calls), _usage(usage)]
    return row, trace


def _details(models, tasks, gold, sources, labels):
    headers = ["Цель", "Статус", *METRICS, "Передано ID", "Значения ПО", "Станции с ПО",
               "Запросы", "Вызовы", "Токены вход / выход"]
    lines = []
    for model in models:
        rows, notes = [], []
        for target in TARGETS:
            task = tasks.get((model, target))
            row, trace = _task_row(target, task, gold)
            rows.append(row)
            if trace is None:
                continue
            _, _, operations, attempted, _, _, calls = trace
            ops = ", ".join(f"{op} {operations[op]}/{attempted[op]}" for op in OPERATIONS)
            inspected = _inspection(calls)
            reasoning_label = "reasoning" if task.get("provider") == "openrouter" else "thinking"
            notes.extend(("", f"#### {row[0]}", "",
                          f"- Запрошенный режим {reasoning_label} — {_text(task.get('think_requested', MISSING))}.",
                          f"- Шаги в успешных запросах / все попытки — {ops}.",
                          f"- Просмотр каталога из 117 строк — {inspected}/117 "
                          "однострочных значений ПО из одного набора."))
            errors = _errors(task, gold)
            if errors is not None:
                _, extra, missing = errors
                av_misses, false_av = (missing, extra) if target else (extra, missing)
                products = _frequencies(av_misses, sources, labels, "counted_antiviruses")
                decoys = _frequencies(false_av, sources, labels, "decoys")
                notes.extend((f"- Продукты на станциях с пропущенным АВ — {products}.",
                              f"- Приманки на станциях, ошибочно отнесённых к классу с АВ — {decoys}."))
            if task.get("plan"):
                notes.extend(("", "План модели перед первым действием", "",
                              "<pre>" + html.escape(task["plan"]) + "</pre>"))
            if calls:
                text = "\n".join(_call(event, index) for index, event in enumerate(calls, 1))
                notes.extend(("", "<details><summary>Вызовы инструментов</summary>", "",
                              f"<pre>{html.escape(text)}</pre>", "", "</details>"))
        lines.extend(("", f"### {_text(model)}", "", *_table(headers, rows), *notes))
    return lines


def _comparison():
    folder = ROOT / "runs/pipeline-100k-01"
    if not (folder / "gold.json").is_file():
        return ["Журналы Haiku и Luna отсутствуют."]
    gold = _read(folder / "gold.json")
    rows = []
    for (_, model, target), task in _tasks(folder).items():
        if model in {"claude-haiku-5-5", "gpt-6-luna"}:
            row, _ = _task_row(target, task, gold)
            rows.append([_text(model), *row])
    headers = ["Модель", "Цель", "Статус", *METRICS, "Передано ID", "Значения ПО",
               "Станции с ПО", "Запросы", "Вызовы", "Токены вход / выход"]
    return _table(headers, rows) if rows else ["Журналы Haiku и Luna отсутствуют."]


def _prompt_history(folder, manifest, tasks):
    """folder (Path) is the current run directory. manifest is a settings dict.
    tasks maps (model name, boolean target) to saved task dicts.
    Return Markdown lines with the actual prompts and any verified control diffs.
    """
    if manifest.get("software_type") != "array":
        return []
    control = manifest.get("control", "")
    if not control or Path(control).name != control or control in (".", ".."):
        return []
    reference = folder.parent / control
    archived = _tasks(reference) if reference.is_dir() else {}
    lines = ["", "## Промпт и изменения", "",
             "Адаптер передаёт поле software как массив названий приложений.",
             f"Контрольная серия — {_text(control)}.", ""]
    for (model, target), task in sorted(tasks.items()):
        messages = task.get("initial_request", {}).get("messages", [])
        if not messages:
            continue
        text = messages[0]["content"]
        old = archived.get((task["provider"], model, target), {})
        prior = old.get("initial_request", {}).get("messages", [])
        title = "с АВ" if target else "без АВ"
        lines.extend([f"### {_text(model)} · {title} · {_text(task['status'])}", "",
                      "<details><summary>Системная инструкция и вопрос</summary>", "",
                      "<pre>" + html.escape("\n\n".join(m["content"] for m in messages)) + "</pre>",
                      "", "</details>", ""])
        if not prior:
            lines.extend(["Сохранённого контрольного запроса для этого вопроса нет.", ""])
            addition = manifest.get("source_of_truth_instruction")
            if (target not in manifest.get("reconstructed_control_targets", []) or not addition
                    or not text.endswith("\n\n" + addition)):
                continue
            baseline = text[:-(len(addition) + 2)]
            lines.extend(["Для сравнения текст контроля восстановлен без дополнительной инструкции. "
                          "Результат модели для этого контроля отсутствует.", ""])
        else:
            baseline = prior[0]["content"]
        diff = "\n".join(unified_diff(baseline.splitlines(), text.splitlines(),
                                      fromfile=control, tofile=folder.name, lineterm=""))
        lines.extend(["<pre>" + html.escape(diff) + "</pre>" if diff else
                      "Системная инструкция совпадает с контрольной.", ""])
    return lines


def report(folder: Path) -> None:
    """Atomically write report.md and return None.

    folder is a pathlib.Path with manifest.json (model and run configuration),
    gold.json (target and neutral arrays of station IDs), sources.json
    (station ID to source ID mapping), and task-*.json journals. Each journal
    describes one model and one boolean target with events in execution order.
    The hosted baseline and product labels are read from the benchmark root.
    """
    manifest = _read(folder / "manifest.json")
    gold = _read(folder / "gold.json")
    sources = _read(folder / "sources.json")
    labels = _read(ROOT / "data/labels.json")
    metadata = {entry["model"]: entry.get("details") or {}
                for entry in manifest.get("models", [])}
    tasks = {}
    for (provider, model, target), task in _tasks(folder).items():
        if provider == manifest.get("provider", "ollama"):
            tasks[model, target] = task
            if task.get("details"):
                metadata.setdefault(model, {}).update(task["details"])
            else:
                metadata.setdefault(model, {})
    models = sorted(metadata, key=lambda model: (_size(metadata[model]), model))
    titles = {"hf": "HF DeepInfra", "openrouter": "OpenRouter", "ollama": "Ollama"}
    title = titles.get(manifest.get("provider", "ollama"), "Ollama")
    lines = [f"# {title} · поиск антивирусов с конвейером запросов", "",
             f"Эталон — с АВ {len(gold['with']):,}, без АВ {len(gold['without']):,}, "
             f"нейтральных {len(gold.get('neutral', [])):,}. "
             "Нейтральные станции исключены из метрик. «Значения ПО» — уникальные "
             "однострочные значения, наблюдавшиеся отдельно в строках без ID.",
             "",
             f"Лимиты — шагов в запросе {_text(manifest.get('max_steps', MISSING))}, "
             f"ходов {_text(manifest.get('turns', MISSING))}, "
             f"вызовов {_text(manifest.get('tool_calls', MISSING))}, "
             f"размер страницы {_text(manifest.get('page', MISSING))}.",
             ""]
    if manifest.get("diagnostic"):
        lines.extend((f"**Диагностический запуск** — {_text(manifest['diagnostic'])}.", ""))
    lines.extend(("## Сводка", "",
                  "«ID / ПО» — число уникальных ID в переданном результате / число "
                  "уникальных однострочных значений ПО, просмотренных отдельно. "
                  "«Точно» — число точных результатов среди завершённых попыток. "
                  "Runner взят из метаданных каталога модели.", ""))
    rows = []
    for model in models:
        details = metadata[model]
        exact = 0
        finished = 0
        running = False
        interrupted = False
        cells = []
        for target in TARGETS:
            task = tasks.get((model, target))
            if task is None:
                cells.extend([MISSING, MISSING, MISSING])
                continue
            errors = _errors(task, gold)
            exact += int(errors is not None and not errors[1] and not errors[2])
            if task["status"] == "running":
                running = True
            elif task["status"] == "interrupted":
                interrupted = True
            else:
                finished += 1
            _, usage, _, _, scalars, _, _ = _trace(task)
            values = sum(len(value.splitlines()) == 1 for value in scalars)
            cells.extend([_text(task["status"]), f"{_submitted(task)} / {values}",
                          usage.get("input_tokens", MISSING)])
        progress = {0: "не начат", 1: "частично", 2: "завершён"}[finished]
        if interrupted:
            progress = "прервано"
        if running:
            progress = "идёт"
        accuracy = f"{exact}/{finished}" if finished else MISSING
        rows.append([_text(model), _text(details.get("parameter_size", MISSING)),
                     _text(details.get("quantization_level", MISSING)),
                     _text(details.get("runner", MISSING)), accuracy, progress, *cells])
    headers = ["Модель", "Параметры", "Квантование", "Runner (каталог)", "Точно", "Прогресс",
               "Без АВ", "ID / ПО", "Вход", "С АВ", "ID / ПО", "Вход"]
    lines.extend(_table(headers, rows))
    lines.extend(("", "## Задачи", *_details(models, tasks, gold, sources, labels),
                  *_prompt_history(folder, manifest, tasks),
                  "", "## Haiku и Luna в исходном запуске с конвейером", "", *_comparison()))
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write("\n".join(lines) + "\n")
            output.close()
            temporary.replace(folder / "report.md")
        finally:
            temporary.unlink(missing_ok=True)
