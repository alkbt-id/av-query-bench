"""Render the benchmark's supplementary raw data browser."""

from collections import defaultdict
from html import escape
import json
from pathlib import Path


STYLE = """
:root { color-scheme: light; --paper: #fcfaf3; --ink: #182a3d;
        --green: #235443; --line: #d7ddd5; --panel: #f0f3ec; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink);
       font: 1rem/1.6 system-ui, sans-serif; }
main { max-width: 72rem; margin: auto; padding: clamp(1rem, 4vw, 3rem); }
h1, h2, h3 { line-height: 1.25; overflow-wrap: anywhere; }
h1 { font-size: clamp(1.8rem, 4vw, 2.5rem); }
h2 { margin-top: 2rem; }
label { display: block; font-weight: 650; }
input { color: inherit; font: inherit; width: min(100%, 34rem); background: white;
        border: 1px solid var(--green); padding: .5rem .75rem; border-radius: .35rem; }
:focus-visible { outline: 3px solid var(--green); outline-offset: 3px; }
.table { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; }
th, td { text-align: left; padding: .65rem; border-bottom: 1px solid var(--line); }
thead th { background: var(--panel); }
td:last-child, td:nth-last-child(2) { font-variant-numeric: tabular-nums; }
article { border-top: 1px solid var(--line); margin-top: 1.25rem; }
details { padding: .6rem .8rem; border-radius: .35rem; background: var(--panel);
          margin-bottom: .6rem; }
summary { cursor: pointer; font-weight: 650; color: var(--green); }
dt { font-weight: 650; }
dd { margin: 0 0 .65rem; overflow-wrap: anywhere; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; padding: .6rem;
      margin: .25rem 0; background: var(--paper); border-radius: .25rem; }
"""

SCRIPT = """
const filter = document.getElementById('filter');
const attempts = [...document.querySelectorAll('details')];
const models = [...document.querySelectorAll('article')];
const totals = [...document.querySelectorAll('tbody tr')];
const status = document.getElementById('status');
function update() {
  const words = filter.value.trim().toLocaleLowerCase('ru').split(/\\s+/u);
  for (const attempt of attempts) {
    const searchable = attempt.textContent.toLocaleLowerCase('ru');
    attempt.hidden = !words.every(word => searchable.includes(word));
  }
  models.forEach((model, index) => {
    model.hidden = !model.querySelector('details:not([hidden])');
    totals[index].hidden = model.hidden;
  });
  status.textContent = `Показано попыток: ${attempts.filter(row => !row.hidden).length} из ${attempts.length}`;
}
filter.addEventListener('input', update);
update();
"""


def render_attempt(row: dict, provider: str, model: str) -> str:
    """Render one escaped attempt as an HTML details element.

    row is one benchmark attempt with round, target, protocol, query,
    passed, diagnostic and details fields. provider and model are strings
    identifying this attempt's API and model tag.

    Returns the HTML fragment as a string.
    """
    target = "С антивирусом" if row['target'] else "Без антивируса"
    outcome = "Пройдена" if row['passed'] else "Ошибка"
    diagnostics = row.get('diagnostic') or {}
    details = row.get('details') or {}
    fields = (
        ('Провайдер', provider),
        ('Модель', model),
        ('Протокол', row['protocol']),
        ('Режим запроса', 'JSON без tools' if row.get('tool_mode')=='json' else 'Вызов инструмента'),
        ('Рассуждения', {'disabled':'Отключены после отказа Ollama','requested':'Запрошены'}.get(row.get('reasoning_mode'))),
        ('Квантизация', details.get('quantization_level')),
        ('Параметры модели', details),
        ('Токены', row.get('usage')),
        ('Запрос', row.get('query')),
        ('Ошибки', diagnostics.get('errors') or row.get('error')),
        ('Лишние продукты', diagnostics.get('false_products')),
        ('Пропущенные продукты', diagnostics.get('missed_products')),
        ('Лишние ID', diagnostics.get('extra_ids')),
        ('Пропущенные ID', diagnostics.get('missed_ids')),
        ('Ошибки по станциям', diagnostics.get('stations')),
    )
    values = []
    for label, value in fields:
        if isinstance(value, (list, dict)):
            content = f'<pre>{escape(json.dumps(value, ensure_ascii=False, indent=2))}</pre>'
        else:
            content = escape(str(value)) if value is not None else '—'
        values.append(f'<dt>{label}</dt><dd>{content}</dd>')
    summary = f"Раунд {row['round']} · {target} · {outcome}"
    return f'<details><summary>{escape(summary)}</summary><dl>{"".join(values)}</dl></details>'


def render(rows: list[dict], path: Path) -> None:
    """Write a standalone UTF-8 HTML report to path.

    rows is a list in execution order with one dict per attempted question.
    Each dict records model and provider strings, round integer, target bool
    (True selects stations with antivirus), protocol string, query dict,
    passed bool, diagnostic dict or None, and details dict of model metadata.
    path is a pathlib.Path whose parent directory already exists.

    Returns None. Per-model counts include all recorded attempts.
    """
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['provider'], row['model']].append(row)

    totals, models = [], []
    for (provider, model), attempts in sorted(grouped.items()):
        passed = sum(attempt['passed'] for attempt in attempts)
        totals.append(
            f'<tr><th scope="row">{escape(model)}</th><td>{escape(provider)}</td>'
            f'<td>{passed}</td><td>{len(attempts)}</td></tr>'
        )
        records = ''.join(render_attempt(row, provider, model) for row in attempts)
        models.append(f'<article><h3>{escape(model)} · {escape(provider)}</h3>{records}</article>')

    path.write_text(f'''<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Результаты проверки запросов к инвентарю</title>
<style>{STYLE}</style>
</head>
<body><main>
<h1>Результаты проверки запросов к инвентарю</h1>
<label for="filter">Поиск по попыткам</label>
<input id="filter" type="search" aria-describedby="status">
<p id="status" role="status">Всего попыток: {len(rows)}</p>
<h2 id="totals">Итоги по моделям</h2>
<div class="table" tabindex="0" role="region" aria-labelledby="totals">
<table aria-labelledby="totals"><thead><tr>
<th scope="col">Модель</th><th scope="col">Провайдер</th>
<th scope="col">Пройдено</th><th scope="col">Попыток</th>
</tr></thead><tbody>{''.join(totals)}</tbody></table></div>
<h2>Попытки</h2>
{''.join(models)}
</main><script>{SCRIPT}</script></body>
</html>
''', encoding='utf-8')
