"""Общие запросы и проверка формата ответов бенчмарка."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SYSTEM = """You are working with inventory records for Windows workstations.
name is the workstation name, user is the user, and hardware lists equipment.
software lists third-party software only. Each line contains the name of one
installed application as registered in Windows.
The list excludes Windows components.
Example value of the software field on one workstation:
Mozilla Firefox
Mozilla Thunderbird
7-Zip

To complete the task, call search once. Return only the tool call."""
QUESTIONS = ('Найди все рабочие станции без антивируса.', 'Найди все рабочие станции с антивирусом.')
MATCH_TOOL = {'type': 'function',
 'function': {'name': 'search',
              'description': 'Searches one record field with a regular expression using Python '
                             're.search with IGNORECASE and DOTALL, without MULTILINE. Search '
                             'covers the entire field, including newlines. In hardware, entries '
                             'are joined with newlines. Use one regular expression with a group in '
                             'parentheses.',
              'parameters': {'type': 'object',
                             'properties': {'field': {'type': 'string',
                                                      'enum': ['name',
                                                               'user',
                                                               'hardware',
                                                               'software']},
                                            'pattern': {'type': 'string', 'minLength': 1},
                                            'matched': {'type': 'boolean',
                                                        'description': 'Set true to return records '
                                                                       'where the expression '
                                                                       'matches at least once. Set '
                                                                       'false to return records '
                                                                       'with no match anywhere in '
                                                                       'the field.'}},
                             'required': ['field', 'pattern', 'matched'],
                             'additionalProperties': False}}}


def pretty(value) -> str:
    """value — JSON-совместимый объект. Возвращает JSON-строку с отступами."""
    return json.dumps(value, ensure_ascii=False, indent=2)


def search_arguments(run) -> dict:
    """run — словарь попытки с нормализованным response или другое JSON-значение.

    Возвращает словарь аргументов единственного вызова search. При отсутствующем
    или неверно сформированном вызове возвращает пустой словарь.
    """
    response = run.get("response") if isinstance(run, dict) else None
    message = response.get("message") if isinstance(response, dict) else None
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return {}
    function = calls[0].get("function")
    if not isinstance(function, dict) or function.get("name") != "search":
        return {}
    arguments = function.get("arguments")
    return arguments if isinstance(arguments, dict) else {}


def validate_response(response, require_thinking=True) -> str:
    """response — нормализованный словарь ответа или другое JSON-значение.

    require_thinking — bool, False при явном отказе Ollama поддерживать think.
    Возвращает строку статуса. Статус ok требует нормального завершения,
    подтверждения рассуждения при включённом режиме и одного вызова search с аргументами
    по схеме. Содержимое регулярного выражения проверяет check_query.
    """
    if not isinstance(response, dict):
        return "missing_response"
    reason = response.get("done_reason")
    if reason == "length":
        return "context_full"
    if reason == "interrupted":
        return "interrupted"
    if reason != "stop":
        return "invalid_finish"
    message = response.get("message")
    if not isinstance(message, dict):
        return "invalid_response"
    thinking = message.get("thinking")
    if require_thinking and (not isinstance(thinking, str) or not thinking.strip()):
        return "missing_thinking"
    query = search_arguments({"response": response})
    if not query:
        return "invalid_tool_call"
    if query.keys() != {"field", "pattern", "matched"}:
        return "invalid_query"
    if query["field"] != "software":
        return "unsupported_field"
    if not isinstance(query["pattern"], str) or not query["pattern"] or type(query["matched"]) is not bool:
        return "invalid_query"
    return "ok"
