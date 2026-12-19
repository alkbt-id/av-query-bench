# Качество выборок compact-05

Каждая строка соответствует сохранённой попытке выполнения. Нейтральные станции исключены.
TP — верно отобранные станции, FP — лишние, FN — пропущенные.
Precision — доля верных среди отобранных, Recall — доля найденных среди эталонных.
F1 — гармоническое среднее Precision и Recall.
При нулевом знаменателе соответствующая метрика равна нулю.
В строках без отправленной выборки метрики не рассчитываются.

| Маршрут и модель | Вопрос | Статус журнала | Результат | TP | FP | FN | Precision | Recall | F1 | Журнал |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| anthropic/claude-haiku-5-5 | Без АВ | done | Точно | 48750 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `compact-05/anthropic-claude-haiku-5-5/task-claude-haiku-5-5-1-0.json` |
| anthropic/claude-haiku-5-5 | С АВ | done | Точно | 50000 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `compact-05/anthropic-claude-haiku-5-5/task-claude-haiku-5-5-1-1.json` |
| openai/gpt-6-luna | Без АВ | done | Точно | 48750 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `compact-05/openai-gpt-6-luna/task-gpt-6-luna-1-0.json` |
| openai/gpt-6-luna | С АВ | done | Точно | 50000 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `compact-05/openai-gpt-6-luna/task-gpt-6-luna-1-1.json` |
| ollama/qwen3.8:27b-q8_0 | Без АВ | done | Точно | 48750 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `ollama-compact-05/task-qwen3.8_27b-q8_0-1-0.json` |
| ollama/qwen3.8:27b-q8_0 | С АВ | done | Точно | 50000 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `ollama-compact-05/task-qwen3.8_27b-q8_0-1-1.json` |
| openrouter/qwen/qwen3-30b-a3b | Без АВ | done | Частично | 32500 | 5000 | 16250 | 0.8667 | 0.6667 | 0.7536 | `openrouter/qwen3-30b-compact-05/task-qwen_qwen3-30b-a3b-1-0.json` |
| openrouter/qwen/qwen3-30b-a3b | С АВ | done | Частично | 5000 | 0 | 45000 | 1.0000 | 0.1000 | 0.1818 | `openrouter/qwen3-30b-compact-05/task-qwen_qwen3-30b-a3b-1-1.json` |
| openrouter/qwen/qwen3-next-80b-a3b-instruct | Без АВ | done | Точно | 48750 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `openrouter/qwen3-next-80b-compact-05/task-qwen_qwen3-next-80b-a3b-instruct-1-0.json` |
| openrouter/qwen/qwen3-next-80b-a3b-instruct | С АВ | done | Частично | 47500 | 0 | 2500 | 1.0000 | 0.9500 | 0.9744 | `openrouter/qwen3-next-80b-compact-05/task-qwen_qwen3-next-80b-a3b-instruct-1-1.json` |
| openrouter/qwen/qwen3.5-122b-a10b | Без АВ | done | Частично | 47500 | 0 | 1250 | 1.0000 | 0.9744 | 0.9870 | `openrouter/qwen35-122b-compact-05/task-qwen_qwen3.5-122b-a10b-1-0.json` |
| openrouter/qwen/qwen3.5-122b-a10b | С АВ | done | Точно | 50000 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `openrouter/qwen35-122b-compact-05/task-qwen_qwen3.5-122b-a10b-1-1.json` |
| openrouter/qwen/qwen3-235b-a22b-2507 | Без АВ | done | Частично | 48750 | 2500 | 0 | 0.9512 | 1.0000 | 0.9750 | `openrouter/qwen35-235b-compact-05/task-qwen_qwen3-235b-a22b-2507-1-0.json` |
| openrouter/qwen/qwen3-235b-a22b-2507 | С АВ | done | Частично | 47500 | 0 | 2500 | 1.0000 | 0.9500 | 0.9744 | `openrouter/qwen35-235b-compact-05/task-qwen_qwen3-235b-a22b-2507-1-1.json` |
| openrouter/qwen/qwen3.5-397b-a17b | Без АВ | done | Точно | 48750 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `openrouter/qwen35-397b-compact-05/task-qwen_qwen3.5-397b-a17b-1-0.json` |
| openrouter/qwen/qwen3.5-397b-a17b | С АВ | done | Точно | 50000 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | `openrouter/qwen35-397b-compact-05/task-qwen_qwen3.5-397b-a17b-1-1.json` |

Всего попыток — 16. Из них точно — 10, частично — 6, без совпадений — 0, без отправки — 0, нет эталона — 0.
