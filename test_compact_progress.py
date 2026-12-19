"""Exercise compact progress reporting against isolated local journals."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compact_progress import render


class CompactProgressTest(unittest.TestCase):
    def test_roster_and_offline_comparison(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for series, status, selected in (
                ("compact-04", "running", ["s01"]),
                ("compact-05", "done", []),
            ):
                folder = root / series / "openai-gpt-6-luna"
                folder.mkdir(parents=True)
                task = {
                    "status": status,
                    "selected": selected,
                    "plan": "private plan text",
                    "events": [
                        {"kind": "failure", "message": "No native call"},
                        {"kind": "query", "result": {
                            "error": "step 1: inspect individual software titles before using contains",
                        }},
                    ],
                }
                (folder / "task-gpt-6-luna-1-0.json").write_text(json.dumps(task))
            report = render(root)
        self.assertEqual(sum(line.startswith("| ") for line in report.splitlines()), 18)
        self.assertIn("| Без АВ | нет журнала | завершено | 1 | 1 | — → да |", report)
        self.assertIn("compact-04 0/16, compact-05 1/16", report)
        self.assertNotIn("private plan text", report)
        self.assertNotIn("s01", report)

    def test_openrouter_subtotals_exclude_open_journals(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "openrouter" / "qwen3-30b-compact-05"
            folder.mkdir(parents=True)
            tasks = {
                "task-plan-0.json": {"status": "planned", "reserved_or_spent_usd": 0.01},
                "task-plan-1.json": {"status": "running", "reserved_or_spent_usd": 0.12},
                "task-qwen_qwen3-30b-a3b-1-0.json": {"status": "error"},
                "task-qwen_qwen3-30b-a3b-1-1.json": {"status": "error", "reserved_or_spent_usd": 0},
            }
            for name, task in tasks.items():
                (folder / name).write_text(json.dumps(task))
            report = render(root)
        self.assertIn("$0.12000000 (текущая запись)", report)
        self.assertIn("Планирование — $0.01000000, running — 1, без суммы — 0, без журнала — 8", report)
        self.assertIn("Выполнение — $0.00000000, running — 0, без суммы — 1, без журнала — 8", report)


if __name__ == "__main__":
    unittest.main()
