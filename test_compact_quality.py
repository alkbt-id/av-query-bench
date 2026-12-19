"""Check saved submission scoring and campaign selection."""

import json
from pathlib import Path
import tempfile
import unittest

from compact_quality import measures, render


class CompactQualityTest(unittest.TestCase):
    gold = {"with": [1, 2], "without": [3], "neutral": [4]}

    def test_outcomes_and_scores(self):
        task = {"status": "done", "target": True, "selected": [1, 2, 4]}
        self.assertEqual(measures(task, self.gold), ("Точно", 2, 0, 0, "1.0000", "1.0000", "1.0000"))
        task["selected"] = [1, 3, 4]
        self.assertEqual(measures(task, self.gold), ("Частично", 1, 1, 1, "0.5000", "0.5000", "0.5000"))
        task["selected"] = []
        self.assertEqual(measures(task, self.gold), ("Без совпадений", 0, 0, 2, "0.0000", "0.0000", "0.0000"))
        self.assertEqual(measures(task, None), ("Нет эталона", *("—",) * 6))
        task["status"] = "error"
        self.assertEqual(measures(task, self.gold), ("Без отправки", *("—",) * 6))

    def test_report_uses_only_selected_campaign_and_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for series in ("compact-04", "compact-05", "compact-050"):
                folder = root / f"route-{series}"
                folder.mkdir()
                task = {"status": "done", "target": False, "selected": [3],
                        "mode": 1, "provider": "local", "model": series}
                (folder / "gold.json").write_text(json.dumps(self.gold))
                for name in ("task-model-1-0.json", "task-plan-0.json"):
                    (folder / name).write_text(json.dumps(task))
            report = render(root, "compact-05")
            self.assertEqual(report.count("| Точно |"), 1)
            self.assertIn("local/compact-05 | Без АВ", report)
            self.assertNotIn("compact-04", report)
            self.assertNotIn("compact-050", report)
            self.assertNotIn("task-plan", report)


if __name__ == "__main__":
    unittest.main()
