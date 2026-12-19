import unittest
from unittest.mock import patch

from pipeline_engine import Engine


class PipelineFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.engine = Engine([
            {
                "id": "station-1",
                "name": "Office",
                "user": "alice",
                "hardware": ["laptop"],
                "software": "Firefox\nEditor",
            },
        ])

    def error_for(self, *steps):
        """steps are ordered query step dictionaries containing an op and its arguments.

        Return the English error message string from the failed query's error result.
        """
        action = {"op": "query", "dataset": "all", "steps": list(steps)}
        with self.assertRaises(ValueError) as failure:
            self.engine.execute(action)
        result = self.engine.error_result(action, failure.exception)
        self.assertIsInstance(result, dict)
        message = result["error"]
        self.assertIsInstance(message, str)
        return message.lower()

    def test_distinct_with_field_suggests_fields(self):
        message = self.error_for({"op": "distinct", "field": "software"})
        self.assertIn("distinct", message)
        self.assertIn('"fields": ["software"]', message)

    def test_distinct_budget_reports_failing_step_and_fields(self):
        with patch("pipeline_engine.MAX_KEYS", 1):
            message = self.error_for(
                {"op": "expand", "field": "software"},
                {"op": "distinct", "fields": ["software"]},
            )

        self.assertRegex(message, r"\bstep\s+#?2\b")
        for part in ("distinct", "limit", "software"):
            self.assertRegex(message, rf"\b{part}\b")

    def test_distinct_budget_counts_only_unique_projected_keys(self):
        with patch("pipeline_engine.MAX_KEYS", 1):
            result = self.engine.execute({
                "op": "query",
                "dataset": "all",
                "steps": [
                    {"op": "expand", "field": "software"},
                    {"op": "distinct", "fields": ["id"]},
                ],
            })
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["fields"], ["id"])

    def test_expand_on_text_suggests_split(self):
        message = self.error_for({"op": "expand", "field": "name"})
        for part in ("expand", "name", "split"):
            self.assertIn(part, message)

    def test_filter_on_software_array_suggests_expand(self):
        message = self.error_for({
            "op": "filter", "field": "software", "test": "in", "value": ["Firefox"],
        })
        for part in ("filter", "software", "array", "expand"):
            self.assertRegex(message, rf"\b{part}\b")

    def test_split_on_software_array_suggests_expand(self):
        message = self.error_for({"op": "split", "field": "software", "separator": "\n"})
        for part in ("split", "software", "array", "expand"):
            self.assertRegex(message, rf"\b{part}\b")

    def test_unknown_field_lists_active_fields(self):
        message = self.error_for(
            {"op": "select", "fields": ["id", "software"]},
            {"op": "expand", "field": "missing"},
        )
        for part in ("missing", "id", "software"):
            self.assertRegex(message, rf"\b{part}\b")


if __name__ == "__main__":
    unittest.main()
