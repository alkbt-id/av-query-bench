"""Offline tests for the short screening stop conditions."""

import unittest

from short_screen import stop_reason


TITLE_INSPECTION = {
    "kind": "inspect",
    "action": {"dataset": "d1", "offset": 0},
    "result": {"rows": [{"software": "Mozilla Firefox"}]},
}
SOFTWARE_QUERY = {
    "kind": "query",
    "action": {"steps": [{"op": "distinct", "fields": ["software"]}]},
    "result": {"dataset": "d1", "count": 117, "fields": ["software"]},
}


class ShortScreenTest(unittest.TestCase):
    def software_filter(self, comparison, value):
        """Build one query event for comparison (test name string) and value.

        value is a string for contains/matches or a string list for in. Return
        an event dictionary with the query action and successful result.
        """
        return {
            "kind": "query",
            "action": {"steps": [
                {"op": "expand", "field": "software"},
                {"op": "filter", "field": "software", "test": comparison, "value": value},
            ]},
            "result": {"dataset": "d2", "count": 3},
        }

    def test_matches_and_contains_stop_without_inspecting_titles(self):
        for comparison in ("matches", "contains"):
            with self.subTest(comparison=comparison):
                event = self.software_filter(comparison, "Firefox")
                reason = stop_reason([SOFTWARE_QUERY, event])
                self.assertIsInstance(reason, str)
                self.assertTrue(reason.strip())

    def test_inspecting_software_array_does_not_count_as_inspecting_titles(self):
        array_inspection = {
            "kind": "inspect",
            "action": {"dataset": "all", "offset": 0},
            "result": {"rows": [{"id": "s1", "software": ["Mozilla Firefox"]}]},
        }
        self.assertTrue(stop_reason([
            array_inspection, self.software_filter("matches", "Firefox"),
        ]))

    def test_prior_standalone_title_inspection_allows_text_filter(self):
        self.assertIsNone(stop_reason([
            TITLE_INSPECTION, self.software_filter("contains", "Firefox"),
        ]))

    def test_exact_membership_does_not_require_prior_inspection(self):
        self.assertIsNone(stop_reason([self.software_filter("in", ["Mozilla Firefox"])]))

    def test_rejected_filter_does_not_stop(self):
        rejected = self.software_filter("matches", "Firefox")
        rejected["result"] = {"error": "Invalid operation"}
        self.assertIsNone(stop_reason([rejected]))

    def test_rejected_inspection_does_not_count_as_progress(self):
        rejected = {
            "kind": "inspect",
            "action": {"dataset": "d1", "offset": 0},
            "result": {"error": "Unknown dataset"},
        }
        self.assertTrue(stop_reason([rejected, self.software_filter("contains", "Firefox")]))

    def test_third_identical_query_without_progress_stops(self):
        repeated = [
            {**SOFTWARE_QUERY, "result": {**SOFTWARE_QUERY["result"], "dataset": f"d{index}"}}
            for index in range(1, 4)
        ]
        self.assertIsNone(stop_reason(repeated[:2]))
        reason = stop_reason(repeated)
        self.assertIsInstance(reason, str)
        self.assertTrue(reason.strip())


if __name__ == "__main__":
    unittest.main()
