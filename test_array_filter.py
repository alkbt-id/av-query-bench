"""Offline coverage for the array-native pipeline contract."""

import json
import unittest

import ollama_pipeline
from pipeline_engine import Engine
from pipeline_schema import array_request
from scale_cards import build


CARDS = [
    {"id": "mixed", "name": " North ", "user": "alice",
     "hardware": [" LAPTOP ", " Dock "], "software": [" Firefox ", "Other"]},
    {"id": "exact", "name": "South", "user": "bob",
     "hardware": ["Desktop"], "software": ["Firefox"]},
    {"id": "different", "name": "East", "user": "carol",
     "hardware": ["Dock"], "software": ["Firefox Nightly", "Other"]},
    {"id": "empty", "name": "West", "user": "dana", "hardware": [], "software": []},
]


class ArrayFilterTest(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(CARDS, array_mode=True)

    def query_rows(self, *steps):
        """steps is an ordered sequence of query-operation dictionaries.
        Return the first page as an ordered list of row dictionaries.
        """
        result = self.engine.execute({"op": "query", "dataset": "all", "steps": list(steps)})
        return self.engine.execute({"op": "inspect", "dataset": result["dataset"]})["rows"]

    def test_array_filter_matches_any_element_and_negates_the_row(self):
        for test, value in (("in", ["Other"]), ("equals", "Other"),
                            ("contains", "ther"), ("matches", "^other$")):
            with self.subTest(test=test):
                step = {"op": "filter", "field": "software", "test": test, "value": value}
                self.assertEqual(self.query_rows(step), [CARDS[0], CARDS[2]])
                self.assertEqual(self.query_rows({**step, "negate": True}), [CARDS[1], CARDS[3]])

    def test_transforms_preserve_array_shape_and_scalar_behavior(self):
        rows = self.query_rows(
            {"op": "trim", "field": "hardware"},
            {"op": "lower", "field": "hardware"},
            {"op": "filter", "field": "hardware", "test": "equals", "value": "laptop"},
            {"op": "trim", "field": "name"},
            {"op": "filter", "field": "name", "test": "equals", "value": "North"},
        )
        self.assertEqual(rows, [{**CARDS[0], "hardware": ["laptop", "dock"], "name": "North"}])
        rows = self.query_rows(
            {"op": "trim", "field": "software"},
            {"op": "lower", "field": "software"},
            {"op": "filter", "field": "software", "test": "in", "value": ["firefox"]},
        )
        self.assertEqual(rows, [
            {**CARDS[0], "software": ["firefox", "other"]},
            {**CARDS[1], "software": ["firefox"]},
        ])
        self.assertEqual(self.query_rows(
            {"op": "trim", "field": "software"},
            {"op": "lower", "field": "software"},
            {"op": "filter", "field": "id", "test": "equals", "value": "empty"},
        ), [CARDS[3]])

    def test_expand_is_unavailable_and_split_error_does_not_recommend_it(self):
        with self.assertRaises(ValueError):
            self.query_rows({"op": "expand", "field": "software"})
        action = {"op": "query", "dataset": "all", "steps": [
            {"op": "split", "field": "software", "separator": "\n"},
        ]}
        with self.assertRaises(ValueError) as raised:
            self.engine.execute(action)
        feedback = self.engine.error_result(action, raised.exception)["error"].lower()
        self.assertIn("software", feedback)
        self.assertIn("array", feedback)
        self.assertNotIn("expand", feedback)

    def test_distinct_returns_the_full_catalog(self):
        cards, _ = build()
        expected = {title for card in cards for title in card["software"].splitlines()}
        engine = Engine(cards, array_mode=True)
        result = engine.execute({"op": "query", "dataset": "all", "steps": [
            {"op": "distinct", "fields": ["software"]},
        ]})
        self.assertEqual(result["count"], 117)
        self.assertEqual({title for (title,) in engine.read(result["dataset"])}, expected)

    def test_native_schema_describes_array_operations_without_expand(self):
        body = ollama_pipeline.payload("qwen3.8:27b-q8_0", True)
        body["messages"][0]["content"] += "\nAvailable tools: query (split, expand, select)."
        result = array_request(body)
        self.assertEqual(result["messages"][0]["content"],
                         body["messages"][0]["content"].replace(", expand", ""))
        query, = (tool["function"] for tool in result["tools"]
                  if tool["function"]["name"] == "query")
        schema = query["parameters"]["properties"]["steps"]["items"]
        self.assertNotIn("expand", json.dumps(schema).lower())
        description = schema["properties"]["op"]["description"]
        self.assertIn("any element", description)
        self.assertIn("empty array", description.lower())
        self.assertIn("negate", description)
        self.assertIn("each element of an array", description)


if __name__ == "__main__":
    unittest.main()
