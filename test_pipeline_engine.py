import unittest

from pipeline_engine import Engine


CARDS = [
    {"id": "mixed", "name": "A", "user": "alice", "hardware": ["laptop"],
     "software": "Firefox\r\n\r\nOther\r\nFirefox\r\n"},
    {"id": "exact", "name": "B", "user": "bob", "hardware": ["desktop"],
     "software": "Firefox"},
    {"id": "different", "name": "C", "user": "carol", "hardware": ["desktop"],
     "software": "Firefox Nightly\nOther"},
    {"id": "empty", "name": "D", "user": "dana", "hardware": [], "software": ""},
]
EXPAND_SOFTWARE = {"op": "expand", "field": "software"}
FIREFOX = {"op": "filter", "field": "software", "test": "in", "value": ["Firefox"]}
IDS = {"op": "select", "fields": ["id"]}
DISTINCT_IDS = {"op": "distinct", "fields": ["id"]}


class PipelineEngineTest(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(CARDS)

    def query(self, *steps, dataset="all"):
        """Execute ordered step dicts over dataset (string handle).
        Return the dataset descriptor dict with its handle, count, and fields.
        """
        return self.engine.execute({"op": "query", "dataset": dataset, "steps": list(steps)})

    def rows(self, descriptor):
        """Inspect the first page of descriptor (dataset descriptor dict).
        Return the ordered list of row dictionaries.
        """
        return self.engine.execute({"op": "inspect", "dataset": descriptor["dataset"]})["rows"]

    def test_inspect_normalizes_software_titles(self):
        result = self.engine.execute({
            "op": "inspect", "dataset": "all", "fields": ["id", "software"],
        })
        self.assertEqual(result["rows"], [
            {"id": "mixed", "software": ["Firefox", "Other", "Firefox"]},
            {"id": "exact", "software": ["Firefox"]},
            {"id": "different", "software": ["Firefox Nightly", "Other"]},
            {"id": "empty", "software": []},
        ])

    def test_exact_software_membership_and_station_complement(self):
        names = self.query(EXPAND_SOFTWARE, {"op": "distinct", "fields": ["software"]})
        self.assertEqual(names["fields"], ["software"])
        self.assertEqual(self.rows(names), [{"software": name} for name in
                                             ("Firefox", "Other", "Firefox Nightly")])
        positive = self.query(EXPAND_SOFTWARE, FIREFOX, DISTINCT_IDS)
        self.assertEqual(positive["count"], 2)
        self.assertEqual(self.rows(positive), [{"id": "mixed"}, {"id": "exact"}])
        complement = self.query(IDS, {"op": "difference", "dataset": positive["dataset"]})
        self.assertEqual(self.rows(complement), [{"id": "different"}, {"id": "empty"}])
        wrong_negation = self.query(EXPAND_SOFTWARE, {**FIREFOX, "negate": True},
                                    DISTINCT_IDS)
        self.assertIn({"id": "mixed"}, self.rows(wrong_negation))
        self.engine.execute({"op": "submit", "dataset": complement["dataset"]})
        self.assertEqual(self.engine.submitted, {"different", "empty"})

    def test_distinct_projects_ordered_columns_before_deduplication(self):
        result = self.query(EXPAND_SOFTWARE, {"op": "distinct", "fields": ["software", "id"]})
        self.assertEqual(result["fields"], ["software", "id"])
        self.assertEqual(result["count"], 5)
        self.assertEqual(self.rows(result), [
            {"software": "Firefox", "id": "mixed"},
            {"software": "Other", "id": "mixed"},
            {"software": "Firefox", "id": "exact"},
            {"software": "Firefox Nightly", "id": "different"},
            {"software": "Other", "id": "different"},
        ])
        follow_on = self.query(EXPAND_SOFTWARE,
                               {"op": "distinct", "fields": ["software", "id"]},
                               FIREFOX, DISTINCT_IDS)
        self.assertEqual(self.rows(follow_on), [{"id": "mixed"}, {"id": "exact"}])

    def test_distinct_array_matches_explicit_expansion(self):
        step = {"op": "distinct", "fields": ["id", "software"]}
        implicit = self.query(step)
        explicit = self.query(EXPAND_SOFTWARE, step)
        self.assertEqual(implicit["fields"], ["id", "software"])
        self.assertEqual(implicit["count"], 5)
        self.assertEqual(self.rows(implicit), self.rows(explicit))
        self.assertEqual(self.rows(implicit), [
            {"id": "mixed", "software": "Firefox"},
            {"id": "mixed", "software": "Other"},
            {"id": "exact", "software": "Firefox"},
            {"id": "different", "software": "Firefox Nightly"},
            {"id": "different", "software": "Other"},
        ])
        self.assertEqual(self.rows(self.query(step, FIREFOX, DISTINCT_IDS)),
                         [{"id": "mixed"}, {"id": "exact"}])

    def test_distinct_multiple_arrays_products_follow_requested_field_order(self):
        self.engine = Engine([
            {**CARDS[0], "hardware": ["laptop", "dock", "laptop"]},
            {**CARDS[1], "hardware": []},
            {**CARDS[3], "hardware": ["tablet"]},
        ])
        hardware_first = self.query({"op": "distinct", "fields": ["hardware", "software"]})
        software_first = self.query({"op": "distinct", "fields": ["software", "hardware"]})
        self.assertEqual(hardware_first["fields"], ["hardware", "software"])
        self.assertEqual(software_first["fields"], ["software", "hardware"])
        self.assertEqual(self.rows(hardware_first), [
            {"hardware": "laptop", "software": "Firefox"},
            {"hardware": "laptop", "software": "Other"},
            {"hardware": "dock", "software": "Firefox"},
            {"hardware": "dock", "software": "Other"},
        ])
        self.assertEqual(self.rows(software_first), [
            {"software": "Firefox", "hardware": "laptop"},
            {"software": "Firefox", "hardware": "dock"},
            {"software": "Other", "hardware": "laptop"},
            {"software": "Other", "hardware": "dock"},
        ])
        hardware = self.query({"op": "distinct", "fields": ["hardware"]})
        self.assertEqual(self.rows(hardware), [
            {"hardware": "laptop"}, {"hardware": "dock"}, {"hardware": "tablet"},
        ])

    def test_distinct_expands_an_array_created_by_split(self):
        self.engine = Engine([{**CARDS[0], "name": "A,B,A"}])
        result = self.query(
            {"op": "split", "field": "name", "separator": ","},
            {"op": "distinct", "fields": ["name"]},
        )
        self.assertEqual(self.rows(result), [{"name": "A"}, {"name": "B"}])

    def test_whole_arrays_mode_preserves_order_and_empty_arrays(self):
        self.engine = Engine([
            {**CARDS[0], "software": "Firefox\nOther"},
            {**CARDS[1], "software": "Other\nFirefox"},
            {**CARDS[2], "software": "Firefox\nOther"},
            CARDS[3],
        ], whole_arrays=True)
        result = self.query({"op": "distinct", "fields": ["software"]})
        self.assertEqual(self.rows(result), [
            {"software": ["Firefox", "Other"]},
            {"software": ["Other", "Firefox"]},
            {"software": []},
        ])

    def test_distinct_rejects_invalid_field_arguments(self):
        for arguments in ({}, {"fields": []}, {"fields": ["id", "id"]},
                          {"fields": ["missing"]}, {"field": "id"}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.query({"op": "distinct", **arguments})

    def test_distinct_drops_unprojected_fields_for_follow_on_steps(self):
        with self.assertRaises(ValueError):
            self.query({"op": "distinct", "fields": ["software"]}, IDS)

    def test_set_operations_compare_fields_by_name(self):
        left = self.query({"op": "filter", "field": "id", "test": "in",
                           "value": ["mixed", "exact"]},
                          {"op": "select", "fields": ["id", "user"]})
        right = self.query({"op": "filter", "field": "id", "test": "in",
                            "value": ["exact", "different"]},
                           {"op": "select", "fields": ["user", "id"]})
        intersection = self.query({"op": "intersect", "dataset": right["dataset"]},
                                  dataset=left["dataset"])
        self.assertEqual(intersection["fields"], ["id", "user"])
        self.assertEqual(self.rows(intersection), [{"id": "exact", "user": "bob"}])
        union = self.query({"op": "union", "dataset": right["dataset"]},
                           dataset=left["dataset"])
        self.assertEqual(union["fields"], ["id", "user"])
        self.assertEqual(self.rows(union), [
            {"id": "mixed", "user": "alice"}, {"id": "exact", "user": "bob"},
            {"id": "different", "user": "carol"},
        ])

    def test_rejects_unexpected_arguments_and_unknown_fields(self):
        with self.assertRaises(ValueError):
            self.query({"op": "select", "fields": ["missing"]})
        with self.assertRaises(ValueError):
            self.engine.execute({"op": "inspect", "dataset": "all", "fields": ["missing"]})
        with self.assertRaises(ValueError):
            self.engine.execute({"op": "inspect", "dataset": "all", "unexpected": True})

    def test_rejects_submission_without_id(self):
        names = self.query({"op": "select", "fields": ["name"]})
        with self.assertRaises(ValueError):
            self.engine.execute({"op": "submit", "dataset": names["dataset"]})
        self.assertIsNone(self.engine.submitted)

    def test_inspect_paging_and_projection(self):
        engine = Engine([{**CARDS[0], "id": str(index)} for index in range(23)])
        action = {"op": "inspect", "dataset": "all", "fields": ["id"]}
        first = engine.execute(action)
        self.assertEqual(first, {
            "rows": [{"id": str(index)} for index in range(20)],
            "offset": 0, "total": 23, "next_offset": 20,
        })
        self.assertEqual(engine.execute({**action, "offset": first["next_offset"]}), {
            "rows": [{"id": str(index)} for index in range(20, 23)],
            "offset": 20, "total": 23, "next_offset": None,
        })


if __name__ == "__main__":
    unittest.main()
