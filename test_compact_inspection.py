import copy
import unittest

import compact_guidance
import compact_prompt
import transfer_native
from pipeline_engine import Engine


class CompactInspectionTest(unittest.TestCase):
    def setUp(self):
        self.cards = [
            {"id": str(i), "name": "device", "user": "user", "hardware": [],
             "software": [f"title-{i:03d}"]}
            for i in range(600)
        ]
        self.engine = Engine(self.cards, compact_pages=True, inspect_progress=True,
                             array_mode=True)

    def inspect(self, dataset, offset=0, **projection):
        """Inspect dataset (str handle) at offset (int, zero-based).
        Optional projection (dict) can contain fields (list[str]). Return one page dict.
        """
        return self.engine.execute(dict(op="inspect", dataset=dataset, offset=offset,
                                        **projection))

    def test_distinct_text_pages_report_offsets_and_coverage(self):
        query = self.engine.execute({
            "op": "query", "dataset": "all",
            "steps": [{"op": "distinct", "fields": ["software"]}],
        })
        self.assertEqual(query["count"], 600)
        dataset = query["dataset"]
        for offset, end, next_offset in ((0, 256, 256), (256, 512, 512), (512, 600, None)):
            page = self.inspect(dataset, offset)
            self.assertEqual(page, {
                "rows": [{"software": f"title-{i:03d}"} for i in range(offset, end)],
                "offset": offset, "total": 600, "next_offset": next_offset,
                "reviewed": end, "remaining": 600 - end,
            })
        self.assertEqual(self.inspect(dataset)["reviewed"], 600)

    def test_arrays_and_projections_of_full_dataset_stay_at_twenty(self):
        arrays = self.engine.execute({
            "op": "query", "dataset": "all",
            "steps": [{"op": "select", "fields": ["software"]}],
        })
        for dataset, projection in ((arrays["dataset"], {}), ("all", {}), ("all", {"fields": ["id"]})):
            with self.subTest(dataset=dataset, projection=projection):
                page = self.inspect(dataset, **projection)
                self.assertEqual((len(page["rows"]), page["next_offset"], page["remaining"]),
                                 (20, 20, 580))


class CompactPromptTest(unittest.TestCase):
    def test_guidance_adds_only_generic_system_instruction(self):
        for model in transfer_native.MODELS:
            for planning in (False, True):
                with self.subTest(model=model, planning=planning):
                    request = transfer_native.request(model, True, planning=planning)
                    original = copy.deepcopy(request)
                    baseline = compact_prompt.adapt(request)
                    adapted = compact_guidance.adapt(request)
                    key = "system" if "system" in adapted else "instructions"
                    self.assertIn(compact_guidance.RULE + " During execution", adapted[key])
                    self.assertNotIn("antivirus", compact_guidance.RULE.casefold())
                    self.assertNotIn("software", compact_guidance.RULE.casefold())
                    self.assertEqual("tools" in adapted, not planning)
                    if not planning:
                        self.assertEqual([tool["name"] for tool in adapted["tools"]],
                                         ["query", "inspect", "submit"])
                    adapted[key] = adapted[key].replace(compact_guidance.RULE + " ", "", 1)
                    self.assertEqual(adapted, baseline)
                    self.assertEqual(request, original)


if __name__ == "__main__":
    unittest.main()
