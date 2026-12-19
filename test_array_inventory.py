"""Verify array inventory and provider payloads with no external calls."""

import json
import unittest

import native_pilot
import scale_pilot
from pipeline_engine import Engine
from pipeline_schema import TOOLS


class ArrayInventoryTest(unittest.TestCase):
    def test_scale_snapshot_and_antivirus_partition(self):
        cards, sources = scale_pilot.build()
        self.assertEqual(len(cards), 100_000)
        gold = scale_pilot.partition(sources)
        source_names = {
            name for card in cards for name in card["software"].splitlines() if name.strip()
        }
        labels = json.loads((native_pilot.ROOT / "data" / "labels.json").read_text())
        antivirus_names = {
            name for label in labels.values() for name in label["counted_antiviruses"]
        } - {scale_pilot.MANAGER}
        engine = Engine(cards)

        expanded = engine.execute({
            "op": "query", "dataset": "all", "steps": [{"op": "expand", "field": "software"}],
        })
        self.assertEqual(expanded["count"], 1_842_500)
        names = engine.execute({
            "op": "query", "dataset": expanded["dataset"],
            "steps": [{"op": "distinct", "fields": ["software"]}],
        })
        self.assertEqual(names["fields"], ["software"])
        self.assertEqual(names["count"], 117)
        self.assertEqual({name for (name,) in engine.read(names["dataset"])}, source_names)

        positives = engine.execute({
            "op": "query", "dataset": expanded["dataset"],
            "steps": [
                {"op": "filter", "field": "software", "test": "in",
                 "value": sorted(antivirus_names)},
                {"op": "distinct", "fields": ["id"]},
            ],
        })
        complement = engine.execute({
            "op": "query", "dataset": "all",
            "steps": [
                {"op": "select", "fields": ["id"]},
                {"op": "difference", "dataset": positives["dataset"]},
            ],
        })
        positive_ids = {station for (station,) in engine.read(positives["dataset"])}
        complement_ids = {station for (station,) in engine.read(complement["dataset"])}
        neutral_ids = set(gold["neutral"])
        self.assertEqual(positive_ids - neutral_ids, set(gold["with"]))
        self.assertEqual(complement_ids - neutral_ids, set(gold["without"]))
        self.assertLessEqual(neutral_ids, complement_ids)

    def test_provider_prompts_preserve_plain_inventory_for_legacy_tools(self):
        for provider, system_key in (("openai", "instructions"), ("anthropic", "system")):
            with self.subTest(provider=provider):
                pipeline = native_pilot.payload(provider, 1, True, tool_specs=TOOLS)
                self.assertIn("software is an array of strings", pipeline[system_key])
                self.assertIn(
                    '["Mozilla Firefox", "Mozilla Thunderbird", "7-Zip"]',
                    pipeline[system_key],
                )

                plain = native_pilot.payload(provider, 1, True)
                self.assertEqual(plain[system_key], native_pilot.INSTRUCTIONS)
                self.assertIn("Each line contains the name of one", plain[system_key])
                self.assertIn("Mozilla Firefox\nMozilla Thunderbird\n7-Zip", plain[system_key])


if __name__ == "__main__":
    unittest.main()
