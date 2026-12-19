import json
import unittest
from collections import Counter

from scale_cards import BACKGROUND_APPS, DATA_DIR, SEED, SUPPLEMENTAL_APPS, build


class ScaleCardsTest(unittest.TestCase):
    def test_expansion(self):
        templates = {
            card["id"]: card
            for card in json.loads((DATA_DIR / "inventory.json").read_text())
        }
        original_labels = json.loads((DATA_DIR / "labels.json").read_text())
        cards, labels = build()
        self.assertEqual(len(cards), 100_000)
        self.assertEqual(Counter(labels.values()), {key: 1250 for key in templates})
        for field in ("id", "name", "user"):
            self.assertEqual(len({card[field] for card in cards}), len(cards))
            self.assertFalse({card[field] for card in cards} & {
                template[field] for template in templates.values()
            })
        self.assertEqual({card["id"] for card in cards}, set(labels))
        distribution = Counter()
        combinations = set()
        software_counts = set()
        for card in cards:
            source_id = labels[card["id"]]
            source = templates[source_id]
            label = original_labels[source_id]
            self.assertEqual(card.keys(), source.keys())
            self.assertEqual(card["hardware"], source["hardware"])
            current = Counter(card["software"].splitlines())
            original = Counter(source["software"].splitlines())
            self.assertEqual(current.total(), original.total())
            removed = original - current
            added = current - original
            self.assertTrue(1 <= removed.total() <= 3)
            self.assertLessEqual(set(removed), BACKGROUND_APPS)
            self.assertLessEqual(
                set(added), BACKGROUND_APPS | SUPPLEMENTAL_APPS.get(label["profile"], set())
            )
            protected = {
                *label["decoys"], *label["counted_antiviruses"],
                "Symantec Endpoint Protection Manager",
            }
            for app in protected:
                self.assertEqual(current[app], original[app])
            category = "with" if label["antivirus"] else (
                "neutral" if current["Symantec Endpoint Protection Manager"] else "without"
            )
            distribution[category] += 1
            combinations.add(tuple(sorted(current.items())))
            software_counts.add(current.total())

        self.assertEqual(distribution, {"with": 50_000, "without": 48_750, "neutral": 1250})
        self.assertGreater(len(combinations), len(templates))
        self.assertGreater(len(software_counts), 1)
        self.assertEqual((cards, labels), build())
        print(
            f"Seed {SEED}; {len(cards):,} cards; {len(combinations):,} distinct "
            f"software combinations; {len(software_counts)} distinct software counts; "
            f"{dict(sorted(distribution.items()))}"
        )


if __name__ == "__main__":
    unittest.main()
