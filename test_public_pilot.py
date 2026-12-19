import json
import unittest
from pathlib import Path


def select_literal(cards: list[dict], arguments: dict) -> list[str]:
    """Replay the original case-insensitive substring algorithm.

    Args:
        cards: Station dictionaries in source order. Each station has an
            id (string), software (list of program-name strings in input
            order), and expected (boolean recording antivirus presence).
        arguments: Literal tool argument object. The field (string) is
            software. The mode (string) is and or or. Substrings is a list
            of nonempty strings. Negate (boolean) inverts the grouped match.

    Returns:
        List of matched station IDs (strings) in input order.
    """
    terms = [term.casefold() for term in arguments["substrings"]]
    combine = {"and": all, "or": any}[arguments["mode"]]
    selected = []
    for card in cards:
        value = "\n".join(card[arguments["field"]]).casefold()
        if combine(term in value for term in terms) != arguments["negate"]:
            selected.append(card["id"])
    return selected


class PublicPilotTest(unittest.TestCase):
    def test_recorded_selections_and_partitions(self):
        data = json.loads(
            (Path(__file__).parent / "docs/data/pilot.json").read_text(encoding="utf-8")
        )
        cards = data["cards"]
        all_ids = {card["id"] for card in cards}
        self.assertEqual(len(cards), 24)
        self.assertEqual(sorted(all_ids), [f"PC-{i:02d}" for i in range(1, 25)])
        with_antivirus = {card["id"] for card in cards if card["expected"]}
        self.assertEqual(len(with_antivirus), 12)
        self.assertEqual(len(data["experiments"]), 3)
        expected_counts = (
            ((12, 11, 0), (9, 5, 3), (13, 0)),
            ((4, 1, 8), (12, 7, 0), (1, 1)),
            ((5, 2, 7), (10, 7, 2), (0, 0)),
        )
        for experiment, counts in zip(data["experiments"], expected_counts):
            with self.subTest(model=experiment["model"], method=experiment["method"]):
                without, with_av = experiment["queries"]
                self.assertIs(without["target"], False)
                self.assertIs(with_av["target"], True)
                for query, expected, stats in zip(
                    (without, with_av), (all_ids - with_antivirus, with_antivirus), counts
                ):
                    selection = query["selected"]
                    selected = set(selection)
                    self.assertEqual(selection, sorted(selected))
                    self.assertLessEqual(selected, all_ids)
                    self.assertEqual(
                        (len(selected & expected), len(selected - expected), len(expected - selected)),
                        stats,
                    )
                    if experiment["method"] == "literal":
                        self.assertEqual(select_literal(cards, query["arguments"]), selection)
                without_ids = set(without["selected"])
                with_ids = set(with_av["selected"])
                self.assertEqual(experiment["both"], sorted(without_ids & with_ids))
                self.assertEqual(experiment["neither"], sorted(all_ids - without_ids - with_ids))
                self.assertEqual((len(experiment["both"]), len(experiment["neither"])), counts[2])


if __name__ == "__main__":
    unittest.main()
