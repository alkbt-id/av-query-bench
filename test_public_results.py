"""Check offline scoring, mask validation and the committed results artifact."""

import unittest

from public_results import ARTIFACT, decode, encode, read_json, score, verify


class PublicResultsTest(unittest.TestCase):
    def test_mask_rank_and_padding(self):
        ranks = {str(rank): rank for rank in range(9)}
        self.assertEqual(encode(["0", "8"], ranks), "AQE=")
        self.assertEqual(decode("AQE=", 9), 257)
        with self.assertRaisesRegex(ValueError, "padding"):
            decode("AQI=", 9)

    def test_neutral_and_empty_selection(self):
        self.assertEqual(score(0b1011, 0b0101, 0b1000),
                         {"tp": 1, "fp": 1, "fn": 1,
                          "precision": "0.5000", "recall": "0.5000", "f1": "0.5000"})
        self.assertEqual(score(0, 1, 0)["f1"], "0.0000")

    def test_public_artifact(self):
        artifact = read_json(ARTIFACT)
        scores = verify(artifact)
        self.assertEqual(len(scores), 32)
        self.assertEqual(sum(metrics is None for metrics in scores), 3)
        artifact["attempts"][0]["metrics"]["tp"] += 1
        with self.assertRaisesRegex(ValueError, "Metric mismatch"):
            verify(artifact)


if __name__ == "__main__":
    unittest.main()
