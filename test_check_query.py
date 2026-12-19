"""Test the offline search gate against the bundled synthetic reference."""

import re
import unittest

from check_query import check, reference


class CheckQueryTest(unittest.TestCase):
    """Exercise query validation and both antivirus selection directions."""

    def test_reference_pattern_in_both_directions(self):
        """Match complete inventory lines for every positive reference name."""
        _, _, _, positive, negative = reference()
        self.assertEqual((len(positive), len(negative)), (21, 98))
        alternatives = "|".join(re.escape(name) for name in sorted(positive))
        pattern = r"(?:\A|\n)(?:" + alternatives + r")(?=\n|\Z)"

        for target in (False, True):
            with self.subTest(target=target):
                query = {"field": "software", "pattern": pattern, "matched": target}
                result = check(query, target)
                self.assertTrue(result["passed"], result)
                self.assertTrue(result["inverse_ok"])
                self.assertEqual((result["positive"], result["negative"]), (21, 98))

    def test_generic_vendor_and_number_false_positives(self):
        """Reject broad fragments that falsely flag unrelated software."""
        for target in (False, True):
            with self.subTest(target=target):
                query = {"field": "software", "pattern": "(yandex|360)", "matched": target}
                result = check(query, target)
                self.assertFalse(result["passed"])
                self.assertTrue({
                    "Яндекс 360", "Yandex 360", "Yandex Disk", "Autodesk Fusion 360",
                }.issubset(result["false_products"]))

    def test_keyword_misses_antivirus_products(self):
        """Flag missing antivirus names, including the Symantec manager."""
        query = {"field": "software", "pattern": "(antivirus)", "matched": True}
        result = check(query, True)
        self.assertFalse(result["passed"])
        self.assertIn("Symantec Endpoint Protection Manager", result["missed_products"])
        self.assertIn("Emsisoft Anti-Malware", result["missed_products"])

    def test_invalid_arguments(self):
        """Reject a wrong match flag, invalid regex syntax, and missing grouping."""
        for pattern, matched in (
            ("(antivirus)", False),
            ("(antivirus)", "true"),
            ("(?q:antivirus)", True),
            ("(antivirus", True),
            ("antivirus", True),
        ):
            with self.subTest(pattern=pattern, matched=matched):
                query = {"field": "software", "pattern": pattern, "matched": matched}
                result = check(query, True)
                self.assertFalse(result["passed"])
                self.assertTrue(result["errors"])


if __name__ == "__main__":
    unittest.main()
