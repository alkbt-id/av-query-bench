"""Check that the scripted replay corrects a broad product filter."""

import unittest

from public_demo import replay


class PublicDemoTest(unittest.TestCase):
    def test_scripted_replay_checks_titles_and_submits_exact_product(self):
        cards = [
            dict(id='s1', name='One', user='u1', hardware=[], software=['Avast Free Antivirus']),
            dict(id='s2', name='Two', user='u2', hardware=[], software=['Avast Secure Browser']),
        ]
        result = replay(cards)
        self.assertIn('inspect individual software titles', result['initial_error'])
        self.assertEqual(result['titles_reviewed'], result['titles'])
        self.assertCountEqual(result['observed_matches'], [
            'Avast Free Antivirus', 'Avast Secure Browser',
        ])
        self.assertEqual(result['submitted'], 1)
