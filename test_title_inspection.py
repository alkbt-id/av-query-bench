"""Regression coverage for recoverable software pattern checks."""

import unittest

from pipeline_engine import Engine, PipelineError


class TitleInspectionTests(unittest.TestCase):
    def test_recover_after_inspecting_individual_titles(self):
        cards = [
            dict(id='1', name='one', user='user', hardware=[], software=['Target AV']),
            dict(id='2', name='two', user='user', hardware=[], software=['Other AV']),
        ]
        for test in ('contains', 'matches'):
            with self.subTest(test=test):
                engine = Engine(cards, array_mode=True, require_title_inspection=True)
                action = dict(op='query', steps=[
                    dict(op='filter', field='software', test=test, value='Target'),
                ])
                engine.execute(dict(op='inspect', dataset='all', fields=['software']))
                with self.assertRaises(PipelineError) as caught:
                    engine.execute(action)
                self.assertEqual(list(engine.schemas), ['all'])
                feedback = engine.error_result(action, caught.exception)['error']
                self.assertIn('miss relevant products or match unrelated ones', feedback)
                self.assertIn('distinct', feedback)
                self.assertTrue(feedback.endswith('and retry the filter.'))

                dataset = engine.execute(dict(op='query', steps=[
                    dict(op='distinct', fields=['software']),
                ]))['dataset']
                engine.execute(dict(op='inspect', dataset=dataset, offset=2, fields=['software']))
                with self.assertRaises(PipelineError):
                    engine.execute(action)
                page = engine.execute(dict(op='inspect', dataset=dataset, fields=['software']))
                self.assertEqual(page['rows'][0], {'software': 'Target AV'})
                result = engine.execute(action)
                self.assertEqual(result['dataset'], 'd2')
                self.assertEqual(result['count'], 1)

    def test_default_allows_filter_before_inspection(self):
        cards = [dict(id='1', name='one', user='user', hardware=[], software=['Target AV'])]
        engine = Engine(cards, array_mode=True)
        self.assertEqual(engine.execute(dict(op='query', steps=[
            dict(op='filter', field='software', test='contains', value='Target'),
        ]))['count'], 1)


if __name__ == '__main__':
    unittest.main()
