"""Offline compact-04 recovery replays through the OpenRouter wire adapter."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ollama_pipeline
import router_range
from router_trials import Continuation
from short_screen import stop_reason


CARDS = [
    dict(id='s1', name='One', user='alice', hardware=[], software=['Target AV']),
    dict(id='s2', name='Two', user='bob', hardware=[], software=['Other AV']),
]


def call(call_id, name, **arguments):
    """call_id and name are strings. arguments are named JSON tool inputs.
    Return one OpenRouter function-call dict with JSON-encoded arguments.
    """
    return dict(id=call_id, type='function',
                function=dict(name=name, arguments=json.dumps(arguments)))


def tool_results(wire):
    """wire (dict) is a request sent to OpenRouter. Return (call ID, decoded
    tool result dict) pairs in message order.
    """
    return [(msg['tool_call_id'], json.loads(msg['content']))
            for msg in wire['messages'] if msg['role'] == 'tool']


class CompactRecoveryReplayTests(unittest.TestCase):
    def replay(self, size, *turns):
        """size (int) selects the OpenRouter model in billions of parameters.
        turns are ordered callbacks accepting a wire request dict and returning
        a list of function-call dicts. Return the resulting task journal dict.
        """
        replies = iter(turns)

        def request(provider, wire):
            """provider (str) and wire (dict) identify a request. Return a scripted
            OpenRouter response dict with zero billed usage.
            """
            self.assertEqual(provider, 'openrouter')
            calls = next(replies)(wire)
            choice = dict(message=dict(tool_calls=calls, content=None),
                          finish_reason='tool_calls' if calls else 'stop')
            return dict(choices=[choice], usage=dict(cost=0))

        def payload(_model, target):
            """_model (str) is the already configured route. target (bool) selects
            the task with AV when true. Return a fresh OpenRouter request dict.
            """
            return router_range.request(target)

        globals_to_restore = ('SIZE', 'MODEL', 'ACTIVE', 'CONTEXT', 'PRICES', 'RESERVE', 'OUT')
        with tempfile.TemporaryDirectory() as folder, patch.multiple(
            router_range, **{key: getattr(router_range, key) for key in globals_to_restore}
        ), patch.object(router_range.providers, '_request', side_effect=request) as mocked:
            router_range.configure_size(size)
            session = Continuation(.5, "Inspect software titles, then filter.",
                                   whole_arrays=False, array_mode=True)
            task = ollama_pipeline.run_task(
                Path(folder) / 'task.json', router_range.MODEL, {}, True, CARDS,
                payload_factory=payload,
                session=session, corrective=True, screen=stop_reason,
            )
        self.assertEqual(task['status'], "done", task["events"])
        self.assertEqual(task['selected'], ['s1'])
        self.assertEqual(mocked.call_count, len(turns))
        return task

    def test_30b_parallel_errors_preserve_ids_and_allow_recovery(self):
        pattern = dict(op='filter', field='software', test='contains', value='Target')

        def first(_wire):
            """Ignore the OpenRouter request dict and return three malformed calls."""
            return [
                call('wrong-field', 'query', dataset='all',
                     steps=[dict(op='distinct', field='software')]),
                call('unknown-handle', 'inspect', dataset='d99', fields=['software']),
                call('premature-filter', 'query', dataset='all', steps=[pattern]),
            ]

        def distinct(wire):
            """Check errors in the OpenRouter request dict and return a distinct call."""
            results = tool_results(wire)
            self.assertEqual([key for key, _ in results],
                             ['wrong-field', 'unknown-handle', 'premature-filter'])
            self.assertIn('"fields": ["software"]', results[0][1]['error'])
            self.assertIn('d99', results[1][1]['error'])
            self.assertIn('all', results[1][1]['error'])
            self.assertIn('inspect individual software titles', results[2][1]['error'])
            return [call('titles', 'query', dataset='all',
                         steps=[dict(op='distinct', fields=['software'])])]

        def inspect(wire):
            """Use the title handle from the OpenRouter request dict and return an inspect call."""
            key, result = tool_results(wire)[-1]
            self.assertEqual(key, 'titles')
            return [call('inspect-titles', 'inspect', dataset=result['dataset'],
                         fields=['software'])]

        def query(wire):
            """Check the OpenRouter request dict and return a filter call."""
            key, result = tool_results(wire)[-1]
            self.assertEqual(key, 'inspect-titles')
            self.assertIn({'software': 'Target AV'}, result['rows'])
            return [call('filter', 'query', dataset='all', steps=[pattern])]

        def submit(wire):
            """Use the selection handle from the OpenRouter request dict and return a submit call."""
            key, result = tool_results(wire)[-1]
            self.assertEqual(key, 'filter')
            self.assertEqual(result['count'], 1)
            return [call('submit', 'submit', dataset=result['dataset'])]

        self.replay(30, first, distinct, inspect, query, submit)

    def test_80b_two_missing_calls_separated_by_success_allow_submission(self):
        reminder = dict(role='user', content=ollama_pipeline.NATIVE_CALL_REMINDER)

        def query(wire):
            """Check the OpenRouter request dict and return a filter call."""
            self.assertEqual(wire['messages'][-1], reminder)
            return [call('filter', 'query', dataset='all', steps=[
                dict(op='filter', field='software', test='in', value=['Target AV']),
            ])]

        def check_filter(wire):
            """Check the OpenRouter request dict and return the selection handle string."""
            key, result = tool_results(wire)[-1]
            self.assertEqual(key, 'filter')
            self.assertEqual(result['count'], 1)
            return result['dataset']

        def missing_again(wire):
            """Check the OpenRouter request dict and return an empty call list."""
            check_filter(wire)
            return []

        def submit(wire):
            """Use the selection handle from the OpenRouter request dict and return a submit call."""
            self.assertEqual(wire['messages'][-1], reminder)
            self.assertEqual(wire['messages'].count(reminder), 2)
            return [call('submit', 'submit', dataset=check_filter(wire))]

        def missing_first(_wire):
            """Ignore the OpenRouter request dict and return an empty call list."""
            return []

        task = self.replay(80, missing_first, query, missing_again, submit)
        self.assertEqual([e['turn'] for e in task['events'] if e['kind'] == 'request'],
                         [1, 2, 3, 4])
