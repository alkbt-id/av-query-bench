"""Offline routing checks for compact trial series."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import compact_guidance
import compact_trial as trial
import guided_trial


class CompactTrialTest(unittest.TestCase):
    def test_corrective_cli_uses_guided_prompts_and_manifest(self):
        for main, script in ((trial.main, 'compact_trial.py'),
                             (guided_trial.main, 'guided_trial.py')):
            with self.subTest(script=script), TemporaryDirectory() as temp:
                with (
                    patch.object(sys, 'argv', [script, '27', '--series', 'compact-05']),
                    patch.object(trial.local.local, 'OUT', Path(temp) / 'base'),
                    patch.object(trial.local, 'prepare',
                                 return_value=({'models': [{'details': {}}]}, [], {}, {})),
                    patch.object(trial.local, 'read', return_value={}),
                    patch.object(trial, 'verify_or_store') as store,
                ):
                    main()
                snapshots = {call.args[0].stem: call.args[1] for call in store.call_args_list}
                self.assertIs(snapshots['manifest']['corrective'], True)
                for target in (0, 1):
                    for prefix in ('prompt-', 'execution-prompt-'):
                        body = snapshots[f'{prefix}{target}']
                        self.assertIn(compact_guidance.RULE, body['messages'][0]['content'])

    def test_corrective_runner_flag_is_exclusive(self):
        for route in ('27', 'haiku', '80'):
            for series in ('compact-04', 'compact-05'):
                with self.subTest(route=route, series=series), TemporaryDirectory() as temp:
                    runner = Mock(return_value={'status': 'complete', 'reserved_or_spent_usd': 0})
                    native_runner = Mock(return_value='complete')
                    with (
                        patch.object(trial.local, 'prepare',
                                     return_value=({'models': [{'details': {}}]}, [], {}, {})),
                        patch.object(trial.local, 'read', return_value={}),
                        patch.object(trial, 'request', return_value={}),
                        patch.object(trial, 'verify_or_store'),
                        patch.object(trial, 'approvals', return_value={False: 'plan', True: 'plan'}),
                        patch.object(trial.local.local, 'run_task', runner),
                        patch.object(trial.local.local, 'report'),
                        patch.object(trial.local.local.providers, 'discover',
                                     return_value=[{'model': trial.local.MODEL}]),
                        patch.object(trial.native, 'run_task', native_runner),
                        patch.object(trial.os, 'getenv', return_value='offline-test'),
                        patch.object(trial.router, 'credentials'),
                        patch.object(trial.transfer, 'job_limit', return_value=.5),
                    ):
                        trial.run(route, series, Path(temp), True, ('hash0', 'hash1'))
                    called_runner = native_runner if route == 'haiku' else runner
                    self.assertEqual(called_runner.call_count, 2)
                    for call in called_runner.call_args_list:
                        if series == 'compact-05':
                            self.assertIs(call.kwargs['corrective'], True)
                        else:
                            self.assertNotIn('corrective', call.kwargs)


if __name__ == '__main__':
    unittest.main()
