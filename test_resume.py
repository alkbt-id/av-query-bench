"""Offline tests for rate-limit backoff and resuming an HF benchmark."""

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import bench
from providers import RateLimited, payload
import resume_hf


class BackoffTest(unittest.TestCase):
    def setUp(self):
        self.send = self.enterContext(patch.object(bench, "send"))
        self.sleep = self.enterContext(patch.object(bench.time, "sleep"))
        self.enterContext(redirect_stdout(StringIO()))
        self.body = {"model": "test"}

    def test_recovers_after_429_and_honors_retry_after(self):
        response = {"done_reason": "stop"}
        self.send.side_effect = [RateLimited("HTTP 429", 75), response]
        self.assertIs(bench.send_with_backoff("hf", self.body), response)
        self.assertEqual(self.send.call_args_list, [call("hf", self.body)] * 2)
        self.sleep.assert_called_once_with(75)

    def test_repeated_429_has_bounded_attempts(self):
        self.send.side_effect = RateLimited("HTTP 429")
        with self.assertRaises(RateLimited):
            bench.send_with_backoff("hf", self.body)
        self.assertEqual(self.send.call_args_list, [call("hf", self.body)] * 5)
        self.assertEqual(self.sleep.call_args_list, [call(15), call(30), call(60), call(120)])

    def test_other_http_error_is_not_retried(self):
        self.send.side_effect = RuntimeError("HTTP 503")
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            bench.send_with_backoff("hf", self.body)
        self.send.assert_called_once_with("hf", self.body)
        self.sleep.assert_not_called()


class ResumeTest(unittest.TestCase):
    def test_preserves_saved_rows_and_retries_failed_attempt_then_resumes(self):
        model = "Qwen/Qwen3.5-397B-A17B:deepinfra"
        slots = [(number, target) for number in range(1, 6) for target in (False, True)]
        bodies = {target: payload("hf", model, target) for target in (False, True)}
        source_rows = [
            {
                "provider": "hf",
                "model": model,
                "round": number,
                "target": target,
                "details": {},
                "protocol": "ok" if index < 5 else "api_error",
            }
            for index, (number, target) in enumerate(slots[:6])
        ]
        config = {
            "mode": "live",
            "rounds": 5,
            "requests": [{"provider": "hf", "body": body} for body in bodies.values()],
        }
        response = {
            "done_reason": "stop",
            "message": {
                "thinking": "present",
                "tool_calls": [{
                    "function": {
                        "name": "search",
                        "arguments": {"field": "software", "pattern": "(Windows Defender)", "matched": True},
                    },
                }],
            },
        }
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {"HF_API_KEY": "fixture-only"}, clear=True),
            patch.object(resume_hf, "read_credentials") as read_credentials,
            patch.object(resume_hf, "send_with_backoff") as send,
            patch.object(resume_hf, "render"),
            redirect_stdout(StringIO()),
        ):
            source = Path(directory)
            original_path = source / "results.json"
            original = json.dumps(source_rows)
            original_path.write_text(original, encoding="utf-8")
            (source / "parameters.json").write_text(json.dumps(config), encoding="utf-8")
            path = source / "resume-Qwen3.5-397B-A17B" / "results.json"
            with patch.object(sys, "argv", ["resume_hf.py", directory, "--model", model, "--live"]):
                send.side_effect = [response, RuntimeError("HTTP 503")]
                self.assertEqual(resume_hf.main(), 1)
                self.assertEqual(send.call_args_list, [call("hf", bodies[True]), call("hf", bodies[False])])
                partial = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(partial[:5], source_rows[:5])
                self.assertEqual(len(partial), 6)
                self.assertEqual(partial[5]["protocol"], "ok")

                send.reset_mock()
                send.side_effect = None
                send.return_value = response
                self.assertEqual(resume_hf.main(), 0)
                self.assertEqual(send.call_args_list, [call("hf", bodies[target]) for _, target in slots[6:]])
                final = path.read_text(encoding="utf-8")
                rows = json.loads(final)
                self.assertEqual(rows[:6], partial)
                self.assertEqual([(row["round"], row["target"]) for row in rows], slots)
                self.assertEqual([row["protocol"] for row in rows], ["ok"] * 10)

                send.reset_mock()
                self.assertEqual(resume_hf.main(), 0)
                send.assert_not_called()
                self.assertEqual(path.read_text(encoding="utf-8"), final)
            self.assertEqual(original_path.read_text(encoding="utf-8"), original)
            read_credentials.assert_not_called()


if __name__ == "__main__":
    unittest.main()
