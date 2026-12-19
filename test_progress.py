"""Offline tests for non-interactive terminal progress."""

import contextlib
import io
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import bench
from check_query import reference


class ProgressTest(unittest.TestCase):
    def capture(self, responses, rounds=1):
        """Run two mocked Ollama models and capture non-TTY output.

        responses is a sequence of normalized response dicts or exceptions
        in call order. rounds is the integer number of question pairs per model.
        Returns the captured text, CLI exit status, and call count.
        """
        terminal = io.StringIO()
        self.assertFalse(terminal.isatty())
        models = [
            {"model": "qwen-one:test", "details": {}},
            {"model": "qwen-two:test", "details": {}},
        ]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {"HF_API_KEY": "synthetic-secret-for-progress"}, clear=True),
            patch.object(bench, "discover", return_value=models),
            patch.object(bench, "send", side_effect=responses) as send,
            contextlib.redirect_stdout(terminal),
            contextlib.redirect_stderr(terminal),
        ):
            status = bench.main([
                "--live", "--providers", "ollama", "--rounds", str(rounds),
                "--out", str(Path(folder) / "run"),
            ])
        output = terminal.getvalue()
        self.assertNotIn("synthetic-secret-for-progress", output)
        return output, status, send.call_count

    def test_each_model_reports_one_pass_and_duration(self):
        positives = reference()[3]
        alternatives = "|".join(re.escape(name) for name in sorted(positives))
        pattern = rf"(?:\A|\n)({alternatives})(?=\n|\Z)"
        response = {
            "done_reason": "stop",
            "message": {
                "thinking": "present",
                "tool_calls": [{
                    "function": {
                        "name": "search",
                        "arguments": {"field": "software", "pattern": pattern, "matched": False},
                    },
                }],
            },
        }
        output, status, calls = self.capture([response] * 4)
        self.assertEqual(status, 0)
        self.assertEqual(calls, 4)
        for model in ("qwen-one:test", "qwen-two:test"):
            lines=[line for line in output.splitlines() if model in line]
            self.assertEqual(len(lines),1)
            self.assertRegex(lines[0],r"Итог 1/2.*без 1/1.*с 0/1.*\d{2}:\d{2}")

    def test_api_error_marks_remaining_attempt_and_redacts_secret(self):
        error = RuntimeError("synthetic-secret-for-progress")
        output, status, calls = self.capture([error, error])
        self.assertEqual(status, 1)
        self.assertEqual(calls, 2)
        for model in ("qwen-one:test", "qwen-two:test"):
            self.assertRegex(output, rf"(?m)^.*{re.escape(model)}.*пропущено 1\b")

    def test_http_400_counts_as_failed_attempt_in_five_rounds(self):
        failure = RuntimeError("ollama HTTP 400.")
        output, status, calls = self.capture([failure, failure], rounds=5)
        self.assertEqual(status, 1)
        self.assertEqual(calls, 2)
        for model in ("qwen-one:test", "qwen-two:test"):
            self.assertRegex(output, rf"(?m)^.*{re.escape(model)}.*пропущено 9\b")
        self.assertIn("HTTP 400", output)


if __name__ == "__main__":
    unittest.main()
