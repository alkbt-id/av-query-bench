"""Offline tests for benchmark execution and report generation."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.out = Path(temporary) / "report"
        self.discover = self.enterContext(
            patch.object(bench, "discover", return_value=[
                {"model": "qwen-test:latest", "details": {}},
            ])
        )
        self.send = self.enterContext(patch.object(bench, "send"))
        self.send.return_value = {
            "done_reason": "stop",
            "message": {
                "thinking": "present",
                "tool_calls": [{
                    "function": {
                        "name": "search",
                        "arguments": {
                            "field": "software",
                            "pattern": "(Windows Defender)",
                            "matched": True,
                        },
                    },
                }],
            },
        }

    def run_benchmark(self, environment, *, live=True):
        """Run one round with an isolated environment and capture console output.

        environment is a dict of string environment variables. live is a bool
        that enables the mocked request path. Returns the integer CLI status.
        """
        argv = ["--rounds", "1", "--out", str(self.out)]
        if live:
            argv.append("--live")
        with patch.dict(os.environ, environment, clear=True), contextlib.redirect_stdout(io.StringIO()):
            return bench.main(argv)

    def providers(self):
        """Return the provider names from mocked sends in call order."""
        return [call.args[0] for call in self.send.call_args_list]

    def assert_report(self):
        """Check the HTML and JSON artifacts and return the list of result rows."""
        self.assertTrue((self.out / "index.html").is_file())
        rows = json.loads((self.out / "results.json").read_text(encoding="utf-8"))
        self.assertIsInstance(rows, list)
        self.assertTrue(rows)
        return rows

    def test_dry_run_does_not_send(self):
        self.assertEqual(self.run_benchmark({"HF_API_KEY": "unused-test-value"}, live=False), 0)
        self.send.assert_not_called()

    def test_live_without_cloud_keys_only_calls_ollama(self):
        self.assertEqual(self.run_benchmark({}), 0)
        self.assertEqual(self.providers(), ["ollama", "ollama"])
        self.assert_report()

    def test_live_with_one_key_only_calls_that_cloud_provider(self):
        for key, provider in (
            ("OPENAI_API_KEY", "openai"),
            ("ANTHROPIC_API_KEY", "anthropic"),
            ("HF_API_KEY", "hf"),
        ):
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as temporary:
                self.out = Path(temporary) / "report"
                self.send.reset_mock()
                self.assertEqual(self.run_benchmark({key: "unused-test-value"}), 0)
                self.assertCountEqual(self.providers(), ["ollama"] * 2 + [provider] * 8)
                self.assert_report()

    def test_failure_does_not_prevent_other_models_or_report(self):
        failed = False

        def send(provider, body):
            """Simulate one provider failure, then return the replay response.

            provider is a provider-name string. body is a JSON request dict.
            Returns the normalized response dict on successful calls.
            """
            nonlocal failed
            if provider == "ollama" and not failed:
                failed = True
                raise RuntimeError("Synthetic Ollama failure")
            return self.send.return_value

        self.send.side_effect = send
        self.run_benchmark({"HF_API_KEY": "unused-test-value"})
        self.assertTrue(failed)
        self.assertEqual(self.providers().count("hf"), 8)
        self.assert_report()


if __name__ == "__main__":
    unittest.main()
