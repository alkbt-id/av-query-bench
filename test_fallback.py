"""Offline integration checks for the Ollama reasoning fallback."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bench
import providers


class ReasoningFallbackTest(unittest.TestCase):
    def test_rejecting_think_retries_only_that_model_and_still_requires_tool(self):
        response = {
            "done_reason": "stop",
            "message": {
                "tool_calls": [{
                    "function": {
                        "name": "search",
                        "arguments": {
                            "field": "software",
                            "pattern": "Windows Defender",
                            "matched": True,
                        },
                    },
                }],
            },
        }
        with_thinking = deepcopy(response)
        with_thinking["message"]["thinking"] = "present"
        replies = iter([
            providers.ThinkingUnsupported("HTTP 400 · нет рассуждений"),
            response,
            {"done_reason": "stop", "message": {}},
            with_thinking,
            with_thinking,
        ])
        requests = []

        def send(provider, body):
            """Capture a provider-name string and JSON request dict.

            Returns the next normalized response dict or raises its exception.
            """
            requests.append((provider, deepcopy(body)))
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with (
            TemporaryDirectory() as folder,
            patch.object(bench, "Progress"),
            patch.object(bench, "send", side_effect=send),
        ):
            rows = bench.collect(
                [("ollama", "unsupported:latest", {}), ("ollama", "supported:latest", {})],
                1,
                Path(folder),
            )

        original = providers.payload("ollama", "unsupported:latest", False)
        retry = {key: value for key, value in original.items() if key != "think"}
        followup = providers.payload("ollama", "unsupported:latest", True)
        del followup["think"]
        self.assertIs(original["think"], True)
        self.assertEqual(requests, [
            ("ollama", original),
            ("ollama", retry),
            ("ollama", followup),
            ("ollama", providers.payload("ollama", "supported:latest", False)),
            ("ollama", providers.payload("ollama", "supported:latest", True)),
        ])
        self.assertIs(requests[3][1]["think"], True)
        self.assertIs(requests[4][1]["think"], True)
        self.assertEqual([row["reasoning_mode"] for row in rows[:2]], ["disabled", "disabled"])
        self.assertEqual(
            [row["protocol"] for row in rows],
            ["ok", "invalid_tool_call", "ok", "ok"],
        )

    def test_generic_bad_request_does_not_retry(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(bench, "Progress"),
            patch.object(bench, "send", side_effect=RuntimeError("HTTP 400")) as send,
        ):
            rows = bench.collect([("ollama", "model:latest", {})], 1, Path(folder))

        send.assert_called_once_with("ollama", providers.payload("ollama", "model:latest", False))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["protocol"], "api_error")
        self.assertEqual(rows[0]["error"], "HTTP 400")


if __name__ == "__main__":
    unittest.main()
