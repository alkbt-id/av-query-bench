"""Verify that HF tool completion passes the shared replay validator."""

import json
import unittest
from unittest.mock import patch

from common import validate_response
from providers import send


class HuggingFaceFinishTest(unittest.TestCase):
    def test_tool_calls_finish_is_accepted_for_replay(self):
        arguments = {"field": "software", "pattern": "(Antivirus)", "matched": True}
        raw = {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "reasoning_content": "Provider reasoning",
                    "tool_calls": [{
                        "function": {"name": "search", "arguments": json.dumps(arguments)},
                    }],
                },
            }],
        }
        with patch("providers._request", return_value=raw):
            normalized = send("hf", {})
        self.assertEqual(normalized["done_reason"], "stop")
        self.assertEqual(normalized["finish_detail"], "tool_calls")
        self.assertEqual(validate_response(normalized), "ok")
