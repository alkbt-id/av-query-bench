"""Offline checks for Ollama models that only support structured JSON output."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import bench
from common import MATCH_TOOL, QUESTIONS
import providers


class JsonFallbackTest(unittest.TestCase):
    def collect_with_rejections(self, rejected_first, *, valid_json=True):
        """Collect one round for one Ollama model with a mocked transport.

        rejected_first is a string, either "tools" or "think", selecting which
        unsupported option Ollama reports first. valid_json is a boolean
        selecting valid or malformed JSON content.

        Returns (rows, requests, queries). rows is a list of persisted result
        dicts in question order, requests is a list of request dicts in send
        order, and queries is a list of expected search dicts in question order.
        """
        errors = {
            "tools": providers.ToolsUnsupported("HTTP 400"),
            "think": providers.ThinkingUnsupported("HTTP 400"),
        }
        rejected_second = "think" if rejected_first == "tools" else "tools"
        requests = []
        queries = [
            {"field": "software", "pattern": "(Windows Defender)", "matched": target}
            for target in (False, True)
        ]

        def request(provider, body):
            """Receive a provider-name string and JSON request dict.

            Returns the raw Ollama response dict or raises an unsupported-option
            error for the first unsupported request option still present.
            """
            self.assertEqual(provider, "ollama")
            requests.append(deepcopy(body))
            for option in (rejected_first, rejected_second):
                if option in body:
                    raise errors[option]
            question = body["messages"][-1]["content"]
            content = json.dumps(queries[QUESTIONS.index(question)]) if valid_json else "{"
            return {"done_reason": "stop", "message": {"content": content}}

        with (
            TemporaryDirectory() as directory,
            patch.object(bench, "Progress"),
            patch.object(providers, "_request", side_effect=request),
        ):
            folder = Path(directory)
            rows = bench.collect([("ollama", "json-only:latest", {})], 1, folder)
            saved = json.loads((folder / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(rows, saved)
        return saved, requests, queries

    def test_falls_back_to_json_regardless_of_rejection_order(self):
        schema = MATCH_TOOL["function"]["parameters"]
        for rejected_first in ("tools", "think"):
            with self.subTest(rejected_first=rejected_first):
                rows, requests, queries = self.collect_with_rejections(rejected_first)

                self.assertEqual([row["protocol"] for row in rows], ["ok", "ok"])
                self.assertEqual([row["tool_mode"] for row in rows], ["json", "json"])
                self.assertEqual([row["query"] for row in rows], queries)
                self.assertEqual(
                    [body["messages"][-1]["content"] for body in requests],
                    [QUESTIONS[0], QUESTIONS[0], QUESTIONS[0], QUESTIONS[1]],
                )
                self.assertEqual(
                    [{"tools", "think"}.intersection(body) for body in requests],
                    [{"tools", "think"}, {"tools", "think"} - {rejected_first}, set(), set()],
                )
                self.assertEqual([body["format"] for body in requests[2:]], [schema, schema])

    def test_malformed_json_does_not_pass(self):
        rows, _, _ = self.collect_with_rejections("tools", valid_json=False)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["tool_mode"], "json")
            self.assertNotEqual(row["protocol"], "ok")
            self.assertFalse(row["passed"])


if __name__ == "__main__":
    unittest.main()
