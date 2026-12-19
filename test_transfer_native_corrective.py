import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import transfer_native

CARDS = [{"id": "s1", "name": "Station One", "user": "alice",
          "software": ["Firefox"], "hardware": ["laptop"]}]


def response(provider, turn, name=None, args=None):
    """provider (str) selects the native format. turn (int) is a unique call ID.
    name (str or None) selects a tool, or a plain text reply when None.
    args (dict or None) is the tool input object. Return one native response dict.
    """
    call_id = str(turn)
    if provider == "anthropic":
        content = dict(type="text", text="continuing") if name is None else {
            "type": "tool_use", "name": name, "input": args, "id": call_id,
        }
        return dict(stop_reason="end_turn" if name is None else "tool_use", content=[content])
    output = dict(type="message", role="assistant", content=[]) if name is None else {
        "type": "function_call", "name": name, "arguments": json.dumps(args), "call_id": call_id,
    }
    return dict(status="completed", output=[output])


class CorrectiveReplayTest(unittest.TestCase):
    def run_script(self, provider, responses):
        """provider (str) selects the route, responses is an ordered sequence
        of native response dicts. Return the journal and ordered request dicts.
        """
        conversation_key = "messages" if provider == "anthropic" else "input"
        body = {"model": "mock-model", conversation_key: []}
        requests = []
        remaining = iter(responses)

        def exchange(route, request):
            """route (str) is the backend, request (dict) is the native body.
            Record the body and return the next synthetic provider response dict.
            """
            self.assertEqual(route, provider)
            requests.append(deepcopy(request))
            return next(remaining)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.json"
            with patch.object(transfer_native.providers, "_request", side_effect=exchange):
                status = transfer_native.run_task(
                    path, provider, True, body, execution=("Approved plan", "0" * 64, CARDS),
                    corrective=True,
                )
            task = json.loads(path.read_text())
        self.assertEqual(status, task["status"])
        return task, [request[conversation_key] for request in requests]

    def test_replay_corrects_missing_calls_and_premature_pattern(self):
        premature = {"dataset": "all", "steps": [
            {"op": "distinct", "fields": ["software"]},
            {"op": "filter", "field": "software", "test": "contains", "value": "Firefox"},
        ]}
        for provider in ("anthropic", "openai"):
            with self.subTest(provider=provider):
                task, requests = self.run_script(provider, [
                    response(provider, 1),
                    response(provider, 2, "query", premature),
                    response(provider, 3),
                    response(provider, 4, "submit", {"dataset": "all"}),
                ])
                self.assertEqual(task["status"], "done")
                self.assertEqual(task["selected"], ["s1"])
                for next_attempt in (1, 3):
                    self.assertIn("submit", requests[next_attempt][-1]["content"])
                tool_result = requests[2][-1]
                if provider == "anthropic":
                    tool_result = tool_result["content"][0]
                    self.assertTrue(tool_result["is_error"])
                    self.assertIn("inspect individual software titles", json.loads(tool_result["content"])["error"])
                else:
                    self.assertIn("inspect individual software titles", json.loads(tool_result["output"])["error"])
                self.assertEqual([e["turn"] for e in task["events"] if e["kind"] == "request"], [1, 2, 3, 4])

    def test_replay_missing_calls_exhaust_turns(self):
        with patch.object(transfer_native.pilot, "SCALE_TURNS", 3):
            task, requests = self.run_script("openai", [response("openai", n) for n in range(3)])
        self.assertEqual((task["status"], task["limit_reason"]), ("limit", "turns"))
        self.assertEqual(len(requests), 3)
