"""Offline contract tests for the benchmark's provider adapters."""

import json
import os
import unittest
from unittest.mock import patch

import providers


EXPECTED_MODELS = {
    "openai": {"gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"},
    "anthropic": {
        "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2",
    },
    "hf": {
        "Qwen/Qwen3.5-397B-A17B:deepinfra", "Qwen/Qwen3.8-2.4T-A95B:modal",
        "openai/gpt-oss-120b:deepinfra", "deepseek-ai/DeepSeek-V3.2:deepinfra",
    },
}
QUESTIONS = {
    False: "Найди все рабочие станции без антивируса.",
    True: "Найди все рабочие станции с антивирусом.",
}
ARGS = {"field": "software", "pattern": "(Sample Product)", "matched": True}
CALL = {"function": {"name": "search", "arguments": ARGS}}
PRIVATE_TEXT = "synthetic freeform and reasoning fixture"
FAKE_KEY = "synthetic-test-credential"


class ProviderTests(unittest.TestCase):
    """Checks request presets and response normalization with no network traffic."""

    def test_cloud_catalog_and_env_names(self):
        self.assertEqual({key: set(value) for key, value in providers.CLOUD.items()}, EXPECTED_MODELS)
        self.assertEqual(
            providers.KEYS,
            {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "hf": "HF_API_KEY"},
        )

    def test_payloads_keep_questions_and_tool_definition(self):
        models = {**EXPECTED_MODELS, "ollama": {"qwen3:0.6b", "gpt-oss:20b"}}
        for provider, tags in models.items():
            for model in sorted(tags):
                for target, question in QUESTIONS.items():
                    with self.subTest(provider=provider, model=model, target=target):
                        body = providers.payload(provider, model, target)
                        self.assertEqual(body["model"], model)
                        messages = body["input"] if provider == "openai" else body["messages"]
                        self.assertEqual(messages[-1], {"role": "user", "content": question})
                        self.assertEqual(len(body["tools"]), 1)
                        tool = body["tools"][0]
                        tool = tool.get("function", tool)
                        self.assertEqual(tool["name"], "search")
                        self.assertTrue(tool["description"].isascii())
                        schema = tool.get("input_schema", tool.get("parameters"))
                        self.assertEqual(set(schema["properties"]), set(ARGS))
                        self.assertEqual(set(schema["required"]), set(ARGS))
                        serialized = json.dumps(body, ensure_ascii=False)
                        for marker in (*providers.KEYS.values(), FAKE_KEY, "inventory.json",
                                       "av_probes.json", "gold.json", "inv-8999"):
                            self.assertNotIn(marker, serialized)
                        self.assertNotIn("cards", body)
                        self.assertNotIn("inventory", body)

    def test_reasoning_presets(self):
        for model in EXPECTED_MODELS["openai"]:
            body = providers.payload("openai", model, True)
            self.assertEqual(body["reasoning"]["effort"], "medium")
            self.assertFalse(body["store"])
        for model in EXPECTED_MODELS["anthropic"]:
            body = providers.payload("anthropic", model, True)
            self.assertEqual(body["thinking"]["type"], "adaptive")
            self.assertEqual(body["output_config"]["effort"], "medium")
        for model in EXPECTED_MODELS["hf"]:
            body = providers.payload("hf", model, True)
            self.assertFalse(body["stream"])
            self.assertEqual(body["temperature"], 0)
            if model.startswith(("openai/", "Qwen/Qwen3.8-")):
                self.assertEqual(body["reasoning_effort"], "medium")
            else:
                self.assertEqual(body["reasoning"], {"enabled": True, "exclude": False})
            if not model.startswith("Qwen/Qwen3.8-"):
                self.assertEqual(body["seed"], 42)
            else:
                self.assertNotIn("seed", body)
        self.assertIs(providers.payload("ollama", "qwen3:0.6b", True)["think"], True)
        self.assertEqual(providers.payload("ollama", "gpt-oss:20b", True)["think"], "medium")

    def test_send_normalizes_tools_and_redacts_model_text(self):
        messages = {"content": PRIVATE_TEXT, "thinking": PRIVATE_TEXT, "tool_calls": [CALL]}
        responses = {
            "ollama": {"model": "qwen3:0.6b", "done_reason": "stop", "message": messages},
            "openai": {
                "status": "completed",
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": PRIVATE_TEXT}]},
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": PRIVATE_TEXT}]},
                    {"type": "function_call", "name": "search", "arguments": json.dumps(ARGS)},
                ],
            },
            "anthropic": {
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": PRIVATE_TEXT},
                    {"type": "thinking", "thinking": PRIVATE_TEXT, "signature": PRIVATE_TEXT},
                    {"type": "tool_use", "name": "search", "input": ARGS},
                ],
            },
            "hf": {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": PRIVATE_TEXT, "reasoning_content": PRIVATE_TEXT,
                        "tool_calls": [{"function": {"name": "search", "arguments": json.dumps(ARGS)}}],
                    },
                }],
            },
        }
        for provider, raw in responses.items():
            with self.subTest(provider=provider):
                model = min(EXPECTED_MODELS.get(provider, {"qwen3:0.6b"}))
                body = providers.payload(provider, model, True)
                normalized = self.mock_send(provider, body, raw)
                self.assertEqual(normalized["done_reason"], "stop")
                self.assertTrue(normalized["message"]["thinking"])
                self.assertEqual(normalized["message"]["tool_calls"], [CALL])
                self.assertNotIn(PRIVATE_TEXT, json.dumps(normalized))
                self.assertNotIn(FAKE_KEY, json.dumps(normalized))

    def mock_send(self, provider, body, raw):
        """provider is the adapter name, body its request dict, raw a fixture dict.

        Returns the normalized response dict after running send with fake connections.
        """
        paths = {
            "ollama": ("127.0.0.1:11434", "/api/chat"),
            "openai": ("api.openai.com", "/v1/responses"),
            "anthropic": ("api.anthropic.com", "/v1/messages"),
            "hf": ("router.huggingface.co", "/v1/chat/completions"),
        }
        host, path = paths[provider]
        with patch.dict(os.environ, dict.fromkeys(providers.KEYS.values(), FAKE_KEY), clear=True), \
             patch.object(providers.http.client, "HTTPConnection") as http, \
             patch.object(providers.http.client, "HTTPSConnection") as https:
            active, inactive = (http, https) if provider == "ollama" else (https, http)
            connection = active.return_value
            reply = connection.getresponse.return_value.__enter__.return_value
            reply.status = 200
            reply.read.return_value = json.dumps(raw).encode()
            normalized = providers.send(provider, body)
            self.assertEqual(active.call_count, 1)
            self.assertEqual(active.call_args.args, (host,))
            inactive.assert_not_called()
            connection.request.assert_called_once()
            call = connection.request.call_args
            self.assertEqual(call.args, ("POST", path))
            self.assertEqual(json.loads(call.kwargs["body"]), body)
            self.assertNotIn(FAKE_KEY.encode(), call.kwargs["body"])
            headers = call.kwargs["headers"]
            if provider == "anthropic":
                self.assertEqual(headers["x-api-key"], FAKE_KEY)
            elif provider == "ollama":
                self.assertNotIn(FAKE_KEY, repr(headers))
            else:
                self.assertEqual(headers["Authorization"], f"Bearer {FAKE_KEY}")
            connection.close.assert_called_once()
        return normalized

    def test_discovery_uses_local_catalog_and_filters_remote_models(self):
        raw = {"models": [
            {"model": "local:latest", "details": {"format": "gguf"}, "size": 42},
            {"name": "second:latest", "size": 17},
            {"model": "fake:cloud"},
            {"model": "alias:latest", "remote_host": "example.invalid"},
            {"model": "unavailable:latest", "size": 0},
        ]}
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(providers.http.client, "HTTPConnection") as http, \
             patch.object(providers.http.client, "HTTPSConnection") as https:
            connection = http.return_value
            reply = connection.getresponse.return_value.__enter__.return_value
            reply.status = 200
            reply.read.return_value = json.dumps(raw).encode()
            self.assertEqual(providers.discover(), [
                {"model": "local:latest", "details": {"format": "gguf"}},
                {"model": "second:latest", "details": {}},
            ])
            self.assertEqual(http.call_args.args, ("127.0.0.1:11434",))
            https.assert_not_called()
            connection.request.assert_called_once_with("GET", "/api/tags", body=None, headers={})

    def test_missing_key_fails_before_transport(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(providers.http.client, "HTTPConnection") as http, \
             patch.object(providers.http.client, "HTTPSConnection") as https:
            for provider, key in providers.KEYS.items():
                with self.subTest(provider=provider), self.assertRaisesRegex(RuntimeError, key):
                    providers.send(provider, {})
            http.assert_not_called()
            https.assert_not_called()


if __name__ == "__main__":
    unittest.main()
