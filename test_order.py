"""Offline checks for sorting benchmark plans by total parameter count."""

import contextlib
import io
import os
import unittest
from unittest.mock import patch

import bench


HF_MODELS = [
    "openai/gpt-oss-120b:deepinfra",
    "Qwen/Qwen3.5-397B-A17B:deepinfra",
    "deepseek-ai/DeepSeek-V3.2:deepinfra",
    "Qwen/Qwen3.8-2.4T-A95B:modal",
]


class PlanOrderTest(unittest.TestCase):
    def test_orders_ollama_and_hf_together_without_dropping_tags(self):
        local_details = {
            "large:latest": {"parameter_size": "2.4T"},
            "small:latest": {"parameter_size": "7.6B"},
            "unknown:latest": {},
            "tiny:latest": {"parameter_size": "268.10M"},
            "qwen3.8:27b-mlx": {},
        }
        entries = [
            {"model": model, "details": details}
            for model, details in local_details.items()
        ]
        with (
            patch.dict(os.environ, {"HF_API_KEY": "test-key"}, clear=True),
            patch.object(bench, "discover", return_value=entries),
        ):
            jobs = bench.plan(["ollama", "hf"])

        self.assertCountEqual(
            jobs,
            [("ollama", model, details) for model, details in local_details.items()]
            + [("hf", model, {"parameter_size":size}) for model,size in
               zip(HF_MODELS,["117B","397B","671B","2.4T"])],
        )
        names = [model for _, model, _ in jobs]
        self.assertEqual(names[:6], ["tiny:latest", "small:latest", "qwen3.8:27b-mlx", *HF_MODELS[:3]])
        self.assertCountEqual(names[6:8], ["large:latest", HF_MODELS[3]])
        self.assertEqual(names[8:], ["unknown:latest"])

    def test_cloud_order_and_fresh_local_metadata(self):
        keys={name:"test-key" for name in bench.KEYS.values()}
        local=[{"model":"big:1b","details":{"parameter_count":12_000_000_000}},
               {"model":"small:8b","details":{"parameter_count":8_000_000_000}}]
        with patch.dict(os.environ,keys,clear=True),patch.object(bench,"discover",side_effect=[local,[]]):
            first=bench.plan(["ollama","hf","anthropic","openai"])
            second=bench.plan(["ollama","hf","anthropic","openai"])
        cloud=[*HF_MODELS,"gpt-6-luna","gpt-6.1-terra","gpt-6.2-sol","gpt-6.3-astra",
               "claude-haiku-5-5","claude-sonnet-5-5","claude-opus-5-5","claude-fable-5-2"]
        self.assertEqual([m for _,m,_ in first],["small:8b","big:1b",*cloud])
        self.assertEqual([m for _,m,_ in second],cloud)

    def test_hf_only_dry_run_keeps_model_order_without_discovering_ollama(self):
        with (
            patch.dict(os.environ, {"HF_API_KEY": "test-key"}, clear=True),
            patch.object(bench, "discover") as discover,
            patch.object(bench, "send") as send,
            patch.object(bench, "payload", return_value={}) as payload,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(bench.main(["--providers", "hf"]), 0)

        discover.assert_not_called()
        send.assert_not_called()
        self.assertEqual(
            [call.args for call in payload.call_args_list],
            [("hf", model, target) for model in HF_MODELS for target in (False, True)],
        )


if __name__ == "__main__":
    unittest.main()
