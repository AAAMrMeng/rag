import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_evaluation.cli import _json_object, _ragas_from_args, build_parser
from rag_evaluation.ragas_backend import (
    RagasConfig,
    RagasEvaluator,
    _llm_factory_options,
)
from rag_evaluation.reasoning import (
    ReasoningConfigurationError,
    resolve_reasoning_policy,
)


class ReasoningPolicyTests(unittest.TestCase):
    def test_passthrough_adds_no_request_fields(self):
        resolution = resolve_reasoning_policy(
            profile="passthrough", mode="default"
        )
        self.assertEqual(resolution.request_patch, {})
        self.assertEqual(resolution.factory_options(), {})

    def test_openai_uses_native_reasoning_effort(self):
        disabled = resolve_reasoning_policy(profile="openai", mode="off")
        high = resolve_reasoning_policy(profile="openai", mode="high")
        self.assertEqual(disabled.factory_options(), {"reasoning_effort": "none"})
        self.assertEqual(high.factory_options(), {"reasoning_effort": "high"})

    def test_dashscope_uses_extra_body(self):
        disabled = resolve_reasoning_policy(profile="dashscope", mode="off")
        budgeted = resolve_reasoning_policy(
            profile="dashscope", mode="on", thinking_budget=8192
        )
        graded = resolve_reasoning_policy(profile="dashscope", mode="xhigh")
        self.assertEqual(
            disabled.factory_options(), {"extra_body": {"enable_thinking": False}}
        )
        self.assertEqual(
            budgeted.factory_options(),
            {"extra_body": {"enable_thinking": True, "thinking_budget": 8192}},
        )
        self.assertEqual(
            graded.factory_options(),
            {"extra_body": {"reasoning_effort": "xhigh"}},
        )

    def test_volcengine_uses_nested_thinking_control(self):
        resolution = resolve_reasoning_policy(profile="volcengine", mode="off")
        self.assertEqual(
            resolution.factory_options(),
            {"extra_body": {"thinking": {"type": "disabled"}}},
        )

    def test_deepseek_combines_native_effort_and_extra_body_toggle(self):
        disabled = resolve_reasoning_policy(profile="deepseek", mode="off")
        maximum = resolve_reasoning_policy(profile="deepseek", mode="max")
        self.assertEqual(
            disabled.factory_options(),
            {"extra_body": {"thinking": {"type": "disabled"}}},
        )
        self.assertEqual(
            maximum.factory_options(),
            {
                "reasoning_effort": "max",
                "extra_body": {"thinking": {"type": "enabled"}},
            },
        )

    def test_custom_body_is_copied_and_sent_through_extra_body(self):
        source = {"vendor_reasoning": {"level": "fast"}}
        resolution = resolve_reasoning_policy(
            profile="custom", mode="low", extra_body=source
        )
        source["vendor_reasoning"]["level"] = "slow"
        self.assertEqual(
            resolution.factory_options(),
            {"extra_body": {"vendor_reasoning": {"level": "fast"}}},
        )

    def test_invalid_or_ambiguous_combinations_fail_before_requests(self):
        cases = (
            {"profile": "passthrough", "mode": "off"},
            {"profile": "openai", "mode": "max"},
            {"profile": "openai", "mode": "low", "thinking_budget": 10},
            {"profile": "dashscope", "mode": "default", "thinking_budget": 10},
            {"profile": "dashscope", "mode": "off", "thinking_budget": 10},
            {"profile": "volcengine", "mode": "medium"},
            {"profile": "deepseek", "mode": "medium"},
            {"profile": "deepseek", "mode": "on", "thinking_budget": 10},
            {"profile": "custom", "mode": "default", "extra_body": {}},
        )
        for case in cases:
            with self.subTest(case=case), self.assertRaises(
                ReasoningConfigurationError
            ):
                resolve_reasoning_policy(**case)

    def test_custom_body_cannot_override_core_fields_or_store_credentials(self):
        for body in (
            {"messages": []},
            {"temperature": 1},
            {"vendor": {"api_key": "secret"}},
        ):
            with self.subTest(body=body), self.assertRaises(
                ReasoningConfigurationError
            ):
                resolve_reasoning_policy(
                    profile="custom", mode="default", extra_body=body
                )

    def test_factory_options_combine_reasoning_and_optional_prompt(self):
        config = RagasConfig(
            base_url="https://example.test/v1",
            model="judge",
            embedding_base_url="https://embedding.example.test/v1",
            embedding_model="embedding",
            reasoning_profile="dashscope",
            reasoning_mode="off",
            concise_prompt=False,
        )
        options = _llm_factory_options(config)
        self.assertNotIn("system_prompt", options)
        self.assertEqual(options["extra_body"], {"enable_thinking": False})
        self.assertEqual(options["max_tokens"], 4096)

    def test_manifest_records_resolved_policy_without_raw_custom_config(self):
        config = RagasConfig(
            base_url="https://example.test/v1",
            model="judge",
            embedding_base_url="https://embedding.example.test/v1",
            embedding_model="embedding",
            reasoning_profile="custom",
            reasoning_mode="off",
            llm_extra_body={"thinking": {"type": "disabled"}},
        )
        with patch("rag_evaluation.ragas_backend.metadata.version", return_value="0.4.3"):
            manifest = RagasEvaluator(config).manifest()
        self.assertNotIn("llm_extra_body", manifest)
        self.assertEqual(manifest["reasoning_profile"], "custom")
        self.assertEqual(manifest["reasoning_mode"], "off")
        self.assertEqual(
            manifest["resolved_request_patch"],
            {"thinking": {"type": "disabled"}},
        )


class ReasoningCliTests(unittest.TestCase):
    def test_evaluate_parser_accepts_reasoning_controls(self):
        args = build_parser().parse_args(
            [
                "evaluate",
                "--source-run",
                "source",
                "--output-dir",
                "output",
                "--ragas-llm-profile",
                "dashscope",
                "--ragas-reasoning-mode",
                "on",
                "--ragas-thinking-budget",
                "8192",
                "--no-ragas-concise-prompt",
            ]
        )
        self.assertEqual(args.ragas_llm_profile, "dashscope")
        self.assertEqual(args.ragas_reasoning_mode, "on")
        self.assertEqual(args.ragas_thinking_budget, 8192)
        self.assertFalse(args.ragas_concise_prompt)

    def test_extra_body_accepts_inline_json_and_file(self):
        expected = {"thinking": {"type": "disabled"}}
        self.assertEqual(_json_object(json.dumps(expected)), expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "extra.json"
            path.write_text(json.dumps(expected), encoding="utf-8")
            self.assertEqual(_json_object(f"@{path}"), expected)

    def test_extra_body_rejects_non_object(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            _json_object("[]")

    def test_deepseek_profile_defaults_to_official_base_url(self):
        with patch.dict(
            os.environ, {"DEEPSEEK_API_KEY": "deepseek-test-key"}, clear=True
        ):
            args = build_parser().parse_args(
                [
                    "evaluate",
                    "--source-run",
                    "source",
                    "--output-dir",
                    "output",
                    "--ragas-llm-profile",
                    "deepseek",
                    "--ragas-llm-model",
                    "deepseek-v4-pro",
                    "--ragas-embedding-base-url",
                    "http://localhost:8000/v1",
                    "--ragas-embedding-model",
                    "embedding",
                ]
            )
            with patch(
                "rag_evaluation.cli.RagasEvaluator",
                side_effect=lambda config: config,
            ):
                config = _ragas_from_args(args)
        self.assertEqual(config.base_url, "https://api.deepseek.com")
        self.assertEqual(config.api_key, "deepseek-test-key")
        self.assertEqual(config.reasoning_profile, "deepseek")


if __name__ == "__main__":
    unittest.main()
