from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from export_qalist_json import cli, evaluation_cli
from export_qalist_json.llm_client import (
    DEFAULT_CLEANING_USAGE_LOG,
    DEFAULT_EVALUATION_USAGE_LOG,
)


class CLISettingsTests(unittest.TestCase):
    def test_cleaning_cli_passes_request_settings_to_checkpoint_config(self) -> None:
        with patch("export_qalist_json.cli.QalistExporter") as exporter:
            exporter.return_value.run.return_value = {"run_summary": {"failed": 0}}
            with patch("export_qalist_json.cli.logging.basicConfig"), patch(
                "export_qalist_json.cli.logging.info"
            ):
                result = cli.main([
                    "--base-url", "https://example.test/v1",
                    "--model", "cleaner",
                    "--temperature", "0.3",
                    "--max-tokens", "6000",
                    "--previous-max-tokens", "5000",
                    "--response-format", "json_object",
                    "--output", "different.cleaned.json",
                ])
            config = exporter.call_args.args[0]
            self.assertEqual(result, 0)
            self.assertEqual(
                (config.temperature, config.max_tokens, config.response_format),
                (0.3, 6000, "json_object"),
            )
            self.assertEqual(config.previous_max_tokens, 5000)
            text_client, vision_client = exporter.call_args.args[1:]
            self.assertIs(text_client.config.usage_recorder, vision_client.config.usage_recorder)
            self.assertEqual(text_client.config.usage_recorder.path, DEFAULT_CLEANING_USAGE_LOG)
            self.assertEqual(vision_client.config.usage_client_role, "vision")

    def test_evaluation_cli_passes_request_settings_to_checkpoint_config(self) -> None:
        with patch("export_qalist_json.evaluation_cli.QalistEvaluator") as evaluator:
            evaluator.return_value.run.return_value = {"summary": {"failed_cases": 0}}
            with patch("export_qalist_json.evaluation_cli.logging.basicConfig"), patch(
                "export_qalist_json.evaluation_cli.logging.info"
            ):
                result = evaluation_cli.main([
                    "--base-url", "https://example.test/v1",
                    "--model", "judge",
                    "--temperature", "0.4",
                    "--max-tokens", "5000",
                    "--previous-max-tokens", "4000",
                    "--response-format", "json_schema",
                    "--output", "different.evaluation.json",
                ])
            config = evaluator.call_args.args[0]
            self.assertEqual(result, 0)
            self.assertEqual(
                (config.temperature, config.max_tokens, config.response_format),
                (0.4, 5000, "json_schema"),
            )
            self.assertEqual(config.previous_max_tokens, 4000)
            text_client, vision_client = evaluator.call_args.args[1:]
            self.assertIs(text_client.config.usage_recorder, vision_client.config.usage_recorder)
            self.assertEqual(config.usage_log_path, DEFAULT_EVALUATION_USAGE_LOG)
            self.assertEqual(vision_client.config.usage_client_role, "vision")

    def test_default_usage_logs_are_separate_under_repository_root(self) -> None:
        root = Path(__file__).resolve().parents[3]
        self.assertEqual(
            DEFAULT_CLEANING_USAGE_LOG,
            root / "model_usage_logs" / "cleaning" / "requests.jsonl",
        )
        self.assertEqual(
            DEFAULT_EVALUATION_USAGE_LOG,
            root / "model_usage_logs" / "evaluation" / "requests.jsonl",
        )

    def test_usage_log_option_overrides_both_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            cleaning_log = base / "custom-cleaning.jsonl"
            evaluation_log = base / "custom-evaluation.jsonl"
            with patch("export_qalist_json.cli.QalistExporter") as exporter:
                exporter.return_value.run.return_value = {"run_summary": {"failed": 0}}
                with patch("export_qalist_json.cli.logging.info"):
                    self.assertEqual(cli.main([
                        "--base-url", "https://example.test/v1", "--model", "cleaner",
                        "--output", str(base / "cleaned.json"),
                        "--usage-log", str(cleaning_log),
                    ]), 0)
                self.assertEqual(
                    exporter.call_args.args[1].config.usage_recorder.path, cleaning_log,
                )
            with patch("export_qalist_json.evaluation_cli.QalistEvaluator") as evaluator:
                evaluator.return_value.run.return_value = {"summary": {"failed_cases": 0}}
                with patch("export_qalist_json.evaluation_cli.logging.info"):
                    self.assertEqual(evaluation_cli.main([
                        "--base-url", "https://example.test/v1", "--model", "judge",
                        "--output", str(base / "evaluation.json"),
                        "--usage-log", str(evaluation_log),
                    ]), 0)
                self.assertEqual(evaluator.call_args.args[0].usage_log_path, evaluation_log)

    def test_evaluation_usage_log_cannot_overwrite_inferred_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            source = base / "source.xlsx"
            cleaned = base / "cleaned.json"
            cleaned.write_text(json.dumps({
                "cases": [], "source_file": str(source),
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "用量日志不能与原始工作簿共用路径"):
                evaluation_cli.main([
                    "--input", str(cleaned), "--output", str(base / "eval.json"),
                    "--checkpoint", str(base / "resume.json"),
                    "--usage-log", str(source),
                    "--base-url", "https://example.test/v1", "--model", "judge",
                ])
            self.assertFalse(source.exists())

    def test_cleaning_cli_reports_usage_write_failures_in_exit_code(self) -> None:
        with patch("export_qalist_json.cli.QalistExporter") as exporter:
            def run() -> dict:
                exporter.call_args.args[1].config.usage_recorder.note_write_failure()
                return {"run_summary": {"failed": 0}}

            exporter.return_value.run.side_effect = run
            with patch("export_qalist_json.cli.logging.info"):
                result = cli.main([
                    "--base-url", "https://example.test/v1", "--model", "cleaner",
                ])
            self.assertEqual(result, 1)

    def test_evaluation_cli_reports_usage_write_failures_in_exit_code(self) -> None:
        with patch("export_qalist_json.evaluation_cli.QalistEvaluator") as evaluator:
            def run() -> dict:
                evaluator.call_args.args[1].config.usage_recorder.note_write_failure()
                return {"summary": {"failed_cases": 0}}

            evaluator.return_value.run.side_effect = run
            with patch("export_qalist_json.evaluation_cli.logging.info"):
                result = evaluation_cli.main([
                    "--base-url", "https://example.test/v1", "--model", "judge",
                ])
            self.assertEqual(result, 1)


if __name__ == "__main__":
    unittest.main()
