from __future__ import annotations

import unittest
from unittest.mock import patch

from export_qalist_json import cli, evaluation_cli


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
                    "--response-format", "json_object",
                ])
            config = exporter.call_args.args[0]
            self.assertEqual(result, 0)
            self.assertEqual(
                (config.temperature, config.max_tokens, config.response_format),
                (0.3, 6000, "json_object"),
            )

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
                    "--response-format", "json_schema",
                ])
            config = evaluator.call_args.args[0]
            self.assertEqual(result, 0)
            self.assertEqual(
                (config.temperature, config.max_tokens, config.response_format),
                (0.4, 5000, "json_schema"),
            )


if __name__ == "__main__":
    unittest.main()
