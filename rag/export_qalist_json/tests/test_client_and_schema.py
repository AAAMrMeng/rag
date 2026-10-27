from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from export_qalist_json.llm_client import (
    ClientConfig,
    LLMHTTPError,
    LLMJSONError,
    OpenAICompatibleClient,
    UsageRecorder,
    extract_json_object,
    normalize_chat_endpoint,
    usage_context,
)


class ClientAndSchemaTests(unittest.TestCase):
    def test_endpoint_normalization(self) -> None:
        self.assertEqual(
            normalize_chat_endpoint("http://localhost:8000"),
            "http://localhost:8000/v1/chat/completions",
        )
        self.assertEqual(
            normalize_chat_endpoint("https://example.test/api/v1"),
            "https://example.test/api/v1/chat/completions",
        )

    def test_json_can_be_extracted_from_fence(self) -> None:
        self.assertEqual(
            extract_json_object('```json\n{"qa_pairs": []}\n```'),
            {"qa_pairs": []},
        )

    def test_schema_is_valid_json_schema(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is optional")
        schema_path = Path(__file__).parents[1] / "schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)

    def test_usage_records_successful_requests_and_context(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = UsageRecorder(Path(directory) / "requests.jsonl")
            client = OpenAICompatibleClient(ClientConfig(
                base_url="https://example.test", api_key="secret", model="test-model",
                usage_recorder=recorder, retries=0,
            ))
            response = {
                "id": "chatcmpl-test", "choices": [{
                    "message": {"content": "{}"}, "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 120, "completion_tokens": 90, "total_tokens": 210,
                    "completion_tokens_details": {"reasoning_tokens": 30, "text_tokens": 60},
                },
            }
            with patch("export_qalist_json.llm_client.request.urlopen", return_value=io.BytesIO(
                json.dumps(response).encode("utf-8")
            )):
                with usage_context(case_uid="case-1", stage="dimension_score"):
                    self.assertEqual(client.complete_json([], {})[0], {})
            records = [json.loads(line) for line in recorder.path.read_text().splitlines()]
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["case_uid"], "case-1")
            self.assertEqual(record["stage"], "dimension_score")
            self.assertEqual(record["input_tokens"], 120)
            self.assertEqual(record["output_tokens"], 90)
            self.assertEqual(record["reasoning_tokens"], 30)
            self.assertEqual(record["output_text_tokens"], 60)
            self.assertEqual(record["output_non_reasoning_tokens"], 60)
            self.assertEqual(record["raw_usage"], response["usage"])
            self.assertEqual(record["finish_reason"], "stop")
            self.assertEqual(recorder.summary()["stages"]["dimension_score"]["requests"], 1)

    def test_vision_request_records_finish_reason(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "image.png"
            image_path.write_bytes(b"image")
            recorder = UsageRecorder(Path(directory) / "vision.jsonl")
            client = OpenAICompatibleClient(ClientConfig(
                base_url="https://example.test", api_key="", model="vision-model",
                usage_recorder=recorder, usage_client_role="vision", retries=0,
            ))
            response = {"choices": [{
                "message": {"content": "图片概要"}, "finish_reason": "length",
            }]}
            with patch("export_qalist_json.llm_client.request.urlopen", return_value=io.BytesIO(
                json.dumps(response).encode("utf-8")
            )):
                with usage_context(case_uid="case-2", stage="image_summary"):
                    self.assertEqual(
                        client.describe_image(image_path, "image/png", "系统", "描述"), "图片概要"
                    )
            record = json.loads(recorder.path.read_text().splitlines()[0])
            self.assertEqual(record["client_role"], "vision")
            self.assertEqual(record["case_uid"], "case-2")
            self.assertEqual(record["stage"], "image_summary")
            self.assertEqual(record["finish_reason"], "length")

    def test_usage_records_response_format_fallback_and_missing_breakdown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = UsageRecorder(Path(directory) / "requests.jsonl")
            client = OpenAICompatibleClient(ClientConfig(
                base_url="https://example.test", api_key="", model="test-model",
                response_format="auto", usage_recorder=recorder, retries=0,
            ))
            rejection = HTTPError(
                "https://example.test", 400, "unsupported", {}, io.BytesIO(b"unsupported")
            )
            success = io.BytesIO(json.dumps({
                "choices": [{"message": {"content": "{}"}}],
                "usage": {
                    "prompt_tokens": 10, "completion_tokens": 8,
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            }).encode("utf-8"))
            with patch("export_qalist_json.llm_client.request.urlopen", side_effect=[
                rejection, success,
            ]):
                self.assertEqual(client.complete_json([], {})[0], {})
            records = [json.loads(line) for line in recorder.path.read_text().splitlines()]
            self.assertEqual([item["status"] for item in records], ["http_error", "success"])
            self.assertEqual([item["response_format"] for item in records], [
                "json_schema", "json_object",
            ])
            self.assertIsNone(records[0]["input_tokens"])
            self.assertIsNone(records[0]["finish_reason"])
            self.assertIsNone(records[1]["finish_reason"])
            self.assertIsNone(records[1]["output_text_tokens"])
            self.assertEqual(records[1]["output_non_reasoning_tokens"], 5)
            self.assertNotEqual(records[0]["call_id"], records[1]["call_id"])

    def test_usage_records_each_http_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = UsageRecorder(Path(directory) / "requests.jsonl")
            client = OpenAICompatibleClient(ClientConfig(
                base_url="https://example.test", api_key="", model="test-model",
                usage_recorder=recorder, retries=1, retry_base_delay=0,
            ))
            failure = HTTPError("https://example.test", 429, "busy", {}, io.BytesIO(b"busy"))
            success = io.BytesIO(json.dumps({
                "choices": [{"message": {"content": "ok"}}],
            }).encode("utf-8"))
            with patch("export_qalist_json.llm_client.request.urlopen", side_effect=[
                failure, success,
            ]), patch("export_qalist_json.llm_client.time.sleep"):
                self.assertEqual(client.complete([]), "ok")
            records = [json.loads(line) for line in recorder.path.read_text().splitlines()]
            self.assertEqual([item["request_attempt"] for item in records], [1, 2])
            self.assertEqual(records[0]["call_id"], records[1]["call_id"])
            self.assertIsNone(records[1]["raw_usage"])
            self.assertEqual(recorder.summary()["stages"]["total"]["requests"], 2)

    def test_usage_is_retained_when_model_content_fails_json_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = UsageRecorder(Path(directory) / "requests.jsonl")
            client = OpenAICompatibleClient(ClientConfig(
                base_url="https://example.test", api_key="", model="test-model",
                usage_recorder=recorder, retries=0,
            ))
            response = {
                "choices": [{"message": {"content": "not JSON"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            }
            with patch("export_qalist_json.llm_client.request.urlopen", return_value=io.BytesIO(
                json.dumps(response).encode("utf-8")
            )):
                with self.assertRaises(LLMJSONError):
                    client.complete_json([], {})
            record = json.loads(recorder.path.read_text().splitlines()[0])
            self.assertEqual(record["status"], "success")
            self.assertEqual((record["input_tokens"], record["output_tokens"]), (5, 2))

    def test_unwritable_usage_path_fails_before_http_request(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.jsonl"
            path.mkdir()
            client = OpenAICompatibleClient(ClientConfig(
                base_url="https://example.test", api_key="", model="test-model",
                usage_recorder=UsageRecorder(path), retries=0,
            ))
            with patch("export_qalist_json.llm_client.request.urlopen") as urlopen:
                with self.assertRaises(IsADirectoryError):
                    client.complete([])
            urlopen.assert_not_called()

    def test_log_write_failure_does_not_discard_successful_model_response(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = UsageRecorder(Path(directory) / "requests.jsonl")
            client = OpenAICompatibleClient(ClientConfig(
                base_url="https://example.test", api_key="", model="test-model",
                usage_recorder=recorder, retries=0,
            ))
            response = io.BytesIO(json.dumps({
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            }).encode("utf-8"))
            with (
                patch("export_qalist_json.llm_client.request.urlopen", return_value=response),
                patch.object(recorder, "record", side_effect=OSError("disk full")),
                self.assertLogs("export_qalist_json.llm_client", level="ERROR"),
            ):
                self.assertEqual(client.complete([]), "ok")
            self.assertEqual(recorder.summary()["write_failures"], 1)
            with patch("export_qalist_json.llm_client.request.urlopen") as urlopen:
                with self.assertRaisesRegex(OSError, "此前写入失败"):
                    client.complete([])
            urlopen.assert_not_called()

    def test_log_write_failure_preserves_model_http_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = UsageRecorder(Path(directory) / "requests.jsonl")
            client = OpenAICompatibleClient(ClientConfig(
                base_url="https://example.test", api_key="", model="test-model",
                usage_recorder=recorder, retries=0,
            ))
            failure = HTTPError("https://example.test", 503, "busy", {}, io.BytesIO(b"busy"))
            with (
                patch("export_qalist_json.llm_client.request.urlopen", side_effect=failure),
                patch.object(recorder, "record", side_effect=OSError("disk full")),
                self.assertLogs("export_qalist_json.llm_client", level="ERROR"),
            ):
                with self.assertRaises(LLMHTTPError) as raised:
                    client.complete([])
            self.assertEqual(raised.exception.status, 503)
            self.assertEqual(recorder.write_failures, 1)

    def test_log_failure_prevents_http_retry_after_transient_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            recorder = UsageRecorder(Path(directory) / "requests.jsonl")
            client = OpenAICompatibleClient(ClientConfig(
                base_url="https://example.test", api_key="", model="test-model",
                usage_recorder=recorder, retries=1, retry_base_delay=0,
            ))
            failure = HTTPError("https://example.test", 503, "busy", {}, io.BytesIO(b"busy"))
            with (
                patch("export_qalist_json.llm_client.request.urlopen", side_effect=[failure]) as urlopen,
                patch.object(recorder, "record", side_effect=OSError("disk full")),
                patch("export_qalist_json.llm_client.time.sleep"),
                self.assertLogs("export_qalist_json.llm_client", level="ERROR"),
            ):
                with self.assertRaises(LLMHTTPError) as raised:
                    client.complete([])
            self.assertEqual(urlopen.call_count, 1)
            self.assertEqual(raised.exception.status, 503)


if __name__ == "__main__":
    unittest.main()
