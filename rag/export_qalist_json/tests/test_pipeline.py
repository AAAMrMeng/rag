from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from export_qalist_json.models import ImageAsset, RawCase
from export_qalist_json.llm_client import LLMJSONError
from export_qalist_json.pipeline import ExportConfig, QalistExporter
from export_qalist_json.validation import validate_and_resolve


class FakeClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.clean_calls = 0
        self.image_calls = 0
        self.messages: list[list[dict[str, Any]]] = []

    def describe_image(self, image_path: Path, mime_type: str, system: str, prompt: str) -> str:
        self.image_calls += 1
        self.asserted_system = system
        return "截图显示命令执行成功。"

    def complete_json(self, messages: list[dict[str, Any]], schema: dict[str, Any]):
        self.clean_calls += 1
        self.messages.append(messages)
        response = self.responses.pop(0)
        return response, json.dumps(response, ensure_ascii=False)


class RepairingFakeClient(FakeClient):
    def complete_json(self, messages: list[dict[str, Any]], schema: dict[str, Any]):
        self.clean_calls += 1
        self.messages.append(messages)
        if self.clean_calls == 1:
            raise LLMJSONError("not-json", "模型响应中没有 JSON")
        response = self.responses.pop(0)
        return response, json.dumps(response, ensure_ascii=False)


class PipelineTests(unittest.TestCase):
    def _config(self, root: Path) -> ExportConfig:
        source = root / "input.xlsx"
        source.write_bytes(b"source fingerprint")
        return ExportConfig(
            input_path=source,
            output_path=root / "cleaned.json",
            checkpoint_path=root / "resume.json",
            image_dir=root / "images",
            model="text-model",
            vision_model="vision-model",
        )

    def test_image_is_described_assigned_and_resume_skips_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            image_path = root / "images" / "diagram.png"
            image_path.parent.mkdir()
            image_path.write_bytes(b"image")
            image = ImageAsset(
                image_id="img_001",
                path=image_path,
                mime_type="image/png",
                sha256="digest",
                source_header="问题描述",
                source_cell="C2",
            )
            case = RawCase(
                case_uid="QA_r2_2",
                sheet="QA",
                row_start=2,
                row_end=2,
                fields={"问题描述": ['<示意图 image_id="img_001"/>'], "回复内容": ["操作成功"]},
                images=[image],
            )
            response = {
                "qa_pairs": [
                    {
                        "question": [{"type": "image_ref", "image_ref": "img_001"}],
                        "answer": [{"type": "text", "text": "操作成功。"}],
                    }
                ]
            }
            first_client = FakeClient([response])

            payload = QalistExporter(config, first_client).process_cases([case])

            self.assertEqual(first_client.image_calls, 1)
            self.assertEqual(first_client.clean_calls, 1)
            self.assertEqual(
                payload["cases"][0]["qa_pairs"][0]["question"][0],
                {"type": "image", "image": "images/diagram.png"},
            )
            self.assertEqual(first_client.messages[0][0]["role"], "system")
            self.assertIn("资深技术知识库编辑", first_client.messages[0][0]["content"])
            self.assertIn("<示意图概要", first_client.messages[0][1]["content"])

            resumed_client = FakeClient([])
            resumed = QalistExporter(config, resumed_client).process_cases([case])
            self.assertEqual(resumed_client.image_calls, 0)
            self.assertEqual(resumed_client.clean_calls, 0)
            self.assertEqual(resumed["cases"], payload["cases"])

            try:
                import jsonschema
            except ImportError:
                pass
            else:
                schema = json.loads(
                    (Path(__file__).parents[1] / "schema.json").read_text(encoding="utf-8")
                )
                written = json.loads(config.output_path.read_text(encoding="utf-8"))
                jsonschema.validate(written, schema)

    def test_empty_pairs_discards_case(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            case = RawCase("QA_r2_2", "QA", 2, 2, {"状态": ["待回复"]})
            payload = QalistExporter(config, FakeClient([{"qa_pairs": []}])).process_cases([case])
            self.assertEqual(payload["cases"], [])
            self.assertEqual(payload["run_summary"]["discarded"], 1)

    def test_invalid_json_gets_semantic_repair_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            case = RawCase(
                "QA_r2_2",
                "QA",
                2,
                2,
                {"问题描述": ["问题"], "回复内容": ["回答"]},
            )
            valid = {
                "qa_pairs": [
                    {
                        "question": [{"type": "text", "text": "问题？"}],
                        "answer": [{"type": "text", "text": "回答。"}],
                    }
                ]
            }
            client = RepairingFakeClient([valid])
            payload = QalistExporter(config, client).process_cases([case])
            self.assertEqual(client.clean_calls, 2)
            self.assertEqual(len(payload["cases"]), 1)
            self.assertEqual(client.messages[1][-1]["role"], "user")
            self.assertIn("结构校验", client.messages[1][-1]["content"])

    def test_missing_image_reference_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "image.png"
            path.write_bytes(b"image")
            image = ImageAsset("img_001", path, "image/png", "digest", "问题描述", "C2")
            response = {
                "qa_pairs": [
                    {
                        "question": [{"type": "text", "text": "问题？"}],
                        "answer": [{"type": "text", "text": "回答。"}],
                    }
                ]
            }
            pairs, errors = validate_and_resolve(response, [image], root / "out.json")
            self.assertIsNone(pairs)
            self.assertTrue(any("未被分配" in error for error in errors))

    def test_case_with_image_can_still_be_discarded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "image.png"
            path.write_bytes(b"image")
            image = ImageAsset("img_001", path, "image/png", "digest", "问题描述", "C2")
            pairs, errors = validate_and_resolve(
                {"qa_pairs": []}, [image], root / "out.json"
            )
            self.assertEqual(pairs, [])
            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
