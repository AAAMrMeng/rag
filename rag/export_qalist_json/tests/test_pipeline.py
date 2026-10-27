from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from export_qalist_json.models import ImageAsset, RawCase
from export_qalist_json.llm_client import ClientConfig, LLMJSONError, OpenAICompatibleClient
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
            coverage_audit=False,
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
            first_output_bytes = config.output_path.read_bytes()
            resumed = QalistExporter(config, resumed_client).process_cases([case])
            self.assertEqual(resumed_client.image_calls, 0)
            self.assertEqual(resumed_client.clean_calls, 0)
            self.assertEqual(resumed["cases"], payload["cases"])
            self.assertEqual(config.output_path.read_bytes(), first_output_bytes)

            changed_client = FakeClient([response])
            changed_config = replace(config, temperature=0.3)
            QalistExporter(changed_config, changed_client).process_cases([case])
            self.assertEqual(changed_client.image_calls, 1)
            self.assertEqual(changed_client.clean_calls, 1)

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

    def test_request_settings_change_processing_signature(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            original = QalistExporter(config, FakeClient([]))
            signature = original._processing_signature()
            image_key = original._image_cache_key("image-digest")
            for changes in (
                {"temperature": 0.3},
                {"response_format": "json_object"},
            ):
                with self.subTest(changes=changes):
                    changed = QalistExporter(replace(config, **changes), FakeClient([]))
                    self.assertNotEqual(changed._processing_signature(), signature)
                    if "response_format" not in changes:
                        self.assertNotEqual(changed._image_cache_key("image-digest"), image_key)
            changed = QalistExporter(replace(config, max_tokens=4096), FakeClient([]))
            self.assertEqual(changed._processing_signature(), signature)
            self.assertNotEqual(changed._image_cache_key("image-digest"), image_key)

    def test_legacy_max_tokens_signature_migrates_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            case = RawCase(
                "QA_r2_2", "QA", 2, 2,
                {"问题描述": ["问题？"], "回复内容": ["回答。"]},
            )
            response = {"qa_pairs": [{
                "question": [{"type": "text", "text": "问题？"}],
                "answer": [{"type": "text", "text": "回答。"}],
            }]}
            original = QalistExporter(config, FakeClient([response]))
            original.process_cases([case])
            state = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            legacy = original._processing_signature(legacy_limits=(8192, 8192))
            state["processing_signature"] = legacy
            state["cases"][case.case_uid]["processing_signature"] = legacy
            config.checkpoint_path.write_text(json.dumps(state), encoding="utf-8")

            resumed_client = FakeClient([])
            changed = QalistExporter(replace(config, max_tokens=16384), resumed_client)
            result = changed.process_cases([case])
            self.assertEqual(resumed_client.clean_calls, 0)
            self.assertEqual(len(result["cases"]), 1)
            migrated = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual(migrated["processing_signature"], changed._processing_signature())
            self.assertEqual(
                migrated["cases"][case.case_uid]["processing_signature"],
                changed._processing_signature(),
            )

    def test_custom_legacy_limit_requires_previous_max_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            original = QalistExporter(config, FakeClient([]))
            signature = original._processing_signature()
            legacy = original._processing_signature(legacy_limits=(12345, 12345))
            state = original._load_state()
            state["processing_signature"] = legacy
            state["cases"] = {"case": {"processing_signature": legacy}}
            unchanged = QalistExporter(config, FakeClient([]))
            unchanged._migrate_legacy_signature(state, signature, "")
            self.assertEqual(state["cases"]["case"]["processing_signature"], legacy)
            migrated = QalistExporter(
                replace(config, previous_max_tokens=12345), FakeClient([])
            )
            migrated._migrate_legacy_signature(state, signature, "")
            self.assertEqual(state["cases"]["case"]["processing_signature"], signature)

    def test_cleaning_and_audit_versions_invalidate_results_not_image_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            original = QalistExporter(config, FakeClient([]))
            signature = original._processing_signature()
            image_key = original._image_cache_key("image-digest")
            for version_name in ("PROMPT_VERSION", "AUDIT_VERSION"):
                with self.subTest(version=version_name):
                    with patch(f"export_qalist_json.pipeline.{version_name}", "future-version"):
                        changed = QalistExporter(config, FakeClient([]))
                        self.assertNotEqual(changed._processing_signature(), signature)
                        self.assertEqual(changed._image_cache_key("image-digest"), image_key)

    def test_image_prompt_version_change_reprocesses_completed_case(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            image_path = root / "images" / "diagram.png"
            image_path.parent.mkdir()
            image_path.write_bytes(b"image")
            image = ImageAsset("img_001", image_path, "image/png", "digest", "问题描述", "C2")
            case = RawCase(
                "QA_r2_2", "QA", 2, 2,
                {"问题描述": ['<示意图 image_id="img_001"/>'], "回复内容": ["操作成功"]},
                images=[image],
            )
            response = {
                "qa_pairs": [{
                    "question": [{"type": "image_ref", "image_ref": "img_001"}],
                    "answer": [{"type": "text", "text": "操作成功。"}],
                }]
            }
            original = QalistExporter(config, FakeClient([response]))
            original.process_cases([case])
            original_signature = original._processing_signature()
            original_image_key = original._image_cache_key(image.sha256)

            with patch("export_qalist_json.pipeline.IMAGE_PROMPT_VERSION", "future-image-version"):
                client = FakeClient([response])
                changed = QalistExporter(config, client)
                self.assertNotEqual(changed._processing_signature(), original_signature)
                self.assertNotEqual(changed._image_cache_key(image.sha256), original_image_key)
                payload = changed.process_cases([case])
                self.assertEqual(client.image_calls, 1)
                self.assertEqual(client.clean_calls, 1)
                self.assertEqual(payload["run_summary"]["exported"], 1)

    def test_actual_client_settings_control_cleaning_signature_and_image_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            text_client = OpenAICompatibleClient(ClientConfig(
                "https://text.test/v1", "", "text-model"
            ))
            vision_client = OpenAICompatibleClient(ClientConfig(
                "https://vision.test/v1", "", "vision-model"
            ))
            original = QalistExporter(config, text_client, vision_client)
            changed_vision = OpenAICompatibleClient(replace(
                vision_client.config, temperature=0.7, max_tokens=4096
            ))
            changed = QalistExporter(config, text_client, changed_vision)
            self.assertNotEqual(original._processing_signature(), changed._processing_signature())
            self.assertNotEqual(original._image_cache_key("digest"), changed._image_cache_key("digest"))

            changed_text = OpenAICompatibleClient(replace(
                text_client.config, response_format="json_object"
            ))
            text_changed = QalistExporter(config, changed_text, vision_client)
            self.assertNotEqual(original._processing_signature(), text_changed._processing_signature())
            self.assertEqual(original._image_cache_key("digest"), text_changed._image_cache_key("digest"))

            max_changed = QalistExporter(
                config,
                OpenAICompatibleClient(replace(text_client.config, max_tokens=12345)),
                OpenAICompatibleClient(replace(vision_client.config, max_tokens=12345)),
            )
            self.assertEqual(original._processing_signature(), max_changed._processing_signature())
            self.assertNotEqual(original._image_cache_key("digest"), max_changed._image_cache_key("digest"))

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

    def test_empty_candidate_with_answerable_intent_is_repaired_and_audited(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            config = replace(config, coverage_audit=True, audit_report_path=root / "audit.json")
            case = RawCase(
                "QA_r2_2", "QA", 2, 2,
                {"问题描述": ["设备支持接口 A 吗？"], "回复内容": ["支持接口 A。"]},
            )
            valid = {
                "qa_pairs": [{
                    "question": [{"type": "text", "text": "设备支持接口 A 吗？"}],
                    "answer": [{"type": "text", "text": "支持接口 A。"}],
                }]
            }
            intent = {
                "question_excerpt": "设备支持接口 A 吗？",
                "answer_excerpt": "支持接口 A。",
                "matched_qa_pair_index": None,
            }
            first_audit = {
                "answerable_intents": [intent], "issues": [],
                "uncertain": False, "reason": "发现漏提",
            }
            second_audit = {
                **first_audit,
                "answerable_intents": [{**intent, "matched_qa_pair_index": 0}],
                "reason": "已覆盖",
            }
            client = FakeClient([{"qa_pairs": []}, first_audit, valid, second_audit])
            payload = QalistExporter(config, client).process_cases([case])
            self.assertEqual(payload["run_summary"]["exported"], 1)
            self.assertEqual(payload["run_summary"]["review_required"], 0)
            self.assertEqual(client.clean_calls, 4)
            self.assertIn("独立审计发现", client.messages[2][-1]["content"])
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual(len(checkpoint["cases"][case.case_uid]["audit_history"]), 2)
            report = json.loads(config.audit_report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["cases"][0]["status"], "completed")

    def test_unresolved_audit_goes_to_review_not_export(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            config = replace(config, coverage_audit=True, max_repair_rounds=0)
            case = RawCase(
                "QA_r2_2", "QA", 2, 2,
                {"问题描述": ["设备支持接口 A 吗？"], "回复内容": ["支持接口 A。"]},
            )
            client = FakeClient([
                {"qa_pairs": []},
                {
                    "answerable_intents": [{
                        "question_excerpt": "设备支持接口 A 吗？",
                        "answer_excerpt": "支持接口 A。",
                        "matched_qa_pair_index": None,
                    }],
                    "issues": [], "uncertain": False, "reason": "遗漏",
                },
            ])
            payload = QalistExporter(config, client).process_cases([case])
            self.assertEqual(payload["cases"], [])
            self.assertEqual(payload["run_summary"]["discarded"], 0)
            self.assertEqual(payload["run_summary"]["review_required"], 1)
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual(checkpoint["cases"][case.case_uid]["status"], "review_required")

    def test_contradictory_missing_issue_retries_audit_not_cleaning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(self._config(root), coverage_audit=True, max_repair_rounds=0)
            case = RawCase(
                "QA_r2_2", "QA", 2, 2,
                {
                    "问题描述": ["具体用途是什么？具体点了哪些胶水？"],
                    "回复内容": ["围坝防三防漆喷到BGA里面"],
                },
            )
            candidate = {
                "qa_pairs": [{
                    "question": [{"type": "text", "text": "点胶的具体用途是什么？"}],
                    "answer": [{"type": "text", "text": "围坝防三防漆喷到BGA里面"}],
                }]
            }
            intent = {
                "question_excerpt": "具体用途是什么？",
                "answer_excerpt": "围坝防三防漆喷到BGA里面",
                "matched_qa_pair_index": 0,
            }
            contradictory_audit = {
                "answerable_intents": [intent],
                "issues": [{
                    "code": "missing_valid_qa",
                    "original_excerpt": "具体点了哪些胶水？",
                    "cleaned_excerpt": "",
                    "qa_pair_index": None,
                    "description": "原文未回答胶水，候选未保留",
                }],
                "uncertain": False,
                "reason": "用途已覆盖",
            }
            corrected_audit = {
                **contradictory_audit,
                "issues": [],
                "reason": "未回答的胶水问题不属于遗漏",
            }
            client = FakeClient([candidate, contradictory_audit, corrected_audit])
            payload = QalistExporter(config, client).process_cases([case])
            self.assertEqual(payload["run_summary"]["exported"], 1)
            self.assertEqual(payload["run_summary"]["review_required"], 0)
            self.assertEqual(client.clean_calls, 3)
            self.assertIn("missing_valid_qa 必须引用未匹配的已回答需求",
                          client.messages[2][-1]["content"])
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual(len(checkpoint["cases"][case.case_uid]["audit_history"]), 1)

    def test_compound_question_false_pass_cannot_be_exported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                self._config(root), coverage_audit=True,
                audit_retries=0, max_repair_rounds=0,
            )
            case = RawCase(
                "QA_r2_2", "QA", 2, 2,
                {
                    "问题描述": ["哪些器件有涉及点胶？具体用途是什么？"],
                    "回复内容": ["围坝防三防漆喷到BGA里面"],
                },
            )
            broad = {
                "qa_pairs": [{
                    "question": [{"type": "text", "text": "哪些器件有涉及点胶？具体用途是什么？"}],
                    "answer": [{"type": "text", "text": "围坝防三防漆喷到BGA里面"}],
                }]
            }
            false_pass = {
                "answerable_intents": [{
                    "question_excerpt": "哪些器件有涉及点胶？具体用途是什么？",
                    "answer_excerpt": "围坝防三防漆喷到BGA里面",
                    "matched_qa_pair_index": 0,
                }],
                "issues": [], "uncertain": False,
                "reason": "只回答了用途，候选已覆盖",
            }
            payload = QalistExporter(
                config, FakeClient([broad, false_pass])
            ).process_cases([case])
            self.assertEqual(payload["cases"], [])
            self.assertEqual(payload["run_summary"]["review_required"], 1)
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            self.assertIn("缺少独立的已回答需求",
                          checkpoint["cases"][case.case_uid]["audit_history"][0]["error"])

    def test_unattributed_copied_question_gets_targeted_repair_and_reaudit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                self._config(root), coverage_audit=True,
                audit_retries=1, max_repair_rounds=1,
            )
            case = RawCase(
                "QA_r2_2", "QA", 2, 2,
                {
                    "问题描述": ["哪些器件有涉及点胶？具体用途是什么？"],
                    "回复内容": ["围坝防三防漆喷到BGA里面"],
                },
            )
            broad = {
                "qa_pairs": [{
                    "question": [{"type": "text", "text": "哪些器件有涉及点胶？具体用途是什么？"}],
                    "answer": [{"type": "text", "text": "围坝防三防漆喷到BGA里面"}],
                }]
            }
            narrowed = {
                "qa_pairs": [{
                    "question": [{"type": "text", "text": "点胶的具体用途是什么？"}],
                    "answer": broad["qa_pairs"][0]["answer"],
                }]
            }
            intent = {
                "question_excerpt": "具体用途是什么？",
                "answer_excerpt": "围坝防三防漆喷到BGA里面",
                "matched_qa_pair_index": 0,
            }
            audit_response = {
                "answerable_intents": [intent], "issues": [],
                "uncertain": False, "reason": "只回答了用途",
            }
            client = FakeClient([
                broad, audit_response, audit_response, narrowed, audit_response,
            ])
            payload = QalistExporter(config, client).process_cases([case])

            self.assertEqual(payload["run_summary"]["exported"], 1)
            self.assertEqual(payload["cases"][0]["qa_pairs"], narrowed["qa_pairs"])
            self.assertEqual(client.clean_calls, 5)
            self.assertIn("未通过结构或证据定位校验", client.messages[2][-1]["content"])
            self.assertIn("缺少独立的已回答需求", client.messages[3][-1]["content"])
            self.assertIn("先前 <case_data> 的原始证据", client.messages[3][-1]["content"])
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            history = checkpoint["cases"][case.case_uid]["audit_history"]
            self.assertEqual(len(history), 2)
            self.assertIsNone(history[0]["audit"])
            self.assertIsNotNone(history[1]["audit"])

    def test_unattributed_question_still_requires_review_after_repair_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                self._config(root), coverage_audit=True,
                audit_retries=0, max_repair_rounds=1,
            )
            case = RawCase(
                "QA_r2_2", "QA", 2, 2,
                {"问题描述": ["问题 A？问题 B？"], "回复内容": ["只回答 B。"]},
            )
            broad = {
                "qa_pairs": [{
                    "question": [{"type": "text", "text": "问题 A？问题 B？"}],
                    "answer": [{"type": "text", "text": "只回答 B。"}],
                }]
            }
            invalid_audit = {
                "answerable_intents": [{
                    "question_excerpt": "问题 B？",
                    "answer_excerpt": "只回答 B。",
                    "matched_qa_pair_index": 0,
                }],
                "issues": [], "uncertain": False, "reason": "只回答 B",
            }
            client = FakeClient([broad, invalid_audit, broad, invalid_audit])
            payload = QalistExporter(config, client).process_cases([case])

            self.assertEqual(payload["cases"], [])
            self.assertEqual(payload["run_summary"]["review_required"], 1)
            self.assertEqual(client.clean_calls, 4)
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual(len(checkpoint["cases"][case.case_uid]["audit_history"]), 2)

    def test_unrelated_invalid_audit_does_not_trigger_candidate_repair(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                self._config(root), coverage_audit=True,
                audit_retries=0, max_repair_rounds=1,
            )
            case = RawCase(
                "QA_r2_2", "QA", 2, 2,
                {"问题描述": ["接口 A 支持吗？"], "回复内容": ["支持。"]},
            )
            candidate = {
                "qa_pairs": [{
                    "question": [{"type": "text", "text": "接口 A 支持吗？"}],
                    "answer": [{"type": "text", "text": "支持。"}],
                }]
            }
            client = FakeClient([candidate, {"unexpected": "audit response"}])
            payload = QalistExporter(config, client).process_cases([case])

            self.assertEqual(payload["cases"], [])
            self.assertEqual(payload["run_summary"]["review_required"], 1)
            self.assertEqual(client.clean_calls, 2)

    def test_stale_checkpoint_entry_cannot_leak_into_partial_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(self._config(root), fail_fast=True)
            first = RawCase("QA_r2_2", "QA", 2, 2, {"问题描述": ["问题 2"]})
            second = RawCase("QA_r3_3", "QA", 3, 3, {"问题描述": ["问题 3"]})
            config.checkpoint_path.write_text(json.dumps({
                "checkpoint_version": 1,
                "cases": {
                    second.case_uid: {
                        "status": "completed",
                        "processing_signature": "outdated",
                        "result": {
                            "case_uid": second.case_uid,
                            "source": second.source_metadata(),
                            "qa_pairs": [{"question": [{"type": "text", "text": "旧问题"}],
                                          "answer": [{"type": "text", "text": "旧回答"}]}],
                        },
                    }
                },
            }), encoding="utf-8")

            class FailingClient(FakeClient):
                def complete_json(self, messages, schema):
                    raise RuntimeError("模拟首条处理中断")

            with self.assertLogs("export_qalist_json.pipeline", level="ERROR"):
                with self.assertRaisesRegex(RuntimeError, "模拟首条处理中断"):
                    QalistExporter(config, FailingClient([])).process_cases([first, second])
            output = json.loads(config.output_path.read_text(encoding="utf-8"))
            self.assertEqual(output["cases"], [])

    def test_rejects_output_overwriting_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            source_bytes = config.input_path.read_bytes()
            with self.assertRaisesRegex(ValueError, "不能覆盖源文件"):
                QalistExporter(replace(config, output_path=config.input_path), FakeClient([]))
            self.assertEqual(config.input_path.read_bytes(), source_bytes)


if __name__ == "__main__":
    unittest.main()
