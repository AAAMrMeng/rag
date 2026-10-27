from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from export_qalist_json.evaluation import (
    EVALUATION_SCORE_VERSION,
    EvaluationConfig,
    QalistEvaluator,
    build_evaluation_summary,
    calculate_evaluation_scores,
    validate_dimension_response,
    validate_evaluation_response,
    validate_issue_response,
    validate_issue_excerpt_response,
    validate_issue_reconciliation_response,
    validate_issue_verification_response,
)
from export_qalist_json.evaluation_prompts import (
    EVALUATION_PROMPT_VERSION,
    DIMENSION_SYSTEM_PROMPT,
    ISSUE_SYSTEM_PROMPT,
    ISSUE_EXCERPT_SYSTEM_PROMPT,
    ISSUE_RECONCILIATION_SYSTEM_PROMPT,
    ISSUE_VERIFICATION_SYSTEM_PROMPT,
    ISSUE_CODES,
    MODEL_DIMENSION_SCHEMA,
    MODEL_ISSUE_SCHEMA,
    MODEL_ISSUE_EXCERPT_SCHEMA,
    MODEL_ISSUE_RECONCILIATION_SCHEMA,
    MODEL_ISSUE_VERIFICATION_SCHEMA,
    build_dimension_instruction,
    build_dimension_repair_instruction,
    build_issue_instruction,
    build_issue_repair_instruction,
    build_issue_excerpt_instruction,
    build_issue_reconciliation_instruction,
    build_issue_verification_instruction,
)
from export_qalist_json.models import ImageAsset, RawCase
from export_qalist_json.llm_client import ClientConfig, OpenAICompatibleClient


class FakeEvaluationClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.pending_issue: dict[str, Any] | None = None
        self.evaluation_calls = 0
        self.image_calls = 0
        self.messages: list[list[dict[str, Any]]] = []

    def describe_image(
        self, image_path: Path, mime_type: str, system: str, prompt: str
    ) -> str:
        self.image_calls += 1
        return "图片中可见一段运行日志。"

    def complete_json(
        self, messages: list[dict[str, Any]], schema: dict[str, Any]
    ) -> tuple[dict[str, Any], str]:
        self.evaluation_calls += 1
        self.messages.append([dict(message) for message in messages])
        if schema is MODEL_DIMENSION_SCHEMA:
            response = self.responses.pop(0)
            if "issues" in response:
                self.pending_issue = response
                response = {"dimensions": response["dimensions"], "reason": response["reason"]}
        elif schema is MODEL_ISSUE_SCHEMA:
            response = self.pending_issue or self.responses.pop(0)
            self.pending_issue = None
            if "dimensions" in response:
                response = {"issues": response["issues"], "reason": response["reason"]}
        else:
            response = self.responses.pop(0)
        return response, json.dumps(response, ensure_ascii=False)


def usable_response(*, with_image: bool = False) -> dict[str, Any]:
    return {
        "dimensions": {
            "evidence_grounding": 5,
            "semantic_completeness": 5,
            "technical_fidelity": 0,
            "image_fidelity": 5 if with_image else 0,
            "qa_alignment": 5,
            "answer_substance": 5,
            "noise_control": 5,
            "language_quality": 4,
            "self_containment": 5,
            "retrieval_specificity": 4,
            "chunk_atomicity": 5,
            "context_completeness": 5,
        },
        "issues": [],
        "reason": "所有问答均有原始证据且可直接使用。",
    }


def unusable_response() -> dict[str, Any]:
    return {
        "dimensions": {
            "evidence_grounding": 2,
            "semantic_completeness": 4,
            "technical_fidelity": 0,
            "image_fidelity": 0,
            "qa_alignment": 3,
            "answer_substance": 4,
            "noise_control": 5,
            "language_quality": 4,
            "self_containment": 4,
            "retrieval_specificity": 4,
            "chunk_atomicity": 5,
            "context_completeness": 4,
        },
        "issues": [
            {
                "severity": "critical",
                "code": "ungrounded_claim",
                "scope": "both",
                "origin": "cleaning_error",
                "qa_pair_index": 0,
                "side": "answer",
                "original_excerpt": "没有明确回复。",
                "cleaned_excerpt": "回答二。",
                "description": "清洗答案包含原始 case 未确认的结论。",
            }
        ],
        "reason": "存在无依据结论，不能直接进入知识库。",
    }


def completed_result(response: dict[str, Any]) -> dict[str, Any]:
    result, errors = validate_evaluation_response(response, qa_pair_count=1)
    if result is None:
        raise AssertionError(errors)
    return result


def verification_response(verdict: str, reason: str = "已核对完整语境。") -> dict[str, Any]:
    return {"judgments": [{"issue_index": 0, "verdict": verdict, "reason": reason}]}


class EvaluationPipelineTests(unittest.TestCase):
    def _config(self, root: Path) -> EvaluationConfig:
        input_path = root / "cleaned.json"
        input_path.write_text('{"cases": []}', encoding="utf-8")
        source_path = root / "source.xlsx"
        source_path.write_bytes(b"source")
        return EvaluationConfig(
            input_path=input_path,
            source_path=source_path,
            output_path=root / "evaluation.json",
            checkpoint_path=root / "evaluation.resume.json",
            image_dir=root / "images",
            model="judge-model",
            vision_model="vision-model",
            text_service="https://judge.test/v1/chat/completions",
            vision_service="https://vision.test/v1/chat/completions",
        )

    @staticmethod
    def _cleaned_case(case_uid: str, question: str, answer: str) -> dict[str, Any]:
        return {
            "case_uid": case_uid,
            "source": {"sheet": "QA", "row_start": 2, "row_end": 2},
            "qa_pairs": [
                {
                    "question": [{"type": "text", "text": question}],
                    "answer": [{"type": "text", "text": answer}],
                }
            ],
        }

    @staticmethod
    def _mixed_issue_response() -> dict[str, Any]:
        response = unusable_response()
        response["issues"].append({
            "severity": "minor",
            "code": "language_impairment",
            "scope": "rag_readiness",
            "origin": "cleaning_error",
            "qa_pair_index": 0,
            "side": "question",
            "original_excerpt": "问题二？",
            "cleaned_excerpt": "问题二？",
            "description": "问题表达有歧义。",
        })
        return response

    def _mixed_issue_case(self) -> tuple[list[dict[str, Any]], list[RawCase]]:
        cleaned = [self._cleaned_case("QA_r2_2", "问题二？", "回答二。")]
        raw = [RawCase(
            "QA_r2_2", "QA", 2, 2,
            {"问题描述": ["问题二？"], "回复内容": ["没有明确回复。"]},
        )]
        return cleaned, raw

    def test_evaluates_cases_aggregates_rate_and_resume_skips_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            cleaned = [
                self._cleaned_case("QA_r2_2", "问题一？", "回答一。"),
                self._cleaned_case("QA_r3_3", "问题二？", "回答二。"),
            ]
            raw = [
                RawCase(
                    "QA_r2_2",
                    "QA",
                    2,
                    2,
                    {"问题描述": ["问题一？"], "回复内容": ["回答一。"]},
                ),
                RawCase(
                    "QA_r3_3",
                    "QA",
                    3,
                    3,
                    {"问题描述": ["问题二？"], "回复内容": ["没有明确回复。"]},
                ),
            ]
            client = FakeEvaluationClient([
                usable_response(), unusable_response(), verification_response("supported")
            ])
            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )

            self.assertEqual(client.evaluation_calls, 5)
            self.assertEqual(payload["summary"]["planned_cases"], 2)
            self.assertEqual(payload["summary"]["usable_cases"], 1)
            self.assertEqual(payload["summary"]["unusable_cases"], 1)
            self.assertEqual(payload["summary"]["usability_rate"], 50.0)
            self.assertEqual(payload["summary"]["strict_usability_rate"], 50.0)
            self.assertEqual(payload["summary"]["evaluation_coverage_rate"], 100.0)
            self.assertEqual(payload["summary"]["average_score"], 68.5)
            self.assertEqual(
                payload["summary"]["average_semantic_fidelity_score"], 70.0
            )
            self.assertEqual(payload["summary"]["average_rag_readiness_score"], 67.5)
            self.assertEqual(payload["summary"]["issue_counts"], {"ungrounded_claim": 1})
            self.assertEqual(payload["evaluation_schema_version"], "2.2")
            self.assertNotIn("answer_excerpt", payload["cases"][1]["issues"][0])
            try:
                import jsonschema
            except ImportError:
                pass
            else:
                schema_path = Path(__file__).parents[1] / "evaluation_schema.json"
                jsonschema.validate(payload, json.loads(schema_path.read_text(encoding="utf-8")))
            self.assertIn("<evaluation_data>", client.messages[0][1]["content"])
            self.assertIn('"original_case"', client.messages[0][1]["content"])
            self.assertIn('"cleaned_case"', client.messages[0][1]["content"])

            resumed_client = FakeEvaluationClient([])
            resumed = QalistEvaluator(config, resumed_client).process_cases(
                cleaned, raw, config.source_path
            )
            self.assertEqual(resumed_client.evaluation_calls, 0)
            self.assertEqual(resumed["cases"], payload["cases"])

            changed_client = FakeEvaluationClient([
                usable_response(), unusable_response(), verification_response("supported")
            ])
            changed = replace(config, temperature=0.4)
            QalistEvaluator(changed, changed_client).process_cases(
                cleaned, raw, changed.source_path
            )
            self.assertEqual(changed_client.evaluation_calls, 5)

            try:
                import jsonschema
            except ImportError:
                pass
            else:
                schema = json.loads(
                    (Path(__file__).parents[1] / "evaluation_schema.json").read_text(
                        encoding="utf-8"
                    )
                )
                jsonschema.validate(resumed, schema)

    def test_request_settings_change_processing_signature(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            original = QalistEvaluator(config, FakeEvaluationClient([]))
            signature = original._processing_signature(config.source_path)
            image_key = original._image_cache_key("image-digest")
            for changes in (
                {"temperature": 0.4},
                {"response_format": "json_object"},
            ):
                with self.subTest(changes=changes):
                    changed = QalistEvaluator(
                        replace(config, **changes), FakeEvaluationClient([])
                    )
                    self.assertNotEqual(
                        changed._processing_signature(config.source_path), signature
                    )
                    if "response_format" not in changes:
                        self.assertNotEqual(changed._image_cache_key("image-digest"), image_key)
            changed = QalistEvaluator(replace(config, max_tokens=8192), FakeEvaluationClient([]))
            self.assertEqual(changed._processing_signature(config.source_path), signature)
            self.assertNotEqual(changed._image_cache_key("image-digest"), image_key)

    def test_legacy_max_tokens_signature_migrates_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            cleaned = [self._cleaned_case("QA_r2_2", "问题？", "回答。")]
            raw = [RawCase(
                "QA_r2_2", "QA", 2, 2,
                {"问题描述": ["问题？"], "回复内容": ["回答。"]},
            )]
            original = QalistEvaluator(config, FakeEvaluationClient([usable_response()]))
            original.process_cases(cleaned, raw, config.source_path)
            state = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            legacy = original._processing_signature(config.source_path, legacy_limits=(4096, 4096))
            state["processing_signature"] = legacy
            state["cases"]["QA_r2_2"]["processing_signature"] = legacy
            config.checkpoint_path.write_text(json.dumps(state), encoding="utf-8")

            resumed_client = FakeEvaluationClient([])
            changed = QalistEvaluator(replace(config, max_tokens=8192), resumed_client)
            result = changed.process_cases(cleaned, raw, config.source_path)
            self.assertEqual(resumed_client.evaluation_calls, 0)
            self.assertEqual(result["summary"]["usable_cases"], 1)
            migrated = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual(
                migrated["cases"]["QA_r2_2"]["processing_signature"],
                changed._processing_signature(config.source_path),
            )

    def test_cleaning_prompt_version_does_not_invalidate_evaluation_or_image_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            original = QalistEvaluator(config, FakeEvaluationClient([]))
            signature = original._processing_signature(config.source_path)
            image_key = original._image_cache_key("image-digest")
            with patch("export_qalist_json.prompts.PROMPT_VERSION", "future-cleaning-version"):
                changed = QalistEvaluator(config, FakeEvaluationClient([]))
                self.assertEqual(changed._processing_signature(config.source_path), signature)
                self.assertEqual(changed._image_cache_key("image-digest"), image_key)
            with patch("export_qalist_json.evaluation.IMAGE_PROMPT_VERSION", "future-image-version"):
                changed = QalistEvaluator(config, FakeEvaluationClient([]))
                self.assertNotEqual(changed._processing_signature(config.source_path), signature)
                self.assertNotEqual(changed._image_cache_key("image-digest"), image_key)

    def test_evaluation_prompt_version_invalidates_evaluation_and_image_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            original = QalistEvaluator(config, FakeEvaluationClient([]))
            signature = original._processing_signature(config.source_path)
            image_key = original._image_cache_key("image-digest")
            with patch("export_qalist_json.evaluation.EVALUATION_PROMPT_VERSION", "future-version"):
                changed = QalistEvaluator(config, FakeEvaluationClient([]))
                self.assertNotEqual(changed._processing_signature(config.source_path), signature)
                self.assertNotEqual(changed._image_cache_key("image-digest"), image_key)

    def test_evaluation_score_version_invalidates_evaluation_not_image_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            original = QalistEvaluator(config, FakeEvaluationClient([]))
            signature = original._processing_signature(config.source_path)
            image_key = original._image_cache_key("image-digest")
            with patch("export_qalist_json.evaluation.EVALUATION_SCORE_VERSION", "future-version"):
                changed = QalistEvaluator(config, FakeEvaluationClient([]))
                self.assertNotEqual(changed._processing_signature(config.source_path), signature)
                self.assertEqual(changed._image_cache_key("image-digest"), image_key)

    def test_actual_client_settings_control_signature_and_image_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            text_client = OpenAICompatibleClient(ClientConfig(
                "https://judge.test/v1", "", "judge-model"
            ))
            vision_client = OpenAICompatibleClient(ClientConfig(
                "https://vision.test/v1", "", "vision-model"
            ))
            actual = QalistEvaluator(config, text_client, vision_client)
            expected_config = replace(config, temperature=0.1, max_tokens=8192)
            expected = QalistEvaluator(expected_config, FakeEvaluationClient([]))
            self.assertEqual(
                actual._processing_signature(config.source_path),
                expected._processing_signature(config.source_path),
            )
            self.assertEqual(actual._image_cache_key("digest"), expected._image_cache_key("digest"))

            changed_vision = OpenAICompatibleClient(replace(
                vision_client.config, temperature=0.5, max_tokens=6000
            ))
            changed = QalistEvaluator(config, text_client, changed_vision)
            self.assertNotEqual(
                actual._processing_signature(config.source_path),
                changed._processing_signature(config.source_path),
            )
            self.assertNotEqual(actual._image_cache_key("digest"), changed._image_cache_key("digest"))

            max_changed = QalistEvaluator(
                config,
                OpenAICompatibleClient(replace(text_client.config, max_tokens=12345)),
                OpenAICompatibleClient(replace(vision_client.config, max_tokens=12345)),
            )
            self.assertEqual(
                actual._processing_signature(config.source_path),
                max_changed._processing_signature(config.source_path),
            )
            self.assertNotEqual(actual._image_cache_key("digest"), max_changed._image_cache_key("digest"))

    def test_actual_client_change_re_evaluates_with_unchanged_evaluation_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            cleaned = [self._cleaned_case("QA_r2_2", "问题一？", "回答一。")]
            raw = [RawCase("QA_r2_2", "QA", 2, 2, {})]
            def response_for_schema(payload):
                properties = payload["response_format"]["json_schema"]["schema"]["properties"]
                complete = usable_response()
                result = (
                    {"dimensions": complete["dimensions"], "reason": complete["reason"]}
                    if "dimensions" in properties
                    else {"issues": complete["issues"], "reason": complete["reason"]}
                )
                return {"choices": [{"message": {"content": json.dumps(result)}}]}
            first_client = OpenAICompatibleClient(ClientConfig(
                "https://judge.test/v1", "", "judge-model"
            ))
            second_client = OpenAICompatibleClient(replace(
                first_client.config, temperature=0.4
            ))
            with patch.object(OpenAICompatibleClient, "_post", side_effect=response_for_schema) as post:
                QalistEvaluator(config, first_client).process_cases(cleaned, raw, config.source_path)
                QalistEvaluator(config, second_client).process_cases(cleaned, raw, config.source_path)
            self.assertEqual(post.call_count, 4)

    def test_changed_judge_does_not_export_old_completed_cases_during_restart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            cleaned = [
                self._cleaned_case("QA_r2_2", "问题一？", "回答一。"),
                self._cleaned_case("QA_r3_3", "问题二？", "回答二。"),
            ]
            raw = [
                RawCase(case["case_uid"], "QA", row, row, {})
                for row, case in zip((2, 3), cleaned)
            ]
            QalistEvaluator(
                config, FakeEvaluationClient([usable_response(), usable_response()])
            ).process_cases(cleaned, raw, config.source_path)

            class StopAfterFirstWrite(QalistEvaluator):
                def _write_output(self, cleaned_cases, source_path, state, active_hashes):
                    super()._write_output(
                        cleaned_cases, source_path, state, active_hashes
                    )
                    raise KeyboardInterrupt("simulate interrupted restart")

            changed = replace(config, model="new-judge")
            with self.assertRaisesRegex(KeyboardInterrupt, "interrupted restart"):
                StopAfterFirstWrite(
                    changed, FakeEvaluationClient([usable_response()])
                ).process_cases(cleaned, raw, changed.source_path)
            output = json.loads(changed.output_path.read_text(encoding="utf-8"))
            self.assertEqual([case["case_uid"] for case in output["cases"]], ["QA_r2_2"])
            self.assertEqual(output["summary"]["planned_cases"], 2)

    def test_image_summary_is_included_and_cached_for_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            image_path = root / "images" / "diagram.png"
            image_path.parent.mkdir()
            image_path.write_bytes(b"image")
            image = ImageAsset(
                "img_001", image_path, "image/png", "digest", "问题描述", "C2"
            )
            raw_case = RawCase(
                "QA_r2_2",
                "QA",
                2,
                2,
                {
                    "问题描述": ['<示意图 image_id="img_001"/>'],
                    "回复内容": ["回答。"],
                },
                images=[image],
            )
            cleaned_case = self._cleaned_case("QA_r2_2", "图中现象是什么？", "回答。")
            cleaned_case["qa_pairs"][0]["question"].append(
                {"type": "image", "image": "images/diagram.png"}
            )
            client = FakeEvaluationClient([usable_response(with_image=True)])

            QalistEvaluator(config, client).process_cases(
                [cleaned_case], [raw_case], config.source_path
            )

            self.assertEqual(client.image_calls, 1)
            instruction = client.messages[0][1]["content"]
            self.assertIn("图片中可见一段运行日志", instruction)
            self.assertIn("cleaned_reference_candidates", instruction)

            changed = replace(config, max_tokens=8192)
            changed_client = FakeEvaluationClient([])
            QalistEvaluator(changed, changed_client).process_cases(
                [cleaned_case], [raw_case], changed.source_path
            )
            self.assertEqual(changed_client.image_calls, 0)
            self.assertEqual(changed_client.evaluation_calls, 0)

    def test_independent_assessments_disagree_without_coercive_repair(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            cleaned = [self._cleaned_case("QA_r2_2", "问题？", "回答。")]
            raw = [
                RawCase(
                    "QA_r2_2",
                    "QA",
                    2,
                    2,
                    {"问题描述": ["问题？"], "回复内容": ["回答。"]},
                )
            ]
            inconsistent = usable_response()
            inconsistent["dimensions"]["retrieval_specificity"] = 3
            inconsistent["issues"] = [
                {
                    "severity": "minor",
                    "code": "retrieval_specificity_gap",
                    "scope": "rag_readiness",
                    "origin": "cleaning_error",
                    "qa_pair_index": 0,
                    "side": "question",
                    "original_excerpt": "问题？",
                    "cleaned_excerpt": "问题？",
                    "description": "检索区分信息不足。",
                }
            ]
            client = FakeEvaluationClient([
                inconsistent,
                verification_response("supported"),
                inconsistent,
                verification_response("supported"),
            ])
            with self.assertLogs("export_qalist_json.evaluation", level="ERROR"):
                payload = QalistEvaluator(config, client).process_cases(
                    cleaned, raw, config.source_path
                )

            self.assertEqual(client.evaluation_calls, 6)
            self.assertEqual(payload["summary"]["failed_cases"], 1)
            self.assertEqual(payload["cases"], [])
            self.assertIn("独立维度与 issue 判定重判后仍不一致", payload["failures"][0]["error"])
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            entry = checkpoint["cases"]["QA_r2_2"]
            self.assertEqual(entry["dimension_assessment"]["dimensions"]["retrieval_specificity"], 3)
            self.assertEqual(entry["issue_assessment"]["issues"][0]["severity"], "minor")
            self.assertEqual(len(entry["cross_check_history"]), 2)

    def test_severe_issue_with_passing_dimensions_is_not_silently_exported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            cleaned, raw = self._mixed_issue_case()
            severe = unusable_response()
            client = FakeEvaluationClient([
                {"dimensions": usable_response()["dimensions"], "reason": "维度独立判定通过。"},
                severe,
                verification_response("supported"),
                {"dimensions": usable_response()["dimensions"], "reason": "第二次维度独立判定通过。"},
                severe,
                verification_response("supported"),
            ])
            with self.assertLogs("export_qalist_json.evaluation", level="ERROR"):
                payload = QalistEvaluator(config, client).process_cases(
                    cleaned, raw, config.source_path
                )
            self.assertEqual(client.evaluation_calls, 6)
            self.assertEqual(payload["summary"]["failed_cases"], 1)
            self.assertEqual(payload["cases"], [])
            self.assertIn("严重语义问题未反映", payload["failures"][0]["error"])
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            self.assertIn("dimension_assessment", checkpoint["cases"]["QA_r2_2"])
            self.assertIn("issue_assessment", checkpoint["cases"]["QA_r2_2"])

    def test_cross_check_retries_both_branches_then_exports_if_consistent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            cleaned, raw = self._mixed_issue_case()
            severe = unusable_response()
            client = FakeEvaluationClient([
                {"dimensions": usable_response()["dimensions"], "reason": "首轮维度通过。"},
                severe,
                verification_response("supported"),
                {"dimensions": severe["dimensions"], "reason": "重判维度不通过。"},
                severe,
                verification_response("supported"),
            ])
            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )
            self.assertEqual(client.evaluation_calls, 6)
            self.assertEqual(payload["summary"]["unusable_cases"], 1)
            self.assertEqual(payload["summary"]["failed_cases"], 0)
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            entry = checkpoint["cases"]["QA_r2_2"]
            self.assertEqual([item["round"] for item in entry["cross_check_history"]], [0, 1])
            self.assertTrue(entry["cross_check_history"][0]["errors"])
            self.assertEqual(entry["cross_check_history"][1]["errors"], [])
            self.assertEqual(entry["issue_reconciliation_history"][1]["exact_matches"], [
                {"claim_index": 0, "issue_index": 0},
            ])
            self.assertEqual(len(client.messages[3]), 2)
            self.assertEqual(len(client.messages[4]), 2)

    def test_cross_round_cannot_silently_drop_supported_issue(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = replace(self._config(Path(directory)), semantic_retries=0)
            cleaned, raw = self._mixed_issue_case()
            client = FakeEvaluationClient([
                {"dimensions": usable_response()["dimensions"], "reason": "首轮评分。"},
                unusable_response(),
                verification_response("supported"),
                {"dimensions": usable_response()["dimensions"], "reason": "二轮评分。"},
                usable_response(),
                {"judgments": [{
                    "claim_index": 0, "verdict": "still_valid", "reason": "原文仍未回答。",
                }]},
            ])
            with self.assertLogs("export_qalist_json.evaluation", level="ERROR"):
                payload = QalistEvaluator(config, client).process_cases(
                    cleaned, raw, config.source_path
                )
            self.assertEqual(payload["summary"]["failed_cases"], 1)
            self.assertEqual(payload["cases"], [])
            self.assertEqual(client.evaluation_calls, 6)
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            entry = checkpoint["cases"]["QA_r2_2"]
            self.assertEqual(entry["issue_reconciliation_history"][1]["judgments"][0]["verdict"], "still_valid")
            self.assertEqual(len(entry["supported_issue_ledger"]), 1)

    def test_duplicate_supported_issues_are_matched_one_to_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = replace(self._config(Path(directory)), semantic_retries=1)
            cleaned, raw = self._mixed_issue_case()
            duplicated = self._mixed_issue_response()
            duplicated["issues"].append(dict(duplicated["issues"][0]))
            client = FakeEvaluationClient([
                duplicated,
                {"judgments": [
                    {"issue_index": 0, "verdict": "supported", "reason": "第一条成立。"},
                    {"issue_index": 1, "verdict": "unsupported", "reason": "表达没有歧义。"},
                    {"issue_index": 2, "verdict": "supported", "reason": "第二条成立。"},
                ]},
                unusable_response(),
                verification_response("supported"),
                {"judgments": [{
                    "claim_index": 1, "verdict": "retracted", "reason": "重复计数应撤销。",
                }]},
            ])
            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )
            self.assertEqual(payload["summary"]["unusable_cases"], 1)
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            history = checkpoint["cases"]["QA_r2_2"]["issue_reconciliation_history"][1]
            self.assertEqual(history["exact_matches"], [{"claim_index": 0, "issue_index": 0}])
            self.assertEqual([item["claim_index"] for item in history["prior_claims"]], [1])
            self.assertEqual(len(checkpoint["cases"]["QA_r2_2"]["supported_issue_ledger"]), 1)

    def test_dimension_retry_does_not_enter_issue_context(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = self._config(Path(directory))
            cleaned = [self._cleaned_case("QA_r2_2", "问题？", "回答。")]
            raw = [RawCase("QA_r2_2", "QA", 2, 2, {
                "问题描述": ["问题？"], "回复内容": ["回答。"],
            })]
            client = FakeEvaluationClient([
                {"dimensions": usable_response()["dimensions"]},
                usable_response(),
            ])
            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )
            self.assertEqual(payload["summary"]["usable_cases"], 1)
            self.assertEqual(client.evaluation_calls, 3)
            self.assertEqual(len(client.messages[1]), 4)
            self.assertEqual(len(client.messages[2]), 2)
            self.assertIn("质量问题诊断员", client.messages[2][0]["content"])

    def test_process_only_missing_qa_claim_is_repaired_before_scoring(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            cleaned = [self._cleaned_case("QA_r2_2", "RC/EP 如何配置？", "从应用区分 RC/EP。")]
            raw = [RawCase(
                "QA_r2_2", "QA", 2, 2,
                {
                    "问题描述": ["RC/EP 如何配置？硬件上怎么连接？"],
                    "回复内容": ["从应用区分 RC/EP。"],
                    "补充回复": ["问题2，已提case确认中，case ID:7863667"],
                },
            )]
            false_missing = usable_response()
            false_missing["dimensions"]["semantic_completeness"] = 3
            false_missing["issues"] = [{
                "severity": "major", "code": "missing_valid_qa",
                "scope": "semantic_fidelity", "origin": "cleaning_error",
                "qa_pair_index": None, "side": "case",
                "original_excerpt": "硬件上怎么连接？",
                "cleaned_excerpt": "",
                "description": "硬件连接问题被遗漏。",
            }]
            client = FakeEvaluationClient([
                {"dimensions": usable_response()["dimensions"], "reason": "维度独立判定通过。"},
                false_missing,
                verification_response("unsupported", "原文仅给出跟踪编号，未回答硬件连接。"),
                usable_response(),
            ])

            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )

            self.assertEqual(client.evaluation_calls, 4)
            self.assertEqual(payload["summary"]["usable_cases"], 1)
            self.assertIn("完整问题、回复和补充回复", client.messages[2][-1]["content"])
            self.assertIn("case ID:7863667", client.messages[2][-1]["content"])
            self.assertIn("完整语境复核不支持", client.messages[3][-1]["content"])
            self.assertNotIn("dimensions", client.messages[3][0]["content"])

    def test_minor_missing_qa_claim_gets_full_context_verification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            cleaned = [self._cleaned_case("QA_r2_2", "RC/EP 如何配置？", "从应用区分 RC/EP。")]
            raw = [RawCase(
                "QA_r2_2", "QA", 2, 2,
                {
                    "问题描述": ["RC/EP 如何配置？硬件上怎么连接？"],
                    "回复内容": ["从应用区分 RC/EP。"],
                    "补充回复": ["问题2，已提case确认中，case ID:7863667"],
                },
            )]
            false_missing = usable_response()
            false_missing["dimensions"]["semantic_completeness"] = 4
            false_missing["issues"] = [{
                "severity": "minor", "code": "missing_valid_qa",
                "scope": "semantic_fidelity", "origin": "cleaning_error",
                "qa_pair_index": None, "side": "case",
                "original_excerpt": "硬件上怎么连接？",
                "cleaned_excerpt": "",
                "description": "硬件连接问题被遗漏。",
            }]
            client = FakeEvaluationClient([
                false_missing,
                verification_response("unsupported", "提单编号不是硬件连接问题的回答。"),
                usable_response(),
            ])

            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )

            self.assertEqual(client.evaluation_calls, 4)
            self.assertEqual(payload["summary"]["usable_cases"], 1)
            self.assertEqual(payload["summary"]["issue_counts"], {})
            self.assertIn("case ID:7863667", client.messages[2][-1]["content"])
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            history = checkpoint["cases"]["QA_r2_2"]["issue_verification_history"]
            self.assertEqual(history[0]["claims"][0]["issue"]["severity"], "minor")
            self.assertEqual(history[0]["judgments"][0]["verdict"], "unsupported")

    def test_supported_minor_issue_is_verified_before_export(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            cleaned = [self._cleaned_case("QA_r2_2", "接口 A 是否支持？", "支持。")]
            raw = [RawCase(
                "QA_r2_2", "QA", 2, 2,
                {"问题描述": ["接口 A 是否支持？"], "回复内容": ["支持。"]},
            )]
            result = usable_response()
            result["issues"] = [{
                "severity": "minor", "code": "language_impairment",
                "scope": "rag_readiness", "origin": "cleaning_error",
                "qa_pair_index": 0, "side": "question",
                "original_excerpt": "接口 A 是否支持？",
                "cleaned_excerpt": "接口 A 是否支持？",
                "description": "问题表达有轻微歧义。",
            }]
            client = FakeEvaluationClient([result, verification_response("supported")])

            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )

            self.assertEqual(client.evaluation_calls, 3)
            self.assertEqual(payload["summary"]["issue_counts"], {"language_impairment": 1})
            self.assertTrue(payload["cases"][0]["usable"])

    def test_uncertain_issue_verification_never_exports_usable_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self._config(root)
            cleaned = [self._cleaned_case("QA_r2_2", "模式是否支持？", "按常规方式设计。")]
            raw = [RawCase(
                "QA_r2_2", "QA", 2, 2,
                {"问题描述": ["模式是否支持？"], "回复内容": ["作用待确认"]},
            )]
            severe = unusable_response()
            severe["issues"][0]["original_excerpt"] = "作用待确认"
            severe["issues"][0]["cleaned_excerpt"] = "按常规方式设计。"
            client = FakeEvaluationClient([
                severe,
                verification_response("uncertain", "原文无法确定该答复的适用范围。"),
            ])
            with self.assertLogs("export_qalist_json.evaluation", level="ERROR"):
                payload = QalistEvaluator(config, client).process_cases(
                    cleaned, raw, config.source_path
                )
            self.assertEqual(payload["summary"]["failed_cases"], 1)
            self.assertEqual(payload["cases"], [])
            self.assertIn("需人工复核", payload["failures"][0]["error"])

    def test_unsupported_issue_without_repair_budget_is_not_exported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(self._config(root), semantic_retries=0)
            cleaned = [self._cleaned_case("QA_r2_2", "接口 A 支持吗？", "支持。")]
            raw = [RawCase(
                "QA_r2_2", "QA", 2, 2,
                {"问题描述": ["接口 A 支持吗？其他接口呢？"], "回复内容": ["支持。"]},
            )]
            severe = usable_response()
            severe["dimensions"]["semantic_completeness"] = 3
            severe["issues"] = [{
                "severity": "major", "code": "missing_valid_qa",
                "scope": "semantic_fidelity", "origin": "cleaning_error",
                "qa_pair_index": None, "side": "case",
                "original_excerpt": "其他接口呢？",
                "cleaned_excerpt": "", "description": "其他接口问题被遗漏。",
            }]
            client = FakeEvaluationClient([
                severe, verification_response("unsupported", "回复没有指明其他接口。")
            ])
            with self.assertLogs("export_qalist_json.evaluation", level="ERROR"):
                payload = QalistEvaluator(config, client).process_cases(
                    cleaned, raw, config.source_path
                )
            self.assertEqual(payload["summary"]["failed_cases"], 1)
            self.assertEqual(payload["cases"], [])
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            history = checkpoint["cases"]["QA_r2_2"]["issue_verification_history"]
            self.assertEqual(history[0]["judgments"][0]["verdict"], "unsupported")

    def test_repair_cannot_drop_previously_supported_severe_issue(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = replace(self._config(Path(directory)), semantic_retries=1)
            cleaned, raw = self._mixed_issue_case()
            client = FakeEvaluationClient([
                self._mixed_issue_response(),
                {"judgments": [
                    {"issue_index": 0, "verdict": "supported", "reason": "原文没有形成回答。"},
                    {"issue_index": 1, "verdict": "unsupported", "reason": "问题表达无歧义。"},
                ]},
                usable_response(),
                {"judgments": [{
                    "claim_index": 0,
                    "verdict": "still_valid",
                    "reason": "原文仍没有支持清洗答案的证据。",
                }]},
            ])

            with self.assertLogs("export_qalist_json.evaluation", level="ERROR"):
                payload = QalistEvaluator(config, client).process_cases(
                    cleaned, raw, config.source_path
                )

            self.assertEqual(client.evaluation_calls, 5)
            self.assertEqual(payload["cases"], [])
            self.assertEqual(payload["summary"]["failed_cases"], 1)
            self.assertIn("重判遗漏了先前已获支持的 issue", payload["failures"][0]["error"])
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            history = checkpoint["cases"]["QA_r2_2"]["issue_reconciliation_history"]
            self.assertEqual(history[1]["judgments"][0]["verdict"], "still_valid")

    def test_later_repair_can_restore_previously_supported_issue(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = replace(self._config(Path(directory)), semantic_retries=2)
            cleaned, raw = self._mixed_issue_case()
            client = FakeEvaluationClient([
                self._mixed_issue_response(),
                {"judgments": [
                    {"issue_index": 0, "verdict": "supported", "reason": "原文没有形成回答。"},
                    {"issue_index": 1, "verdict": "unsupported", "reason": "问题表达无歧义。"},
                ]},
                usable_response(),
                {"judgments": [{
                    "claim_index": 0,
                    "verdict": "still_valid",
                    "reason": "原文仍不支持清洗答案。",
                }]},
                unusable_response(),
                verification_response("supported"),
            ])

            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )

            self.assertEqual(client.evaluation_calls, 7)
            self.assertEqual(payload["summary"]["unusable_cases"], 1)
            self.assertEqual(payload["summary"]["failed_cases"], 0)
            self.assertEqual(payload["summary"]["issue_counts"], {"ungrounded_claim": 1})

    def test_reworded_supported_issue_can_be_reconciled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = replace(self._config(Path(directory)), semantic_retries=1)
            cleaned, raw = self._mixed_issue_case()
            reworded = unusable_response()
            reworded["issues"][0]["original_excerpt"] = "明确回复"
            reworded["issues"][0]["description"] = "清洗答案没有原文依据。"
            client = FakeEvaluationClient([
                self._mixed_issue_response(),
                {"judgments": [
                    {"issue_index": 0, "verdict": "supported", "reason": "原文没有形成回答。"},
                    {"issue_index": 1, "verdict": "unsupported", "reason": "问题表达无歧义。"},
                ]},
                reworded,
                verification_response("supported"),
                {"judgments": [{
                    "claim_index": 0,
                    "verdict": "equivalent",
                    "replacement_issue_index": 0,
                    "reason": "问题定位改写，但缺陷、分类和严重度相同。",
                }]},
            ])

            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )

            self.assertEqual(client.evaluation_calls, 6)
            self.assertEqual(payload["summary"]["unusable_cases"], 1)
            self.assertEqual(payload["cases"][0]["issues"], reworded["issues"])
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual(
                checkpoint["cases"]["QA_r2_2"]["issue_excerpt_history"][0]
                ["judgments"][0]["verdict"],
                "equivalent",
            )

    def test_changed_excerpt_is_new_issue_and_old_one_needs_deletion_review(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = replace(self._config(Path(directory)), semantic_retries=1)
            cleaned, raw = self._mixed_issue_case()
            changed = unusable_response()
            changed["issues"][0]["original_excerpt"] = "明确回复"
            client = FakeEvaluationClient([
                self._mixed_issue_response(),
                {"judgments": [
                    {"issue_index": 0, "verdict": "supported", "reason": "旧问题成立。"},
                    {"issue_index": 1, "verdict": "unsupported", "reason": "没有歧义。"},
                ]},
                changed,
                verification_response("supported"),
                {"judgments": [{
                    "claim_index": 0, "verdict": "changed",
                    "replacement_issue_index": None, "reason": "摘录定位的证据不同。",
                }]},
                {"judgments": [{
                    "claim_index": 0, "verdict": "retracted", "reason": "旧定位并不成立。",
                }]},
            ])
            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )
            self.assertEqual(payload["summary"]["unusable_cases"], 1)
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            entry = checkpoint["cases"]["QA_r2_2"]
            self.assertEqual(entry["issue_reconciliation_history"][1]["new_supported_issue_indices"], [0])
            self.assertEqual(entry["issue_reconciliation_history"][1]["judgments"][0]["verdict"], "retracted")
            self.assertEqual(entry["supported_issue_ledger"], changed["issues"])

    def test_supported_issue_requires_explicit_retraction_before_removal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = replace(self._config(Path(directory)), semantic_retries=1)
            cleaned, _ = self._mixed_issue_case()
            raw = [RawCase(
                "QA_r2_2", "QA", 2, 2,
                {
                    "问题描述": ["问题二？"],
                    "回复内容": ["没有明确回复。"],
                    "补充回复": ["回答二。"],
                },
            )]
            client = FakeEvaluationClient([
                {"dimensions": usable_response()["dimensions"], "reason": "维度独立判定通过。"},
                self._mixed_issue_response(),
                {"judgments": [
                    {"issue_index": 0, "verdict": "supported", "reason": "原文没有形成回答。"},
                    {"issue_index": 1, "verdict": "unsupported", "reason": "问题表达无歧义。"},
                ]},
                usable_response(),
                {"judgments": [{
                    "claim_index": 0,
                    "verdict": "retracted",
                    "reason": "补充回复已直接给出“回答二。”，先前无依据判断有误。",
                }]},
            ])

            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )

            self.assertEqual(client.evaluation_calls, 5)
            self.assertEqual(payload["summary"]["usable_cases"], 1)
            checkpoint = json.loads(config.checkpoint_path.read_text(encoding="utf-8"))
            self.assertEqual(
                checkpoint["cases"]["QA_r2_2"]["issue_reconciliation_history"][1]
                ["judgments"][0]["verdict"],
                "retracted",
            )


class EvaluationContractTests(unittest.TestCase):
    @staticmethod
    def _missing_qa_response(question: str) -> dict[str, Any]:
        response = usable_response()
        response["dimensions"]["semantic_completeness"] = 3
        response["issues"] = [{
            "severity": "major",
            "code": "missing_valid_qa",
            "scope": "semantic_fidelity",
            "origin": "cleaning_error",
            "qa_pair_index": None,
            "side": "case",
            "original_excerpt": question,
            "cleaned_excerpt": "",
            "description": "原文存在未被保留的有效问答。",
        }]
        return response

    def test_prompt_has_fixed_criteria_and_no_business_examples(self) -> None:
        payload = {
            "case_uid": "QA_r2_2",
            "original_case": {"found": True, "raw_fields": {}},
            "cleaned_case": {"case_uid": "QA_r2_2", "qa_pairs": []},
        }
        dimensions = build_dimension_instruction(payload)
        issues = build_issue_instruction(payload)
        self.assertEqual(EVALUATION_PROMPT_VERSION, "3.2")
        self.assertIn("独立的技术问答质量维度评审员", DIMENSION_SYSTEM_PROMPT)
        self.assertIn("独立的技术问答质量问题诊断员", ISSUE_SYSTEM_PROMPT)
        self.assertIn("十二个评分维度", dimensions)
        self.assertIn("semantic_completeness", dimensions)
        self.assertIn("context_completeness", dimensions)
        self.assertNotIn("只能从以下 code 中选择", dimensions)
        self.assertNotIn('"issues"', dimensions)
        self.assertIn("只能从以下 code 中选择", issues)
        self.assertIn("source_limitation", issues)
        self.assertIn("qa_pair_index", issues)
        self.assertNotIn('"dimensions"', issues)
        self.assertEqual(set(MODEL_DIMENSION_SCHEMA["properties"]), {"dimensions", "reason"})
        self.assertEqual(set(MODEL_ISSUE_SCHEMA["properties"]), {"issues", "reason"})
        model_issue = MODEL_ISSUE_SCHEMA["properties"]["issues"]["items"]
        self.assertNotIn("answer_excerpt", model_issue["properties"])
        verification = build_issue_verification_instruction(
            {"raw_fields": {"问题描述": ["问题？"], "回复内容": ["待确认"]}},
            {"qa_pairs": []},
            [{"issue_index": 0, "issue": {"code": "missing_valid_qa"}}],
        )
        self.assertIn("独立的评估问题复核员", ISSUE_VERIFICATION_SYSTEM_PROMPT)
        self.assertIn("完整问题、回复和补充回复", verification)
        self.assertIn("每一条评估 issue", verification)
        self.assertIn("对每条 issue，分别核对其事实依据、code、origin、scope 和 severity", verification)
        self.assertNotIn("answer_excerpt", verification)
        self.assertIn("verification_data", verification)
        self.assertIn("judgments", MODEL_ISSUE_VERIFICATION_SCHEMA["properties"])
        reconciliation = build_issue_reconciliation_instruction(
            {"raw_fields": {"问题描述": ["问题？"], "回复内容": ["回答。"]}},
            {"qa_pairs": []},
            [{"claim_index": 0, "issue": {"code": "missing_valid_qa"}}],
            [],
        )
        excerpt = build_issue_excerpt_instruction(
            {"raw_fields": {"问题描述": ["问题？"], "回复内容": ["回答。"]}},
            {"qa_pairs": []},
            [{"claim_index": 0, "issue": {"code": "missing_valid_qa"}}],
            [{"issue_index": 0, "issue": {"code": "missing_valid_qa"}}],
        )
        self.assertIn("独立的 issue 摘录等价核对员", ISSUE_EXCERPT_SYSTEM_PROMPT)
        self.assertIn("excerpt_comparison_data", excerpt)
        self.assertIn("judgments", MODEL_ISSUE_EXCERPT_SCHEMA["properties"])
        self.assertIn("独立的已确认 issue 删除核对员", ISSUE_RECONCILIATION_SYSTEM_PROMPT)
        self.assertIn("先前获复核支持但本轮无等价项的判断", reconciliation)
        self.assertIn("两者都不是原文事实", reconciliation)
        self.assertIn("reconciliation_data", reconciliation)
        self.assertIn("judgments", MODEL_ISSUE_RECONCILIATION_SCHEMA["properties"])
        for instruction in (dimensions, issues):
            self.assertEqual(instruction.count("<evaluation_data>"), 1)
            self.assertEqual(instruction.count("</evaluation_data>"), 1)

    def test_prompt_calibrates_answerability_without_cross_branch_leakage(self) -> None:
        payload = {
            "case_uid": "QA_r2_2",
            "original_case": {"raw_fields": {"问题描述": ["对象如何配置？"], "回复内容": ["回复正文"]}},
            "cleaned_case": {"case_uid": "QA_r2_2", "qa_pairs": []},
        }
        dimensions = build_dimension_instruction(payload)
        issues = build_issue_instruction(payload)
        verification = build_issue_verification_instruction(
            payload["original_case"], payload["cleaned_case"], []
        )
        reconciliation = build_issue_reconciliation_instruction(
            payload["original_case"], payload["cleaned_case"], [], []
        )
        for instruction in (dimensions, issues):
            self.assertIn("只有原文有效回复解决同一命题", instruction)
            self.assertIn("原文未解决的具体需求不能因清洗未保留", instruction)
        self.assertIn("4 表示局部不足但当前知识单元仍可直接使用", dimensions)
        self.assertIn("已获回答需求中原文已有", dimensions)
        self.assertNotIn("只能从以下 code 中选择", dimensions)
        self.assertIn("不得只因原问更长", issues)
        self.assertIn("缺口的来源和影响范围须分别判断", issues)
        self.assertNotIn("评分时区分缺陷的实际影响", issues)
        self.assertIn("不能把原始答复不足归为清洗错误", verification)
        self.assertIn("缺陷程度被夸大时标 unsupported", verification)
        self.assertIn("区分原文信息不足与清洗造成的缺失", reconciliation)

    def test_validation_enforces_usability_thresholds_and_issue_shape(self) -> None:
        valid, errors = validate_evaluation_response(usable_response())
        self.assertIsNotNone(valid)
        self.assertEqual(errors, [])
        self.assertEqual(valid["score"], 97)
        self.assertEqual(valid["semantic_fidelity_score"], 100)
        self.assertEqual(valid["rag_readiness_score"], 95)
        self.assertTrue(valid["usable"])

        inconsistent = usable_response()
        inconsistent["dimensions"]["evidence_grounding"] = 3
        valid, errors = validate_evaluation_response(inconsistent)
        self.assertIsNone(valid)
        self.assertTrue(any("major/critical" in error for error in errors))

        invalid_code = unusable_response()
        invalid_code["issues"][0]["code"] = "Not Snake Case"
        valid, errors = validate_evaluation_response(invalid_code)
        self.assertIsNone(valid)
        self.assertTrue(any("固定 taxonomy" in error for error in errors))

        invalid_locator = unusable_response()
        invalid_locator["issues"][0]["qa_pair_index"] = 2
        valid, errors = validate_evaluation_response(invalid_locator, qa_pair_count=1)
        self.assertIsNone(valid)
        self.assertTrue(any("超出" in error for error in errors))

        invalid_excerpt = unusable_response()
        invalid_excerpt["issues"][0]["cleaned_excerpt"] = "不存在的清洗片段"
        valid, errors = validate_evaluation_response(
            invalid_excerpt,
            qa_pair_count=1,
            original_case={"raw_fields": {"回复内容": ["没有明确回复。"]}},
            cleaned_case={"qa_pairs": [{"answer": [{"text": "回答二。"}]}]},
        )
        self.assertIsNone(valid)
        self.assertTrue(any("不存在于 cleaned_case" in error for error in errors))

    def test_language_quality_three_fails_rag_hard_gate(self) -> None:
        response = usable_response()
        response["dimensions"]["language_quality"] = 3
        valid, errors = validate_evaluation_response(response)
        self.assertIsNone(valid)
        self.assertTrue(any("RAG 适配硬维度" in error for error in errors))

        response["issues"] = [{
            "severity": "major",
            "code": "language_impairment",
            "scope": "rag_readiness",
            "origin": "cleaning_error",
            "qa_pair_index": 0,
            "side": "answer",
            "original_excerpt": "原始明确回答。",
            "cleaned_excerpt": "表达不清的回答。",
            "description": "清洗回答含有影响理解的歧义。",
        }]
        valid, errors = validate_evaluation_response(
            response,
            qa_pair_count=1,
            original_case={"raw_fields": {"回复内容": ["原始明确回答。"]}},
            cleaned_case={"qa_pairs": [{"answer": [{"type": "text", "text": "表达不清的回答。"}]}]},
        )
        self.assertEqual(errors, [])
        self.assertIsNotNone(valid)
        self.assertFalse(valid["usable"])

    def test_independent_validators_do_not_force_cross_consistency(self) -> None:
        low = usable_response()
        low["dimensions"]["semantic_completeness"] = 3
        dimensions, dimension_errors = validate_dimension_response({
            "dimensions": low["dimensions"], "reason": "存在完整性疑虑。",
        })
        issues, issue_errors = validate_issue_response({
            "issues": [], "reason": "未发现可定位问题。",
        })
        self.assertEqual(dimension_errors, [])
        self.assertEqual(issue_errors, [])
        self.assertIsNotNone(dimensions)
        self.assertIsNotNone(issues)
        combined, cross_errors = validate_evaluation_response(low)
        self.assertIsNone(combined)
        self.assertTrue(any("语义保持硬维度" in error for error in cross_errors))

        malformed = unusable_response()["issues"][0]
        malformed["severity"] = []
        issues, issue_errors = validate_issue_response({
            "issues": [malformed], "reason": "错误结构。",
        })
        self.assertIsNone(issues)
        self.assertTrue(any("severity 不合法" in error for error in issue_errors))

    def test_missing_qa_uses_the_same_excerpt_rules_as_other_codes(self) -> None:
        question = "接口 A 支持吗？"
        original = {"raw_fields": {"问题描述": [question], "回复内容": ["不支持。"]}}
        cleaned = {"qa_pairs": []}
        response = self._missing_qa_response(question)
        valid, errors = validate_evaluation_response(
            response, original_case=original, cleaned_case=cleaned
        )
        self.assertEqual(errors, [])
        self.assertIsNotNone(valid)
        self.assertFalse(valid["usable"])

        response["issues"][0]["original_excerpt"] = "原文中不存在的问题？"
        valid, errors = validate_evaluation_response(response, original_case=original)
        self.assertIsNone(valid)
        self.assertTrue(any("不存在于 original_case" in error for error in errors))

        response["issues"][0]["original_excerpt"] = question
        response["issues"][0]["answer_excerpt"] = "不支持。"
        valid, errors = validate_evaluation_response(response, original_case=original)
        self.assertIsNone(valid)
        self.assertTrue(any("结构不合法" in error for error in errors))

    def test_missing_qa_excerpt_does_not_determine_answerability(self) -> None:
        cases = (
            ("r31", "哪些器件有涉及点胶？", "围坝防三防漆喷到BGA里面"),
            (
                "r52",
                "硬件上怎么连的？包括时钟和边带协商信号",
                "问题2，已提case确认中，case ID:7863667",
            ),
            ("r55", "SOC在识别到UFS里没东西会自动进入到USB BOOT模式？", "直接配死成0000"),
            (
                "r65",
                "需要MCU如何配合？",
                "2025/7/3：YW自行分析MCU如何配合",
            ),
            ("r71", "高速信号是否支持prbs31测试？", "0611：需要提case给Q"),
        )
        for case_id, question, reply in cases:
            with self.subTest(case_id=case_id):
                original = {"raw_fields": {"问题描述": [question], "回复内容": [reply]}}
                response = self._missing_qa_response(question)
                valid, errors = validate_evaluation_response(response, original_case=original)
                self.assertIsNotNone(valid)
                self.assertEqual(errors, [])

    def test_issue_verification_requires_exact_indices_and_valid_verdicts(self) -> None:
        judgments, errors = validate_issue_verification_response(
            {"judgments": [
                {"issue_index": 2, "verdict": "supported", "reason": "有原文证据。"},
                {"issue_index": 0, "verdict": "unsupported", "reason": "原文未回答。"},
            ]},
            [0, 2],
        )
        self.assertEqual(errors, [])
        self.assertEqual([item["issue_index"] for item in judgments], [0, 2])

        for response in (
            {"judgments": [{"issue_index": 0, "verdict": "supported", "reason": "有效"}]},
            {"judgments": [{"issue_index": True, "verdict": "supported", "reason": "有效"}]},
            {"judgments": [{"issue_index": 0, "verdict": [], "reason": "有效"}]},
        ):
            with self.subTest(response=response):
                judgments, errors = validate_issue_verification_response(response, [0, 2])
                self.assertIsNone(judgments)
                self.assertTrue(errors)

    def test_excerpt_mapping_requires_complete_and_matching_core(self) -> None:
        prior = unusable_response()["issues"][0]
        replacement = dict(prior, original_excerpt="明确回复")
        claims = [{"claim_index": 2, "issue": prior}]
        supported = [{"issue_index": 1, "issue": replacement}]
        valid_response = {"judgments": [{
            "claim_index": 2,
            "verdict": "equivalent",
            "replacement_issue_index": 1,
            "reason": "仅摘录方式不同，实际缺陷一致。",
        }]}
        judgments, errors = validate_issue_excerpt_response(
            valid_response, claims, supported
        )
        self.assertEqual(errors, [])
        self.assertEqual(judgments, valid_response["judgments"])

        invalid_responses = (
            {"judgments": []},
            {"judgments": [dict(valid_response["judgments"][0], replacement_issue_index=3)]},
            {"judgments": [dict(valid_response["judgments"][0], verdict="retracted")]},
            {"judgments": [dict(valid_response["judgments"][0], claim_index=True)]},
        )
        for response in invalid_responses:
            with self.subTest(response=response):
                judgments, errors = validate_issue_excerpt_response(
                    response, claims, supported
                )
                self.assertIsNone(judgments)
                self.assertTrue(errors)

        downgraded = [{"issue_index": 1, "issue": dict(replacement, severity="minor")}]
        judgments, errors = validate_issue_excerpt_response(
            valid_response, claims, downgraded
        )
        self.assertIsNone(judgments)
        self.assertTrue(any("六个分类定位字段不一致" in error for error in errors))

    def test_removal_review_requires_complete_verdicts(self) -> None:
        claims = [{"claim_index": 2, "issue": unusable_response()["issues"][0]}]
        accepted = {"judgments": [{
            "claim_index": 2, "verdict": "retracted", "reason": "原文已给出回答。",
        }]}
        self.assertEqual(
            validate_issue_reconciliation_response(accepted, claims),
            (accepted["judgments"], []),
        )
        for response in (
            {"judgments": []},
            {"judgments": [dict(accepted["judgments"][0], replacement_issue_index=None)]},
            {"judgments": [dict(accepted["judgments"][0], verdict="equivalent")]},
        ):
            with self.subTest(response=response):
                judgments, errors = validate_issue_reconciliation_response(response, claims)
                self.assertIsNone(judgments)
                self.assertTrue(errors)


    def test_deterministic_scores_apply_scope_and_severity_caps(self) -> None:
        usable = completed_result(usable_response())
        unusable = completed_result(unusable_response())
        self.assertEqual(
            calculate_evaluation_scores(usable["dimensions"], usable["issues"]),
            (97, 100, 95),
        )
        self.assertEqual(
            (
                unusable["score"],
                unusable["semantic_fidelity_score"],
                unusable["rag_readiness_score"],
            ),
            (40, 40, 40),
        )
        self.assertFalse(unusable["usable"])

    def test_source_information_origin_and_scope_are_model_selected(self) -> None:
        response = unusable_response()
        response["issues"][0].update({
            "code": "source_information_insufficient",
            "origin": "cleaning_error",
        })
        valid, errors = validate_evaluation_response(response, qa_pair_count=1)
        self.assertEqual(errors, [])
        self.assertIsNotNone(valid)
        self.assertEqual(valid["semantic_fidelity_score"], 40)
        self.assertEqual(valid["rag_readiness_score"], 40)

        response["issues"][0]["origin"] = "source_limitation"
        valid, errors = validate_evaluation_response(response, qa_pair_count=1)
        self.assertEqual(errors, [])
        self.assertIsNotNone(valid)
        self.assertEqual(valid["semantic_fidelity_score"], 40)

        source_limited = usable_response()
        source_limited["dimensions"]["answer_substance"] = 2
        source_limited["issues"] = [
            {
                "severity": "major",
                "code": "source_information_insufficient",
                "scope": "rag_readiness",
                "origin": "source_limitation",
                "qa_pair_index": 0,
                "side": "answer",
                "original_excerpt": "回答。",
                "cleaned_excerpt": "回答。",
                "description": "原始回复没有形成可复用技术信息。",
            }
        ]
        valid, errors = validate_evaluation_response(source_limited, qa_pair_count=1)
        self.assertEqual(errors, [])
        self.assertIsNotNone(valid)
        self.assertEqual(valid["semantic_fidelity_score"], 100)
        self.assertEqual(valid["rag_readiness_score"], 70)
        self.assertEqual(valid["score"], 70)
        self.assertFalse(valid["usable"])

    def test_summary_exposes_rate_coverage_scores_and_issue_counts(self) -> None:
        completed = [
            completed_result(usable_response()),
            completed_result(unusable_response()),
        ]
        summary = build_evaluation_summary(
            3, completed, [{"case_uid": "QA_r4_4", "error": "timeout"}]
        )
        self.assertEqual(summary["usability_rate"], 50.0)
        self.assertEqual(summary["strict_usability_rate"], 33.33)
        self.assertEqual(summary["evaluation_coverage_rate"], 66.67)
        self.assertEqual(summary["failed_cases"], 1)
        self.assertEqual(summary["average_score"], 68.5)
        self.assertEqual(summary["average_semantic_fidelity_score"], 70.0)
        self.assertEqual(summary["average_rag_readiness_score"], 67.5)
        self.assertEqual(summary["issue_counts"], {"ungrounded_claim": 1})

    def test_repair_prompt_keeps_previous_output_outside_evidence(self) -> None:
        dimension_repair = build_dimension_repair_instruction("previous", ["bad score"])
        issue_repair = build_issue_repair_instruction("previous", ["bad issue"])
        self.assertIn("不是原文事实", dimension_repair)
        self.assertIn("不是原文事实", issue_repair)
        self.assertIn("previous", dimension_repair)
        self.assertIn("previous", issue_repair)
        self.assertNotIn("issues 和 reason", dimension_repair)
        self.assertNotIn("dimensions 和 reason", issue_repair)

    def test_evaluation_schema_is_valid_json_schema(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is optional")
        schema = json.loads(
            (Path(__file__).parents[1] / "evaluation_schema.json").read_text(
                encoding="utf-8"
            )
        )
        jsonschema.Draft202012Validator.check_schema(schema)
        jsonschema.Draft202012Validator.check_schema(MODEL_DIMENSION_SCHEMA)
        jsonschema.Draft202012Validator.check_schema(MODEL_ISSUE_SCHEMA)
        jsonschema.Draft202012Validator.check_schema(MODEL_ISSUE_VERIFICATION_SCHEMA)
        jsonschema.Draft202012Validator.check_schema(MODEL_ISSUE_EXCERPT_SCHEMA)
        jsonschema.Draft202012Validator.check_schema(MODEL_ISSUE_RECONCILIATION_SCHEMA)
        self.assertEqual(set(schema["$defs"]["issue"]["properties"]["code"]["enum"]), set(ISSUE_CODES))
        self.assertEqual(schema["properties"]["evaluation_schema_version"]["const"], "2.2")
        self.assertEqual(EVALUATION_SCORE_VERSION, "1.1")
        self.assertEqual(schema["properties"]["evaluation_score_version"]["const"], EVALUATION_SCORE_VERSION)
        self.assertNotIn("answer_excerpt", schema["$defs"]["issue"]["properties"])
        model_issue = MODEL_ISSUE_SCHEMA["properties"]["issues"]["items"]
        self.assertEqual(set(schema["$defs"]["issue"]["required"]), set(model_issue["required"]))
        self.assertEqual(set(schema["$defs"]["issue"]["properties"]), set(model_issue["properties"]))


if __name__ == "__main__":
    unittest.main()
