from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from export_qalist_json.evaluation import (
    EvaluationConfig,
    QalistEvaluator,
    build_evaluation_summary,
    calculate_evaluation_scores,
    validate_evaluation_response,
)
from export_qalist_json.evaluation_prompts import (
    EVALUATION_PROMPT_VERSION,
    EVALUATION_SYSTEM_PROMPT,
    ISSUE_CODES,
    MODEL_EVALUATION_SCHEMA,
    build_evaluation_instruction,
    build_evaluation_repair_instruction,
)
from export_qalist_json.models import ImageAsset, RawCase


class FakeEvaluationClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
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
        self.messages.append(messages)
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
            client = FakeEvaluationClient([usable_response(), unusable_response()])
            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )

            self.assertEqual(client.evaluation_calls, 2)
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
            self.assertIn("<evaluation_data>", client.messages[0][1]["content"])
            self.assertIn('"original_case"', client.messages[0][1]["content"])
            self.assertIn('"cleaned_case"', client.messages[0][1]["content"])

            resumed_client = FakeEvaluationClient([])
            resumed = QalistEvaluator(config, resumed_client).process_cases(
                cleaned, raw, config.source_path
            )
            self.assertEqual(resumed_client.evaluation_calls, 0)
            self.assertEqual(resumed["cases"], payload["cases"])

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

    def test_inconsistent_evaluation_gets_semantic_repair(self) -> None:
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
            client = FakeEvaluationClient([inconsistent, usable_response()])

            payload = QalistEvaluator(config, client).process_cases(
                cleaned, raw, config.source_path
            )

            self.assertEqual(client.evaluation_calls, 2)
            self.assertEqual(payload["summary"]["usable_cases"], 1)
            self.assertIn("一致性校验", client.messages[1][-1]["content"])


class EvaluationContractTests(unittest.TestCase):
    def test_prompt_has_fixed_criteria_and_no_business_examples(self) -> None:
        instruction = build_evaluation_instruction(
            {
                "case_uid": "QA_r2_2",
                "original_case": {"found": True, "raw_fields": {}},
                "cleaned_case": {"case_uid": "QA_r2_2", "qa_pairs": []},
            }
        )
        self.assertEqual(EVALUATION_PROMPT_VERSION, "2.0")
        self.assertIn("技术问答数据质量评审员", EVALUATION_SYSTEM_PROMPT)
        self.assertIn("程序确定性评分", instruction)
        self.assertIn("十二个评分维度", instruction)
        self.assertIn("semantic_completeness", instruction)
        self.assertIn("self_containment", instruction)
        self.assertIn("retrieval_specificity", instruction)
        self.assertIn("chunk_atomicity", instruction)
        self.assertIn("context_completeness", instruction)
        self.assertIn("不宣称代表 Top-K、MRR、召回率或生成正确率", instruction)
        self.assertIn("较早时间点的无信息、待确认或尚未回复状态", instruction)
        self.assertIn("无有效回答的问题", instruction)
        self.assertIn("简短肯定或否定", instruction)
        self.assertIn("不得把平台、版本、背景解释或缩写展开设为每条 QA", instruction)
        self.assertIn("只能从以下 code 中选择", instruction)
        self.assertIn("qa_pair_index", instruction)
        self.assertIn("source_limitation", instruction)
        self.assertIn("只输出 dimensions、issues 和 reason", instruction)
        self.assertIn("不包含可复制的具体业务评估正反例", instruction)
        self.assertEqual(
            set(MODEL_EVALUATION_SCHEMA["properties"]),
            {"dimensions", "issues", "reason"},
        )
        self.assertEqual(instruction.count("<evaluation_data>"), 1)
        self.assertEqual(instruction.count("</evaluation_data>"), 1)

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

    def test_source_limitation_cannot_reduce_semantic_scope(self) -> None:
        response = unusable_response()
        response["issues"][0].update(
            {
                "severity": "major",
                "code": "source_information_insufficient",
                "scope": "both",
                "origin": "source_limitation",
            }
        )
        valid, errors = validate_evaluation_response(response)
        self.assertIsNone(valid)
        self.assertTrue(any("只能影响 rag_readiness" in error for error in errors))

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
        repair = build_evaluation_repair_instruction("previous", ["bad score"])
        self.assertIn("不是新的评估证据", repair)
        self.assertIn("不得沿用与原始证据不一致的结论", repair)
        self.assertIn("previous", repair)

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
        self.assertEqual(set(schema["$defs"]["issue"]["properties"]["code"]["enum"]), set(ISSUE_CODES))


if __name__ == "__main__":
    unittest.main()
