from __future__ import annotations

import unittest

from export_qalist_json.coverage_audit import (
    AUDIT_VERSION,
    audit_decision,
    build_audit_instruction,
    build_targeted_repair_instruction,
    build_unattributed_question_repair_instruction,
    validate_audit_response,
)


class CoverageAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original = {
            "raw_fields": {
                "问题描述": ["接口 A 支持吗？"],
                "回复内容": ["仅版本 2 支持接口 A。"],
            }
        }
        self.candidate = {
            "qa_pairs": [
                {
                    "question": [{"type": "text", "text": "接口 A 支持吗？"}],
                    "answer": [{"type": "text", "text": "支持接口 A。"}],
                }
            ]
        }
        self.response = {
            "answerable_intents": [
                {
                    "question_excerpt": "接口 A 支持吗？",
                    "answer_excerpt": "仅版本 2 支持接口 A。",
                    "matched_qa_pair_index": 0,
                }
            ],
            "issues": [
                {
                    "code": "context_omission",
                    "original_excerpt": "仅版本 2 支持接口 A。",
                    "cleaned_excerpt": "支持接口 A。",
                    "qa_pair_index": 0,
                    "description": "版本限制丢失",
                }
            ],
            "uncertain": False,
            "reason": "版本限制遗漏",
        }

    def test_valid_audit_has_exact_source_locations(self) -> None:
        audit, errors = validate_audit_response(
            self.response, self.original, self.candidate
        )
        self.assertEqual(errors, [])
        self.assertEqual(
            audit["answerable_intents"][0]["answer_location"],
            {"field": "回复内容", "value_index": 0, "excerpt": "仅版本 2 支持接口 A。"},
        )
        self.assertEqual(audit_decision(audit), "repair")

    def test_rejects_invented_evidence_and_out_of_range_pair(self) -> None:
        self.response["answerable_intents"][0]["answer_excerpt"] = "版本 3 支持"
        self.response["issues"][0]["qa_pair_index"] = 2
        audit, errors = validate_audit_response(
            self.response, self.original, self.candidate
        )
        self.assertIsNone(audit)
        self.assertTrue(any("answer_excerpt" in error for error in errors))
        self.assertTrue(any("越界" in error for error in errors))

    def test_empty_case_passes_without_invented_intent(self) -> None:
        response = {
            "answerable_intents": [], "issues": [],
            "uncertain": False, "reason": "原文仅有待回复状态",
        }
        audit, errors = validate_audit_response(
            response, {"raw_fields": {"回复内容": ["待回复"]}}, {"qa_pairs": []}
        )
        self.assertEqual(errors, [])
        self.assertEqual(audit_decision(audit), "pass")

    def test_rejects_missing_issue_when_every_answered_intent_is_matched(self) -> None:
        original = {
            "raw_fields": {
                "问题描述": [
                    "哪些器件有涉及点胶？具体用途是什么？具体点了哪些胶水，对应胶水的厂家和型号。"
                ],
                "回复内容": ["围坝防三防漆喷到BGA里面"],
            }
        }
        candidate = {
            "qa_pairs": [{
                "question": [{"type": "text", "text": "点胶的具体用途是什么？"}],
                "answer": [{"type": "text", "text": "围坝防三防漆喷到BGA里面"}],
            }]
        }
        response = {
            "answerable_intents": [{
                "question_excerpt": "具体用途是什么？",
                "answer_excerpt": "围坝防三防漆喷到BGA里面",
                "matched_qa_pair_index": 0,
            }],
            "issues": [{
                "code": "missing_valid_qa",
                "original_excerpt": "具体点了哪些胶水，对应胶水的厂家和型号",
                "cleaned_excerpt": "",
                "qa_pair_index": None,
                "description": "原文未回答胶水型号，候选未保留",
            }],
            "uncertain": False,
            "reason": "仅用途得到回答",
        }
        audit, errors = validate_audit_response(response, original, candidate)
        self.assertIsNone(audit)
        self.assertTrue(any("必须引用未匹配的已回答需求" in error for error in errors))

    def test_missing_issue_must_identify_its_unmatched_answered_intent(self) -> None:
        original = {
            "raw_fields": {
                "问题描述": ["接口 A 支持吗？接口 B 支持吗？"],
                "回复内容": ["接口 A 支持。接口 B 不支持。"],
            }
        }
        response = {
            "answerable_intents": [{
                "question_excerpt": "接口 A 支持吗？",
                "answer_excerpt": "接口 A 支持。",
                "matched_qa_pair_index": 0,
            }, {
                "question_excerpt": "接口 B 支持吗？",
                "answer_excerpt": "接口 B 不支持。",
                "matched_qa_pair_index": None,
            }],
            "issues": [{
                "code": "missing_valid_qa",
                "original_excerpt": "接口 B 支持吗？",
                "cleaned_excerpt": "",
                "qa_pair_index": None,
                "description": "接口 B 的否定答复没有进入候选",
            }],
            "uncertain": False,
            "reason": "遗漏接口 B",
        }
        audit, errors = validate_audit_response(response, original, self.candidate)
        self.assertEqual(errors, [])
        self.assertEqual(audit_decision(audit), "repair")
        response["issues"][0]["original_excerpt"] = "接口 A 支持吗？"
        audit, errors = validate_audit_response(response, original, self.candidate)
        self.assertIsNone(audit)
        self.assertTrue(any("必须引用未匹配的已回答需求" in error for error in errors))

    def test_prompts_limit_partial_answers_to_answered_subquestions(self) -> None:
        self.assertEqual(AUDIT_VERSION, "1.3")
        instruction = build_audit_instruction(self.original, self.candidate)
        self.assertIn("先拆分复合问题", instruction)
        self.assertIn("候选 question 未混入原文未回答的子问题", instruction)
        self.assertIn("原文未回答的子问题不属于遗漏", instruction)
        self.assertIn("不能把多个子问合成一个已回答的 question_excerpt", instruction)
        self.assertIn("报告 qa_misalignment", instruction)
        repair = build_targeted_repair_instruction(self.candidate, {"issues": []})
        self.assertIn("从候选 question 中删去未被回答的子问题", repair)
        self.assertIn("不得为未回答部分补造答案", repair)
        invalid_audit_repair = build_unattributed_question_repair_instruction(
            self.candidate, "逐字保留的子问题缺少独立定位"
        )
        self.assertIn("先前 <case_data> 的原始证据", invalid_audit_repair)
        self.assertIn("不证明原文已经或尚未回答", invalid_audit_repair)
        self.assertIn("只保留原文明示且由原文回复直接回答的子问题", invalid_audit_repair)

    def test_rejects_r31_style_compound_question_false_pass(self) -> None:
        original = {
            "raw_fields": {
                "问题描述": ["哪些器件有涉及点胶？具体用途是什么？具体点了哪些胶水？"],
                "回复内容": ["围坝防三防漆喷到BGA里面"],
            }
        }
        candidate = {
            "qa_pairs": [{
                "question": [{"type": "text", "text": "哪些器件有涉及点胶？具体用途是什么？"}],
                "answer": [{"type": "text", "text": "围坝防三防漆喷到BGA里面。"}],
            }]
        }
        false_pass = {
            "answerable_intents": [{
                "question_excerpt": "哪些器件有涉及点胶？具体用途是什么？",
                "answer_excerpt": "围坝防三防漆喷到BGA里面",
                "matched_qa_pair_index": 0,
            }],
            "issues": [],
            "uncertain": False,
            "reason": "只回答了用途，候选已覆盖",
        }
        audit, errors = validate_audit_response(false_pass, original, candidate)
        self.assertIsNone(audit)
        self.assertEqual(sum("缺少独立的已回答需求" in error for error in errors), 2)

        detected = {
            **false_pass,
            "answerable_intents": [{
                "question_excerpt": "具体用途是什么？",
                "answer_excerpt": "围坝防三防漆喷到BGA里面",
                "matched_qa_pair_index": None,
            }],
            "issues": [{
                "code": "qa_misalignment",
                "original_excerpt": "哪些器件有涉及点胶？",
                "cleaned_excerpt": "哪些器件有涉及点胶？具体用途是什么？",
                "qa_pair_index": 0,
                "description": "候选混入原文未回答的器件问题",
            }],
            "reason": "仅用途得到回答，候选问题范围过宽",
        }
        audit, errors = validate_audit_response(detected, original, candidate)
        self.assertEqual(errors, [])
        self.assertEqual(audit_decision(audit), "repair")

        narrowed = {
            "qa_pairs": [{
                "question": [{"type": "text", "text": "点胶的具体用途是什么？"}],
                "answer": candidate["qa_pairs"][0]["answer"],
            }]
        }
        corrected = {
            **false_pass,
            "answerable_intents": [{
                "question_excerpt": "具体用途是什么？",
                "answer_excerpt": "围坝防三防漆喷到BGA里面",
                "matched_qa_pair_index": 0,
            }],
        }
        audit, errors = validate_audit_response(corrected, original, narrowed)
        self.assertEqual(errors, [])
        self.assertEqual(audit_decision(audit), "pass")

    def test_copied_multiple_answered_questions_can_share_one_pair(self) -> None:
        original = {
            "raw_fields": {
                "问题描述": ["接口 A 支持吗？接口 B 支持吗？"],
                "回复内容": ["接口 A 支持。接口 B 不支持。"],
            }
        }
        candidate = {
            "qa_pairs": [{
                "question": [{"type": "text", "text": "接口 A 支持吗？接口 B 支持吗？"}],
                "answer": [{"type": "text", "text": "接口 A 支持。接口 B 不支持。"}],
            }]
        }
        audit_response = {
            "answerable_intents": [{
                "question_excerpt": "接口 A 支持吗？",
                "answer_excerpt": "接口 A 支持。",
                "matched_qa_pair_index": 0,
            }, {
                "question_excerpt": "接口 B 支持吗？",
                "answer_excerpt": "接口 B 不支持。",
                "matched_qa_pair_index": 0,
            }],
            "issues": [],
            "uncertain": False,
            "reason": "两个子问题均已回答",
        }
        audit, errors = validate_audit_response(audit_response, original, candidate)
        self.assertEqual(errors, [])
        self.assertEqual(audit_decision(audit), "pass")


if __name__ == "__main__":
    unittest.main()
