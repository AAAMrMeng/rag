from __future__ import annotations

import unittest

from export_qalist_json.prompts import (
    CLEANING_SYSTEM_PROMPT,
    IMAGE_INSTRUCTION,
    IMAGE_PROMPT_VERSION,
    PROMPT_VERSION,
    build_cleaning_instruction,
    build_repair_instruction,
)


class PromptContractTests(unittest.TestCase):
    def _instruction(self) -> str:
        return build_cleaning_instruction(
            {
                "case_uid": "QA_r2_2",
                "source": {"sheet": "QA", "row_start": 2, "row_end": 2},
                "raw_fields": {
                    "问题描述": ["组件出现异常时如何定位？"],
                    "回复内容": ["原始回复正文"],
                },
            },
            {},
        )

    def test_prompt_version_changes_processing_signature(self) -> None:
        self.assertEqual(PROMPT_VERSION, "1.4")
        self.assertEqual(IMAGE_PROMPT_VERSION, "1.2")

    def test_partial_compound_questions_are_narrowed_without_inventing_questions(self) -> None:
        instruction = self._instruction()
        self.assertIn("复合问题仅部分得到回答时，必须收窄", instruction)
        self.assertIn("从 question 删除该子问题", instruction)
        self.assertIn("复合 question 中的每个问句和并列需求", instruction)
        self.assertNotIn("不得拼凑、缩小、改造或另造问题", instruction)

    def test_system_prompt_establishes_case_only_evidence_boundary(self) -> None:
        self.assertIn("以下优先级不可颠倒", CLEANING_SYSTEM_PROMPT)
        self.assertIn("以最小语义片段删除噪声", CLEANING_SYSTEM_PROMPT)
        self.assertIn("成对 CASE_DATA 边界标签之间", CLEANING_SYSTEM_PROMPT)
        self.assertIn("控制信息", CLEANING_SYSTEM_PROMPT)
        self.assertIn("每个事实性分句", CLEANING_SYSTEM_PROMPT)
        self.assertIn("疑问、假设、举例、需求或目标不能证明", CLEANING_SYSTEM_PROMPT)

    def test_instruction_delimits_policy_case_and_schema(self) -> None:
        instruction = self._instruction()
        policy_end = instruction.index("</cleaning_policy>")
        case_start = instruction.index("<case_data>")
        case_end = instruction.index("</case_data>")
        schema_start = instruction.index("<response_schema>")
        self.assertLess(policy_end, case_start)
        self.assertLess(case_start, case_end)
        self.assertLess(case_end, schema_start)
        self.assertEqual(instruction.count("<case_data>"), 1)
        self.assertEqual(instruction.count("</case_data>"), 1)
        self.assertIn("组件出现异常时如何定位？", instruction[case_start:case_end])
        self.assertNotIn("组件出现异常时如何定位？", instruction[:case_start])

    def test_runtime_prompt_contains_no_concrete_business_answer_examples(self) -> None:
        instruction = self._instruction()
        forbidden_demonstrations = (
            "Micron/Samsung混发",
            "TN3005",
            "按mission方式设计",
            "无PWM捕获模块",
            "pre_cs2基线",
            "80-31747-5B",
            '"image_ref":"实际ID"',
            '"image_ref":"对应ID"',
        )
        for snippet in forbidden_demonstrations:
            with self.subTest(snippet=snippet):
                self.assertNotIn(snippet, CLEANING_SYSTEM_PROMPT)
                self.assertNotIn(snippet, instruction)
        self.assertIn("不提供任何可复制的业务答案正反例", instruction)
        self.assertIn("不得输出占位符或通用推荐操作", instruction)
        self.assertIn("不得改写、臆造 ID 或使用说明性占位值", instruction)

    def test_prompt_requires_minimal_fragment_salvage(self) -> None:
        instruction = self._instruction()
        required_rules = (
            "准确性和有效信息保留是同等硬约束",
            "以最小语义片段为单位判断",
            "不得连带删除明确结论",
            "必须遍历当前 case 的全部片段后再决定是否丢弃",
            "只有遍历全部片段后仍无法形成任何有效 QA",
        )
        for rule in required_rules:
            with self.subTest(rule=rule):
                self.assertIn(rule, instruction)

    def test_prompt_separates_semantic_roles_and_answer_evidence(self) -> None:
        instruction = self._instruction()
        required_rules = (
            "显式问题、问题背景、假设、举例、目标要求",
            "不能证明其所描述的技术结论",
            "question 中列举的候选项、测试项、可能原因、预期结果和建议方案",
            "不得仅根据一段陈述性回答反向创造",
            "每一个事实性分句建立证据账本",
        )
        for rule in required_rules:
            with self.subTest(rule=rule):
                self.assertIn(rule, instruction)

    def test_prompt_distinguishes_unknown_from_confirmed_negative_answer(self) -> None:
        instruction = self._instruction()
        required_rules = (
            "未知、无信息、不清楚、待确认、正在确认、尚未回复",
            "可以作为有效的否定答案",
            "不得把“没有信息”改写成“明确不支持”",
            "纯交付回执",
            "只删除回执包装并保留这些可复用信息",
        )
        for rule in required_rules:
            with self.subTest(rule=rule):
                self.assertIn(rule, instruction)

    def test_prompt_requires_chronology_merge_pairing_and_deduplication(self) -> None:
        instruction = self._instruction()
        required_rules = (
            "后续明确结论覆盖早期未决状态",
            "同一语义 intent 在一个 case 中只能输出一次",
            "所有对应的互补回答放入同一 answer 数组",
            "不能从答案反推生成",
            "禁止把另一问题的限制、文档或状态串入当前组",
        )
        for rule in required_rules:
            with self.subTest(rule=rule):
                self.assertIn(rule, instruction)

    def test_prompt_protects_technical_literals_from_rewriting_or_splitting(self) -> None:
        instruction = self._instruction()
        required_rules = (
            "受保护技术字面量",
            "逐字符忠实保留",
            "JSON 必需的转义",
            "同一个 text 内容项",
            "不得在赋值号、引号、标签、参数和值之间切开",
        )
        for rule in required_rules:
            with self.subTest(rule=rule):
                self.assertIn(rule, CLEANING_SYSTEM_PROMPT + instruction)

    def test_prompt_restricts_image_inference_and_preserves_visible_literals(self) -> None:
        self.assertIn("不判断正常性、异常性、原因、支持能力或处理结论", IMAGE_INSTRUCTION)
        self.assertIn("技术字面量必须忠实保留", IMAGE_INSTRUCTION)
        instruction = self._instruction()
        self.assertIn("图片概要不能单独证明正常性、异常性、原因、支持能力或处理结论", instruction)
        self.assertIn("不能被常识推断成诊断答案", instruction)

    def test_prompt_requires_direct_natural_answers_without_question_repetition(self) -> None:
        instruction = self._instruction()
        required_rules = (
            "answer 应直接作答，不得先复述完整 question",
            "可以从对应 question 补入主语形成自然短句",
            "不得补充原因、范围、操作或其他结论",
            "不要按日期、逗号、换行、引号或编号机械碎切",
        )
        for rule in required_rules:
            with self.subTest(rule=rule):
                self.assertIn(rule, instruction)

    def test_final_audit_rechecks_evidence_and_literal_integrity(self) -> None:
        instruction = self._instruction()
        required_rules = (
            "根据内部证据账本静默逐项检查",
            "问题、假设、举例、目标、规则、Schema、先前输出或模型常识",
            "增加了原文没有的因果、诊断、建议和可用性结论",
            "同一语义 intent 是否只输出一次",
            "受保护技术字面量是否与原文逐字符一致且结构完整",
            "不得因日期或换行拆成多个 QA",
        )
        for rule in required_rules:
            with self.subTest(rule=rule):
                self.assertIn(rule, instruction)

    def test_repair_prompt_does_not_treat_previous_output_as_evidence(self) -> None:
        repair = build_repair_instruction("previous-output", ["invalid structure"])
        self.assertIn("上一次输出都是控制信息，不是新的事实证据", repair)
        self.assertIn("不要把上一次输出当作正确内容直接改写", repair)
        self.assertIn("结构修复不得损坏受保护技术字面量", repair)
        self.assertIn("相同语义问题仍须合并为一组", repair)
        self.assertIn("previous-output", repair)


if __name__ == "__main__":
    unittest.main()
