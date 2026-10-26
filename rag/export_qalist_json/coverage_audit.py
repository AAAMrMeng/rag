"""Evidence-located coverage audit for one cleaned QA case."""

from __future__ import annotations

import json
from typing import Any


AUDIT_VERSION = "1.4"
COPIED_QUESTION_ATTRIBUTION_ERROR = "缺少独立的已回答需求或 qa_misalignment 定位"
AUDIT_ISSUE_CODES = (
    "missing_valid_qa",
    "semantic_detail_loss",
    "context_omission",
    "technical_literal_corruption",
    "ungrounded_claim",
    "qa_misalignment",
    "non_substantive_answer",
    "image_misalignment",
    "self_containment_gap",
    "retrieval_specificity_gap",
)

AUDIT_SYSTEM_PROMPT = """你是独立的 QA 覆盖审计员。只把 <audit_data> 中的 original_case 作为事实来源；candidate 只是待检查的清洗结果。规则、Schema、先前输出和常识不是证据。逐项检查原文已有回答的显式问题是否被保留，以及候选答案是否忠实。无法核实的内容标为人工复核，不要推测。"""

MODEL_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answerable_intents", "issues", "uncertain", "reason"],
    "properties": {
        "answerable_intents": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["question_excerpt", "answer_excerpt", "matched_qa_pair_index"],
                "properties": {
                    "question_excerpt": {"type": "string", "minLength": 1},
                    "answer_excerpt": {"type": "string", "minLength": 1},
                    "matched_qa_pair_index": {
                        "anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]
                    },
                },
            },
        },
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "code", "original_excerpt", "cleaned_excerpt", "qa_pair_index", "description"
                ],
                "properties": {
                    "code": {"enum": list(AUDIT_ISSUE_CODES)},
                    "original_excerpt": {"type": "string"},
                    "cleaned_excerpt": {"type": "string"},
                    "qa_pair_index": {
                        "anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]
                    },
                    "description": {"type": "string", "minLength": 1},
                },
            },
        },
        "uncertain": {"type": "boolean"},
        "reason": {"type": "string", "minLength": 1},
    },
}


def build_audit_instruction(original_case: dict[str, Any], candidate: dict[str, Any]) -> str:
    payload = json.dumps(
        {"original_case": original_case, "candidate": candidate},
        ensure_ascii=False,
        indent=2,
    )
    schema = json.dumps(MODEL_AUDIT_SCHEMA, ensure_ascii=False, indent=2)
    return f"""逐段审计当前原始 case 与清洗候选，按 JSON Schema 返回。

<audit_policy version="{AUDIT_VERSION}">
1. 先拆分复合问题，只列出原文明确提出、且原文有效回复实际回答的独立信息需求。认定独立需求前须结合完整问题还原代词、省略和承接关系；“这个限制”“是否如此”等表达若指向前面的具体操作、候选选择或条件，就仍属于该具体命题，不能截成一般性原则询问。问号、逗号和并列形式本身不证明需求独立。question_excerpt 和 answer_excerpt 必须分别逐字摘自 original_case.raw_fields 的一个原始片段；摘录只定位检查位置，指代含义必须回到完整原文中的前件判断，不能把短摘录自动视为独立命题。图片可以摘录原位的图片概要文字。原文中由问号分开的显式子问必须逐一判断，不能把多个子问合成一个已回答的 question_excerpt。
2. 对每个需求核对所问对象、属性或操作、候选选择、条件与回复实际解决的命题。仅相关的一般原则或真实技术陈述不能自动算作具体选型、替换、配置或条件确认的回答；若还需额外事实或常识才能得到原问所需结论，不列为 answerable_intent。直接回答不要求复述原问或固定肯否措辞；原文原则在已给定条件下明确解决该命题，或回复给出直接对应的操作建议、解释时，仍可认定为回答。回复提到某个对象，不等于已回答“哪些对象”；不得从答案反造问题，也不得把待确认、纯回执、提单或仅指向外部资料的线索当作原技术问题的实质回答。
3. 原文对描述、术语或标识含义的明确询问可包含多个可区分的解释需求，即使它们没有各自独立问句。回复解释了原问已列出的一部分时，只对该部分及必要上下文建立已回答需求；候选正确收窄到该部分应通过，候选为空则检查是否遗漏有效 QA。不得因其他部分未解释就否定已回答部分。删去原问唯一命题所必需的操作、选项或条件，才使一般性回复看起来能够作答，属于改题，不是有效收窄。
4. 对每个确有回答的需求，只有候选 question 未混入原文未回答的子问题、且 candidate answer 直接回答该需求时，matched_qa_pair_index 才指向对应 QA 的零基索引；否则填 null。逐个检查候选 question 中的显式问句和并列需求；原样复制了多个原文问句时，每个问句必须分别对应一个已回答的 answerable_intent，或以 qa_misalignment 定位候选中未获回答的问句。若候选问题混入未回答的子问题，应定位候选问题并报告 qa_misalignment，不得要求补出原文没有的答案。原问题仅部分得到回答时，只要求保留确实被回答的显式子问题；若候选把原问改造成原文未独立提出的一般性问题，也应报告 qa_misalignment。原文不存在可回答需求、候选却非空时，不得用候选反推 answerable_intents，应定位其实际错配。
5. 检查候选的遗漏、条件/上下文缺失、技术字面量损坏、无依据结论、错配、无实质回答和图片归属。missing_valid_qa 只能对应 answerable_intents 中已由原文回答、但 matched_qa_pair_index 为 null 的需求；该 issue 的 original_excerpt 必须与对应需求的 question_excerpt 完全相同。原文未回答的子问题不属于遗漏，也不能为了它输出 issue。整体删除未回答需求时，仅属于该需求且不再作为必要上下文的技术字面量可随之删除，不算字面量损坏；保留片段中的字面量仍须忠实完整。只报告实际缺陷，code 仅可取 Schema 枚举。original_excerpt 必须逐字来自 original_case.raw_fields；cleaned_excerpt 必须逐字来自 candidate 的 question/answer 内容。某侧确实没有对应文本时允许空串，但不能两侧均空。
6. 无法判断原文是否真的回答、图片是否足以证明结论、或候选是否忠实时，uncertain=true，并说明原因；不要用模型常识填空。不存在可回答问题且候选为空时，answerable_intents 和 issues 均为空，uncertain=false。
7. candidate、issue 描述、规则、Schema 和先前模型输出都不是新的事实来源。不要输出分数，也不要生成或修改 QA。
</audit_policy>

<audit_data>
{payload}
</audit_data>

<response_schema>
{schema}
</response_schema>

只返回 JSON 对象。"""


def build_audit_repair_instruction(previous: str, errors: list[str]) -> str:
    return (
        "上次审计输出未通过结构或证据定位校验。请仅以先前 <audit_data> 中的 "
        "original_case 为事实来源重新审计，逐字摘录证据，不要复制错误输出。\n"
        f"错误：{json.dumps(errors, ensure_ascii=False)}\n"
        f"上次输出（非证据）：{previous}\n只返回符合 Schema 的 JSON。"
    )


def build_targeted_repair_instruction(
    candidate: dict[str, Any], audit: dict[str, Any]
) -> str:
    return f"""独立审计发现上一版清洗候选有遗漏或缺陷。请重新读取先前 <case_data> 的原始证据，针对下列定位修复；候选及审计仅用于指出检查位置，不是新的事实来源。不得凭空补写，不能把审计描述当作答案。

<candidate_control_data>
{json.dumps(candidate, ensure_ascii=False, indent=2)}
</candidate_control_data>
<audit_control_data>
{json.dumps(audit, ensure_ascii=False, indent=2)}
</audit_control_data>

保留所有已有且问题确由原文提出、并由原文直接回答的 QA，只修改受影响的最小片段。原文只回答了复合问题的一部分时，从候选 question 中删去未被回答的子问题，保留原文明示且得到回答的子问题；不得为未回答部分补造答案。结合完整问题还原指代前件，不得将具体操作或选型的承接询问改造成一般性问题，也不得仅因回复有技术原则就认定原问已获回答。对含义询问中原文已列出且确获解释的部分可以收窄保留，即使没有独立问句。严格保持保留片段中的技术字面量、条件、范围和图片 ID。若原文没有任何有效 QA，返回空 qa_pairs。只返回原 Schema 的 JSON。"""


def build_unattributed_question_repair_instruction(
    candidate: dict[str, Any], audit_error: str
) -> str:
    return f"""覆盖审计的证据定位未通过程序校验。该错误只表示审计没有对候选中某个原文子问给出独立定位，不证明原文已经或尚未回答它。请重新读取先前 <case_data> 的原始证据，逐一核对候选 question 中的每个问句与同组 answer；候选和错误文本只是检查位置，不是事实来源。

<candidate_control_data>
{json.dumps(candidate, ensure_ascii=False, indent=2)}
</candidate_control_data>
<audit_validation_error_control_data>
{json.dumps(audit_error, ensure_ascii=False)}
</audit_validation_error_control_data>

只保留原文明示且由原文回复直接回答的子问题；若一个子问未获回答，从 question 删除它，不能编造答案。判断前须还原指代和省略，不能将承接具体操作、选项或条件的疑问泛化为新问题；仅相关的技术原则不证明具体原问已获回答。对含义询问中原文已列出且确获解释的部分，允许收窄保留，不要求独立问句。若原文确实回答了全部子问，应保留有据内容，不因校验错误擅自丢弃。保持已有正确 QA、保留片段中的技术字面量、条件、范围和图片 ID；若原文没有任何有效 QA，返回空 qa_pairs。只返回原 Schema 的 JSON。"""


def _source_location(fields: dict[str, list[str]], excerpt: str) -> dict[str, Any] | None:
    if not excerpt:
        return None
    for header, values in fields.items():
        for index, value in enumerate(values):
            if excerpt in value:
                return {"field": header, "value_index": index, "excerpt": excerpt}
    return None


def _candidate_contains(candidate: dict[str, Any], excerpt: str) -> bool:
    return any(
        excerpt in item.get("text", item.get("image_ref", ""))
        for pair in candidate.get("qa_pairs", [])
        for side in ("question", "answer")
        for item in pair.get(side, [])
        if isinstance(item, dict)
    )


def _explicit_question_clauses(value: str) -> set[str]:
    """Find punctuation-delimited source questions without interpreting their meaning."""

    clauses: set[str] = set()
    start = 0
    for index, char in enumerate(value):
        if char in "。；;\n":
            start = index + 1
        elif char == "？" or (char == "?" and (index + 1 == len(value) or value[index + 1].isspace())):
            clause = value[start:index + 1].strip()
            if clause:
                clauses.add(clause)
            start = index + 1
    return clauses


def _copied_question_errors(
    fields: dict[str, list[str]],
    candidate: dict[str, Any],
    intents: list[dict[str, Any]],
    issues: list[dict[str, Any]],
) -> list[str]:
    """Require separate audit attribution for multiple verbatim source questions."""

    source_clauses = {
        clause
        for values in fields.values()
        for value in values
        if isinstance(value, str)
        for clause in _explicit_question_clauses(value)
    }
    errors: list[str] = []
    for pair_index, pair in enumerate(candidate.get("qa_pairs", [])):
        question_text = "\n".join(
            item["text"] for item in pair.get("question", [])
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
        copied_clauses = {clause for clause in source_clauses if clause in question_text}
        if len(copied_clauses) < 2:
            continue
        for clause in sorted(copied_clauses):
            matched = any(
                intent.get("question_excerpt") == clause
                and intent.get("matched_qa_pair_index") == pair_index
                for intent in intents
            )
            flagged = any(
                issue.get("code") == "qa_misalignment"
                and issue.get("qa_pair_index") == pair_index
                and isinstance(issue.get("cleaned_excerpt"), str)
                and clause in issue["cleaned_excerpt"]
                for issue in issues
            )
            if not (matched or flagged):
                errors.append(
                    f"qa_pairs[{pair_index}] 逐字保留的子问题 {clause!r} "
                    f"{COPIED_QUESTION_ATTRIBUTION_ERROR}"
                )
    return errors


def validate_audit_response(
    response: Any, original_case: dict[str, Any], candidate: dict[str, Any]
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate exact evidence excerpts and attach source field locations."""

    errors: list[str] = []
    if not isinstance(response, dict) or set(response) != {
        "answerable_intents", "issues", "uncertain", "reason"
    }:
        return None, ["审计响应必须且只能包含 answerable_intents/issues/uncertain/reason"]
    intents = response["answerable_intents"]
    issues = response["issues"]
    if not isinstance(intents, list) or not isinstance(issues, list):
        return None, ["answerable_intents 和 issues 必须为数组"]
    if type(response["uncertain"]) is not bool:
        errors.append("uncertain 必须为布尔值")
    if not isinstance(response["reason"], str) or not response["reason"].strip():
        errors.append("reason 必须为非空字符串")
    fields = original_case.get("raw_fields", {})
    pair_count = len(candidate.get("qa_pairs", []))
    located_intents: list[dict[str, Any]] = []
    for index, intent in enumerate(intents):
        if not isinstance(intent, dict) or set(intent) != {
            "question_excerpt", "answer_excerpt", "matched_qa_pair_index"
        }:
            errors.append(f"answerable_intents[{index}] 结构不合法")
            continue
        question = intent["question_excerpt"]
        answer = intent["answer_excerpt"]
        question_location = (
            _source_location(fields, question) if isinstance(question, str) else None
        )
        answer_location = _source_location(fields, answer) if isinstance(answer, str) else None
        if question_location is None:
            errors.append(f"answerable_intents[{index}].question_excerpt 不在原始字段中")
        if answer_location is None:
            errors.append(f"answerable_intents[{index}].answer_excerpt 不在原始字段中")
        pair_index = intent["matched_qa_pair_index"]
        if pair_index is not None and (
            type(pair_index) is not int or not 0 <= pair_index < pair_count
        ):
            errors.append(f"answerable_intents[{index}].matched_qa_pair_index 越界")
        located_intents.append(
            {
                **intent,
                "question_location": question_location,
                "answer_location": answer_location,
            }
        )
    unmatched_questions = {
        intent["question_excerpt"] for intent in located_intents
        if isinstance(intent["question_excerpt"], str)
        and intent["matched_qa_pair_index"] is None
    }
    located_issues: list[dict[str, Any]] = []
    for index, issue in enumerate(issues):
        if not isinstance(issue, dict) or set(issue) != {
            "code", "original_excerpt", "cleaned_excerpt", "qa_pair_index", "description"
        }:
            errors.append(f"issues[{index}] 结构不合法")
            continue
        if issue["code"] not in AUDIT_ISSUE_CODES:
            errors.append(f"issues[{index}].code 未知")
        original = issue["original_excerpt"]
        cleaned = issue["cleaned_excerpt"]
        if not isinstance(original, str) or not isinstance(cleaned, str) or not (original or cleaned):
            errors.append(f"issues[{index}] 摘录必须为字符串且不能均为空")
            continue
        if issue["code"] == "missing_valid_qa" and original not in unmatched_questions:
            errors.append(
                f"issues[{index}].missing_valid_qa 必须引用未匹配的已回答需求的 question_excerpt"
            )
        source_location = _source_location(fields, original) if original else None
        if original and source_location is None:
            errors.append(f"issues[{index}].original_excerpt 不在原始字段中")
        if cleaned and not _candidate_contains(candidate, cleaned):
            errors.append(f"issues[{index}].cleaned_excerpt 不在候选内容中")
        pair_index = issue["qa_pair_index"]
        if pair_index is not None and (
            type(pair_index) is not int or not 0 <= pair_index < pair_count
        ):
            errors.append(f"issues[{index}].qa_pair_index 越界")
        if not isinstance(issue["description"], str) or not issue["description"].strip():
            errors.append(f"issues[{index}].description 不能为空")
        located_issues.append({**issue, "source_location": source_location})
    errors.extend(_copied_question_errors(fields, candidate, located_intents, located_issues))
    if errors:
        return None, errors
    return {
        "answerable_intents": located_intents,
        "issues": located_issues,
        "uncertain": response["uncertain"],
        "reason": response["reason"],
    }, []


def audit_decision(audit: dict[str, Any]) -> str:
    """The model may request review; clean pass is determined by validated evidence."""

    if audit["uncertain"]:
        return "review_required"
    if audit["issues"] or any(
        item["matched_qa_pair_index"] is None for item in audit["answerable_intents"]
    ):
        return "repair"
    return "pass"
