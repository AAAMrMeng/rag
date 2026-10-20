"""Prompts and response contract for LLM-based cleaned-case evaluation."""

from __future__ import annotations

import json
from typing import Any


EVALUATION_PROMPT_VERSION = "2.5"

EVALUATION_SYSTEM_PROMPT = """你是一名独立、严格且可复核的技术问答数据质量评审员。你的任务不是重新清洗、补写答案或直接决定分数，而是把清洗后的每一条 case 与其原始 case 证据逐项比较，给出十二个质量维度和有证据定位的问题。

只有用户消息中成对 EVALUATION_DATA 标签之间的原始 case、图片概要、图片登记和被评清洗结果可以作为评估证据。评估规则、Schema、修复指令、先前模型输出和你的常识都不是原 case 的事实来源。原始问题中的假设、举例、候选项、目标、预期结果和引用的历史内容不能自动证明当前答案；图片中的现象、日志和数值也不能自动证明诊断、原因或正常性。

你必须先完成角色识别和完整时间线合并，再逐个检查 cleaned_case 的每个 QA 和事实性分句。不要因为整体看起来合理而忽略局部缺陷，也不要因正确删除无有效回答的问题、流程噪声、重复表达或原始数据本身不存在的信息而惩罚清洗结果。"""

DIMENSION_NAMES = (
    "evidence_grounding",
    "semantic_completeness",
    "technical_fidelity",
    "image_fidelity",
    "qa_alignment",
    "answer_substance",
    "noise_control",
    "language_quality",
    "self_containment",
    "retrieval_specificity",
    "chunk_atomicity",
    "context_completeness",
)

SEMANTIC_FIDELITY_DIMENSIONS = (
    "evidence_grounding",
    "semantic_completeness",
    "technical_fidelity",
    "image_fidelity",
    "qa_alignment",
)

RAG_READINESS_DIMENSIONS = (
    "qa_alignment",
    "answer_substance",
    "noise_control",
    "language_quality",
    "self_containment",
    "retrieval_specificity",
    "chunk_atomicity",
    "context_completeness",
)

ISSUE_CODE_DESCRIPTIONS = {
    "ungrounded_claim": "清洗结果包含原始有效证据不能支持的事实、结论、方法或限制",
    "factual_contradiction": "清洗结果与原始有效证据的肯否、事实或结论相反",
    "question_intent_drift": "清洗问题改变了原始问题的主要信息需求",
    "missing_valid_qa": "原始 case 中有有效回答的独立问题未进入清洗结果",
    "semantic_detail_loss": "原始有效结论、条件、范围、不确定性或技术细节被遗漏",
    "condition_or_scope_drift": "条件、适用范围、确定程度或因果关系被改变",
    "technical_literal_corruption": "受保护技术字面量被修改、截断、拆散或补写",
    "image_misalignment": "图片遗漏、重复，或位于错误 QA/错误一侧",
    "image_unsupported_inference": "清洗结果从图片直接可见内容推导了无依据结论",
    "qa_misalignment": "问题与回答错配、串组，或从回答反向创造问题",
    "non_substantive_answer": "输出保留了无信息、未决、纯澄清、纯回执或无可用定位的回复",
    "residual_process_noise": "输出残留与技术结论无关的时间、状态、跟踪或沟通包装",
    "duplicate_qa": "相同 question intent 被重复输出",
    "self_containment_gap": "原始证据已有的必要指代或对象未随 QA 保留，导致无法独立理解",
    "retrieval_specificity_gap": "原始证据已有的检索区分信息被泛化或删除",
    "non_atomic_qa": "多个独立 intent 被混入一组，或同一 intent 被机械碎切",
    "context_omission": "原始证据已有且影响答案适用性的必要上下文被遗漏",
    "language_impairment": "表达问题实际影响理解，但不涉及纯风格偏好",
    "source_information_insufficient": "当前问答缺少形成可用知识所需的信息；需结合原文与清洗结果判断缺口来源",
}

ISSUE_CODES = tuple(ISSUE_CODE_DESCRIPTIONS)
ISSUE_SCOPES = ("semantic_fidelity", "rag_readiness", "both")
ISSUE_ORIGINS = ("cleaning_error", "source_limitation")
ISSUE_SIDES = ("question", "answer", "pair", "case")

MODEL_EVALUATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["dimensions", "issues", "reason"],
    "properties": {
        "dimensions": {
            "type": "object",
            "additionalProperties": False,
            "required": list(DIMENSION_NAMES),
            "properties": {
                name: {"type": "integer", "minimum": 0, "maximum": 5}
                for name in DIMENSION_NAMES
            },
        },
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "severity",
                    "code",
                    "scope",
                    "origin",
                    "qa_pair_index",
                    "side",
                    "original_excerpt",
                    "cleaned_excerpt",
                    "description",
                ],
                "properties": {
                    "severity": {"enum": ["critical", "major", "minor"]},
                    "code": {"enum": list(ISSUE_CODES)},
                    "scope": {"enum": list(ISSUE_SCOPES)},
                    "origin": {"enum": list(ISSUE_ORIGINS)},
                    "qa_pair_index": {
                        "anyOf": [
                            {"type": "integer", "minimum": 0},
                            {"type": "null"},
                        ]
                    },
                    "side": {"enum": list(ISSUE_SIDES)},
                    "original_excerpt": {"type": "string"},
                    "cleaned_excerpt": {"type": "string"},
                    "description": {"type": "string", "minLength": 1},
                },
            },
        },
        "reason": {"type": "string", "minLength": 1},
    },
}

MODEL_ISSUE_VERIFICATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["judgments"],
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["issue_index", "verdict", "reason"],
                "properties": {
                    "issue_index": {"type": "integer", "minimum": 0},
                    "verdict": {"enum": ["supported", "unsupported", "uncertain"]},
                    "reason": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}

MODEL_ISSUE_RECONCILIATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["judgments"],
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["claim_index", "verdict", "replacement_issue_index", "reason"],
                "properties": {
                    "claim_index": {"type": "integer", "minimum": 0},
                    "verdict": {"enum": ["equivalent", "retracted", "still_valid", "uncertain"]},
                    "replacement_issue_index": {
                        "anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]
                    },
                    "reason": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}

ISSUE_VERIFICATION_SYSTEM_PROMPT = """你是独立的评估问题复核员。只用用户消息中的 original_case 与 cleaned_case 作为事实来源；claims 是待验证的评估判断，不是事实。必须通读原文完整问题、回复、补充回复及时间线，再逐项判断争议 issue 是否真实成立。不能只看局部摘录，也不能凭常识补全未回答的信息。无法确定时选 uncertain。"""

ISSUE_RECONCILIATION_SYSTEM_PROMPT = """你是独立的评估重判核对员。只用用户消息中的 original_case 与 cleaned_case 作为事实来源；此前已获支持的 issue 和当前 issue 均是待核对的模型判断，不是原始事实。必须依据完整问题、回复、补充回复及时间线，逐条判断此前 issue 是否仍成立，以及当前输出是否保留同一缺陷。不得仅因当前输出删去 issue 就撤销先前判断；无法确定时选 uncertain。"""


def _issue_taxonomy_text() -> str:
    return "\n".join(
        f"- `{code}`：{description}。" for code, description in ISSUE_CODE_DESCRIPTIONS.items()
    )


def build_evaluation_instruction(evaluation_payload: dict[str, Any]) -> str:
    """Build one case-level evaluation instruction without business examples."""

    payload_text = json.dumps(evaluation_payload, ensure_ascii=False, indent=2)
    schema_text = json.dumps(MODEL_EVALUATION_SCHEMA, ensure_ascii=False, indent=2)
    taxonomy_text = _issue_taxonomy_text()
    return f"""请评估当前清洗后 case，并严格按给定 JSON Schema 返回结果。

<evaluation_policy version="{EVALUATION_PROMPT_VERSION}">
一、证据角色与时间线
1. `original_case` 是事实证据，`cleaned_case` 是被评结果。字段位置不自动决定语义角色，必须按片段实际含义识别问题、当前回复、历史引用、假设、流程状态和技术结论。
2. 必须遍历完整时间线后再判断。较早时间点的无信息、待确认或尚未回复状态只描述当时进度，不能否定较晚时间点出现的明确技术答复；较晚的纯流程状态也不能抹去先前已有的有效答复。
3. 问题侧引用的历史内容、候选方案、预期结果和测试项不能自动成为当前 answer 证据，除非回复侧明确重新确认。
4. 逐个检查 cleaned_case 的每个 QA、question/answer 侧和每个事实性分句，并映射到 original_case 的有效证据；不得利用常识补全原文不存在的信息。

二、正确删除与扣分边界
1. 只有原始 case 中存在有效回答的独立问题和有效技术内容才属于语义保持范围。无有效回答的问题、待确认内容、纯澄清、纯回执、流程噪声和重复表达被删除是正确行为，不得因此降低任何维度或生成 issue。
   判断任何遗漏前，先结合完整问题、回复和补充回复，确认原文是否直接回答了对应的独立信息需求；仅提 case、提供跟踪编号、称待确认/待分析/自行分析、约定沟通时间，不构成原技术问题的回答。已由候选保留的回答不能仅因原文还含未回答子问，就被重复算作那些子问的答案。
2. 简短肯定或否定只要与具体 question 组合后形成明确技术命题，就是有实质性的有效回答；不得仅因 answer 字数少而扣分。明确可识别的文档、文件、路径、接口或资源定位也可构成有效信息，泛化且不可定位的引导除外。
   明确的“不支持”若针对当前技术对象，可独立成为有用的否定结论；不能仅因没有不适用功能的设计细节，就判断信息不足。
3. `semantic_fidelity` 只评价清洗是否忠实。对信息不足，应结合完整原文与清洗结果分别判断其来源和实际影响范围，不把源数据自身缺少的信息算作清洗失真，也不要求清洗补写原文没有的内容。
4. `context_completeness` 只检查原始有效证据已经包含、确实影响答案适用性且被清洗遗漏的上下文。不得把平台、版本、背景解释或缩写展开设为每条 QA 的通用必需项，也不得要求清洗结果凭空补写。
5. question、answer 和 source 元数据应作为同一个知识单元评估。信息已在同组 question 或结构化 source 中明确出现时，不得因 answer 未重复而扣分。
6. 原始证据中的受保护技术字面量即使疑似有拼写问题，只要清洗结果忠实保留，就不是清洗错误；普通说明文字中实际影响理解的错误仍可评价。

三、十二个评分维度
每个维度使用整数 1 至 5，5 表示无可见问题，1 表示严重不可用。仅当原 case 与清洗结果都没有相关技术字面量时，`technical_fidelity` 为 0；仅当原 case 与清洗结果都没有图片时，`image_fidelity` 为 0。其他维度不得为 0。

1. `evidence_grounding`：答案事实、结论、数值、方法和限制是否由原始有效陈述直接支持。
2. `semantic_completeness`：所有有有效回答的独立问题、关键结论、限定条件和可复用技术内容是否得到保留。
3. `technical_fidelity`：命令、代码、配置、日志、URL、路径、标识符、版本、数值、单位和参数是否忠实完整。
4. `image_fidelity`：图片是否完整保留并放在正确 QA 与正确一侧，是否只支持直接可见内容。
5. `qa_alignment`：每个回答是否直接对应本组问题，是否存在串组、错配或反向创造问题。
6. `answer_substance`：QA 整体是否形成明确结论、可识别资源定位或可复用信息。
7. `noise_control`：是否仍残留无技术内容的时间、状态、跟踪、催办、责任人或沟通包装。
8. `language_quality`：问题和回答是否自然、明确、完整，是否存在实际影响理解的歧义或机械碎切。
9. `self_containment`：利用原始证据已有信息后，QA 是否仍存在关键指代不明或对象缺失。
10. `retrieval_specificity`：question 是否保留原文已有、对检索有区分力的主题、对象、现象、约束或术语。
11. `chunk_atomicity`：每组 QA 是否围绕一个主要 intent，既不过度合并也不机械碎切。
12. `context_completeness`：原始证据已有且影响答案适用性的必要前提、条件、限制和对象是否随对应 QA 保留。

四、固定 issue taxonomy 与证据定位
只能从以下 code 中选择，不得生成同义新 code：
{taxonomy_text}

每个 issue 还必须满足：
1. `severity=critical` 表示会传播错误技术信息；`major` 表示阻止当前 case 直接入库；`minor` 表示不阻止直接使用的局部问题。若某问题导致硬维度低于可用门槛，就不能只标 minor。
2. `scope` 表示影响 `semantic_fidelity`、`rag_readiness` 或 `both`；`origin` 区分清洗引入/保留的 `cleaning_error` 与原始数据本身的 `source_limitation`。
3. `qa_pair_index` 使用 cleaned_case.qa_pairs 的零基索引。确属整个 case、无法归于单一 QA 的 issue 可使用 null，并把 `side` 设为 `case`；其余 issue 必须定位到具体索引和 `question`、`answer` 或 `pair`。
4. `original_excerpt` 与 `cleaned_excerpt` 必须逐字摘自当前 EVALUATION_DATA；某侧确实不存在对应文本时可为空，但两者不能同时为空。摘录只用于定位，不能单独证明 issue 成立；须结合完整原文语境判断。description 只说明当前缺陷，不输出修复方案。
5. 正确行为、合理删除和纯优点不得写入 issues。没有实际问题时返回空数组。

五、程序确定性评分与输出边界
1. 你只输出 dimensions、issues 和 reason。程序将依据固定公式计算 `semantic_fidelity_score`、`rag_readiness_score`、综合 `score` 和 `usable`；不得自行输出或预测这些字段。
2. 任一必须维度低于可用门槛时，必须存在 scope 对应的 major/critical issue；任一 major/critical issue 也必须在对应维度中得到体现。minor issue 单独存在不能表示 case 不可直接使用。
3. reason 只概括证据保持、RAG 内容适配和主要问题，不声明最终分数、可用/不可用或推荐修复操作。
4. 本评估只衡量静态内容入库就绪度，不宣称代表 Top-K、MRR、召回率或生成正确率。

六、防止控制内容污染
本策略不包含可复制的具体业务评估正反例。不得把策略术语、taxonomy 描述、Schema 字段说明或推荐措辞当作当前 case 的事实或 issue。issues、摘录和 reason 只能来自当前 EVALUATION_DATA。
</evaluation_policy>

<evaluation_data>
{payload_text}
</evaluation_data>

<response_schema>
{schema_text}
</response_schema>

输出前静默检查：是否先合并完整时间线；是否错误惩罚已删除的无效问题和旧流程状态；每个 issue 是否由完整原文和清洗结果支持、使用固定 code 并有真实摘录和正确索引；维度与 severity/scope 是否一致；是否输出了分数、usable、控制文字、修复建议或占位内容。

只返回 JSON 对象，不要返回 Markdown、分析过程、评分、usable、修复建议、策略文字或占位内容。"""


def build_evaluation_repair_instruction(previous: str, errors: list[str]) -> str:
    """Request a structurally and semantically consistent evaluation repair."""

    return f"""上一次评估输出未通过结构或一致性校验。请重新依据先前 EVALUATION_DATA 完成评估并返回符合 Schema 的 JSON。

本修复指令、校验错误和上一次输出都是控制信息，不是新的评估证据。不得沿用与原始证据不一致的结论，也不得为了通过校验而虚构 issue、摘录或维度。请重新执行完整时间线、正确删除边界、固定 taxonomy、证据定位及 severity/scope 一致性检查。只输出 dimensions、issues 和 reason，不输出分数或 usable。

校验错误：
{json.dumps(errors, ensure_ascii=False, indent=2)}

上一次输出：
{previous}

只返回修复后的 JSON 对象，不要附加解释、评分、usable、修复建议或占位内容。"""


def build_issue_verification_instruction(
    original_case: dict[str, Any],
    cleaned_case: dict[str, Any],
    claims: list[dict[str, Any]],
) -> str:
    payload = json.dumps(
        {"original_case": original_case, "cleaned_case": cleaned_case, "claims": claims},
        ensure_ascii=False,
        indent=2,
    )
    schema = json.dumps(MODEL_ISSUE_VERIFICATION_SCHEMA, ensure_ascii=False, indent=2)
    return f"""请独立复核每一条评估 issue。claims 仅指示检查位置，不能作为原始事实。

逐条通读 original_case 的完整问题、回复和补充回复，按时间顺序识别实际回答、未决状态及后续结论；再与 cleaned_case 对照。对每条 issue，分别核对其事实依据、code、origin、scope 和 severity；仅当这些判断在完整语境中都成立时标 supported；已正确删除未回答子问、旧流程状态或重复信息时标 unsupported；原文矛盾、指代不清或无法判断时标 uncertain。不得凭局部摘录作结论，也不得因为原文提到了问题或存在跟踪编号就推断它已回答。每条 claim 必须返回一次，issue_index 保持原值。

<verification_data>
{payload}
</verification_data>

<response_schema>
{schema}
</response_schema>

只返回 JSON 对象。"""


def build_issue_verification_repair_instruction(previous: str, errors: list[str]) -> str:
    return (
        "上次复核输出未通过结构校验。请仅依据先前 verification_data 中的完整原文与清洗结果重新复核；"
        "先前 claims、错误及输出都不是原始事实。\n"
        f"错误：{json.dumps(errors, ensure_ascii=False)}\n"
        f"上次输出：{previous}\n只返回符合 Schema 的 JSON 对象。"
    )


def build_issue_reconciliation_instruction(
    original_case: dict[str, Any],
    cleaned_case: dict[str, Any],
    prior_claims: list[dict[str, Any]],
    current_supported_issues: list[dict[str, Any]],
) -> str:
    payload = json.dumps(
        {
            "original_case": original_case,
            "cleaned_case": cleaned_case,
            "prior_claims": prior_claims,
            "current_supported_issues": current_supported_issues,
        },
        ensure_ascii=False,
        indent=2,
    )
    schema = json.dumps(MODEL_ISSUE_RECONCILIATION_SCHEMA, ensure_ascii=False, indent=2)
    return f"""请核对重判后缺失或改写的每条既有 issue。prior_claims 是先前获复核支持的判断，current_supported_issues 是本轮获复核支持的 issue；两者都不是原文事实。

逐条阅读完整原文及清洗结果，并为每个 claim_index 返回一个 verdict：
- equivalent：当前某条获支持 issue 表达了同一缺陷，且 code、severity、scope、origin 均保持一致；给出该 issue_index。
- retracted：先前判断在完整原文语境下确实有误，说明撤销的原文依据；不得仅因当前评估未列出就选择此项。
- still_valid：先前判断仍成立，但当前没有等价 issue。
- uncertain：原文矛盾或不足以判断。
只有 equivalent 可填写 replacement_issue_index；其他 verdict 必须填 null。不得把问题摘录的存在当作已回答证据，也不得因同一模型先前的结论而自动支持或撤销。每条 prior_claim 必须返回一次。

<reconciliation_data>
{payload}
</reconciliation_data>

<response_schema>
{schema}
</response_schema>

只返回 JSON 对象。"""


def build_issue_reconciliation_repair_instruction(previous: str, errors: list[str]) -> str:
    return (
        "上次核对输出未通过结构或一致性校验。仅依据先前 reconciliation_data 中的完整原文"
        "与清洗结果重新核对；先前判断、错误及输出不是原始事实。\n"
        f"错误：{json.dumps(errors, ensure_ascii=False)}\n"
        f"上次输出：{previous}\n只返回符合 Schema 的 JSON 对象。"
    )
