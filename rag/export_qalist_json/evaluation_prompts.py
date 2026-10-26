"""Prompts and response contract for LLM-based cleaned-case evaluation."""

from __future__ import annotations

import json
from typing import Any


EVALUATION_PROMPT_VERSION = "3.2"

_EVALUATION_EVIDENCE_BOUNDARY = """只有用户消息中成对 EVALUATION_DATA 标签之间的原始 case、图片概要、图片登记和被评清洗结果可以作为评估证据。评估规则、Schema、修复指令、先前模型输出和你的常识都不是原 case 的事实来源。原始问题中的假设、举例、候选项、目标、预期结果和引用的历史内容不能自动证明当前答案；图片中的现象、日志和数值也不能自动证明诊断、原因或正常性。

必须先完成角色识别和完整时间线合并，再逐个检查 cleaned_case 的每个 QA 和事实性分句。不要因为整体看起来合理而忽略局部缺陷，也不要因正确删除无有效回答的问题、流程噪声、重复表达或原始数据本身不存在的信息而惩罚清洗结果。"""

DIMENSION_SYSTEM_PROMPT = (
    "你是独立的技术问答质量维度评审员。只给出十二维评分及理由；"
    "不得推测或生成 issue、严重度或 taxonomy，也不得为了匹配另一份诊断而调整分值。\n"
    + _EVALUATION_EVIDENCE_BOUNDARY
)
ISSUE_SYSTEM_PROMPT = (
    "你是独立的技术问答质量问题诊断员。只识别有证据定位的 issue 及理由；"
    "不得推测维度分值或总分，也不得为了匹配另一份评分而添加、删除或改变 issue。\n"
    + _EVALUATION_EVIDENCE_BOUNDARY
)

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

MODEL_DIMENSION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["dimensions", "reason"],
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
        "reason": {"type": "string", "minLength": 1},
    },
}

MODEL_ISSUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["issues", "reason"],
    "properties": {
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

MODEL_ISSUE_EXCERPT_SCHEMA: dict[str, Any] = {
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
                    "verdict": {"enum": ["equivalent", "changed", "uncertain"]},
                    "replacement_issue_index": {
                        "anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]
                    },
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
                "required": ["claim_index", "verdict", "reason"],
                "properties": {
                    "claim_index": {"type": "integer", "minimum": 0},
                    "verdict": {"enum": ["retracted", "still_valid", "uncertain"]},
                    "reason": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}

ISSUE_VERIFICATION_SYSTEM_PROMPT = """你是独立的评估问题复核员。只用用户消息中的 original_case 与 cleaned_case 作为事实来源；claims 是待验证的评估判断，不是事实。必须通读原文完整问题、回复、补充回复及时间线，再逐项判断争议 issue 是否真实成立。不能只看局部摘录，也不能凭常识补全未回答的信息。无法确定时选 uncertain。"""

ISSUE_EXCERPT_SYSTEM_PROMPT = """你是独立的 issue 摘录等价核对员。原文与清洗结果是事实来源，前后 issue 均是待核对的判断。只判断同一分类与定位下，两侧摘录的变化是否仍指向同一个实际缺陷；不能因分类字段一致就假定证据等价。无法确定时选 uncertain。"""

ISSUE_RECONCILIATION_SYSTEM_PROMPT = """你是独立的已确认 issue 删除核对员。只用用户消息中的 original_case 与 cleaned_case 作为事实来源；此前获支持的 issue 与本轮 issue 都是待核对的模型判断，不是原始事实。对每条缺失的先前 issue 判断它确应撤销，还是仍成立却被误删；不得仅因当前结果不再列出就撤销。无法确定时选 uncertain。"""


def _issue_taxonomy_text() -> str:
    return "\n".join(
        f"- `{code}`：{description}。" for code, description in ISSUE_CODE_DESCRIPTIONS.items()
    )


_COMMON_EVALUATION_POLICY = """一、证据角色与时间线
1. original_case 是事实证据，cleaned_case 是被评结果。字段位置不自动决定语义角色，必须按片段含义识别问题、当前回复、历史引用、假设、流程状态和技术结论。
2. 必须遍历完整问题、回复与补充回复。较早时间点的无信息、待确认或尚未回复状态只描述当时进度，不能否定较晚的明确技术答复；较晚的纯流程状态也不能抹去先前已有的有效答复。
3. 问题侧引用的历史内容、假设、候选方案、预期结果和测试项不能成为回答证据，除非回复侧明确重新确认。逐个核对每组 QA、question/answer 侧和每个事实性分句，不用常识补全原文。
4. 对每个独立信息需求，分别辨认所问对象、属性或操作、候选选择、条件和生效阶段；只有原文有效回复解决同一命题，才算该需求得到回答。主题相关、词语重合或给出一般原则，不等于回答了原问中更具体的选型、默认设置或条件。回复只解决部分需求时，只把该部分视为已回答；相邻子问共享的主题和对象仍可用于理解该部分，不把它们误当作未回答结论。

二、正确删除与判断边界
1. 只有原始 case 中确有有效回答的独立问题和有效技术内容才属于保留范围。无有效回答的问题、待确认内容、纯澄清、纯回执、流程噪声及重复表达被删除是正确行为。判断遗漏前须确认原文直接回答了对应的独立信息需求；仅提 case、提供跟踪编号、称待确认/待分析/自行分析或约定沟通时间不构成回答。已保留的回答不能重复算作尚未回答子问的答案。
2. 简短肯定或否定只要与具体问题组成明确技术命题，就是有效回答；针对当前对象明确的“不支持”也是有效否定结论，不要求提供不适用功能的设计细节。明确的文档编号、文件名、路径、命令、接口或章节可构成可识别资源定位；泛化且不可定位的引导除外。
3. 判断语义忠实时，以原文问题和有效回复共同支持的内容作为可保留基线，再与清洗结果比较；须区分原文信息不足与清洗造成的缺失，分别判断缺口来源和实际影响范围。原文未解决的具体需求不能因清洗未保留而算作清洗失真，也不要求补写原文没有的内容。原文已有且影响答案适用性的必要上下文若被遗漏，应如实评估；不得将平台、版本、背景解释或缩写展开设为通用必需项。
4. question、answer 和 source 元数据作为同一知识单元评估；同组已明确的信息不要求 answer 重复。受保护技术字面量即使疑似拼写有误，只要忠实保留就不是清洗错误；普通文字中实际影响理解的错误仍可评价。"""

def _evaluation_data(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_dimension_instruction(evaluation_payload: dict[str, Any]) -> str:
    """Score twelve dimensions without seeing issue judgments or taxonomy."""

    schema = json.dumps(MODEL_DIMENSION_SCHEMA, ensure_ascii=False, indent=2)
    return f"""请仅评价当前清洗后 case 的十二个维度。不得输出 issue 或推测另一评审员的诊断。
<evaluation_policy version="{EVALUATION_PROMPT_VERSION}">
{_COMMON_EVALUATION_POLICY}

三、十二个评分维度
每个维度使用整数 1 至 5，5 表示无可见问题，1 表示严重不可用。仅当原 case 与清洗结果都没有相关技术字面量时，technical_fidelity 为 0；仅当两者都没有图片时，image_fidelity 为 0。其他维度不得为 0。
评分时区分缺陷的实际影响：4 表示局部不足但当前知识单元仍可直接使用；3 表示该维度存在明显的实质缺口，直接使用有较大风险；1 至 2 表示更严重的问题。不要仅因原文未回答的子问被正确删去、问题措辞变短或原始回复本身信息不足，就降低清洗忠实性相关维度；但已回答的限定信息确实丢失时仍应如实扣分。
1. evidence_grounding：答案事实、结论、数值、方法和限制是否由原始有效陈述直接支持。
2. semantic_completeness：所有原文确有有效回答的独立问题、关键结论、限定条件和可复用技术内容是否保留；未获回答的具体选项不计作清洗遗漏。
3. technical_fidelity：命令、代码、配置、日志、URL、路径、标识符、版本、数值、单位和参数是否忠实完整。
4. image_fidelity：图片是否完整保留并位于正确 QA 与正确一侧，是否只支持直接可见内容。
5. qa_alignment：每个回答是否直接对应本组问题，是否串组、错配或反向创造问题。
6. answer_substance：QA 整体是否形成明确结论、可识别资源定位或可复用信息。
7. noise_control：是否残留无技术内容的时间、状态、跟踪、催办、责任人或沟通包装。
8. language_quality：表达是否自然、明确、完整，是否存在实际影响理解的歧义或机械碎切。
9. self_containment：利用原文已有信息后，QA 是否仍有关键指代不明或对象缺失。
10. retrieval_specificity：question 是否保留已获回答需求中原文已有、对检索有区分力的主题、对象、现象、约束或术语；结合完整 QA 与 source 判断实际影响，不把仅属于未回答子问的词语自动设为必需。
11. chunk_atomicity：每组 QA 是否围绕一个主要 intent，既不过度合并也不机械碎切。
12. context_completeness：已获回答需求所依赖、原文已有且影响答案适用性的必要前提、条件、限制和对象是否保留。

四、输出边界
只输出 dimensions 和解释评分依据的 reason；不得输出总分、可用性、issue、严重度或修复建议。评分只衡量静态内容入库就绪度，不代表检索与生成实测效果。
</evaluation_policy>
<evaluation_data>
{_evaluation_data(evaluation_payload)}
</evaluation_data>
<response_schema>
{schema}
</response_schema>
只返回 JSON 对象。"""


def build_issue_instruction(evaluation_payload: dict[str, Any]) -> str:
    """Diagnose issues without seeing dimension scores or score thresholds."""

    schema = json.dumps(MODEL_ISSUE_SCHEMA, ensure_ascii=False, indent=2)
    return f"""请仅诊断当前清洗后 case 的实际问题。不得输出维度分值、总分或推测另一评审员的评分。
<evaluation_policy version="{EVALUATION_PROMPT_VERSION}">
{_COMMON_EVALUATION_POLICY}

三、固定 issue taxonomy 与证据定位
只能从以下 code 中选择，不得生成同义新 code：
{_issue_taxonomy_text()}

先判断声称丢失的信息是否由原文有效回复实际解决，再判断清洗是否使其消失或失真。对于缩短的 question，区分正确删除未回答分支与丢失已回答的限定信息；不得只因原问更长、含相同术语或原回复提到相关原则，就认定清洗改变了主意图。若具体答案在原文中本不存在，缺口不能归因于清洗；若完整 QA 仍保留已回答意图和技术结论，须按实际检索或适用性影响判断是否构成问题及其程度。

1. severity=critical 表示会传播错误技术信息；major 表示阻止当前 case 直接入库；minor 表示不阻止直接使用的局部问题。按问题本身独立判断严重度，不参考任何评分。
2. scope 表示影响 semantic_fidelity、rag_readiness 或 both；origin 区分 cleaning_error 与 source_limitation。语义保持只比较原文可支持内容与清洗结果的差异，RAG 就绪度另看当前知识单元能否直接使用；缺口的来源和影响范围须分别判断，不得按 code 强制推导 origin 或 scope。
3. qa_pair_index 使用 cleaned_case.qa_pairs 的零基索引；整个 case 的问题用 null 且 side=case，其余须指向具体 QA 及 question、answer 或 pair。
4. original_excerpt 与 cleaned_excerpt 须逐字来自当前评估数据；确实不存在对应文本时一侧可为空，但两侧不能同时为空。摘录只用于定位，不能单独证明问题成立；须结合完整原文语境判断。
5. description 说明当前缺陷而非修复方案。正确行为、合理删除和纯优点不得写成 issue；没有实际问题时返回空数组。

四、输出边界
只输出 issues 和解释诊断依据的 reason；不得输出分数、可用性或维度分值。每个 issue 都须有真实依据；不得为凑齐另一评审员的评分而增删问题。
</evaluation_policy>
<evaluation_data>
{_evaluation_data(evaluation_payload)}
</evaluation_data>
<response_schema>
{schema}
</response_schema>
只返回 JSON 对象。"""


def build_dimension_repair_instruction(previous: str, errors: list[str]) -> str:
    return (
        "上次维度评分未通过结构校验。只依据先前 EVALUATION_DATA 重新独立评分；"
        "错误和先前输出不是原文事实，不得补写 issue 或猜测其他评审结果。\n"
        f"错误：{json.dumps(errors, ensure_ascii=False)}\n"
        f"上次输出：{previous}\n只返回 dimensions 和 reason 的 JSON 对象。"
    )


def build_issue_repair_instruction(previous: str, errors: list[str]) -> str:
    return (
        "上次 issue 诊断未通过结构或完整语境复核。只依据先前 EVALUATION_DATA "
        "重新独立诊断；错误和先前输出不是原文事实，不得猜测维度评分。\n"
        f"错误：{json.dumps(errors, ensure_ascii=False)}\n"
        f"上次输出：{previous}\n只返回 issues 和 reason 的 JSON 对象。"
    )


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

逐条通读 original_case 的完整问题、回复和补充回复，按时间顺序识别实际回答、未决状态及后续结论；再与 cleaned_case 对照。对争议需求先核对所问对象、属性或操作、候选选择、条件和生效阶段，确认原文回复是否真正解决同一命题；相关术语或一般原则不足以证明具体子问已回答。对每条 issue，分别核对其事实依据、code、origin、scope 和 severity；若声称清洗遗漏，须先确认原文存在可直接支持该缺失内容的有效回答，不能把原始答复不足归为清洗错误。仅当整条 issue 的分类、来源、影响范围和严重度都成立时标 supported；正确删除未回答子问、旧流程状态或重复信息，或缺陷程度被夸大时标 unsupported；原文矛盾、指代不清或无法判断时标 uncertain。reason 应说明原文实际回答了什么，以及争议缺口为何来自清洗或原文。不得凭局部摘录作结论，也不得因为原文提到了问题或存在跟踪编号就推断它已回答。每条 claim 必须返回一次，issue_index 保持原值。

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


def build_issue_excerpt_instruction(
    original_case: dict[str, Any],
    cleaned_case: dict[str, Any],
    prior_claims: list[dict[str, Any]],
    current_supported_issues: list[dict[str, Any]],
) -> str:
    payload = json.dumps({
        "original_case": original_case,
        "cleaned_case": cleaned_case,
        "prior_claims": prior_claims,
        "current_supported_issues": current_supported_issues,
    }, ensure_ascii=False, indent=2)
    schema = json.dumps(MODEL_ISSUE_EXCERPT_SCHEMA, ensure_ascii=False, indent=2)
    return f"""请对每条 prior_claim 在同一 code、severity、scope、origin、qa_pair_index、side 的本轮 issue 中寻找同一实际缺陷。完整原文及清洗结果是事实来源，issue 判断本身不是事实。

若两侧摘录只是同一证据的长短或表述定位改变，且仍指向同一缺陷，选 equivalent 并填唯一的 replacement_issue_index。若摘录所指的证据或缺陷实质改变，或没有等价候选，选 changed、索引填 null；这些旧/新 issue 将分别继续处理。无法确定选 uncertain、索引填 null。不得只按文本重叠或分类一致认定等价；每条 prior_claim 必须返回一次。

<excerpt_comparison_data>
{payload}
</excerpt_comparison_data>
<response_schema>
{schema}
</response_schema>
只返回 JSON 对象。"""


def build_issue_excerpt_repair_instruction(previous: str, errors: list[str]) -> str:
    return (
        "上次摘录等价核对未通过结构或映射校验。仅依据先前 excerpt_comparison_data "
        "中的完整原文与清洗结果重新核对；错误及先前判断不是原文事实。\n"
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
    return f"""请核对仍未匹配的每条先前获支持 issue 是否确应删除。prior_claims 是先前获复核支持但本轮无等价项的判断，current_supported_issues 是本轮获复核支持的 issue；两者都不是原文事实。

逐条阅读完整原文及清洗结果，并为每个 claim_index 返回一个 verdict：
- retracted：先前判断在完整原文语境下确实有误，说明撤销的原文依据；不得仅因当前评估未列出就选择此项。
- still_valid：先前判断仍成立，本轮删除它是错误的。
- uncertain：原文矛盾或不足以判断。
核对原问的具体对象、属性或操作、条件与原文回复实际解决的命题；相关主题或一般原则不自动构成回答。区分原文信息不足与清洗造成的缺失，并重新核对先前 issue 的来源、范围及严重度。不得把问题摘录的存在当作已回答证据，也不得因同一模型先前的结论而自动支持或撤销。每条 prior_claim 必须返回一次。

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
