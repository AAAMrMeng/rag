# 架构文档

最后更新：2026-08-21  
模块版本：1.3.0  
输出 Schema：1.0  
清洗提示词版本：1.2  
评估输出 Schema：2.0  
评估提示词版本：2.0  
评估评分公式版本：1.0

## 目标与边界

模块负责从 `qalist.xlsx` 提取当前 QA 工作表中的原始 case 和图片，并把内容理解、原子片段角色识别、流程噪声判断、时间线合并、QA 拆分配对及普通语言优化交给大模型。清洗策略把准确性和有效信息保留视为同等硬约束：以最小语义片段删除噪声，只有遍历整个 case 后仍无有效 QA 才丢弃；所有输出事实必须能从当前 case 的有效陈述或图片中的直接可见内容追溯。独立评估流水线再把清洗 case 与原始 Excel 证据逐条交给评估模型；模型只输出维度、固定 issue 与证据定位，程序确定性生成综合评分、语义保持度、RAG 适配度及综合 case 可用性，并汇总可用率、三类分数均值、覆盖率和问题统计。程序侧只保留不可避免的结构规则：OOXML 解包、行与图片锚点关联、模型协议、schema/一致性校验、评分聚合、图片引用替换和持久化。

默认处理具有“问题描述”和“回复内容”表头的 `00` 至 `09` 编号页。若工作簿没有这种编号页，则处理所有具有相同表头的页。可显式开启全部 QA 页，用于处理历史备份等数据。

## 组件

| 文件 | 职责 |
| --- | --- |
| `schema.json` | 最终标准化 JSON 的 Draft 2020-12 Schema；核心结构为 `cases[].qa_pairs[]`。 |
| `evaluation_schema.json` | 评估 JSON 的 Draft 2020-12 Schema；定义逐 case 判定、汇总指标和失败记录。 |
| `models.py` | `RawCase`、`ImageAsset` 内部数据模型。 |
| `xlsx_reader.py` | 仅依赖标准库的 OOXML 读取器；解析共享字符串、工作表、WPS `DISPIMG`、drawing 锚点并导出图片。 |
| `prompts.py` | 系统身份、图片概要指令、CASE_DATA 证据边界、原子片段筛选、QA 配对去重、技术字面量保真、模型响应 schema 和修复提示词。运行时清洗策略不包含具体业务答案示例。 |
| `evaluation_prompts.py` | 独立评估身份、完整时间线与扣分边界、十二维标准、固定 issue taxonomy/定位字段、模型判断响应 schema 和修复提示词；不包含具体业务评估正反例。 |
| `llm_client.py` | OpenAI 兼容 Chat Completions HTTP 客户端、结构化输出降级和传输重试。 |
| `validation.py` | 校验 QA 成对结构、非空侧、图片引用完整性；把 `image_ref` 替换为最终路径。 |
| `../kbase_storage.py` | 多工作流共用的 UTF-8 JSON/JSONL 读取与原子写入。 |
| `pipeline.py` | case 顺序调度、图片概要缓存、语义修复重试、断点复用和最终输出。 |
| `evaluation.py` | 读取清洗结果、匹配原始 case、图片概要缓存、逐 case 评估、issue 摘录/索引与严重等级一致性校验、确定性评分、独立断点和指标聚合。 |
| `cli.py` / `__main__.py` | 参数、环境变量、文本/视觉客户端装配和退出码。 |
| `evaluation_cli.py` / `evaluate.py` | 独立评估命令 `python -m export_qalist_json.evaluate` 的参数、客户端装配、汇总日志和退出码。 |
| `tests/` | 独立 `unittest` 测试模组，使用最小 OOXML 和假模型离线验证。 |
| `changelog/` | 只追加的变更记录，用于定位行为版本和辅助回退。 |

## 数据流

```text
qalist.xlsx
    |
    v
xlsx_reader -- 文本字段 + 图片锚点 --> RawCase[]
    |                                      |
    | 每张图片                             | 原始字段/占位符
    v                                      v
视觉模型 --> 图片概要缓存 -------> 清洗模型（系统身份 + case instruction）
                                           |
                                           v
                              {qa_pairs: question/answer + image_ref}
                                           |
                                           v
                           validation：结构校验、图片恰好一次、路径替换
                                           |
                       +-------------------+-------------------+
                       v                                       v
                 resume.json                              cleaned.json
```

评估数据流独立于清洗输出，不会回写或修改被评文件：

```text
cleaned.json ------------------------------+
                                           |
qalist.xlsx --> xlsx_reader --> RawCase[] -+--> 评估模型
                              |            |      |
                              v            |      v
                       视觉概要缓存 --------+  dimensions/固定 issues/reason
                                                   |
                                                   v
                                        程序确定性评分与 usable
                                                   |
                              +--------------------+--------------------+
                              v                                         v
                   evaluation.resume.json                    evaluation.json
                                                              summary 可用率
```

## Case 边界

有问题或回复主列文本的行建立新 case。紧邻其后的行如果主列只包含图片、并可带“补充回复”文本，则作为上一条 case 的延续；这是为了支持工作簿中图片另占一行的排版。`row_start`/`row_end` 和 `case_uid` 会记录合并范围。其余多问、多答、追问归属和流程噪声不通过正则切割，而由模型理解。

## 语义清洗协议

文本模型只允许把唯一一对 `CASE_DATA` 边界标签内的原始字段和原位图片概要作为事实证据。系统身份、清洗策略、图片登记、Schema、校验错误、修复指令和先前输出均属于控制信息，不能贡献新的技术实体、数值、命令、路径、操作或结论。运行时 prompt 刻意不放入具体业务答案正反例，以降低示例内容被复制到输出的风险。

模型在单次调用内静默执行以下语义阶段：

1. 将最小语义片段区分为显式问题、背景、假设、举例、目标、技术现象、明确结论、操作方法、资源定位、流程状态和交付回执；
2. 仅从显式问题或信息需求建立 question intent；问题、假设、举例和目标不能证明 answer 结论，回答不能反向创造原文未提出的问题；
3. 为每个 intent 匹配能直接回答它的有效陈述，逐片段删除无信息、未决状态和流程包装，同时保留混合段落与后续时间线中的明确技术内容；
4. 合并同一语义 intent 的多次更新和互补回答，确保单个 case 内同一问题只输出一次，并阻止不同问题的回答串组；
5. 区分“未知/无信息”和“明确不支持/不存在/受限”，删除纯交付回执和无具体位置或方法的泛化建议；
6. 将命令、代码、配置、XML、JSON、DTS、日志、URL、路径、标识符、版本、数值和参数视为受保护技术字面量，只允许 JSON 必需转义，并保持连续片段不被拆分；
7. 为 answer 的每个事实性分句建立不输出的证据账本，审计来源角色、肯定性、条件、范围、不确定程度及技术字面量完整性；遍历全部片段后仍无有效回答才输出空 `qa_pairs`。

模型不得把问题中的候选项、测试项、可能原因、预期结果或建议方案升级为答案，也不得利用常识补全诊断、因果或操作。普通说明文字可做克制整理，但受保护技术字面量不可改写。修复轮次重新以原始 CASE_DATA 为事实来源，校验错误和先前输出不会成为新证据，并继续执行字面量保真与语义去重。程序校验器仍只检查结构和图片引用，不使用正则做二次语义删噪，因此最终语义质量仍取决于模型对该协议的遵循。

## 结果评估协议

评估入口只处理清洗 JSON 中实际导出的非空 case，并按 `case_uid` 与原始工作簿的 `RawCase` 对齐。原始 case、原位图片概要及图片路径登记放在唯一 `EVALUATION_DATA` 证据区，清洗 case 作为被评对象；评估规则、Schema、修复指令和先前输出均不能提供原始技术事实。原 case 缺失时仍交由模型显式判定，而不是由程序伪造语义评分。

评估模型不输出分数或 `usable`。模型必须先合并完整时间线：早期未决状态不否定后续明确答复，后续纯流程状态也不抹去已有技术内容。正确删除无有效回答的问题、流程噪声和重复表达不影响任何维度；简短肯否只要与具体 question 共同形成明确技术命题即可有实质性。只有原始证据已包含且影响答案适用性的上下文被清洗遗漏时，才记为清洗错误；源数据自身不足使用 `source_limitation`，只影响 RAG 侧，不降低语义保持，也不要求补写原文没有的平台、版本或背景。

诊断维度共十二项。语义侧为 `evidence_grounding`、`semantic_completeness`、`technical_fidelity`、`image_fidelity`，并与 RAG 侧共享 `qa_alignment`；RAG 侧另含 `answer_substance`、`noise_control`、`language_quality`、`self_containment`、`retrieval_specificity`、`chunk_atomicity`、`context_completeness`。除确实不适用的技术字面量和图片维度可记 0 外，各维度为 1 至 5。issue 分为 `critical`、`major`、`minor`，使用固定 code 并描述当前 case 的实际缺陷，不输出修复建议。

issue code 只能来自 `evaluation_prompts.py` 的固定 taxonomy。每个 issue 必须携带 severity、影响 scope、问题 origin、零基 QA 索引/侧别以及 original/cleaned 逐字摘录；case 级遗漏可使用 null 索引。程序校验 code 枚举、索引范围、摘录确实存在、source limitation 只影响 RAG，以及 major/critical 与相关硬维度相互一致。minor 单独存在不能让 case 不可直接使用，合理删除或纯优点不得作为 issue。

评分公式版本 1.0 由程序执行：语义分与 RAG 分分别取适用维度的等权平均并缩放至 0–100；通过对应硬维度时最低为 80；major/critical 根据 scope 将相关分项及综合分分别封顶为 70/40；综合分是两个分项的调和平均并受最严重 issue 封顶。`usable=true` 必须无 major/critical、三类分数均至少 80，且事实依据、语义完整性、配对、实质性、噪声、自包含、检索辨识度、原子性、上下文及适用技术/图片维度通过硬门槛，语言维度至少 3。公式版本进入处理签名，未来仅调整权重或上限也会安全失效旧断点结果。

最终汇总完全由程序从已通过校验的逐 case 结果计算：综合 `usability_rate` 以成功评估数为分母，`strict_usability_rate` 以计划数为分母，`evaluation_coverage_rate` 表示成功覆盖率；同时分别计算 `average_score`、`average_semantic_fidelity_score`、`average_rag_readiness_score`、忽略不适用 0 分后的十二维均分和 issue 类别计数。评估失败单列在 `failures`，不会静默当作不可用。评估输出由 `evaluation_schema.json` 校验，不改变清洗 `schema.json`。

## 图片协议

图片在单个 case 内获得稳定的 `img_001` 等引用。视觉模型只概括直接可见内容，不用常识判断正常性、异常性、原因、支持能力或处理结论；技术字面量保持忠实。概要以 XML 风格边界原位替换工作表字段中的图片占位符后放入 instruction，清洗模型只能把图片直接可见内容作为证据，不能把错误日志、测量值或运行现象自动升级成诊断答案。模型响应只能输出 `image_ref`，不能复制概要。校验器执行以下结构约束：

1. 非空 QA 输出中，输入 case 的每张图片必须恰好引用一次；
2. 引用必须落在某个 QA 对的 question 或 answer 中；
3. question/answer 允许仅包含图片；
4. 若模型判定整个 case 无有效 QA，可返回空数组，此时不要求保留图片；
5. 最终文件只保存 `{type: "image", image: "路径"}`，不保存概要。

图片概要缓存键包含图片 SHA-256、视觉模型、视觉服务和提示词版本，避免模型配置改变后误用旧概要。

## 断点状态机

每条 case 的状态为：

```text
未记录/failed/processing --开始或恢复--> processing
processing --有效 QA--> completed
processing --无有效 QA--> discarded
processing --异常--> failed
```

`completed` 和 `discarded` 只有在 `source_hash` 与 `processing_signature` 都相同时才复用。签名包含 schema/提示词版本、文本与视觉模型/服务、工作表范围和图片路径策略。状态文件不保存 API key。

写入采用“同目录临时文件、flush、fsync、`os.replace`”流程。进程在任意写入点终止时，旧文件或新文件至少有一份完整存在。

评估使用独立断点，状态为 `processing/completed/failed`。只有清洗 case 与原始 case 联合哈希、评估处理签名均一致的 `completed` 结果才复用；签名包含评估 schema/提示词/评分公式、图片概要提示词版本、文本与视觉模型/服务、工作表范围、原始工作簿和图片目录。图片概要另按图片摘要与这些视觉配置缓存。评估 checkpoint 与清洗 checkpoint 互不兼容、互不覆盖，且同样不保存 API key。

## 错误与重试

- HTTP 408/409/425/429/5xx、网络错误和超时：客户端指数退避重试。
- `response_format=auto`：服务因 400/404/422 不支持结构化格式时逐级降级。
- JSON 可解析但清洗结构、图片引用不合法，或评估的维度、固定 issue、证据定位与 severity/scope 不一致：把精确错误反馈给对应模型做语义层修复；分数和 usable 由程序生成，不进入模型修复。
- 单 case 最终失败：默认写入 `failed` 后继续；CLI 最终返回非零。`--fail-fast` 可立即停止。

## 最近变更

2026-08-21：[评估时间线、固定 taxonomy 与确定性评分](changelog/2026-08-21-evaluation-reliability.md)。评估模型职责收缩为证据化判断，程序新增定位校验和版本化确定性评分；评估输出 issue 结构变化，清洗数据流不变。

## 版本与变更要求

任何结构调整必须同步修改本文件、对应 schema、测试和 README。清洗提示词语义变化提升 `PROMPT_VERSION`；清洗输出兼容性变化提升 `SCHEMA_VERSION`；清洗断点不兼容时提升 `CHECKPOINT_VERSION`。评估提示词、评估输出、评分公式和评估断点分别由 `EVALUATION_PROMPT_VERSION`、`EVALUATION_SCHEMA_VERSION`、`EVALUATION_SCORE_VERSION`、`EVALUATION_CHECKPOINT_VERSION` 管理。每次变更在 `changelog/` 新增记录，说明修改文件、行为影响、验证方式和回退办法。
