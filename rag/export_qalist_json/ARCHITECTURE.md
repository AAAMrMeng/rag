# 架构文档

最后更新：2026-10-27<br>
模块版本：1.3.1<br>
输出 Schema：1.0  
清洗提示词版本：1.3<br>
图片概要提示词版本：1.2<br>
覆盖审计提示词版本：1.3<br>
评估输出 Schema：2.2<br>
评估提示词版本：3.2<br>
评估评分公式版本：1.1

## 目标与边界

模块从 `qalist.xlsx` 提取原始 case 和图片，交由模型做语义清洗；独立覆盖审计再列举原文确有回答的问题，验证逐字摘录并定位候选遗漏与失真。审计发现缺陷时定向修复并复审，无法确定时进入人工复核队列，不进入正式结果。独立评估流水线仍负责十二维质量诊断和确定性评分。增量模式可原样保留经旧评估确认可用的 case，仅重跑严重清洗缺陷和人工指定的 case；旧评估失败项默认先重评。报告以全部原始 case 为固定分母统计可用率。程序只校验结构、证据摘录存在性和状态一致性，不以规则声称替代语义判断或人工抽检。

默认处理具有“问题描述”和“回复内容”表头的 `00` 至 `09` 编号页。若工作簿没有这种编号页，则处理所有具有相同表头的页。可显式开启全部 QA 页，用于处理历史备份等数据。

## 组件

| 文件 | 职责 |
| --- | --- |
| `schema.json` | 最终标准化 JSON 的 Draft 2020-12 Schema；核心结构为 `cases[].qa_pairs[]`。 |
| `evaluation_schema.json` | 评估 JSON 的 Draft 2020-12 Schema；定义逐 case 判定、汇总指标和失败记录。 |
| `models.py` | `RawCase`、`ImageAsset` 内部数据模型。 |
| `xlsx_reader.py` | 仅依赖标准库的 OOXML 读取器；解析共享字符串、工作表、WPS `DISPIMG`、drawing 锚点并导出图片。 |
| `prompts.py` | 系统身份、图片概要指令、CASE_DATA 证据边界、原子片段筛选、QA 配对去重、技术字面量保真、模型响应 schema 和修复提示词。运行时清洗策略不包含具体业务答案示例。 |
| `coverage_audit.py` | 独立覆盖审计提示词/响应约束、原文逐字摘录与 QA 索引校验、问题分流及定向修复指令。 |
| `baseline.py` | 核验旧清洗、评估和评估断点的指纹及结果一致性，选择可保留 case 与增量修复目标。 |
| `evaluation_prompts.py` | 独立评估身份、完整时间线与扣分边界、十二维标准、固定 issue taxonomy/定位字段、模型判断响应 schema 和修复提示词；不包含具体业务评估正反例。 |
| `llm_client.py` | OpenAI 兼容 Chat Completions HTTP 客户端、结构化输出降级、传输重试，以及每次 HTTP 尝试的 JSONL 用量记录与本轮汇总。 |
| `validation.py` | 校验 QA 成对结构、非空侧、图片引用完整性；把 `image_ref` 替换为最终路径。 |
| `../kbase_storage.py` | 多工作流共用的 UTF-8 JSON/JSONL 读取与原子写入。 |
| `pipeline.py` | case 调度、图片缓存、清洗—覆盖审计—定向修复循环、复核队列、增量保留、断点和审计报告。 |
| `evaluation.py` | 读取清洗结果、匹配原始 case、图片概要缓存、逐 case 评估、issue 摘录/索引与严重等级一致性校验、确定性评分、独立断点和指标聚合。 |
| `cli.py` / `__main__.py` | 参数、环境变量、文本/视觉客户端装配和退出码。 |
| `evaluation_cli.py` / `evaluate.py` | 独立评估命令 `python -m export_qalist_json.evaluate` 的参数、客户端装配、汇总日志和退出码。 |
| `report.py` | 不调用模型，核对清洗/评估断点指纹，以全部原始 case 为分母汇总可用率，并支持同源 A/B 对比。 |
| `tests/` | 独立 `unittest` 测试模组，使用最小 OOXML 和假模型离线验证。 |
| `changelog/` | 只追加的变更记录，用于定位行为版本和辅助回退。 |

清洗和评估的逐请求用量日志分别固定写入仓库根目录下的 `model_usage_logs/cleaning/requests.jsonl` 与 `model_usage_logs/evaluation/requests.jsonl`，不依赖输出文件路径；CLI 的 `--usage-log` 可覆盖默认路径。日志目录在第一次模型请求前创建，且不纳入处理签名。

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
                                           v
                       coverage_audit：原文摘录、问题覆盖、候选缺陷
                                           |
                       +-------------------+-------------------+
                       |                   |                   |
                       v                   v                   v
                     通过              定向修复并复审          人工复核队列
                       |                   |                   |
                       +-------> resume.json + audit.json <----+
                                    |
                                cleaned.json（仅通过）
```

评估数据流独立于清洗输出，不会回写或修改被评文件：

```text
cleaned.json ------------------------------+
                                           |
qalist.xlsx --> xlsx_reader --> RawCase[] -+--> 维度分支：十二项评分
                              |            |        |
                              v            +--> issue 分支：定位/复核/记录核对
                       视觉概要缓存 --------+        |
                                                v
                                         交叉检查；冲突时两边重判一次
                                                |
                                                v
                                        程序确定性评分与 usable
                                                   |
                              +--------------------+--------------------+
                              v                                         v
                   evaluation.resume.json                    evaluation.json
                                                              summary 可用率
```

清洗与评估的文本/视觉请求均通过 `llm_client.py`。命令行将同一个用量记录器交给两个客户端；case 和阶段标签由调度层提供，客户端在每次实际 HTTP 尝试结束时独立追加 JSONL 记录，包含服务端返回的首个 choice 的 `finish_reason`，缺失时记 `null`。日志不参与清洗或评估处理签名，不改变断点复用结果。
客户端在发送请求前先验证日志路径可写。后续日志写入失败时保留已完成请求的原响应或异常，同时记录故障、阻止新模型请求并使命令以非零状态结束；日志故障本身不改写模型已给出的判定。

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

## 覆盖审计与增量修复

独立覆盖审计适用于非空和空候选。审计输出每个可回答显式问题的 question/answer 原文逐字摘录、匹配 QA 索引、缺陷定位、是否不确定以及理由；程序拒绝不存在于原字段中的摘录和越界索引，并要求 `missing_valid_qa` 的原文摘录精确对应一个已回答但未匹配的需求。原文中由问号分开的显式子问须逐一判断；若候选逐字保留至少两个原文问句，程序要求每个问句分别对应已匹配需求或定位到 `qa_misalignment`，防止将多问合并为一个“已回答”摘录而误放行。复合问题中没有被回答的子问题不得作为遗漏，候选 question 混入此类子问题时应报告错配并定向收窄。该程序约束仅覆盖逐字保留且由问号分开的多问；改写后的问题和无问号的并列需求仍依赖模型判断与人工抽检。审计先在 `audit_retries` 预算内修复结构；如果最终无效审计仍包含候选逐字子问缺少独立归因的校验错误，则在 `max_repair_rounds` 预算内让清洗模型依据原文和校验错误重审候选，再重新审计。校验错误不是事实证据，也不证明子问已回答或未回答；不包含该错误的无效审计不触发候选修复。通过后，非空候选导出、空候选丢弃；审计不可校验、不确定或修复后仍有缺陷时设 `review_required`，候选只存断点和审计报告。该审计仍是模型判断，不等于人工真值。跨 case 引用不自动合并，避免行号能解析但技术主题不匹配时引入伪证据。

增量模式要求旧清洗、旧评估及旧评估断点与当前 XLSX 的路径、SHA-256 指纹和逐 case 结果一致。旧评估 `usable=true` 且未被人工指定重跑的 case 原样保留；带 `major/critical cleaning_error` 的不可用 case 和人工指定 UID 进入新清洗—审计流程；评估失败项默认 `skipped`，须先重新评估，只有显式开启 `--reclean-evaluation-failures` 才重清洗。其余未选中项亦设 `skipped`，不宣称已正确丢弃。新旧输出必须同目录，以保留图片相对路径。处理签名包含基线内容和目标集摘要，避免跨轮复用错误断点。`report.py` 只在断点与结果一致时按完整原始 case 清单计算可用率；A/B 比较还要求两轮原始 UID 集合和顺序相同。

## 结果评估协议

评估入口只处理清洗 JSON 中实际导出的非空 case，并按 `case_uid` 与原始工作簿的 `RawCase` 对齐。原始 case、原位图片概要及图片路径登记放在唯一 `EVALUATION_DATA` 证据区，清洗 case 作为被评对象；评估规则、Schema、修复指令和先前输出均不能提供原始技术事实。原 case 缺失时仍交由模型显式判定，而不是由程序伪造语义评分。

评估模型不输出总分或 `usable`。维度评分和 issue 诊断分别在独立消息上下文中调用，彼此只共享同一份原始 case 与清洗结果，不共享对方的分值、issue、理由或重试历史。两条分支都必须先合并完整时间线：早期未决状态不否定后续明确答复，后续纯流程状态也不抹去已有技术内容。正确删除无有效回答的问题、流程噪声和重复表达不影响判断；简短肯否只要与具体 question 共同形成明确技术命题即可有实质性。只有原始证据已包含且影响答案适用性的上下文被清洗遗漏时，才记为清洗错误；源数据自身不足不能算作清洗失真，也不要求补写原文没有的平台、版本或背景。issue 诊断模型依据完整语境判断每条 issue 的 `origin` 和 `scope`，程序不按 code 或 origin 强制映射。

诊断维度共十二项。语义侧为 `evidence_grounding`、`semantic_completeness`、`technical_fidelity`、`image_fidelity`，并与 RAG 侧共享 `qa_alignment`；RAG 侧另含 `answer_substance`、`noise_control`、`language_quality`、`self_containment`、`retrieval_specificity`、`chunk_atomicity`、`context_completeness`。除确实不适用的技术字面量和图片维度可记 0 外，各维度为 1 至 5。issue 分为 `critical`、`major`、`minor`，使用固定 code 并描述当前 case 的实际缺陷，不输出修复建议。

issue code 只能来自 `evaluation_prompts.py` 的固定 taxonomy。每个 issue 必须携带 severity、影响 scope、问题 origin、零基 QA 索引/侧别以及 original/cleaned 逐字摘录；确属整个 case 的问题可使用 null 索引。所有 code 共用结构校验，评估输出不含 `answer_excerpt`；issue 分支独立校验 code、索引和摘录，维度分支只校验十二维结构、范围和理由。凡有 issue，无论 severity 均在独立调用中核对其完整语境、分类、来源、影响范围和严重度；不成立只重评 issue、不确定则失败并待人工核查。跨重评轮次维护已获支持 issue 的记录：逐一匹配八字段完全一致项；六个分类定位字段一致、仅摘录不同的项另作同一缺陷等价核对；其余旧项单独判断正确撤销或错误删除，新项加入记录。错误删除须继续重判或失败，核对不确定则人工复核。两条分支均完成后，程序才交叉检查 major/critical 与相关硬维度：首次不一致时从相同原始输入完整重判两条分支一次，第二次仍不一致才保留两轮判断至断点并将 case 标为失败；绝不自动调整分值或 issue 以强行对齐。核对采用相同的完整原文证据边界，提示词版本进入处理签名。结构或语义重试受 `semantic_retries` 限制。无 issue 且无待核对旧问题时不增加复核调用。minor 单独存在不能让 case 不可直接使用，合理删除或纯优点不得作为 issue。

评分公式版本 1.1 由程序执行：语义分与 RAG 分分别取适用维度的等权平均并缩放至 0–100；通过对应硬维度时最低为 80；major/critical 根据 scope 将相关分项及综合分分别封顶为 70/40；综合分是两个分项的调和平均并受最严重 issue 封顶。`usable=true` 必须无 major/critical、三类分数均至少 80，且事实依据、语义完整性、配对、实质性、噪声、语言、自包含、检索辨识度、原子性、上下文及适用技术/图片维度均达到 4 分硬门槛。公式版本进入处理签名，未来仅调整权重或上限也会安全失效旧断点结果。

最终汇总完全由程序从已通过校验的逐 case 结果计算：综合 `usability_rate` 以成功评估数为分母，`strict_usability_rate` 以计划数为分母，`evaluation_coverage_rate` 表示成功覆盖率；同时分别计算 `average_score`、`average_semantic_fidelity_score`、`average_rag_readiness_score`、忽略不适用 0 分后的十二维均分和 issue 类别计数。评估失败单列在 `failures`，不会静默当作不可用。评估输出由 `evaluation_schema.json` 校验，不改变清洗 `schema.json`。

## 图片协议

图片在单个 case 内获得稳定的 `img_001` 等引用。视觉模型只概括直接可见内容，不用常识判断正常性、异常性、原因、支持能力或处理结论；技术字面量保持忠实。概要以 XML 风格边界原位替换工作表字段中的图片占位符后放入 instruction，清洗模型只能把图片直接可见内容作为证据，不能把错误日志、测量值或运行现象自动升级成诊断答案。模型响应只能输出 `image_ref`，不能复制概要。校验器执行以下结构约束：

1. 非空 QA 输出中，输入 case 的每张图片必须恰好引用一次；
2. 引用必须落在某个 QA 对的 question 或 answer 中；
3. question/answer 允许仅包含图片；
4. 若模型判定整个 case 无有效 QA，可返回空数组，此时不要求保留图片；
5. 最终文件只保存 `{type: "image", image: "路径"}`，不保存概要。

图片概要缓存键包含图片 SHA-256、视觉模型、视觉服务和独立的图片概要提示词版本，避免模型配置改变后误用旧概要。清洗策略版本独立变化不会仅因此触发视觉模型重跑。

## 断点状态机

每条 case 的状态为：

```text
未记录/failed/processing --开始或恢复--> processing
processing --审计通过且有 QA--> completed
processing --审计通过且无 QA--> discarded
processing --审计不确定或修复后仍有缺陷--> review_required
processing --异常--> failed
增量模式中非目标 case --旧评估可用--> completed
增量模式中非目标 case --未获可用结论--> skipped
```

`completed`、`discarded` 和 `review_required` 只有在 `source_hash` 与 `processing_signature` 都相同时才复用；`--retry-review` 只强制重试待复核项。签名包含 schema、清洗提示词、图片概要提示词、审计版本、文本与视觉模型/服务、温度、JSON 响应模式、工作表范围、图片路径策略和增量基线摘要，不包含文本或视觉 `max_tokens`。实际模型请求仍使用该参数；图片概要缓存另纳入实际参与视觉请求的温度和最大输出 token 数。旧签名仅在按原先 token 上限重算后完全匹配时迁移，每条 case 仍校验原始内容哈希；旧自定义上限可通过 `--previous-max-tokens` 提供。状态文件不保存 API key。

写入采用“同目录临时文件、flush、fsync、`os.replace`”流程。进程在任意写入点终止时，旧文件或新文件至少有一份完整存在。

评估使用独立断点，状态为 `processing/completed/failed`。只有清洗 case 与原始 case 联合哈希、评估处理签名均一致的 `completed` 结果才复用；签名包含评估 schema/提示词/评分公式、图片概要提示词版本、文本与视觉模型/服务、实际请求的温度、JSON 响应模式、工作表范围、原始工作簿和图片目录，不包含文本或视觉 `max_tokens`。图片概要另按图片摘要及视觉请求实际使用的温度和最大输出 token 数缓存。旧签名也只在原签名可重算验证时迁移。评估 checkpoint 与清洗 checkpoint 互不兼容、互不覆盖，且同样不保存 API key。

## 错误与重试

- HTTP 408/409/425/429/5xx、网络错误和超时：客户端指数退避重试。
- `response_format=auto`：服务因 400/404/422 不支持结构化格式时逐级降级。
- JSON 可解析但清洗结构、图片引用不合法：把精确错误反馈给清洗模型做语义层修复。评估维度结构错误只反馈维度分支，issue 结构、证据定位或完整语境复核错误只反馈 issue 分支；两份独立判断的硬维度与严重 issue 不一致时，重新独立运行两条分支一次，不反馈对方结果、不自动改分或增删 issue。分数和 usable 由程序生成，不进入模型修复。
- 单 case 最终失败：默认写入 `failed` 后继续；CLI 最终返回非零。`--fail-fast` 可立即停止。

## 最近变更

2026-10-27：[撤回清洗与覆盖审计 1.4 提示词](changelog/2026-10-27-revert-cleaning-audit-prompts.md)。恢复两类提示词及修复提示词至 1.3 文本；保留其他流程修改。

2026-10-27：[记录模型结束原因并调整 token 上限续传](changelog/2026-10-27-finish-reason-and-max-token-resume.md)。文本与视觉请求均记录 `finish_reason`；`max_tokens` 不再影响 case 处理签名，旧签名可验证时迁移。

2026-10-23：[清洗与覆盖审计的指代及可回答性边界](changelog/2026-10-23-cleaning-answerability-and-coreference.md)。历史调整，现已撤回。

2026-10-22：[固定且分离的用量日志默认路径](changelog/2026-10-22-fixed-usage-log-paths.md)。清洗与评估各自写入仓库根目录下的独立子目录，不再由输出文件名推导。

2026-10-21：[issue 记录核对与一次交叉重判](changelog/2026-10-21-issue-ledger-and-cross-recheck.md)。八字段逐一匹配、摘录等价与删除分开核对；交叉不一致时完整重判两分支一次。

2026-10-20：[维度与 issue 独立评估](changelog/2026-10-20-independent-dimension-issue-evaluation.md)。两条盲化调用独立生成并校验判断；交叉不一致时保留证据并待人工复核，不强行对齐。

2026-10-19：[防止重评丢失已获支持的 issue](changelog/2026-10-19-preserve-verified-issues.md)。混合裁决后保留已确认问题；改写或撤销须按完整原文再核对，不能直接把不可用 case 重判为可用。

2026-10-19：[所有评估 issue 均经完整语境复核](changelog/2026-10-19-evaluation-all-issue-verification.md)。包括 `minor` 在内的每条 issue 都必须通过独立复核，避免流程性回复被误报为遗漏。

2026-10-19：[评估 issue 统一处理](changelog/2026-10-19-unified-evaluation-issues.md)。移除评估输出中的 `answer_excerpt` 及两个 issue code 的专用硬校验，来源和影响范围由模型判断。

2026-10-16：[严重评估问题的完整语境复核](changelog/2026-10-16-evaluation-context-verification.md)。移除流程词硬编码；对 major/critical issue 独立读取完整原文和清洗 QA 复核，不成立则重判，不确定则人工核查。

2026-10-15：[评估遗漏 QA 的回答证据校验](changelog/2026-10-15-evaluation-answer-evidence.md)。`missing_valid_qa` 新增原文回复摘录定位，排除明确的未决/提单流程状态，收紧部分回答与否定回答的评估边界；评估提示词和输出结构均升级至 2.1。

2026-10-15：[审计归因失败后的候选修复](changelog/2026-10-15-unattributed-question-repair.md)。子问定位缺失的审计重试仍失败时，在既有修复预算内重查原文、修复候选并复审；其他审计异常仍人工复核。

2026-10-15：[图片提示词版本进入清洗签名](changelog/2026-10-15-image-prompt-signature.md)。图片提示词升级时已完成 case 不再误用旧清洗结果。

2026-10-15：[复合问题部分回答防误放行](changelog/2026-10-15-compound-question-audit.md)。清洗提示词明确收窄已回答子问题，覆盖审计增加逐字复制多问的独立归因校验；图片概要提示词单独版本化。

2026-10-14：[审计遗漏判定一致性](changelog/2026-10-14-audit-consistency.md)。缺失 QA 必须指向已回答但未匹配的需求；收紧复合问题部分回答的审计和定向修复规则。

2026-10-13：[覆盖审计与增量修复](changelog/2026-10-13-coverage-and-incremental-repair.md)。空结果需独立审计，修复保留证据定位，无法确认者进入复核队列；可沿用旧评估可用 case，并按原始 case 固定分母比较。

2026-08-21：[评估时间线、固定 taxonomy 与确定性评分](changelog/2026-08-21-evaluation-reliability.md)。评估模型职责收缩为证据化判断，程序新增定位校验和版本化确定性评分；评估输出 issue 结构变化，清洗数据流不变。

## 版本与变更要求

任何结构调整必须同步修改本文件、对应 schema、测试和 README。清洗提示词语义变化提升 `PROMPT_VERSION`；图片概要提示词语义变化提升 `IMAGE_PROMPT_VERSION`；覆盖审计提示词或校验协议变化提升 `AUDIT_VERSION`；清洗输出兼容性变化提升 `SCHEMA_VERSION`；清洗断点不兼容时提升 `CHECKPOINT_VERSION`。评估提示词、评估输出、评分公式和评估断点分别由 `EVALUATION_PROMPT_VERSION`、`EVALUATION_SCHEMA_VERSION`、`EVALUATION_SCORE_VERSION`、`EVALUATION_CHECKPOINT_VERSION` 管理。每次变更在 `changelog/` 新增记录，说明修改文件、行为影响、验证方式和回退办法。
