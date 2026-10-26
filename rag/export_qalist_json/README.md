# qalist.xlsx 大模型清洗导出模块

本模块逐条读取 `qalist.xlsx` 的 case，通过 OpenAI Chat Completions 兼容接口完成噪声清洗、问答识别与配对、克制的语义语法优化，并输出由 [`schema.json`](schema.json) 定义的 JSON。它同时支持 WPS `DISPIMG` 单元格图片和普通 Excel drawing 图片。

## 输出结构

问题和回答不再分开汇总，而是在同一 `qa_pairs` 元素中一一对应：

```json
{
  "schema_version": "1.0",
  "generated_at": "2026-08-17T12:00:00Z",
  "source_file": "/path/to/qalist.xlsx",
  "cases": [
    {
      "case_uid": "01_底软_r3_3",
      "source": {
        "sheet": "01 底软",
        "row_start": 3,
        "row_end": 3,
        "category": "UFS烧录"
      },
      "qa_pairs": [
        {
          "question": [{"type": "text", "text": "……"}],
          "answer": [{"type": "text", "text": "……"}]
        }
      ]
    }
  ]
}
```

每一侧都是有序内容数组，可以包含 `text` 和 `image`。因此图片可以单独作为问题或回答。没有任何有效 QA 对的 case 不会进入最终文件。

## 清洗准则与证据边界

清洗模型以最小语义片段为判断单位，准确性与有效信息保留是同等硬约束。模型先区分显式问题、背景、假设、举例、目标、技术现象、结论、方法、资源位置和流程噪声，再逐项配对；混合段落只删除无效部分，不会因为存在待确认或 CASE 跟踪记录而连带删除同段或后续更新中的明确技术结论。只有遍历整个 case 后仍找不到有效 QA 才丢弃该 case。

疑问、假设、举例和目标要求不能作为答案证据，尤其不能把 question 中列举的候选项或预期结果改写成已确认结论。资料未知、无信息、尚未回复和泛化沟通建议均不构成答案；原文明确确认“不支持、不存在、不能提供或受限”则属于有效的否定答案。纯“已提供”回执会删除，但随附的具体文档编号、文件名、路径、命令、接口、章节和实际内容会保留。

同一语义问题在一个 case 中只输出一次，分散在时间线中的有效回答会合并到同一组；模型不能根据回答反向创造问题，也不能把其他问题的限制或资源串入当前组。复合问题只得到部分回答时，候选 question 必须收窄到原文明示且确有回答的子问题，不能保留整句造成误导。回答应直接作答而不复述完整问题，简短的明确肯定或否定可以补入原问题主语形成自然短句，但不能扩展原因或范围。

清洗和覆盖审计均结合完整原文还原指代、省略与承接关系。“这个限制”等疑问若承接具体操作、选项或条件，就不能拆成一般性原则询问。回复仅包含相关的一般原则、仍不能解决原问具体命题时，不形成有效 QA；遍历后没有其他有效 QA 则返回空结果。原文明确询问描述或术语含义、回复解释其中已列出的一部分时，可以收窄保留该部分及必要上下文，无需原文另有独立问句。整体删除未回答需求时可删除仅属于该需求的技术字面量，保留片段中的字面量仍须忠实完整。

运行时提示词不包含具体业务答案示例，避免模型把示例中的型号、命令或推荐操作复制到结果。唯一事实来源是成对 `CASE_DATA` 标签内的当前原始 case 与原位图片概要；清洗规则、Schema、图片登记、校验错误和先前输出都只是控制信息。输出中的技术实体、数值、命令、路径、操作和结论必须能从当前 case 逐项追溯。

编辑日期会被删除，但日志时间戳、版本标识、文件名/路径中的日期以及影响技术结论的时间范围应保留。流程状态会被删除，但设备模式、协议状态、错误状态等技术语义不受影响。

代码、命令、配置、XML、JSON、DTS、日志、URL、路径、标识符、版本、数值和参数属于受保护技术字面量。模型只能执行 JSON 所需的转义，不能翻译、修复、截断或拆散；连续技术片段应保存在同一个 `text` 内容项中。普通说明文字仍可做克制的语法和语义整理。

## 覆盖审计、空结果与人工复核

默认对每条清洗候选（包括空 `qa_pairs`）执行独立覆盖审计。审计模型列出原文已有实质回答的显式问题，给出问题与回答的原文逐字摘录、对应候选 QA 索引以及实际缺陷；程序校验摘录确实存在于原始字段、索引有效。复合问题中未被原文回答的子问题不得进入候选问题或被报为遗漏；`missing_valid_qa` 必须以原文问题摘录精确指向一个已回答但未匹配候选的需求。候选逐字复制了两个及以上由问号分开的原文问句时，程序要求审计逐问标出已回答需求或 `qa_misalignment`，避免把多问合并成一个摘录误判通过。发现漏提或失真时，清洗模型在修复预算内定向修复并复审；审计重试后仍存在“逐字保留的子问题缺少独立定位”校验错误时，也可在同一预算内让清洗模型依据原文与错误重查候选，再重新审计。错误只指出检查位置，不证明子问已回答或未回答；其他审计异常仍直接待复核。空结果只有在审计未发现可回答问题且无争议时才记为 `discarded`；审计输出不合法、判断不确定或修复后仍有缺陷时记为 `review_required`，候选只留在断点和审计报告中，不进入正式清洗 JSON。该程序防线不覆盖改写后的复合问题或无问号的并列需求，审计是模型辅助检查，并不等于人工真值。

默认写入 `qalist.llm.audit.json`：逐 case 记录状态、理由、原文摘录定位、审计轮次及待复核候选。`--retry-review` 可以只重试同一签名下的待复核 case；`--max-repair-rounds` 和 `--audit-retries` 可调整预算。`--no-coverage-audit` 仅供对照实验，关闭后空结果恢复直接丢弃。完整审计会增加模型调用量，建议先以 `--max-cases 5` 验证成本和判定质量。

当前清洗提示词版本为 `1.4`，审计版本为 `1.4`；两者进入清洗处理签名，旧清洗断点的目标 case 将重新处理。图片概要提示词仍为 `1.2`，相同视觉配置下，原断点内已有概要缓存仍可复用；新建断点不自动读取其他断点的缓存。验证时宜用新的输出、断点和审计报告文件名保存本轮结果。基线清洗和评估文件不需改动；同一评估配置下，评估处理签名不因本次更新而变化，但清洗内容改变的 case 仍需重新评估。增量模式中未被指定重跑的可用基线 case 继续原样保留，不代表经过本版清洗重判。

仅凭“参见其他行/文档”的文字不会自动合并其他 case。跨 case 证据须先由人工核对引用对象、平台版本和问题范围；不匹配或只给资料线索的记录不能被改写为确定结论。

## 运行

推荐用环境变量保存密钥，避免密钥进入 shell 历史：

```bash
export QALIST_BASE_URL="https://api.example.com/v1"
export QALIST_API_KEY="your-key"
export QALIST_MODEL="your-text-model"

python3 -m export_qalist_json \
  --input qalist.xlsx \
  --output qalist.llm.cleaned.json \
  --checkpoint qalist.llm.resume.json \
  --image-dir qalist_llm_images
```

本地 OpenAI 兼容服务可使用同一入口，例如：

```bash
python3 -m export_qalist_json \
  --base-url http://127.0.0.1:8002/v1 \
  --api-key EMPTY \
  --model /data/zirui/models--nvidia--Qwen3.6-35B-A3B-NVFP4
```

如果文本模型不支持看图，可为视觉模型单独指定兼容服务：

```bash
export QALIST_VISION_BASE_URL="https://vision.example.com/v1"
export QALIST_VISION_API_KEY="vision-key"
export QALIST_VISION_MODEL="vision-model"
python3 -m export_qalist_json
```

常用参数：

- `--max-cases N`：先处理前 N 条，用于小规模验收提示词和模型能力。
- `--response-format auto`：依次尝试 `json_schema`、`json_object` 和普通 JSON 提示，兼容能力不同的本地服务。
- `--semantic-retries N`：模型输出结构不合法时，将校验错误反馈给模型修复。
- `--audit-retries N`：覆盖审计的结构/摘录校验重试次数。
- `--max-repair-rounds N`：覆盖审计发现缺陷后的最多定向修复轮数，默认 1。
- `--retry-review`：重试断点中 `review_required` 的 case，其余已完成 case 保持复用。
- `--fail-fast`：任一 case 失败即退出；默认记录失败并继续其他 case。
- `--absolute-image-paths`：输出绝对图片路径；默认输出相对于 JSON 文件目录的路径。
- `--include-all-qa-sheets`：也处理“历史备份”等非编号但具有 QA 表头的工作表。默认若存在 `00` 至 `09` 编号 QA 页，只处理这些当前页，以免重复导出备份数据。

完整参数可用 `python3 -m export_qalist_json --help` 查看。

### 利用既有评估做增量修复

可保留旧评估中明确可用的 case，仅重处理旧评估中存在 `major/critical cleaning_error` 的 case。旧评估失败项默认留待重新评估，不假定清洗有错；确需重清洗时可显式加 `--reclean-evaluation-failures`。额外误丢弃 UID 由人工审查后写入一行一个 UID 的文本文件（或 JSON 字符串数组），通过 `--extra-target-uids` 加入。未选中的其余 case 标为 `skipped`，并非声称它们均已正确丢弃。

若评估断点已经由当前版本生成，可用原来的 `python3 -m export_qalist_json.evaluate` 命令、同一旧清洗文件/评估输出/评估断点重试那 5 条评估失败项；签名一致的成功项会复用，失败项会重评。升级前的旧断点未记录模型请求参数，首次用当前版本续跑会重新评估全部 case，而非仅重试 5 条。若暂不希望全量重评，可先使用现有旧评估作为增量基线，5 条失败项默认保持 `skipped`，后续再同口径重评。若旧评估仍失败，这些 case 不会被当作清洗错误自动重洗，也不会混入新正式输出。

```bash
python3 -m export_qalist_json \
  --input qalist.xlsx \
  --output qalist.repaired.cleaned.json \
  --checkpoint qalist.repaired.resume.json \
  --audit-report qalist.repaired.audit.json \
  --baseline-cleaned qalist.llm.cleaned.json \
  --baseline-evaluation qalist.eval.remote.json \
  --baseline-evaluation-checkpoint qalist.eval.remote.resume.json \
  --extra-target-uids manually_reviewed_false_discards.txt
```

增量模式要求源 XLSX、基线清洗文件及评估断点的指纹吻合，并逐条核对评估记录的处理签名与 case 内容哈希；配置变更后尚未重评的旧结果不能作为基线。新旧清洗 JSON 必须位于同一目录，以保证已有图片相对路径仍有效。新输出路径不能覆盖基线文件。待复核、失败和未选中 case 不会混入正式结果。上述命令仍需配置前文所述的模型服务参数/环境变量。

### 以全部原始 case 为分母报告可用率

评估完新清洗结果后，用独立报告命令固定 722 条原始 case 的分母，并区分“已导出”“成功评估”“评为可用”和“评估失败”及各状态数量：

```bash
python3 -m export_qalist_json.report \
  --cleaned qalist.repaired.cleaned.json \
  --cleaning-checkpoint qalist.repaired.resume.json \
  --evaluation qalist.repaired.eval.json \
  --evaluation-checkpoint qalist.repaired.eval.resume.json
```

报告同时给出原始 case 可用率和已评估 case 可用率；`usable_case_qa_pairs` 只表示这些合格 case 内的 QA 对数，不是逐对人工验收率。报告逐条校验清洗和评估结果是否属于当前处理签名与 case 内容哈希；过期且未导出的断点记录计为 `pending`，过期结果若仍出现在正式 JSON 中则拒绝统计。若当前断点已记录 `completed`、正式清洗 JSON 却尚未导出对应 case（例如恰在两次写入之间中断），报告也会拒绝统计；恢复清洗任务后可重新生成结果。若需与旧结果做同分母 A/B 比较，再提供 `--baseline-cleaned`、`--baseline-cleaning-checkpoint`、`--baseline-evaluation`、`--baseline-evaluation-checkpoint` 四个参数；程序要求两轮均使用包含模型请求参数的新版评估签名且签名一致，防止把不同模型/提示词/评分口径混比。旧断点仍可用于单独报告或增量基线，但不能用于严格 A/B 比较；报告会列出新增和失去可用性的 UID。人工抽检与评估器尺度校准仍是发布前必要步骤，不能只追逐单次模型分数。

## 结果可用性评估

模块提供独立的大模型评估入口。它逐条把清洗后的 case 与原始 Excel case 对照。评估模型只负责十二个诊断维度、固定类别且有证据定位的 issue 和判定理由；程序再确定性计算 0 至 100 的综合 `score`、`semantic_fidelity_score`、`rag_readiness_score` 及 `usable`，避免模型直接给分造成尺度漂移。语义分衡量对原始 case 有效语义的保持度，RAG 分衡量作为下游知识库独立数据单元的内容层适配度：

```bash
python3 -m export_qalist_json.evaluate \
  --input qalist.llm.cleaned.json \
  --source-xlsx qalist.xlsx \
  --output qalist.llm.evaluation.json \
  --checkpoint qalist.llm.evaluation.resume.json \
  --image-dir qalist_llm_images
```

如果被评 JSON 的 `source_file` 指向仍然存在的原始工作簿，可以省略 `--source-xlsx`。评估默认复用 `QALIST_BASE_URL`、`QALIST_API_KEY` 和 `QALIST_MODEL`；也可以通过 `QALIST_EVAL_BASE_URL`、`QALIST_EVAL_API_KEY`、`QALIST_EVAL_MODEL` 或对应命令行参数为评估指定独立模型。图片评估可使用 `QALIST_EVAL_VISION_*`，未提供时依次回退到清洗视觉配置和评估文本配置。

语义保持度检查事实依据、有效信息完整性、问答对应关系、肯否/条件/范围、技术字面量和图片含义是否被新增、遗漏或扭曲。RAG 适配度检查问答配对、回答实质性、噪声、语言，以及显式的 `self_containment`、`retrieval_specificity`、`chunk_atomicity`、`context_completeness` 四项指标。后者是静态的内容入库就绪度，不等同于真实检索或生成实验中的 Top-K、MRR、召回率或答案正确率。

评估会先合并完整时间线：较早的未决状态不会否定较晚的明确技术答复。正确删除无有效回答的问题、流程噪声和重复内容不扣分；简短肯否回答只要和具体 question 共同构成明确命题，就可视为有实质性。上下文只在原始证据已提供且确实影响适用性、清洗结果又将其遗漏时扣清洗分；源数据自身不足不能算作清洗失真，也不要求模型凭空补写平台或版本。每条 issue 的来源和影响范围由模型结合完整语境判断。

维度分值与 issue 诊断由两条相互盲化的模型分支独立生成，使用相同的原始 case、清洗结果和图片概要；维度提示词不提供 issue taxonomy，issue 提示词不提供分值或维度评分规则。维度分支只校验十二维结构、取值范围及理由，错误只在本分支重试。issue 分支校验结构和证据定位，并对每条 issue 独立做完整语境复核；有不支持项时只重判 issue，保留本轮已获支持项。每次重判先逐一比对先前与本轮获支持 issue 的八个字段；完全一致直接保留，仅摘录不同且其他六项一致时单独核对是否为同一缺陷的等价定位；其余旧项逐条判断是正确撤销还是错误删除，新项加入已支持记录。错误删除仍须继续重判或失败，不能悄悄移除。各分支重试受 `--semantic-retries` 限制。两边完成后才交叉检查硬维度与 major/critical issue：首次不一致时两条分支均从原始输入完整重判一次；再次不一致则在断点保存两轮判断，记为评估失败、待人工核查，不自动改分或增删 issue。一致时才按原公式计算分数与 `usable` 并导出；`reason` 由两份理由确定性拼接。交叉检查不能代替人工真值抽检。

每个 issue 的 `code` 只能来自固定 taxonomy，并携带 `scope`、`origin`、零基 `qa_pair_index`、问题侧别，以及在 original/cleaned 数据中可验证的逐字摘录。所有 code 共用同一套结构校验；评估输出不含 `answer_excerpt`，程序不根据 code 强制推导 `origin` 或 `scope`。程序拒绝缺少摘录、引用错误字段、越界索引、未知 code；独立判断完成后再校验维度/severity 一致性，但不靠单条摘录或词语匹配判断是否实质回答。只要存在 issue（包括 `minor`），独立复核就会读取完整原文时间线、清洗 QA 和该 case 的所有争议判断：全部确认成立才接受，不成立则要求 issue 诊断器重判，无法确定或复核失败则将该 case 记为评估失败、待人工核查。复核、摘录等价核对、旧 issue 删除核对及两分支交叉检查分别记入断点的 `issue_verification_history`、`issue_excerpt_history`、`issue_reconciliation_history`、`cross_check_history`；`supported_issue_ledger` 记录当前仍获支持的问题。完成两条独立判断的 case 至少有维度和 issue 两次调用；含 issue 时另有复核调用。

评估输出结构仍为 2.2，评估提示词现为 3.2；旧评估断点不能按新版口径复用。新版提示词要求分支和 issue 复核核对原问的具体对象、操作、条件与原文回复实际解决的命题，区分源信息不足和清洗造成的缺失，并按实际影响校准局部与阻断性缺陷；不改变独立分支、交叉检查或评分公式。请对同一清洗输入使用新的评估输出和断点路径重评；历史评估文件保留作对照。待确认的原始技术结论（例如回复先称待确认、随后给出未明确覆盖该对象的设计建议）仍需人工裁决，模型复核不能替代人工真值。

三个评分使用版本化固定公式（当前评分版本 `1.1`）：语义分和 RAG 分分别由适用维度的等权平均得到；通过对应硬维度时保证不低于 80；major/critical issue 按 scope 对相关分项和综合分施加 70/40 上限；综合分使用两个分项的调和平均，并受最严重 issue 上限约束。因此一侧高分不能掩盖另一侧明显缺陷。单个 case 只有在没有 `critical`/`major` 问题、三类评分均不低于 80 且全部适用硬维度（包括 `language_quality`）达到 4 分时才记为可用。评分版本变更会使旧评估断点失效；评估输出由 [`evaluation_schema.json`](evaluation_schema.json) 定义，汇总字段包括：

- `usability_rate`：可用 case 数除以成功评估 case 数，是主要可用率；
- `strict_usability_rate`：可用 case 数除以计划评估 case 数，把评估失败和未完成计入分母；
- `evaluation_coverage_rate`：成功评估 case 数除以计划评估 case 数；
- `average_score`：所有成功评估 case 的综合评分平均值；
- `average_semantic_fidelity_score`：所有成功评估 case 的语义保持度平均分；
- `average_rag_readiness_score`：所有成功评估 case 的 RAG 内容适配度平均分；
- `dimension_averages`：十二个诊断维度的均分，不适用的技术/图片 0 分不参与对应维度平均；
- `issue_counts`：按固定 taxonomy code 聚合的问题数量；
- `cases`：逐 case 的 `usable`、综合评分、两个独立分项评分、维度、问题和理由；
- `failures`：调用或输出校验失败的 case，不会被静默计为不可用。

评估也采用独立断点文件，每完成一个 case 都会原子保存；重新执行同一命令会跳过输入内容、原始证据、评估提示词、评分公式、模型、服务和模型请求参数均未变化的已完成 case。`--max-cases N` 可先评估小批量。评估提示词不包含具体业务正反例，评价说明不输出修复方案，避免将建议误当作原始事实。

## 模型用量日志

清洗命令默认把每次实际 HTTP 请求的用量追加到 `/data/zirui/Kbase/model_usage_logs/cleaning/requests.jsonl`，评估命令默认追加到 `/data/zirui/Kbase/model_usage_logs/evaluation/requests.jsonl`。这两个默认路径由仓库位置确定，不随各自的 `--output` 改变；仓库迁移时路径随仓库根目录迁移。可用 `--usage-log PATH` 覆盖默认路径。文本和视觉调用共用所属命令的日志文件；HTTP 重试、JSON 响应格式回退、校验后重判会各自留下记录。断点复用或图片概要缓存命中时没有模型请求，也不会增加日志。每次命令启动生成新的 `run_id`，因此追加到旧日志后仍可区分各轮运行；命令结束时在标准日志输出本轮按阶段汇总的请求数和可获得的 token 数。

每行包含 `run_id`、`call_id`、`request_attempt`、`case_uid`、`stage`、文本/视觉角色、模型、响应格式、请求状态、`raw_usage`，以及规范化的 `input_tokens`、`output_tokens`、`total_tokens`、`reasoning_tokens`、`output_text_tokens`。`output_non_reasoning_tokens` 是 `output_tokens - reasoning_tokens`，仅表示非思考输出，不一定全是正文。只有服务端明确返回 `completion_tokens_details.text_tokens` 时，`output_text_tokens` 才是直接报告的正文用量；其他缺失字段记录为 `null`，汇总中的 `*_reported_requests` 表示有多少次请求真正提供了该项，不能把缺失值理解成零。`status=success` 仅表示 HTTP 响应可解析，不代表候选或评估通过语义校验。模块不主动记录 API key、提示词、图片或模型正文，但会原样记录服务端的 `usage` 对象；追加日志不进入处理签名，不会触发已完成 case 重跑。若历史响应未保存用量，无法从已有断点精确补录。

发起模型 HTTP 请求前会检查用量日志路径可写；路径不可写时不会产生该次模型请求。若运行过程中日志写入失败，程序会记录错误并在本轮汇总中增加 `write_failures`，保留已完成请求的响应或原始模型异常，并停止后续模型请求，避免继续产生无法记录的用量；清洗或评估命令最终返回非零退出码，提醒核查日志缺口。

例如查看本次运行的逐请求用量：

```bash
jq -c '{run_id, case_uid, stage, status, input_tokens, output_tokens, reasoning_tokens, output_text_tokens}' /data/zirui/Kbase/model_usage_logs/evaluation/requests.jsonl
```

## 图片流程

1. 从工作簿导出图片，并根据图片二进制摘要建立缓存。
2. 视觉模型仅根据可见内容生成客观概要，不利用常识判断正常性、异常性、原因、支持能力或处理结论。
3. 图片概要以 `<示意图概要 image_id="…">` 原位嵌入对应原始字段，与其他文本共同交给清洗模型。
4. 清洗模型把对应 `image_ref` 放入正确 QA 对的 question 或 answer；图片中的日志、测量值和运行现象不会被自动升级成诊断答案。
5. 结构校验要求每张图片恰好分配一次，随后程序将 `image_ref` 替换成图片路径，概要不会写入最终 JSON。

若整个 case 无有效 QA，允许返回空 `qa_pairs` 并连同图片一起舍弃。

## 断点续接

断点文件在每张新图片完成概要后、每条 case 开始/结束后，以及每轮候选和覆盖审计完成后原子更新。处理中断的 case 会从清洗阶段重新尝试，已完成且签名一致的 case 直接续接：

- 已成功且源内容未变化的 case 直接复用；
- 已丢弃且源内容未变化的 case 直接跳过；
- 处理中断或失败的 case 会重试；
- 源 case、schema、提示词、模型、服务地址、路径策略变化时，相应 case 会重新处理；
- API key 永远不会写入断点文件。

清洗、图片概要或审计提示词版本，以及 `--temperature`、`--max-tokens`、`--response-format` 变化会改变清洗处理签名，使已有 `completed`/`discarded`/`review_required` case 自动重新处理。通过 Python API 传入 `OpenAICompatibleClient` 时，签名以实际文本和视觉客户端的请求参数为准，并分别记录两者的温度和最大输出 token 数。图片概要请求不使用 JSON 响应模式，因此其缓存键包含图片、模型/服务、独立的图片概要提示词版本、视觉客户端的温度和最大输出 token 数，但不包含 `--response-format`；仅更新清洗提示词不会使图片概要缓存失效。本次将图片提示词版本补入清洗处理签名，因此升级后旧清洗断点会一次性失效并重处理目标 case；图片提示词内容及缓存键未变，已有图片概要仍可复用。评估签名不受此项清洗签名修复影响；若需与旧结果做严格 A/B 比较，仍须满足前述新版评估签名一致性要求。

最终输出也会在每条 case 后重建并原子替换，因此中途退出时已经完成的数据仍是合法 JSON。

## 测试

测试不访问真实模型，也不依赖 `openpyxl` 或 `pytest`：

```bash
python3 -m unittest discover -s export_qalist_json/tests -v
```

建议正式全量运行前先用 `--max-cases 5` 检查所选模型的清洗质量和结构化输出能力。
评估流程也建议先运行 `python3 -m export_qalist_json.evaluate --max-cases 5 ...`，确认评估模型的判定尺度稳定后再评估全量结果。

## 维护约定

- 组织边界和数据流记录在 [`ARCHITECTURE.md`](ARCHITECTURE.md)。模块结构改变时必须同步更新。
- 每次代码、schema、提示词或行为变更，都在 [`changelog/`](changelog/) 新增一份带日期的 Markdown 记录；不要覆盖旧记录。
- schema 或提示词改变时同步提升相应版本，以使断点自动失效并安全重跑。
