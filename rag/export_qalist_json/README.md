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

同一语义问题在一个 case 中只输出一次，分散在时间线中的有效回答会合并到同一组；模型不能根据回答反向创造问题，也不能把其他问题的限制或资源串入当前组。回答应直接作答而不复述完整问题，简短的明确肯定或否定可以补入原问题主语形成自然短句，但不能扩展原因或范围。

运行时提示词不包含具体业务答案示例，避免模型把示例中的型号、命令或推荐操作复制到结果。唯一事实来源是成对 `CASE_DATA` 标签内的当前原始 case 与原位图片概要；清洗规则、Schema、图片登记、校验错误和先前输出都只是控制信息。输出中的技术实体、数值、命令、路径、操作和结论必须能从当前 case 逐项追溯。

编辑日期会被删除，但日志时间戳、版本标识、文件名/路径中的日期以及影响技术结论的时间范围应保留。流程状态会被删除，但设备模式、协议状态、错误状态等技术语义不受影响。

代码、命令、配置、XML、JSON、DTS、日志、URL、路径、标识符、版本、数值和参数属于受保护技术字面量。模型只能执行 JSON 所需的转义，不能翻译、修复、截断或拆散；连续技术片段应保存在同一个 `text` 内容项中。普通说明文字仍可做克制的语法和语义整理。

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
- `--fail-fast`：任一 case 失败即退出；默认记录失败并继续其他 case。
- `--absolute-image-paths`：输出绝对图片路径；默认输出相对于 JSON 文件目录的路径。
- `--include-all-qa-sheets`：也处理“历史备份”等非编号但具有 QA 表头的工作表。默认若存在 `00` 至 `09` 编号 QA 页，只处理这些当前页，以免重复导出备份数据。

完整参数可用 `python3 -m export_qalist_json --help` 查看。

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

评估会先合并完整时间线：较早的未决状态不会否定较晚的明确技术答复。正确删除无有效回答的问题、流程噪声和重复内容不扣分；简短肯否回答只要和具体 question 共同构成明确命题，就可视为有实质性。上下文只在原始证据已提供且确实影响适用性、清洗结果又将其遗漏时扣清洗分；源数据自身不足只影响 RAG 分项，不降低语义保持度，也不要求模型凭空补写平台或版本。

每个 issue 的 `code` 只能来自固定 taxonomy，并携带 `scope`、`origin`、零基 `qa_pair_index`、问题侧别，以及在 original/cleaned 数据中可验证的逐字摘录。`origin=cleaning_error` 表示清洗引入或保留的缺陷，`source_limitation` 表示清洗忠实但源数据本身不足。程序会拒绝不存在于输入中的摘录、越界索引、同义新 code，以及 severity、scope 与维度不一致的响应并要求模型修复。

三个评分使用版本化固定公式：语义分和 RAG 分分别由适用维度的等权平均得到；通过对应硬维度时保证不低于 80；major/critical issue 按 scope 对相关分项和综合分施加 70/40 上限；综合分使用两个分项的调和平均，并受最严重 issue 上限约束。因此一侧高分不能掩盖另一侧明显缺陷。单个 case 只有在没有 `critical`/`major` 问题、三类评分均不低于 80 且全部硬维度通过时才记为可用。评估输出由 [`evaluation_schema.json`](evaluation_schema.json) 定义，汇总字段包括：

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

评估也采用独立断点文件，每完成一个 case 都会原子保存；重新执行同一命令会跳过输入内容、原始证据、评估提示词、评分公式、模型和服务配置均未变化的已完成 case。`--max-cases N` 可先评估小批量。评估提示词不包含具体业务正反例，评价说明不输出修复方案，避免将建议误当作原始事实。

## 图片流程

1. 从工作簿导出图片，并根据图片二进制摘要建立缓存。
2. 视觉模型仅根据可见内容生成客观概要，不利用常识判断正常性、异常性、原因、支持能力或处理结论。
3. 图片概要以 `<示意图概要 image_id="…">` 原位嵌入对应原始字段，与其他文本共同交给清洗模型。
4. 清洗模型把对应 `image_ref` 放入正确 QA 对的 question 或 answer；图片中的日志、测量值和运行现象不会被自动升级成诊断答案。
5. 结构校验要求每张图片恰好分配一次，随后程序将 `image_ref` 替换成图片路径，概要不会写入最终 JSON。

若整个 case 无有效 QA，允许返回空 `qa_pairs` 并连同图片一起舍弃。

## 断点续接

断点文件在每张新图片完成概要后、每条 case 开始和结束后原子更新。重新执行完全相同的命令即可续接：

- 已成功且源内容未变化的 case 直接复用；
- 已丢弃且源内容未变化的 case 直接跳过；
- 处理中断或失败的 case 会重试；
- 源 case、schema、提示词、模型、服务地址、路径策略变化时，相应 case 会重新处理；
- API key 永远不会写入断点文件。

提示词版本升级会改变处理签名，使已有 `completed`/`discarded` case 自动重新处理。当前图片概要缓存键也包含提示词版本，因此提示词升级后含图 case 会重新生成图片概要。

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
