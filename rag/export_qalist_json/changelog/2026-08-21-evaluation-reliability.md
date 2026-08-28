# 2026-08-21 评估时间线、固定 taxonomy 与确定性评分

## 摘要

按评估结果复盘的前三项优先级优化评估流程：修正完整时间线、正确删除无回答问题、短肯否回答和上下文扣分边界；把自由生成的 issue code 改为固定 taxonomy，并要求每个 issue 输出影响范围、来源归因、QA 索引/侧别及可验证的原始/清洗逐字摘录；取消模型直接输出三个分数和 `usable`，改由程序使用版本化固定公式确定性计算并校验 severity/scope 与硬维度的一致性。

## 涉及文件

- 修改 `evaluation_prompts.py`：评估提示词升级至 2.0，新增完整时间线与扣分边界、固定 issue taxonomy/定位协议，并把模型响应收缩为 dimensions/issues/reason。
- 修改 `evaluation.py`：评估输出 Schema 常量升级至 2.0，新增评分公式版本 1.0、证据摘录和索引校验、严重等级/影响范围一致性校验及确定性三分数和 usable 计算。
- 修改 `evaluation_schema.json`：输出 Schema 升级至 2.0，增加顶层 `evaluation_score_version`，把 issue 扩展为固定 code、scope、origin、定位和双侧摘录结构。
- 修改 `tests/test_evaluation.py`：更新假模型协议，并覆盖时间线/边界提示词、模型禁止直接评分、固定 taxonomy、证据定位、source limitation 隔离、严重等级上限和确定性评分。
- 修改 `__init__.py`：模块版本从 1.2.1 升级至 1.3.0。
- 修改 `README.md`：说明评估边界、固定 issue 结构、确定性公式和断点失效行为。
- 修改 `ARCHITECTURE.md`：同步评估组件职责、数据流、协议、版本、评分公式、失败修复与处理签名当前态。
- 新增 `changelog/2026-08-21-evaluation-reliability.md`：记录本次兼容性、验证和路径级回退方法。

## 行为与兼容性

- 时间线：较早的未决/未回复状态不再否定较晚的明确技术答复，后续纯状态也不抹去已有技术内容。
- 正确删除：原始问题没有有效回答时，删除该问题不降低语义、RAG 或上下文维度；短肯否与具体 question 能形成明确命题时不因字数少扣分。
- 上下文：只把原始证据已包含且确实影响适用性、又被清洗遗漏的信息记为 cleaning error；源数据自身不足使用 `origin=source_limitation` 且只影响 RAG 分项，不要求补写原文不存在的平台、版本或背景。
- 模型响应：从 dimensions/issues/reason 加三个分数和 usable，变更为只允许 dimensions/issues/reason。程序拒绝模型自行输出评分字段。
- issue：code 只能从 19 个固定类别选择；新增 `scope`、`origin`、`qa_pair_index`、`side`、`original_excerpt`、`cleaned_excerpt` 必需字段。程序验证非 case 级索引范围、摘录确实存在于输入、source limitation 不影响语义分，以及 major/critical 与相关硬维度一致。
- 评分：新增 `EVALUATION_SCORE_VERSION = "1.0"`。语义/RAG 分为适用维度等权平均缩放；通过域硬门槛时最低 80；major/critical 按 scope 对分项和综合分封顶 70/40；综合分使用两个分项的调和平均。`usable` 完全由程序根据严重问题、三分数和硬维度生成。
- 评估输出 Schema：`EVALUATION_SCHEMA_VERSION` 与 `evaluation_schema.json` 从 1.2 升级至 2.0。顶层新增评分公式版本，issue 结构不兼容；消费端必须适配新字段。
- 评估提示词：`EVALUATION_PROMPT_VERSION` 从 1.2 升级至 2.0；仍不包含具体业务正反例或可复制推荐操作。
- 评估断点：`EVALUATION_CHECKPOINT_VERSION = 1` 和状态结构无不兼容影响。评估 schema、prompt、score 版本都进入处理签名，因此旧 completed 结果不会复用，会自动按 2.0 重新评估；含图 case 的图片概要缓存随 prompt 版本更新。
- 清洗提示词 1.2、清洗输出 Schema 1.0、清洗 checkpoint、清洗 CLI、工作簿读取和图片路径协议：无影响。
- 模块公共版本：从 1.2.1 升级至 1.3.0；现有公开类导出无影响。

## 架构影响

评估分支从“模型同时判断与评分、程序检查字段一致性”调整为“模型提供证据化维度与固定问题、程序验证定位并确定性评分”。新增独立评分公式版本，保证只调整权重或严重等级上限时也会改变处理签名。最终 JSON 仍保留综合 score、两个分项、usable 和原有汇总指标，但 issue 结构升级；清洗分支、原始 case 对齐、视觉概要、checkpoint 状态机、失败隔离和原子持久化组件边界不变。

## 验证

已执行：

```bash
python3 -m unittest export_qalist_json.tests.test_evaluation -v
python3 -m unittest discover -s export_qalist_json/tests -v
python3 -m compileall -q export_qalist_json
python3 -m export_qalist_json.evaluate --help
# 使用当前 qalist.llm.cleaned.json/qalist.xlsx、max_cases=1、临时目录和假模型
# 运行 QalistEvaluator.run()，再以 evaluation_schema.json 校验输出。
python3 /home/zirui/.codex/skills/export-qalist-json-change-guard/scripts/verify_change_docs.py \
  --root /data/zirui/Kbase/rag/export_qalist_json \
  --changelog changelog/2026-08-21-evaluation-reliability.md \
  --changed-file evaluation_prompts.py \
  --changed-file evaluation.py \
  --changed-file evaluation_schema.json \
  --changed-file tests/test_evaluation.py \
  --changed-file __init__.py \
  --changed-file README.md \
  --changed-file ARCHITECTURE.md
```

结果：10 项评估定向测试全部通过；全量 32 项单元测试全部通过；模块编译检查通过；评估 CLI 帮助正常输出；变更文档守卫确认 7 个任务内维护文件与架构文档、追加式日志同步。端到端冒烟读取当前清洗 JSON 和原始工作簿首条 case，在临时目录通过假模型生成评估 Schema 2.0 / Prompt 2.0 / Score 1.0 输出，综合分 100、usable=true，并通过 `evaluation_schema.json` 校验。该结果只验证计算与结构链路，不代表真实质量；未调用真实外部模型，也未改写当前 `qalist.llm.evaluation.json`。

## 回退

当前目录没有可用 Git 仓库，无法记录基线提交，也不应使用整树重置。若需回退到评估协议 1.2：

1. 在 `evaluation_prompts.py` 恢复 1.2 的自由 snake_case issue 和模型直接输出 usable/score/semantic_fidelity_score/rag_readiness_score 协议，将 `EVALUATION_PROMPT_VERSION` 恢复为 `"1.2"`。
2. 在 `evaluation.py` 移除固定 taxonomy/证据定位校验与 `calculate_evaluation_scores`，恢复对模型三分数和 usable 的范围及硬门槛一致性校验，将 `EVALUATION_SCHEMA_VERSION` 恢复为 `"1.2"`，移除 `EVALUATION_SCORE_VERSION` 及其 checkpoint/output/signature 字段。
3. 在 `evaluation_schema.json` 恢复 1.2 const，移除顶层 `evaluation_score_version`，把 issue 恢复为 severity/code/description，并同步恢复 `tests/test_evaluation.py` 的旧模型响应夹具与断言。
4. 将 `__init__.py` 模块版本恢复为 `1.2.1`，把 `README.md` 与 `ARCHITECTURE.md` 恢复为模型直接评分的 1.2 当前态，并新增追加式回退日志；不要删除本日志。
5. 2.0 checkpoint 的 completed 结果和 issue 结构不能强制复用于 1.2。回退时应使用与 1.2 处理签名匹配的 checkpoint 备份，或指定新的评估 checkpoint/output 重跑；清洗 checkpoint 与本次变更无耦合。
6. 重新执行评估定向测试、全量测试、编译、CLI 帮助、端到端 Schema 校验和文档守卫，确认输出重新符合评估 Schema 1.2。
