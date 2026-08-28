# 2026-08-19 拆分语义保持度与 RAG 适配度评分

## 摘要

保留 `usable` 及汇总中的综合 `usability_rate`，把原有单一 `score` 拆分为逐 case 的 `semantic_fidelity_score` 与 `rag_readiness_score`。前者独立衡量清洗结果对原始 case 有效语义的保持度，后者独立衡量结果作为下游 RAG 知识库数据单元的静态内容适配度；程序要求两项均达标后才允许综合判定为可用。评估维度由七项扩展为十二项，新增语义完整性、自包含性、检索辨识度、知识片段原子性和上下文完整性，并在汇总中分别计算两类平均分。

## 涉及文件

- 修改 `evaluation_prompts.py`：评估提示词版本升级至 1.1，定义双独立分数、十二项诊断维度和双侧可用性硬门槛。
- 修改 `evaluation.py`：评估输出 Schema 常量升级至 1.1，校验双分数和新增维度，分别聚合两类平均分。
- 修改 `evaluation_cli.py`：完成日志增加语义保持度与 RAG 适配度平均分。
- 修改 `evaluation_schema.json`：以双分数字段替换单一 `score`，以双平均分替换 `average_score`，增加五项诊断维度并将版本升级至 1.1。
- 修改 `tests/test_evaluation.py`：更新假模型响应和断言，覆盖双分数独立性、双侧门槛、新维度、汇总与 Schema。
- 修改 `__init__.py`：模块版本从 1.1.0 升级至 1.2.0。
- 修改 `README.md`：说明两个分数的边界、综合可用率口径、新维度和静态 RAG 评估限制。
- 修改 `ARCHITECTURE.md`：同步当前评估协议、版本、组件职责、数据流输出和聚合事实。
- 新增 `changelog/2026-08-19-split-evaluation-scores.md`：记录本次行为、兼容性、验证和路径级回退方式。

## 行为与兼容性

- 用户行为：评估命令不变；结果继续提供综合 `usable`、`usability_rate`、`strict_usability_rate` 和 `evaluation_coverage_rate`。
- 分数口径：每条 case 不再输出单一 `score`，改为 `semantic_fidelity_score` 和 `rag_readiness_score`；summary 不再输出 `average_score`，改为 `average_semantic_fidelity_score` 和 `average_rag_readiness_score`。
- 综合门槛：`usable=true` 要求无 critical/major issue、两个分数均至少 80，并同时满足语义保持与 RAG 适配维度门槛；任一侧不通过都会使该 case 不可用。
- RAG 边界：`rag_readiness_score` 是自包含、可检索、原子化和上下文充分等内容层入库就绪度，不代表实际 Top-K、MRR、召回率或生成正确率。
- 评估输出 Schema：`EVALUATION_SCHEMA_VERSION` 和 `evaluation_schema.json` 从 1.0 升级至 1.1；这是评估输出的不兼容结构变更，消费端需改读双分数字段。
- 评估提示词：`EVALUATION_PROMPT_VERSION` 从 1.0 升级至 1.1；仍不包含具体业务正反例或可复制的推荐操作。
- 评估断点：`EVALUATION_CHECKPOINT_VERSION = 1` 和 checkpoint 结构无影响。评估处理签名包含 Schema 与提示词版本，因此旧 completed 结果不会复用，会按新协议自动重新评估；图片概要缓存键包含评估提示词版本，含图 case 会重新生成概要。
- 清洗提示词 `PROMPT_VERSION = "1.2"`、清洗输出 `SCHEMA_VERSION = "1.0"`、清洗 checkpoint 和清洗处理签名：无影响。
- 现有清洗 JSON、清洗 CLI、原始工作簿读取和图片路径协议：无影响。
- 模块公共版本：从 1.1.0 升级至 1.2.0；公共类导出无变化。

## 架构影响

评估模型响应从“综合布尔值 + 单分数 + 七维”调整为“综合布尔值 + 双独立分数 + 十二维”。语义保持侧新增 `semantic_completeness` 并与 RAG 侧共享 `qa_alignment`；RAG 侧新增 `self_containment`、`retrieval_specificity`、`chunk_atomicity`、`context_completeness`。程序仍只做结构、范围和硬门槛一致性校验，不用硬编码规则替代模型的语义判断。清洗分支、评估输入对齐、图片概要、失败隔离和原子持久化的数据流与组件边界不变。

## 验证

已执行：

```bash
python3 -m unittest export_qalist_json.tests.test_evaluation -v
python3 -m unittest discover -s export_qalist_json/tests -v
python3 -m compileall -q export_qalist_json
python3 -m export_qalist_json.evaluate --help
python3 /home/zirui/.codex/skills/export-qalist-json-change-guard/scripts/verify_change_docs.py \
  --root /data/zirui/Kbase/rag/export_qalist_json \
  --changelog changelog/2026-08-19-split-evaluation-scores.md \
  --changed-file evaluation_prompts.py \
  --changed-file evaluation.py \
  --changed-file evaluation_cli.py \
  --changed-file evaluation_schema.json \
  --changed-file tests/test_evaluation.py \
  --changed-file __init__.py \
  --changed-file README.md \
  --changed-file ARCHITECTURE.md
```

结果：评估模组 8 项定向测试全部通过；全量 30 项单元测试全部通过；模块编译检查通过；评估 CLI 帮助正常输出；变更文档守卫确认 8 个任务内维护文件与架构文档、追加式日志同步。测试中的端到端假模型结果通过 `evaluation_schema.json` 1.1 校验，并验证 50% 综合可用率、双平均分、断点跳过和不一致响应修复。未调用真实外部模型，因此真实评估模型对新双分数尺度的稳定性仍需用小 batch 验收。

## 回退

当前目录没有可用 Git 仓库，无法记录基线提交，也不应使用整树重置。按以下路径级逆向步骤回退，并保留用户生成结果的备份：

1. 在 `evaluation_prompts.py` 恢复 1.0 的单一 `score` 响应、七维说明与旧硬门槛，将 `EVALUATION_PROMPT_VERSION` 恢复为 `"1.0"`。
2. 在 `evaluation.py` 恢复单一 `score` 校验和 `average_score` 聚合，将 `EVALUATION_SCHEMA_VERSION` 恢复为 `"1.0"`；在 `evaluation_cli.py` 移除双平均分日志字段。
3. 在 `evaluation_schema.json` 恢复 1.0 的 `score`、`average_score` 和七维结构；同步恢复 `tests/test_evaluation.py` 中的旧响应夹具与断言。
4. 将 `__init__.py` 的模块版本恢复为 `1.1.0`，把 `README.md` 和 `ARCHITECTURE.md` 恢复为单分数、七维评估当前态，并新增一份追加式回退日志；不要删除本日志。
5. 评估 1.1 的 checkpoint 中 completed 结果包含双分数，不能强行供 1.0 输出复用。回退后应使用与 1.0 处理签名匹配的 checkpoint 备份，或指定新的评估 checkpoint/output 重新运行。清洗 checkpoint 与本次变更无耦合。
6. 重新执行评估定向测试、全量测试、模块编译、CLI 帮助与变更文档守卫，确认输出重新符合评估 Schema 1.0，且清洗流水线未受影响。
