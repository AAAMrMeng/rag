# 2026-08-19 恢复综合评分并保留双分项

## 摘要

修正上一版对“拆分分项评分”的理解：恢复并保留原有逐 case 综合 `score` 和汇总 `average_score`，同时继续提供 `semantic_fidelity_score`、`rag_readiness_score` 及各自平均分。综合 `usable` 与 `usability_rate` 保持单一总体可用性口径；case 只有在综合评分、两个分项评分和对应诊断维度均通过时才可判为可用。

## 涉及文件

- 修改 `evaluation_prompts.py`：评估提示词版本升级至 1.2，恢复综合 `score` 并明确其与两个独立分项评分的关系。
- 修改 `evaluation.py`：评估输出 Schema 常量升级至 1.2，恢复综合评分校验、硬门槛和 `average_score` 聚合。
- 修改 `evaluation_cli.py`：评估完成日志恢复展示综合平均分。
- 修改 `evaluation_schema.json`：恢复逐 case `score` 和 summary `average_score`，版本升级至 1.2。
- 修改 `tests/test_evaluation.py`：恢复综合评分夹具和断言，覆盖综合评分门槛及三类平均分。
- 修改 `__init__.py`：模块版本从 1.2.0 升级至 1.2.1。
- 修改 `README.md`：说明综合评分被保留并与两个分项评分同时输出。
- 修改 `ARCHITECTURE.md`：同步三类评分、版本、硬门槛、数据流输出和汇总当前态。
- 新增 `changelog/2026-08-19-restore-comprehensive-score.md`：记录本次修正、兼容性、验证与回退步骤。

## 行为与兼容性

- 用户行为：评估命令不变，主要综合可用率仍为 `usability_rate`。
- 逐 case 输出：在 `semantic_fidelity_score` 和 `rag_readiness_score` 基础上恢复 `score`；三者均为 0 至 100 的整数。
- summary 输出：在两个分项平均分基础上恢复 `average_score`。
- 评分关系：`score` 概括整体质量，但不替代两个分项，也不采用强制固定算术公式；`usable=true` 要求三类评分均至少 80、无 critical/major issue 且所有对应维度通过。
- 评估输出 Schema：`EVALUATION_SCHEMA_VERSION` 和 `evaluation_schema.json` 从 1.1 升级至 1.2。相对 1.1 新增必需字段，1.1 的消费者和输出不能直接当作 1.2 使用。
- 评估提示词：`EVALUATION_PROMPT_VERSION` 从 1.1 升级至 1.2；仍不包含具体业务正反例或可复制推荐操作。
- 评估断点：`EVALUATION_CHECKPOINT_VERSION = 1` 和 checkpoint 结构无影响。Schema/提示词版本进入处理签名，因此 1.1 的 completed 评估会自动重新执行，含图 case 的概要缓存也会按新提示词版本更新。
- 清洗提示词 1.2、清洗输出 Schema 1.0、清洗 checkpoint、清洗 CLI、原始工作簿读取和图片协议：无影响。
- 模块公共版本：从 1.2.0 升级至 1.2.1；公共类导出无影响。

## 架构影响

评估模型响应由“综合布尔值 + 双分项评分 + 十二维”修正为“综合布尔值 + 综合评分 + 双分项评分 + 十二维”。程序恢复综合评分的结构、范围、可用性一致性校验和平均值聚合；评估输入对齐、图片概要、问题分级、断点状态机、失败隔离和原子持久化均不变，清洗分支和组件边界也不变。

## 验证

已执行：

```bash
python3 -m unittest export_qalist_json.tests.test_evaluation -v
python3 -m unittest discover -s export_qalist_json/tests -v
python3 -m compileall -q export_qalist_json
python3 -m export_qalist_json.evaluate --help
python3 /home/zirui/.codex/skills/export-qalist-json-change-guard/scripts/verify_change_docs.py \
  --root /data/zirui/Kbase/rag/export_qalist_json \
  --changelog changelog/2026-08-19-restore-comprehensive-score.md \
  --changed-file evaluation_prompts.py \
  --changed-file evaluation.py \
  --changed-file evaluation_cli.py \
  --changed-file evaluation_schema.json \
  --changed-file tests/test_evaluation.py \
  --changed-file __init__.py \
  --changed-file README.md \
  --changed-file ARCHITECTURE.md
```

结果：评估模组 8 项定向测试全部通过；全量 30 项单元测试全部通过；模块编译检查通过；评估 CLI 帮助正常输出；变更文档守卫确认 8 个任务内维护文件与架构文档、追加式日志同步。测试中的假模型端到端结果通过评估 Schema 1.2 校验，并覆盖综合评分及两个分项评分的门槛、三类平均分、断点跳过和不一致响应修复。未调用真实外部模型。

## 回退

当前目录没有可用 Git 仓库，无法记录基线提交，也不应使用整树重置。若需回退到评估协议 1.1：

1. 在 `evaluation_prompts.py` 移除必需 `score`、综合评分说明和综合分门槛，将 `EVALUATION_PROMPT_VERSION` 恢复为 `"1.1"`。
2. 在 `evaluation.py` 移除 `score` 校验、门槛和 `average_score` 聚合，将 `EVALUATION_SCHEMA_VERSION` 恢复为 `"1.1"`；在 `evaluation_cli.py` 移除综合均分日志字段。
3. 在 `evaluation_schema.json` 移除逐 case `score` 与 summary `average_score`，恢复 1.1 const；同步恢复 `tests/test_evaluation.py` 的 1.1 夹具和断言。
4. 将 `__init__.py` 的模块版本恢复为 `1.2.0`，把 `README.md` 和 `ARCHITECTURE.md` 恢复为双分项且无综合分的 1.1 当前态，并新增追加式回退日志；不要删除本日志。
5. 1.2 checkpoint 的 completed 结果含综合评分，不能强制复用于 1.1。回退时应使用与 1.1 处理签名匹配的断点备份，或指定新的评估 checkpoint/output 重新运行；清洗 checkpoint 不受影响。
6. 重新执行定向测试、全量测试、编译、CLI 帮助和文档守卫，确认输出符合评估 Schema 1.1。
