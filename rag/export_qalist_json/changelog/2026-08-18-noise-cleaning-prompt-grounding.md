# 2026-08-18 强化噪声清洗与证据边界

## 摘要

针对清洗结果中残留的编辑日期、待确认、CASE 跟踪、关闭记录、纯交付回执和泛化复测建议，重写文本清洗提示词。新策略以准确率优先，要求按时间线保留最终实质结论，并用唯一 CASE_DATA 区块限定事实来源。运行时 prompt 不再放置具体业务答案正反例，降低示例中的型号、命令或推荐操作被复制成结果的风险。

## 涉及文件

- 修改 `prompts.py`：提示词版本升级为 1.1，强化系统证据边界、有效回答标准、流程噪声分类、时间线合并、资源回执处理、最终可追溯审计和修复轮次约束。
- 新增 `tests/test_prompts.py`：覆盖唯一证据边界、无具体业务示例、有效回答/时间线规则、版本和修复提示词契约。
- 修改 `README.md`：记录准确率优先的清洗准则、证据来源、防示例污染策略和断点重处理影响。
- 修改 `ARCHITECTURE.md`：同步提示词版本、语义清洗协议、缓存影响和最近变更。
- 新增 `changelog/2026-08-18-noise-cleaning-prompt-grounding.md`：记录本次变更及回退要求。

## 行为与兼容性

- 用户行为：预期舍弃更多没有实质答案的 case/QA；同一问题的多次更新会合并，待确认与过程状态不再单独成组；混合内容只保留有依据的技术部分。
- 示例污染：运行时清洗 prompt 不包含具体业务答案输出示例，并要求所有技术实体、数值、命令、路径、操作和结论只能来自当前 CASE_DATA 区块。
- 提示词：`PROMPT_VERSION` 从 `1.0` 升级为 `1.1`。
- 处理签名：受提示词版本影响而变化，现有 `completed` 与 `discarded` case 不会直接复用，将自动重新处理。
- 图片缓存：当前图片概要缓存键包含提示词版本，因此含图 case 会使用新缓存键重新生成概要。
- 输出 Schema：仍为 `1.0`，无影响。
- checkpoint 文件结构：仍为版本 `1`，无格式兼容性影响；旧断点文件可以读取，但旧处理结果因签名变化不会复用。
- 模型调用、图片分组、结构校验、原子写入和 CLI 参数：无影响。

## 架构影响

组件边界、数据流、输出结构和断点状态机不变。`prompts.py` 的语义职责得到强化：唯一 CASE_DATA 区块成为事实边界，模型在单次清洗调用内执行实质回答筛选、时间线归并、流程噪声删除和输出可追溯审计。结构校验器仍不承担正则语义清洗。

## 验证

已执行：

```bash
python3 -m unittest discover -s export_qalist_json/tests -v
python3 -m compileall -q export_qalist_json
python3 /home/zirui/.codex/skills/export-qalist-json-change-guard/scripts/verify_change_docs.py \
  --root /data/zirui/Kbase/rag/export_qalist_json \
  --changelog changelog/2026-08-18-noise-cleaning-prompt-grounding.md \
  --changed-file prompts.py \
  --changed-file tests/test_prompts.py \
  --changed-file README.md \
  --changed-file ARCHITECTURE.md
```

结果：15 项单元测试全部通过，模块编译检查通过，变更守卫确认 4 个任务内维护文件与架构文档、追加式日志同步。额外执行静态 prompt 探针，确认运行时 instruction 只有一对 `case_data` 标签和一对 `response_schema` 标签；未调用真实外部模型，因此模型端的实际清洗质量尚需用小批量 case 验收。

## 回退

当前目录没有可用 Git 基线提交。回退时执行路径级逆向修改，不要重置整个工作区：

1. 将 `prompts.py` 中 `PROMPT_VERSION` 恢复为 `1.0`，并恢复 1.0 版 `CLEANING_SYSTEM_PROMPT`、`build_cleaning_instruction()` 与 `build_repair_instruction()` 内容。
2. 移除或改写仅针对 1.1 契约的 `tests/test_prompts.py`，使测试期望与回退后的提示词版本一致。
3. 从 `README.md` 撤回“清洗准则与证据边界”及提示词 1.1 缓存影响说明；将 `ARCHITECTURE.md` 的提示词版本和语义清洗当前态恢复为 1.0，并新增一份追加式回退日志，不删除本日志。
4. 如需恢复旧输出，应同时恢复提示词 1.0 运行时生成的 `qalist.llm.resume.json` 与对应输出备份；若没有匹配备份，使用回退后的提示词重新运行。1.1 写入的 case 处理签名与 1.0 不同，不能视为同版缓存。
5. 重新执行 `python3 -m unittest discover -s export_qalist_json/tests -v` 和 `python3 -m compileall -q export_qalist_json`，并确认架构文档显示的提示词版本与 `PROMPT_VERSION` 一致。
