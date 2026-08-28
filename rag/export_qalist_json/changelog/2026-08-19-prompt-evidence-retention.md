# 2026-08-19 平衡证据保真与有效信息保留

## 摘要

根据全量清洗结果中暴露的有效答案误删、无信息回复残留、问题举例被改成答案、重复 QA、跨问题串组、图片现象被推断为诊断结论以及代码/配置片段截断问题，重构文本与图片提示词。新策略以最小语义片段为处理单位，在不降低事实证据要求的前提下保留混合段落和时间线中的明确技术内容；同时新增语义角色边界、同义问题合并、逐分句证据账本、图片推理限制和受保护技术字面量逐字符保真要求。运行时提示词继续不包含可复制的具体业务答案正反例。

## 涉及文件

- 修改 `prompts.py`：提示词版本升级为 1.2；重写系统身份、图片概要指令、清洗策略、最终审计和结构修复指令。
- 修改 `tests/test_prompts.py`：扩展提示词契约测试，覆盖最小片段保留、语义角色、无信息与明确否定区分、时间线合并、QA 去重、技术字面量、图片推理边界、语言质量和修复轮次。
- 修改 `README.md`：同步清洗行为、证据角色、有效否定答案、技术字面量和图片推理规则。
- 修改 `ARCHITECTURE.md`：同步提示词版本、语义清洗协议、图片证据边界和最近变更。
- 新增 `changelog/2026-08-19-prompt-evidence-retention.md`：记录本次行为变化、验证和回退方法。

## 行为与兼容性

- 用户行为：模型应逐片段删除日期、待确认、CASE 跟踪和回执包装，不再因同一 case 含流程噪声而整条舍弃明确答案；整个 case 仅在遍历全部片段后仍无有效 QA 时丢弃。
- 证据行为：问题、背景、假设、举例和目标不能证明答案；每个 answer 事实分句需映射到 CASE_DATA 中的有效陈述，不能从问题候选项、图片现象或模型常识补充结论。
- 配对行为：同一 case 内的同义 question intent 只输出一次，互补回答合并；不得从答案反推新问题或把其他问题的内容串组。
- 技术文本：命令、代码、配置、XML、JSON、DTS、日志、URL、路径、标识符、版本、数值和参数只允许 JSON 必需转义，不得语义改写、截断或机械拆分。
- 无效与否定：未知、无信息和尚未回复继续视为无效；原文明确定义的不支持、不存在、不能提供或受限仍可作为有效否定答案。
- 示例污染：清洗策略没有加入具体业务答案正反例，并继续禁止控制信息、占位内容和通用推荐操作进入输出。
- 提示词：`PROMPT_VERSION` 从 `1.1` 升级为 `1.2`。
- 处理签名：随提示词版本变化；旧 `completed` 和 `discarded` 结果不会复用，下次运行将重新处理所有计划 case。
- 图片缓存：缓存键包含提示词版本，含图 case 将重新生成图片概要。
- 输出 Schema：仍为 `1.0`，无影响。
- 断点/checkpoint 文件结构：仍为版本 `1`，无格式兼容性影响；原文件可读取，但 1.1 处理结果不能作为 1.2 同版缓存复用。
- CLI、模型协议、图片引用替换、结构校验和最终 JSON 结构：无影响。

## 架构影响

组件边界、调用链、输出结构和断点状态机不变。`prompts.py` 的内部语义协议由整体“准确率优先”改为按原子片段兼顾证据准确性与有效信息保留，并新增受保护技术字面量及图片直接可见证据边界。`validation.py` 仍只负责结构和图片引用校验，不增加硬编码语义过滤规则。

## 验证

已执行：

```bash
python3 -m unittest discover -s export_qalist_json/tests -v
python3 -m compileall -q export_qalist_json
python3 /home/zirui/.codex/skills/export-qalist-json-change-guard/scripts/verify_change_docs.py \
  --root /data/zirui/Kbase/rag/export_qalist_json \
  --changelog changelog/2026-08-19-prompt-evidence-retention.md \
  --changed-file prompts.py \
  --changed-file tests/test_prompts.py \
  --changed-file README.md \
  --changed-file ARCHITECTURE.md
```

最终结果：22 项单元测试全部通过，模块编译检查通过，变更文档守卫确认 4 个任务内维护文件与架构文档、追加式日志同步。首次运行测试时有 1 项旧占位措辞断言失败，更新该契约断言后重新执行全量测试通过；守卫首次检查提示缺少中文“断点”兼容性表述，补充后检查通过。未调用真实外部模型，因此实际召回率、无依据结论抑制、QA 合并和技术片段保真效果仍需使用新的 1.2 处理签名运行小批量样本验收。

## 回退

当前工作目录没有可用的 Git 仓库基线，不能依赖提交号回退，也不要重置整个工作区。应执行以下路径级逆向修改：

1. 在 `prompts.py` 中将 `PROMPT_VERSION` 恢复为 `1.1`，并从上一份日志 `changelog/2026-08-18-noise-cleaning-prompt-grounding.md` 对应版本恢复 1.1 的 `IMAGE_INSTRUCTION`、`CLEANING_SYSTEM_PROMPT`、`build_cleaning_instruction()` 和 `build_repair_instruction()`。
2. 将 `tests/test_prompts.py` 恢复为 1.1 契约：版本断言改回 1.1，并撤回仅针对最小片段、语义角色、技术字面量和图片推理边界的 1.2 断言。
3. 在 `README.md` 恢复 1.1 的“准确率优先”说明；在 `ARCHITECTURE.md` 将提示词版本、语义清洗协议和图片协议恢复到 1.1 当前态，并新增一份追加式回退日志记录本次回退，不删除本日志。
4. 如需恢复 1.1 输出，应同时使用与提示词 1.1 处理签名匹配的 checkpoint/output 备份；没有匹配备份时，用回退后的提示词重新运行。已经由 1.2 写入的 `completed`/`discarded` 结果不能当作 1.1 同版缓存。
5. 重新执行 `python3 -m unittest discover -s export_qalist_json/tests -v`、`python3 -m compileall -q export_qalist_json` 和变更文档守卫，确认代码中的 `PROMPT_VERSION`、测试期望、README、架构文档和断点处理签名语义一致。
