# 2026-08-19 新增 LLM 结果可用性评估流水线

## 摘要

新增独立的大模型评估模组，逐条把清洗 JSON 中的 case 与原始 Excel case 及图片可见内容对照，按照事实依据、问答配对、回答实质性、噪声控制、技术保真、图片保真和语言质量七个维度输出可用性、总分、问题列表和判定理由。程序对模型评分与硬门槛的一致性做结构校验，并确定性汇总主要可用率、严格可用率、评估覆盖率、平均分、维度均分和问题类别计数。评估拥有独立 CLI、Schema、断点续评和图片概要缓存，不修改被评清洗结果。

## 涉及文件

- 新增 `evaluation_prompts.py`：定义评估身份、唯一 EVALUATION_DATA 证据区、七维评估标准、可用性硬门槛、模型响应 Schema 和修复提示词。
- 新增 `evaluation.py`：实现原始 case 对齐、图片概要、逐 case 模型评估、一致性校验、独立 checkpoint、恢复复用和汇总指标计算。
- 新增 `evaluation_cli.py`：实现评估参数、环境变量、文本/视觉客户端装配、汇总日志和退出码。
- 新增 `evaluate.py`：提供 `python3 -m export_qalist_json.evaluate` 独立入口。
- 新增 `evaluation_schema.json`：定义评估输出 1.0 的逐 case 结果、summary 和 failures 结构。
- 新增 `tests/test_evaluation.py`：覆盖提示词契约、评分一致性、汇总计算、图片概要、断点复用、语义修复、CLI 所依赖的输出 Schema。
- 修改 `__init__.py`：导出 `EvaluationConfig`、`QalistEvaluator`，模块版本从 1.0.0 升级为 1.1.0。
- 修改 `README.md`：增加评估运行方式、环境变量、硬门槛、指标口径、断点和小批量验收说明。
- 修改 `ARCHITECTURE.md`：增加评估组件、数据流、证据协议、状态机、版本常量和最近变更。
- 新增 `changelog/2026-08-19-llm-usability-evaluator.md`：记录本次实现、兼容性、验证和回退方法。

## 行为与兼容性

- 用户行为：可通过 `python3 -m export_qalist_json.evaluate` 评估清洗 JSON；默认使用清洗 JSON 的 `source_file`，也可用 `--source-xlsx` 显式指定原始工作簿。
- 评估范围：逐条评估清洗 JSON 中实际导出的非空 case；未导出的 discarded 原始 case 不进入可用率分母。
- 可用性口径：模型输出七维评分、issues 和 usable；程序要求无 critical/major issue、总分至少 80、核心维度至少 4、语言至少 3，并校验各字段一致，否则触发语义修复。
- 汇总口径：`usability_rate` 以成功评估 case 为分母；`strict_usability_rate` 以计划 case 为分母；`evaluation_coverage_rate` 单独呈现评估成功覆盖率。调用失败进入 `failures`，不会静默记为内容不可用。
- 断点：使用独立 evaluation checkpoint，状态与清洗 checkpoint 互不覆盖；输入 case、原始证据、评估提示词、模型或服务变化时，相应已完成结果不会复用。
- 图片：含图 case 使用原始工作簿图片生成客观概要并缓存；评估模型同时看到原位概要、图片登记和清洗后的图片路径，用于判断遗漏、错侧和无依据图片推理。
- 评估提示词：新增 `EVALUATION_PROMPT_VERSION = "1.0"`，没有具体业务评估正反例。
- 评估输出 Schema：新增 `EVALUATION_SCHEMA_VERSION = "1.0"` 和 `evaluation_schema.json`。
- 评估 checkpoint：新增 `EVALUATION_CHECKPOINT_VERSION = 1`；后续不兼容变化需独立升级。
- 清洗提示词 `PROMPT_VERSION = "1.2"`：无影响。
- 清洗输出 `schema.json` / `SCHEMA_VERSION = "1.0"`：无影响。
- 清洗 checkpoint / `CHECKPOINT_VERSION = 1`、现有 CLI 命令、清洗处理签名和已有输出：无影响。
- 模块公共版本：从 1.0.0 升级为 1.1.0；新增 API，不移除或改变已有 `ExportConfig`、`QalistExporter`。

## 架构影响

在现有清洗数据流旁新增只读评估分支：`cleaned.json` 与 `qalist.xlsx` 汇合后进入评估模型，结果分别原子写入 evaluation checkpoint 和 evaluation JSON。评估与清洗复用 OOXML 读取器、OpenAI 兼容客户端、图片概要提示和原子 JSON 持久化，但使用独立 prompt、schema、状态机签名和输出文件。现有清洗组件边界、输出结构和断点语义不变。

## 验证

已执行：

```bash
python3 -m unittest discover -s export_qalist_json/tests -v
python3 -m compileall -q export_qalist_json
python3 -m export_qalist_json.evaluate --help
# 另以 python3 临时脚本实例化 QalistEvaluator，使用当前 cleaned JSON/xlsx、
# max_cases=1 和假评估客户端完成端到端 run()，并校验 evaluation_schema.json。
python3 /home/zirui/.codex/skills/export-qalist-json-change-guard/scripts/verify_change_docs.py \
  --root /data/zirui/Kbase/rag/export_qalist_json \
  --changelog changelog/2026-08-19-llm-usability-evaluator.md \
  --changed-file evaluation_prompts.py \
  --changed-file evaluation.py \
  --changed-file evaluation_cli.py \
  --changed-file evaluate.py \
  --changed-file evaluation_schema.json \
  --changed-file tests/test_evaluation.py \
  --changed-file __init__.py \
  --changed-file README.md \
  --changed-file ARCHITECTURE.md
```

结果：30 项单元测试全部通过；模块编译检查通过；独立评估 CLI 帮助正常输出；变更文档守卫确认 9 个任务内维护文件与架构文档、追加式日志同步。测试使用假模型离线验证两条 case 的 50% 可用率、严格可用率、覆盖率、issue 聚合、图片概要、断点跳过、不一致评估修复和生成结果通过 `evaluation_schema.json`。额外冒烟测试使用当前 `qalist.llm.cleaned.json` 与 `qalist.xlsx` 真实读取首条 case，在临时目录完成评估 `run()`、得到 100% 假模型汇总并通过评估 Schema；该百分比只验证计算链路，不代表真实质量。未调用真实外部模型，也未对当前工作区生成实际评估文件，因此真实模型判定尺度和实际可用率尚未验收。

## 回退

当前目录没有可用 Git 仓库基线，不能依赖提交号或整树重置。按以下路径级逆向步骤回退，并保留用户运行生成的评估结果备份：

1. 移除新增维护文件 `evaluation_prompts.py`、`evaluation.py`、`evaluation_cli.py`、`evaluate.py`、`evaluation_schema.json` 和 `tests/test_evaluation.py`；不要删除用户生成的 `qalist.llm.evaluation.json` 或 evaluation checkpoint，除非用户明确要求。
2. 在 `__init__.py` 移除 `EvaluationConfig`、`QalistEvaluator` 导入和导出，将 `__version__` 恢复为 `1.0.0`，保留原有 `ExportConfig`、`QalistExporter`。
3. 从 `README.md` 撤回“结果可用性评估”及评估小批量说明；在 `ARCHITECTURE.md` 恢复模块版本 1.0.0，移除评估 Schema/提示词版本、组件、数据流、协议和独立断点描述，并把最近变更恢复为上一份当前态。另新增一份追加式回退日志，不删除本日志。
4. evaluation checkpoint 只与评估版本、输入、原始证据和模型配置耦合，不影响清洗断点。若未来重新启用评估 1.0，可保留匹配文件；若评估实现或提示词版本不同，应使用匹配 checkpoint 备份或重新评估，不要强行复用。
5. 重新执行 `python3 -m unittest discover -s export_qalist_json/tests -v`、`python3 -m compileall -q export_qalist_json` 和变更文档守卫，确认清洗测试仍通过、`python3 -m export_qalist_json.evaluate` 不再作为公开入口、README 与架构文档一致。
