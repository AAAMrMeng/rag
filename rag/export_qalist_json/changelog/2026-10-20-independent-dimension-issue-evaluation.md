# 维度与 issue 独立评估（2026-10-20）

- 维度评分与 issue 诊断改为两个独立的模型调用、提示词及 JSON Schema。双方只读取相同的原始 case 和清洗结果，不读取另一方判断或重试历史。
- 维度只做结构与分值范围校验；issue 只做结构、证据定位和完整语境复核。issue 不成立时，仅在 issue 分支重判，先前获支持 issue 的守恒核对保留。
- 两条分支完成后才进行硬维度与 major/critical issue 的双向一致性检查。不一致时，记录 `dimension_assessment`、`issue_assessment` 并标为评估失败、待人工核查，不自动调分或增删 issue。
- 最终评估 JSON 结构仍为 2.2，评分公式仍为 1.0；两份理由确定性拼接。提示词版本升为 3.0，使旧断点结果失效。完成两条独立判断的 case 至少需要两次文本模型调用。

涉及文件：`evaluation.py`、`evaluation_prompts.py`、`tests/test_evaluation.py`、`README.md`、`ARCHITECTURE.md` 及本记录。

验证：`python3 -m unittest discover -s export_qalist_json/tests -q`（90 项通过）；`python3 -m compileall -q export_qalist_json`；`git diff --check`。仍需用新的评估输出和断点进行小样本真实模型验证。

回退：恢复上述评估代码、提示词、测试和文档至本次变更前，使用与回退后提示词版本匹配的评估断点；不要让 3.0 版断点结果按旧口径复用。
