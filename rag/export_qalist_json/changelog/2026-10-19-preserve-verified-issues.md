# 防止重评丢失已获支持的 issue（2026-10-19）

- `evaluation.py`：在一次 case 的语义重试之间保留获复核支持的 issue。新评估若丢失或改写，先比较不含 description 的结构身份；仍不一致时，按完整原文调用独立核对。等价改写须保持 code、severity、scope、origin；确认先前判断有误才允许撤销；仍成立但未保留则继续重试，预算用尽标为评估失败；无法确定亦标失败。不直接拼接 issue 或沿用旧维度，最终分数仍由通过校验的新评估计算。
- `evaluation_prompts.py`：新增独立重判核对契约及响应 Schema；评估提示词版本从 2.4 升为 2.5，进入处理签名。评估输出 Schema 和评分公式不变。
- `tests/test_evaluation.py`：覆盖 supported 严重问题与 unsupported minor 问题混合时不得静默丢失；等价改写、显式撤销，以及核对结果的索引和评分字段约束。
- `README.md`、`ARCHITECTURE.md`：同步重评守恒规则、断点历史和额外调用说明。

验证：`python3 -m unittest discover -s export_qalist_json/tests -q`；`python3 -m compileall -q export_qalist_json`；`git diff --check`。

回退：恢复本次修改前的重试逻辑、提示词、测试和文档；恢复时使用新的评估输出与断点路径，避免复用不同复核口径的结果。
