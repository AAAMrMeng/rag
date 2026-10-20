# 评估 issue 统一处理（2026-10-19）

- `evaluation_prompts.py`：评估模型 issue 不再输出 `answer_excerpt`；所有 code 使用相同的原文/清洗摘录规则，并依据完整语境判断 `origin`、`scope` 和是否存在实际缺陷。严重 issue 的独立复核同样按通用规则核对事实、code、origin、scope 和 severity。
- `evaluation.py`：移除 `missing_valid_qa` 的专用摘录和定位校验、`source_information_insufficient` 的 origin 映射校验，以及 `source_limitation` 到 RAG scope 的硬映射。保留 code 枚举、结构、摘录存在性、索引范围、严重度与硬维度一致性校验；按 severity 触发独立复核的机制不变。
- `evaluation_schema.json`：移除 issue 的 `answer_excerpt` 字段，评估输出版本升级为 2.2；评估提示词版本升级为 2.3。版本进入处理签名，旧断点中的评估结果不会被复用。旧评估 JSON 不符合新 Schema，请使用新的输出和断点路径重评。
- `tests/test_evaluation.py`：覆盖统一结构、无专用摘录、模型可选择 origin/scope、严重 issue 的完整语境复核和 Schema 版本。
- 清洗阶段 `coverage_audit.py` 中的 `answerable_intents.answer_excerpt` 是另一套审计协议，本次未改。

验证：`python3 -m unittest discover -s export_qalist_json/tests -q`；`python3 -m compileall -q export_qalist_json`；`git diff --check`。

回退：恢复本次修改前的评估提示词、校验器、测试及文档，并使用对应版本的评估输出/断点。不要将 2.2 输出当作旧版 2.1 输出读取。
