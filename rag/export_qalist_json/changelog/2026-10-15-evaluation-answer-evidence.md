# 评估遗漏 QA 的回答证据校验

- 修改：`evaluation_prompts.py`、`evaluation.py`、`evaluation_schema.json`、评估测试及文档。
- `missing_valid_qa` 必须给出原文问题摘录，以及位于“回复内容”或“补充回复”的直接回答摘录；明确的提单、待确认和自行分析状态不能充当回答证据。其他 issue 的 `answer_excerpt` 为空。
- 评估规则强调：未回答的复合问题子问不构成遗漏；已被技术答复取代的旧流程状态不必保留；明确的“不支持”可以是完整、可复用的否定结论。
- 评估提示词与输出 schema 从 2.0 升至 2.1；处理签名随之变化，旧评估断点不会复用。既有清洗结果不变。字符串证据校验不能判断语义匹配，仍需人工抽检，r54 类不明确技术答复保留人工裁决。
- 验证：运行 `python3 -m unittest discover -s export_qalist_json/tests -q`；对同一清洗 JSON 使用新的评估输出和断点路径重评，并核查旧误判 case 和新失败项。
- 回退：回退上述代码、schema、测试和文档，恢复评估提示词与 schema 2.0；不要用旧断点覆盖 2.1 的评估结果。
