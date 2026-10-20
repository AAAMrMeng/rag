# 严重评估问题的完整语境复核

- 修改：`evaluation.py`、`evaluation_prompts.py`、评估测试与文档；评估提示词由 2.1 升至 2.2，输出结构仍为 2.1。
- 移除对 `answer_excerpt` 的流程词正则判定。该字段只负责定位原文回复，不能单独证明问答有效。
- 对每轮评估中的 major/critical issue，使用同一文本模型客户端发起独立角色的复核调用，读取原始 case 完整时间线、清洗 QA 和争议 issue，逐项返回 `supported`、`unsupported` 或 `uncertain`。不成立时使用既有语义重试预算让评估器重判；不确定或复核输出不合法时，case 进入评估失败队列，不能自动记为可用。
- 复核的 claims、判断及原因写入评估断点 `issue_verification_history`，便于逐条核查。仅有 minor 或无 issue 的评估不增加复核调用。
- 影响：严重问题 case 的模型调用量增加；提示词版本变化使旧评估完成项重新评估。该措施减少局部摘录误判，但独立模型复核仍不等于人工真值。
- 验证：`python3 -m unittest discover -s export_qalist_json/tests -q`；对同一 53 条清洗结果使用新输出和断点路径重评，查看旧误判 case 与新增评估失败项。
- 回退：回退上述代码和文档，恢复评估提示词 2.1；保留独立的旧评估文件，不覆盖新旧结果。
