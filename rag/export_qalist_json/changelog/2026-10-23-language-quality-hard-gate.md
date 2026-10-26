# 语言质量硬门槛统一为 4 分

- `evaluation.py` 将 RAG 硬维度 `language_quality` 的通过条件由 3 分提升至 4 分；3 分及以下现在需要与相应的 major/critical RAG issue 保持一致，且不能判为 `usable=true`。
- 评分规则版本由 `1.0` 提升至 `1.1`，同步 `evaluation_schema.json`、架构说明和 README。评分版本进入处理签名，旧评估断点不会按新版规则复用；图片概要缓存不因评分版本变化失效。
- 增加门槛、一致性校验与评分版本签名测试；不修改模型提示词或独立分支工作流。
- 回退时需同步恢复门槛、评分版本、Schema 常量及文档，并重新评估受影响的 case。
