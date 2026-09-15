# rag_retrieval

检索模块保留 `rag_retrieval` 的原有公开调用方式，并按职责拆分实现：

- `routing.py`：技术问题与闲聊的路由判断。
- `retriever.py`：Milvus 索引加载、稠密/稀疏/混合召回及 rerank。
- `evidence.py`：检索上下文的全局去重及基于字符位置的精确拼接。
- `synthesis.py`：证据收集、文本与多模态答案生成、终止状态日志，
  以及失败时的文本回退。
- `trace.py`：一次真实请求的候选、入选节点、最终上下文、图片、耗时、
  token 与回退信息。
- `constants.py`：检索模式、提示词和检索默认值。
- `workflow.py`：交互式/单次 CLI 编排。
- `__main__.py`：`python -m rag_retrieval` 的命令行入口。

业务代码应优先从包级 API 导入：

```python
from rag_retrieval import load_hybrid_index, query_with_multimodal
```

评估或诊断场景可调用 `RAGService.ask_with_trace()`；它与 `ask()` 共用同一条
生产执行链，只额外返回可序列化的 `RAGResult.trace`，不会为指标重新检索。
完整评估命令和 benchmark 格式见 `rag_evaluation/README.md`。

默认技术回答使用 thinking 采样参数
`temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5`；闲聊等
non-thinking 调用使用 `temperature=0.7, top_p=0.8`。默认最大回答长度为
4096 token。服务入口可分别通过 `RAG_TEMPERATURE`、`RAG_TOP_P`、
`RAG_NON_THINKING_TEMPERATURE`、`RAG_NON_THINKING_TOP_P`、
`RAG_PRESENCE_PENALTY`、`RAG_REPETITION_PENALTY` 和
`RAG_TEXT_MAX_TOKENS` 覆盖这些值。

技术查询零召回时会直接返回证据不足，不会退化为无知识库约束的回答。模型请求
均使用有限超时；rerank 服务异常时会按原召回顺序降级。

选中证据会先全局删除空文本、完全重复文本及被其他 chunk 完整包含的文本，
再依据同一源文档的 `chunk_start`/`chunk_end` 字符区间拼接相连 chunk，
仅在位置元数据与实际重叠文本一致时消除 overlap，不使用固定字符阈值推测。
