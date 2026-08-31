# rag_retrieval

检索模块保留 `rag_retrieval` 的原有公开调用方式，并按职责拆分实现：

- `routing.py`：技术问题与闲聊的路由判断。
- `retriever.py`：Milvus 索引加载、稠密/稀疏/混合召回及 rerank。
- `synthesis.py`：文本与多模态答案生成，以及失败时的文本回退。
- `api_client.py`：`rag_common.api_client` 的历史导入兼容层。
- `constants.py`：检索模式、提示词和检索默认值。
- `workflow.py`：交互式/单次 CLI 编排及历史导入兼容层。
- `__main__.py`：`python -m rag_retrieval` 的命令行入口。

业务代码应优先从包级 API 导入：

```python
from rag_retrieval import load_hybrid_index, query_with_multimodal
```

已有的 `from rag_retrieval.workflow import ...` 调用仍然兼容。
