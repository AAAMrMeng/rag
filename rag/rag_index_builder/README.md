# rag_index_builder

Markdown 多模态索引构建模块按职责拆分：

- `sources.py`：Markdown 发现、Markdown/HTML 图片解析及分块。
- `image_description.py`：调用多模态服务生成图片摘要。
- `vector_store.py`：创建 Milvus 稠密 + BM25 稀疏索引。
- `workflow.py`：断点状态、缓存和批量插入编排，同时兼容旧导入路径。
- `__main__.py`：`python -m rag_index_builder` 命令行入口。

公开调用仍可从包级 API 导入：

```python
from rag_index_builder import build_index, process_single_md_file
```
