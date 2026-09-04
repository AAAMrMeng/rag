# rag_index_builder

Markdown 多模态索引构建模块按职责拆分：

- `sources.py`：Markdown 发现、Markdown/HTML 图片解析及分块。
- `image_description.py`：使用 non-thinking 参数调用多模态服务生成简短图片摘要。
- `vector_store.py`：创建 Milvus 稠密 + BM25 稀疏索引。
- `workflow.py`：断点状态、缓存和批量插入编排，同时兼容旧导入路径。
- `__main__.py`：`python -m rag_index_builder` 命令行入口。

公开调用仍可从包级 API 导入：

```python
from rag_index_builder import build_index, process_single_md_file
```

节点使用源文件指纹和 chunk 序号生成稳定 ID。处理状态同时记录内容指纹、
处理配置签名和节点 ID；图片描述缓存只复用图片内容、模型及提示词版本均一致的
成功结果。metadata schema 已加入 `source_fingerprint`、`chunk_index`、
`chunk_start` 和 `chunk_end`；后两者是 chunk 在图片标记已标准化的 Markdown
正文中的字符区间，用于检索后精确消除 chunk overlap。升级后需使用
`--rebuild` 重建原 Markdown 索引。
