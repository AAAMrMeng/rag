# rag_common

RAG 公共层按基础设施职责拆分：

- `defaults.py`：CLI 与服务入口共享的默认模型、端点和数值。
- `cli.py`：兼容的公共 CLI 参数集合。
- `config.py`：检索配置与精简的建库配置构造。
- `console.py`：日志、区段标题和终端预览。
- `state.py`：处理状态、图片路径和图片描述缓存的 JSON 持久化。
- `embedding.py`：token 安全分段及 OpenAI 兼容 embedding。
- `generation.py`：thinking/non-thinking 生成采样参数及重复惩罚配置。
- `http.py`：模型服务请求的有限超时及可恢复错误重试。
- `api_client.py`：OpenAI 兼容接口的 URL、认证头和响应文本解析。
- `media.py`：模型请求共用的本地图片 JPEG/Base64 编码。
- `milvus.py`：Milvus 连接、BM25、统一向量库配置和 metadata schema。
业务模块应优先从 `rag_common` 包级 API 导入。

跨工作流的轻量 JSON/JSONL 持久化由顶层 `kbase_storage.py` 提供，导入时不会
加载模型或向量库依赖。

可通过 `RAG_CONNECT_TIMEOUT`、`RAG_ROUTING_TIMEOUT`、
`RAG_RERANK_TIMEOUT`、`RAG_GENERATION_TIMEOUT`、
`RAG_IMAGE_DESCRIPTION_TIMEOUT` 和 `RAG_HTTP_RETRIES` 调整请求策略。
