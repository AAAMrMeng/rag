import os
import threading
from dataclasses import dataclass
from typing import Any, Optional

from llama_index.core import VectorStoreIndex

from rag_common import build_generation_config
from rag_retrieval import load_hybrid_index, query_with_multimodal


def get_env_bool(name: str, default: bool) -> bool:
    """Read a strict boolean environment variable."""
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value, got {value!r}.")


@dataclass
class ServiceConfig:
    embedding_model: str = os.getenv("RAG_EMBEDDING_MODEL", "models--BAAI--bge-m3")
    embedding_tokenizer: str = os.getenv("RAG_EMBEDDING_TOKENIZER", "/data/zirui/models--BAAI--bge-m3")
    chat_model: str = os.getenv("RAG_CHAT_MODEL", "/data/zirui/models--nvidia--Qwen3.6-35B-A3B-NVFP4")
    multimodal_model_name: str = os.getenv("RAG_MULTIMODAL_MODEL", "/data/zirui/models--nvidia--Qwen3.6-35B-A3B-NVFP4")
    vllm_api_key: str = os.getenv("RAG_VLLM_API_KEY", "EMPTY")
    embedding_endpoint: str = os.getenv("RAG_EMBEDDING_ENDPOINT", "http://localhost:8000/v1")
    chat_endpoint: str = os.getenv("RAG_CHAT_ENDPOINT", "http://localhost:8002/v1")
    multimodal_endpoint: str = os.getenv("RAG_MULTIMODAL_ENDPOINT", "http://localhost:8002/v1")
    rerank_endpoint: str = os.getenv("RAG_RERANK_ENDPOINT", "http://localhost:8001/v1")
    rerank_model: str = os.getenv("RAG_RERANK_MODEL", "models--BAAI--bge-reranker-v2-m3")
    rerank_enabled: bool = get_env_bool("RAG_RERANK_ENABLED", True)
    db_path: str = os.getenv("RAG_DB_PATH", "./milvus_doc.db")
    chunk_size: int = int(os.getenv("RAG_CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
    retrieval_top_k: int = int(os.getenv("RAG_TOP_K", os.getenv("RAG_RETRIEVAL_TOP_K", "3")))
    retrieval_mode: str = os.getenv("RAG_RETRIEVAL_MODE", "hybrid")
    hybrid_top_k: int = int(os.getenv("RAG_HYBRID_TOP_K", "20"))
    text_max_tokens: int = int(os.getenv("RAG_TEXT_MAX_TOKENS", "20480"))
    thinking_token_budget: int = int(os.getenv("RAG_THINKING_TOKEN_BUDGET", "1024"))
    sampling_top_k: int = int(os.getenv("RAG_SAMPLING_TOP_K", "20"))
    top_p: float = float(os.getenv("RAG_TOP_P", "0.9"))
    temperature: float = float(os.getenv("RAG_TEMPERATURE", "0.0"))

    feishu_app_id: str = os.getenv("FEISHU_APP_ID", "")
    feishu_app_secret: str = os.getenv("FEISHU_APP_SECRET", "")
    feishu_verification_token: str = os.getenv("FEISHU_VERIFICATION_TOKEN", "")
    feishu_base_url: str = os.getenv("FEISHU_BASE_URL", "https://open.feishu.cn")
    feishu_require_mention: bool = get_env_bool("FEISHU_REQUIRE_MENTION", True)
    feishu_reply_chunk_size: int = int(os.getenv("FEISHU_REPLY_CHUNK_SIZE", "3500"))

    def as_rag_config(self) -> dict[str, Any]:
        return {
            "embedding_model": self.embedding_model,
            "embedding_tokenizer": self.embedding_tokenizer,
            "chat_model": self.chat_model,
            "vllm_api_key": self.vllm_api_key,
            "embedding_endpoint": self.embedding_endpoint,
            "chat_endpoint": self.chat_endpoint,
            "rerank_endpoint": self.rerank_endpoint,
            "rerank_model": self.rerank_model,
            "rerank_enabled": self.rerank_enabled,
            "db_path": self.db_path,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "retrieval_top_k": self.retrieval_top_k,
            "retrieval_mode": self.retrieval_mode,
            "hybrid_top_k": self.hybrid_top_k,
            "multimodal_model_name": self.multimodal_model_name,
            "text_max_tokens": self.text_max_tokens,
            "generation_config": build_generation_config(
                top_k=self.sampling_top_k,
                top_p=self.top_p,
                temperature=self.temperature,
                thinking_token_budget=self.thinking_token_budget,
            ),
        }


class RAGService:
    def __init__(self, config: ServiceConfig) -> None:
        self.config = config
        self._index: Optional[VectorStoreIndex] = None
        self._lock = threading.Lock()

    def _build_index(self) -> VectorStoreIndex:
        return load_hybrid_index(self.config.as_rag_config())

    def get_index(self) -> VectorStoreIndex:
        if self._index is None:
            with self._lock:
                if self._index is None:
                    self._index = self._build_index()
        return self._index

    def ask(
        self,
        question: str,
        retrieval_top_k: Optional[int] = None,
        use_multimodal: bool = True,
        retrieval_mode: Optional[str] = None,
        rerank_enabled: Optional[bool] = None,
    ) -> str:
        index = self.get_index()
        generation_config = build_generation_config(
            top_k=self.config.sampling_top_k,
            top_p=self.config.top_p,
            temperature=self.config.temperature,
            thinking_token_budget=self.config.thinking_token_budget,
        )
        response = query_with_multimodal(
            index=index,
            question=question,
            retrieval_top_k=retrieval_top_k or self.config.retrieval_top_k,
            chat_endpoint=self.config.chat_endpoint,
            chat_model=self.config.chat_model,
            multimodal_endpoint=self.config.multimodal_endpoint,
            multimodal_model_name=self.config.multimodal_model_name,
            generation_config=generation_config,
            text_max_tokens=self.config.text_max_tokens,
            hybrid_top_k=self.config.hybrid_top_k,
            rerank_endpoint=self.config.rerank_endpoint,
            rerank_model=self.config.rerank_model,
            retrieval_mode=retrieval_mode or self.config.retrieval_mode,
            rerank_enabled=(
                self.config.rerank_enabled
                if rerank_enabled is None
                else rerank_enabled
            ),
            use_multimodal=use_multimodal,
        )
        print(
            "[rag-runtime] raw response:",
            f"type={type(response).__name__}",
            f"repr={response!r}",
        )
        answer = str(response).strip()
        print(
            "[rag-runtime] normalized answer:",
            f"len={len(answer)}",
            f"repr={answer!r}",
        )
        return answer
