import os
import threading
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Optional

from llama_index.core import VectorStoreIndex

from rag_common import build_generation_config
from rag_common.defaults import (
    DEFAULT_CANDIDATE_TOP_K,
    DEFAULT_CHAT_ENDPOINT,
    DEFAULT_CHAT_MODEL,
    DEFAULT_DB_PATH,
    DEFAULT_EMBEDDING_ENDPOINT,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_TOKENIZER,
    DEFAULT_MULTIMODAL_ENDPOINT,
    DEFAULT_MULTIMODAL_MODEL,
    DEFAULT_NON_THINKING_TEMPERATURE,
    DEFAULT_NON_THINKING_TOP_P,
    DEFAULT_PRESENCE_PENALTY,
    DEFAULT_RERANK_ENDPOINT,
    DEFAULT_RERANK_MODEL,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_RETRIEVAL_TOP_K,
    DEFAULT_SAMPLING_TOP_K,
    DEFAULT_TEMPERATURE,
    DEFAULT_TEXT_MAX_TOKENS,
    DEFAULT_THINKING_TOKEN_BUDGET,
    DEFAULT_TOP_P,
    DEFAULT_VLLM_API_KEY,
)
from rag_retrieval import (
    RAGResult,
    classify_query_route,
    load_hybrid_index,
    query_with_multimodal_trace,
)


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
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_tokenizer: str = DEFAULT_EMBEDDING_TOKENIZER
    chat_model: str = DEFAULT_CHAT_MODEL
    multimodal_model_name: str = DEFAULT_MULTIMODAL_MODEL
    vllm_api_key: str = DEFAULT_VLLM_API_KEY
    embedding_endpoint: str = DEFAULT_EMBEDDING_ENDPOINT
    chat_endpoint: str = DEFAULT_CHAT_ENDPOINT
    multimodal_endpoint: str = DEFAULT_MULTIMODAL_ENDPOINT
    rerank_endpoint: str = DEFAULT_RERANK_ENDPOINT
    rerank_model: str = DEFAULT_RERANK_MODEL
    rerank_enabled: bool = True
    preload_index: bool = True
    db_path: str = DEFAULT_DB_PATH
    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE
    hybrid_top_k: int = DEFAULT_CANDIDATE_TOP_K
    text_max_tokens: int = DEFAULT_TEXT_MAX_TOKENS
    thinking_token_budget: int = DEFAULT_THINKING_TOKEN_BUDGET
    sampling_top_k: int = DEFAULT_SAMPLING_TOP_K
    top_p: float = DEFAULT_TOP_P
    temperature: float = DEFAULT_TEMPERATURE
    presence_penalty: float = DEFAULT_PRESENCE_PENALTY
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY
    non_thinking_top_p: float = DEFAULT_NON_THINKING_TOP_P
    non_thinking_temperature: float = DEFAULT_NON_THINKING_TEMPERATURE

    @classmethod
    def from_env(cls) -> "ServiceConfig":
        """Read and convert environment variables at instance creation time."""
        def env_int(name: str, default: int) -> int:
            try:
                return int(os.getenv(name, str(default)))
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer.") from exc

        def env_float(name: str, default: float) -> float:
            try:
                return float(os.getenv(name, str(default)))
            except ValueError as exc:
                raise ValueError(f"{name} must be a number.") from exc

        legacy_top_k = os.getenv("RAG_TOP_K")
        if legacy_top_k is not None:
            try:
                retrieval_top_k = int(legacy_top_k)
            except ValueError as exc:
                raise ValueError("RAG_TOP_K must be an integer.") from exc
        else:
            retrieval_top_k = env_int(
                "RAG_RETRIEVAL_TOP_K", DEFAULT_RETRIEVAL_TOP_K
            )
        config = cls(
            embedding_model=os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            embedding_tokenizer=os.getenv(
                "RAG_EMBEDDING_TOKENIZER", DEFAULT_EMBEDDING_TOKENIZER
            ),
            chat_model=os.getenv("RAG_CHAT_MODEL", DEFAULT_CHAT_MODEL),
            multimodal_model_name=os.getenv(
                "RAG_MULTIMODAL_MODEL", DEFAULT_MULTIMODAL_MODEL
            ),
            vllm_api_key=os.getenv("RAG_VLLM_API_KEY", DEFAULT_VLLM_API_KEY),
            embedding_endpoint=os.getenv(
                "RAG_EMBEDDING_ENDPOINT", DEFAULT_EMBEDDING_ENDPOINT
            ),
            chat_endpoint=os.getenv("RAG_CHAT_ENDPOINT", DEFAULT_CHAT_ENDPOINT),
            multimodal_endpoint=os.getenv(
                "RAG_MULTIMODAL_ENDPOINT", DEFAULT_MULTIMODAL_ENDPOINT
            ),
            rerank_endpoint=os.getenv("RAG_RERANK_ENDPOINT", DEFAULT_RERANK_ENDPOINT),
            rerank_model=os.getenv("RAG_RERANK_MODEL", DEFAULT_RERANK_MODEL),
            rerank_enabled=get_env_bool("RAG_RERANK_ENABLED", True),
            preload_index=get_env_bool("RAG_PRELOAD_INDEX", True),
            db_path=os.getenv("RAG_DB_PATH", DEFAULT_DB_PATH),
            retrieval_top_k=retrieval_top_k,
            retrieval_mode=os.getenv("RAG_RETRIEVAL_MODE", DEFAULT_RETRIEVAL_MODE),
            hybrid_top_k=env_int("RAG_HYBRID_TOP_K", DEFAULT_CANDIDATE_TOP_K),
            text_max_tokens=env_int("RAG_TEXT_MAX_TOKENS", DEFAULT_TEXT_MAX_TOKENS),
            thinking_token_budget=env_int(
                "RAG_THINKING_TOKEN_BUDGET", DEFAULT_THINKING_TOKEN_BUDGET
            ),
            sampling_top_k=env_int("RAG_SAMPLING_TOP_K", DEFAULT_SAMPLING_TOP_K),
            top_p=env_float("RAG_TOP_P", DEFAULT_TOP_P),
            temperature=env_float("RAG_TEMPERATURE", DEFAULT_TEMPERATURE),
            presence_penalty=env_float(
                "RAG_PRESENCE_PENALTY", DEFAULT_PRESENCE_PENALTY
            ),
            repetition_penalty=env_float(
                "RAG_REPETITION_PENALTY", DEFAULT_REPETITION_PENALTY
            ),
            non_thinking_top_p=env_float(
                "RAG_NON_THINKING_TOP_P", DEFAULT_NON_THINKING_TOP_P
            ),
            non_thinking_temperature=env_float(
                "RAG_NON_THINKING_TEMPERATURE", DEFAULT_NON_THINKING_TEMPERATURE
            ),
        )
        config.validate()
        return config

    def validate(self) -> None:
        """Validate retrieval and generation settings before startup."""
        if self.retrieval_mode not in {"dense", "sparse", "hybrid"}:
            raise ValueError("retrieval_mode must be dense, sparse, or hybrid.")
        if self.retrieval_top_k <= 0 or self.hybrid_top_k <= 0:
            raise ValueError("retrieval top-k values must be greater than zero.")
        if self.text_max_tokens <= 0:
            raise ValueError("text_max_tokens must be greater than zero.")
        if not 0 <= self.thinking_token_budget < self.text_max_tokens:
            raise ValueError(
                "thinking_token_budget must be non-negative and below text_max_tokens."
            )
        for name, endpoint in (
            ("embedding_endpoint", self.embedding_endpoint),
            ("chat_endpoint", self.chat_endpoint),
            ("multimodal_endpoint", self.multimodal_endpoint),
            ("rerank_endpoint", self.rerank_endpoint),
        ):
            if not endpoint.startswith(("http://", "https://")):
                raise ValueError(f"{name} must be an HTTP(S) URL.")
        self.build_generation_config()
        self.build_non_thinking_generation_config()

    def build_generation_config(self) -> dict[str, Any]:
        """Build generation options for thinking-enabled technical answers."""
        return build_generation_config(
            top_k=self.sampling_top_k,
            top_p=self.top_p,
            temperature=self.temperature,
            thinking_token_budget=self.thinking_token_budget,
            presence_penalty=self.presence_penalty,
            repetition_penalty=self.repetition_penalty,
        )

    def build_non_thinking_generation_config(self) -> dict[str, Any]:
        """Build generation options for direct non-thinking answers."""
        return build_generation_config(
            top_k=self.sampling_top_k,
            top_p=self.non_thinking_top_p,
            temperature=self.non_thinking_temperature,
            thinking_token_budget=None,
            presence_penalty=self.presence_penalty,
            repetition_penalty=self.repetition_penalty,
        )

    def as_index_config(self) -> dict[str, Any]:
        """Return only the settings required to load the existing index."""
        return {
            "embedding_model": self.embedding_model,
            "embedding_tokenizer": self.embedding_tokenizer,
            "vllm_api_key": self.vllm_api_key,
            "embedding_endpoint": self.embedding_endpoint,
            "db_path": self.db_path,
        }


class RAGService:
    def __init__(self, config: ServiceConfig) -> None:
        self.config = config
        self._index: Optional[VectorStoreIndex] = None
        self._lock = threading.Lock()

    def _build_index(self) -> VectorStoreIndex:
        return load_hybrid_index(self.config.as_index_config())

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
        result = self.ask_with_trace(
            question=question,
            retrieval_top_k=retrieval_top_k,
            use_multimodal=use_multimodal,
            retrieval_mode=retrieval_mode,
            rerank_enabled=rerank_enabled,
        )
        return result.answer.strip()

    def ask_with_trace(
        self,
        question: str,
        retrieval_top_k: Optional[int] = None,
        use_multimodal: bool = True,
        retrieval_mode: Optional[str] = None,
        rerank_enabled: Optional[bool] = None,
        *,
        generate_answer: bool = True,
    ) -> RAGResult:
        """Run one request and expose the exact evidence and stage timings used."""
        total_started = perf_counter()
        route_started = perf_counter()
        route = classify_query_route(
            question=question,
            chat_endpoint=self.config.chat_endpoint,
            chat_model=self.config.chat_model,
            vllm_api_key=self.config.vllm_api_key,
        )
        route_latency_ms = (perf_counter() - route_started) * 1000
        index = None
        index_load_latency_ms = 0.0
        if route == "RETRIEVE":
            index_started = perf_counter()
            index = self.get_index()
            index_load_latency_ms = (perf_counter() - index_started) * 1000
        effective_top_k = (
            self.config.retrieval_top_k
            if retrieval_top_k is None
            else retrieval_top_k
        )
        effective_mode = (
            self.config.retrieval_mode
            if retrieval_mode is None
            else retrieval_mode
        )
        effective_rerank = (
            self.config.rerank_enabled
            if rerank_enabled is None
            else rerank_enabled
        )
        result = query_with_multimodal_trace(
            index=index,
            question=question,
            retrieval_top_k=effective_top_k,
            chat_endpoint=self.config.chat_endpoint,
            chat_model=self.config.chat_model,
            multimodal_endpoint=self.config.multimodal_endpoint,
            multimodal_model_name=self.config.multimodal_model_name,
            generation_config=self.config.build_generation_config(),
            non_thinking_generation_config=(
                self.config.build_non_thinking_generation_config()
            ),
            text_max_tokens=self.config.text_max_tokens,
            hybrid_top_k=self.config.hybrid_top_k,
            rerank_endpoint=self.config.rerank_endpoint,
            rerank_model=self.config.rerank_model,
            retrieval_mode=effective_mode,
            rerank_enabled=effective_rerank,
            vllm_api_key=self.config.vllm_api_key,
            use_multimodal=use_multimodal,
            route_override=route,
            generate_answer=generate_answer,
            route_latency_ms=route_latency_ms,
            index_load_latency_ms=index_load_latency_ms,
            configuration={
                "embedding_model": self.config.embedding_model,
                "chat_model": self.config.chat_model,
                "multimodal_model": self.config.multimodal_model_name,
                "rerank_model": self.config.rerank_model,
                "db_path": self.config.db_path,
                "retrieval_top_k": effective_top_k,
                "candidate_top_k": self.config.hybrid_top_k,
                "retrieval_mode": effective_mode,
                "rerank_enabled": effective_rerank,
                "use_multimodal": use_multimodal,
                "generate_answer": generate_answer,
            },
        )
        result.trace.total_latency_ms = (perf_counter() - total_started) * 1000
        return result
