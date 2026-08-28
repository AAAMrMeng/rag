"""Shared configuration and infrastructure for the RAG packages."""

import json
import os
import shutil
from typing import List, Tuple, Dict, Set, Any, Optional
from argparse import Namespace
from tqdm import tqdm
from llama_index.core import Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai_like import OpenAILikeEmbedding
from llama_index.vector_stores.milvus.utils import BM25BuiltInFunction
from pymilvus import DataType, MilvusClient

COLLECTION_NAME = "llamacollection"
SPARSE_EMBEDDING_FIELD = "sparse_embedding"
BM25_FUNCTION_NAME = "text_to_sparse_bm25"
METADATA_FIELDS = ("source_file", "image_paths", "type")
METADATA_FIELD_TYPES = (DataType.VARCHAR, DataType.VARCHAR, DataType.VARCHAR)
MAX_EMBEDDING_TEXT_TOKENS = 6000
MILVUS_GRPC_OPTIONS = {
    "grpc.keepalive_time_ms": 300_000,
    "grpc.keepalive_timeout_ms": 20_000,
    "grpc.keepalive_permit_without_calls": False,
}
_TOKENIZER_CACHE: Dict[str, Any] = {}


def log_message(level: str, message: str) -> None:
    """Print compact, consistent shell output."""
    tqdm.write(f"[{level}] {message}")


def log_section(title: str) -> None:
    """Print a readable section header."""
    tqdm.write(f"\n=== {title} ===")


def preview_text(text: str, limit: int = 120) -> str:
    """Render a single-line preview for terminal summaries."""
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def fit_progress_desc(desc: str, reserved_width: int = 40, min_width: int = 24) -> str:
    """Trim tqdm descriptions so they leave room for the progress bar."""
    term_width = shutil.get_terminal_size(fallback=(100, 20)).columns
    max_desc_width = max(min_width, term_width - reserved_width)
    normalized = " ".join(desc.split())
    if len(normalized) <= max_desc_width:
        return normalized
    if max_desc_width <= 3:
        return normalized[:max_desc_width]
    return normalized[: max_desc_width - 3] + "..."

def get_processed_files_state(state_file: str) -> Set[str]:
    """加载已处理文件路径集合"""
    if os.path.exists(state_file):
        with open(state_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return set(data.get("processed_files", []))
    return set()

def save_processed_files_state(state_file: str, processed_set: Set[str]):
    """保存已处理文件路径集合"""
    with open(state_file, 'w', encoding='utf-8') as f:
        json.dump({"processed_files": list(processed_set)}, f, indent=2)

def serialize_image_paths(paths: List[str]) -> str:
    """Store image paths as a JSON string so the Milvus field type is stable."""
    return json.dumps(sorted(set(paths)), ensure_ascii=False)


def parse_image_paths(value: Any) -> List[str]:
    """Accept legacy list values and current JSON-string values."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def get_embedding_tokenizer(model_name: str) -> Any:
    """Load and cache the tokenizer that matches the embedding model."""
    if model_name in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[model_name]

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Token-based embedding hard split requires `transformers` to be installed."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    _TOKENIZER_CACHE[model_name] = tokenizer
    return tokenizer


def split_text_by_token_limit(
    text: str,
    tokenizer: Any,
    max_tokens: int,
) -> List[Tuple[str, int]]:
    """Force-split text into token-bounded chunks using the embedding tokenizer."""
    normalized = text.strip()
    if not normalized:
        return []

    token_ids = tokenizer.encode(normalized, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return [(normalized, len(token_ids))]

    parts: List[Tuple[str, int]] = []
    for start in range(0, len(token_ids), max_tokens):
        chunk_ids = token_ids[start:start + max_tokens]
        chunk_text = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        if chunk_text:
            parts.append((chunk_text, len(chunk_ids)))
    return parts


class SafeOpenAILikeEmbedding(OpenAILikeEmbedding):
    """Embed oversized text by splitting it into smaller requests and averaging vectors."""

    def __init__(
        self,
        *args: Any,
        tokenizer_name: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._embedding_model_name = getattr(self, "model_name", None) or getattr(self, "model", None)
        if not self._embedding_model_name:
            raise ValueError("SafeOpenAILikeEmbedding requires a resolvable embedding model name.")
        self._tokenizer = get_embedding_tokenizer(
            tokenizer_name or self._embedding_model_name
        )

    def _average_embeddings(
        self,
        embeddings: List[List[float]],
        weights: List[int],
    ) -> List[float]:
        if not embeddings:
            return []
        dims = len(embeddings[0])
        totals = [0.0] * dims
        total_weight = float(sum(weights))
        for embedding, weight in zip(embeddings, weights):
            for idx, value in enumerate(embedding):
                totals[idx] += value * weight
        return [value / total_weight for value in totals]

    def _embed_with_hard_split(self, text: str) -> List[float]:
        parts = split_text_by_token_limit(
            text,
            tokenizer=self._tokenizer,
            max_tokens=MAX_EMBEDDING_TEXT_TOKENS,
        )
        if len(parts) <= 1:
            return super()._get_text_embedding(text)

        log_message(
            "INFO",
            f"Embedding oversized text via {len(parts)} sub-request(s); "
            f"original_chars={len(text)} max_part_tokens={MAX_EMBEDDING_TEXT_TOKENS}",
        )
        part_embeddings = [super()._get_text_embedding(part_text) for part_text, _ in parts]
        return self._average_embeddings(
            part_embeddings,
            [token_count for _, token_count in parts],
        )

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed_with_hard_split(text)

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_with_hard_split(text) for text in texts]


def build_generation_config(
    top_k: int,
    top_p: float,
    temperature: float,
    thinking_token_budget: Optional[int] = 1024,
) -> Dict[str, Any]:
    """Build shared sampling config for all model calls."""
    config = {
        "top_k": top_k,
        "top_p": top_p,
        "temperature": temperature,
    }
    if thinking_token_budget is not None and thinking_token_budget > 0:
        config["thinking_token_budget"] = thinking_token_budget
    return config


def apply_generation_config(
    payload: Dict[str, Any],
    generation_config: Dict[str, Any],
    include_thinking_budget: bool = True,
) -> Dict[str, Any]:
    """Attach shared sampling config to an OpenAI-compatible request payload."""
    config_update = dict(generation_config)
    if not include_thinking_budget:
        config_update.pop("thinking_token_budget", None)
    payload.update(config_update)
    return payload


def get_milvus_grpc_options() -> Dict[str, Any]:
    """Return conservative gRPC keepalive options for Milvus Lite."""
    return dict(MILVUS_GRPC_OPTIONS)


def get_milvus_connection_args(db_path: str) -> Dict[str, Any]:
    """Return shared connection arguments for direct Milvus clients."""
    return {
        "uri": db_path,
        "grpc_options": get_milvus_grpc_options(),
    }


def get_bm25_function() -> BM25BuiltInFunction:
    """Build the shared Milvus BM25 sparse embedding function."""
    return BM25BuiltInFunction(
        input_field_names="text",
        output_field_names=SPARSE_EMBEDDING_FIELD,
        function_name=BM25_FUNCTION_NAME,
    )


def get_collection_field_names(db_path: str, collection_name: str) -> Set[str]:
    """Return the set of field names for an existing Milvus collection."""
    client = MilvusClient(**get_milvus_connection_args(db_path))
    try:
        collections = set(client.list_collections())
        if collection_name not in collections:
            return set()
        schema = client.describe_collection(collection_name)
        return {
            field["name"]
            for field in schema.get("fields", [])
            if "name" in field
        }
    finally:
        client.close()


def ensure_metadata_schema(db_path: str, collection_name: str, overwrite: bool) -> None:
    """
    Refuse to reuse an existing collection whose schema lacks the expected metadata fields.
    This script relies on explicit scalar fields instead of dynamic metadata.
    """
    existing_fields = get_collection_field_names(db_path, collection_name)
    if not existing_fields:
        return
    missing_fields = [field for field in METADATA_FIELDS if field not in existing_fields]
    if not missing_fields:
        return
    if overwrite:
        log_message(
            "INFO",
            f"Existing collection '{collection_name}' is missing metadata fields "
            f"{missing_fields}; rebuilding it because --rebuild was provided."
        )
        return
    raise RuntimeError(
        f"Existing Milvus collection '{collection_name}' is missing metadata fields "
        f"{missing_fields}. This usually means the collection was created by an older "
        f"schema. Re-run with --rebuild to recreate the collection."
    )


def load_cache(cache_file: str) -> Dict[str, str]:
    if os.path.exists(cache_file):
        with open(cache_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_cache(cache_file: str, cache: Dict[str, str]):
    with open(cache_file, 'w', encoding='utf-8') as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)

def init_config(args: Namespace) -> Dict[str, Any]:
    """Initialize configuration with command line arguments"""
    generation_config = build_generation_config(
        top_k=args.sampling_top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        thinking_token_budget=args.thinking_token_budget,
    )
    return {
        "embedding_model": args.embedding_model,
        "embedding_tokenizer": args.embedding_tokenizer,
        "chat_model": args.chat_model,
        "vllm_api_key": args.vllm_api_key,
        "embedding_endpoint": args.embedding_endpoint,
        "chat_endpoint": args.chat_endpoint,
        "multimodal_endpoint": args.multimodal_endpoint,
        "rerank_endpoint": args.rerank_endpoint,
        "rerank_model": args.rerank_model,
        "rerank_enabled": args.rerank,
        "db_path": args.db_path,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "retrieval_top_k": args.retrieval_top_k,
        "retrieval_mode": args.retrieval_mode,
        "hybrid_top_k": args.hybrid_top_k,
        "multimodal_model_name": args.multimodal_model_name,
        "text_max_tokens": args.text_max_tokens,
        "thinking_token_budget": args.thinking_token_budget,
        "generation_config": generation_config,
    }


def setup_models(config: dict[str, Any]):
    """Configure embedding and chat models"""
    Settings.embed_model = SafeOpenAILikeEmbedding(
        api_base=config["embedding_endpoint"],
        api_key=config["vllm_api_key"],
        model_name=config["embedding_model"],
        tokenizer_name=config.get("embedding_tokenizer"),
        timeout=120.0,
    )

    Settings.transformations = [
        SentenceSplitter(
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
        )
    ]
