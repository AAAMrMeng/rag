"""Embedding setup and token-safe request splitting."""

from typing import Any, Dict, List, Optional, Tuple

from llama_index.core import Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.openai_like import OpenAILikeEmbedding

from .console import log_message

MAX_EMBEDDING_TEXT_TOKENS = 6000
_TOKENIZER_CACHE: Dict[str, Any] = {}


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
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero.")
    normalized = text.strip()
    if not normalized:
        return []

    token_ids = tokenizer.encode(normalized, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return [(normalized, len(token_ids))]

    parts: List[Tuple[str, int]] = []
    for start in range(0, len(token_ids), max_tokens):
        chunk_ids = token_ids[start : start + max_tokens]
        chunk_text = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        if chunk_text:
            parts.append((chunk_text, len(chunk_ids)))
    return parts


class SafeOpenAILikeEmbedding(OpenAILikeEmbedding):
    """Embed oversized text by splitting requests and averaging their vectors."""

    def __init__(
        self,
        *args: Any,
        tokenizer_name: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._embedding_model_name = (
            getattr(self, "model_name", None) or getattr(self, "model", None)
        )
        if not self._embedding_model_name:
            raise ValueError(
                "SafeOpenAILikeEmbedding requires a resolvable embedding model name."
            )
        self._tokenizer = get_embedding_tokenizer(
            tokenizer_name or self._embedding_model_name
        )

    @staticmethod
    def _average_embeddings(
        embeddings: List[List[float]],
        weights: List[int],
    ) -> List[float]:
        if not embeddings:
            return []
        dims = len(embeddings[0])
        totals = [0.0] * dims
        total_weight = float(sum(weights))
        for embedding, weight in zip(embeddings, weights):
            for index, value in enumerate(embedding):
                totals[index] += value * weight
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
            f"original_chars={len(text)} "
            f"max_part_tokens={MAX_EMBEDDING_TEXT_TOKENS}",
        )
        parent_get_embedding = super()._get_text_embedding
        part_embeddings = [
            parent_get_embedding(part_text) for part_text, _ in parts
        ]
        return self._average_embeddings(
            part_embeddings,
            [token_count for _, token_count in parts],
        )

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed_with_hard_split(text)

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_with_hard_split(text) for text in texts]


def setup_models(
    config: dict[str, Any],
    configure_transformations: bool = True,
) -> Optional[SentenceSplitter]:
    """Configure embeddings and optionally the shared text splitter."""
    Settings.embed_model = SafeOpenAILikeEmbedding(
        api_base=config["embedding_endpoint"],
        api_key=config["vllm_api_key"],
        model_name=config["embedding_model"],
        tokenizer_name=config.get("embedding_tokenizer"),
        timeout=120.0,
    )
    if not configure_transformations:
        return None
    splitter = SentenceSplitter(
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"],
    )
    Settings.transformations = [splitter]
    return splitter
