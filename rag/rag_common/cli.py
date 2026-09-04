"""Command-line option groups for independent RAG modules."""

import argparse

from .defaults import (
    DEFAULT_CANDIDATE_TOP_K,
    DEFAULT_CHAT_ENDPOINT,
    DEFAULT_CHAT_MODEL,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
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


def _add_shared_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_thinking: bool = True,
) -> argparse.ArgumentParser:
    """Add model, endpoint, database, and generation options."""
    parser.add_argument(
        "--multimodal-endpoint",
        default=DEFAULT_MULTIMODAL_ENDPOINT,
        help="vLLM multimodal service endpoint",
    )
    parser.add_argument(
        "--multimodal-model-name",
        default=DEFAULT_MULTIMODAL_MODEL,
        help="Model name for multimodal service",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="Served model name for embeddings",
    )
    parser.add_argument(
        "--embedding-tokenizer",
        default=DEFAULT_EMBEDDING_TOKENIZER,
        help="Local embedding tokenizer path used for safe token splitting",
    )
    parser.add_argument(
        "--vllm-api-key",
        default=DEFAULT_VLLM_API_KEY,
        help="API key for vLLM compatible services",
    )
    parser.add_argument(
        "--embedding-endpoint",
        default=DEFAULT_EMBEDDING_ENDPOINT,
        help="Base URL for embedding service",
    )
    parser.add_argument(
        "--db-path",
        default=DEFAULT_DB_PATH,
        help="Path to Milvus database",
    )
    parser.add_argument(
        "--sampling-top-k",
        type=int,
        default=DEFAULT_SAMPLING_TOP_K,
        help="Shared sampling top-k for model generation calls",
    )
    if include_thinking:
        parser.add_argument(
            "--top-p",
            type=float,
            default=DEFAULT_TOP_P,
            help="Top-p for thinking-enabled model generation calls",
        )
        parser.add_argument(
            "--temperature",
            type=float,
            default=DEFAULT_TEMPERATURE,
            help="Temperature for thinking-enabled model generation calls",
        )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=DEFAULT_PRESENCE_PENALTY,
        help="Presence penalty for model generation calls",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=DEFAULT_REPETITION_PENALTY,
        help="Repetition penalty for model generation calls",
    )
    parser.add_argument(
        "--non-thinking-temperature",
        type=float,
        default=DEFAULT_NON_THINKING_TEMPERATURE,
        help="Temperature for non-thinking generation calls",
    )
    parser.add_argument(
        "--non-thinking-top-p",
        type=float,
        default=DEFAULT_NON_THINKING_TOP_P,
        help="Top-p for non-thinking generation calls",
    )
    if include_thinking:
        parser.add_argument(
            "--thinking-token-budget",
            type=int,
            default=DEFAULT_THINKING_TOKEN_BUDGET,
            help="Max thinking/reasoning tokens to allow per generation request",
        )
    return parser


def add_index_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Add only options consumed by index construction."""
    _add_shared_arguments(parser, include_thinking=False)
    parser.add_argument(
        "-c",
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Chunk size for document splitting",
    )
    parser.add_argument(
        "-o",
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Chunk overlap for document splitting",
    )
    return parser


def add_common_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Add the complete option set consumed by retrieval workflows."""
    _add_shared_arguments(parser)
    parser.add_argument(
        "--chat-model",
        default=DEFAULT_CHAT_MODEL,
        help="Model name for chat",
    )
    parser.add_argument(
        "--chat-endpoint",
        default=DEFAULT_CHAT_ENDPOINT,
        help="Base URL for chat service",
    )
    parser.add_argument(
        "--rerank-endpoint",
        default=DEFAULT_RERANK_ENDPOINT,
        help="Base URL for the vLLM rerank service",
    )
    parser.add_argument(
        "--rerank-model",
        default=DEFAULT_RERANK_MODEL,
        help="Served model name for reranking",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable cross-encoder reranking",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        "--retrieval-top-k",
        dest="retrieval_top_k",
        type=int,
        default=DEFAULT_RETRIEVAL_TOP_K,
        help="Number of reranked results used for answer synthesis",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=("dense", "sparse", "hybrid"),
        default=DEFAULT_RETRIEVAL_MODE,
        help="Retrieval mode: dense vectors, BM25 sparse, or RRF hybrid",
    )
    parser.add_argument(
        "--candidate-top-k",
        "--hybrid-top-k",
        dest="hybrid_top_k",
        type=int,
        default=DEFAULT_CANDIDATE_TOP_K,
        help="Number of candidates sent to the reranker in any retrieval mode",
    )
    parser.add_argument(
        "--text-max-tokens",
        type=int,
        default=DEFAULT_TEXT_MAX_TOKENS,
        help="Shared max output tokens for text and multimodal answer generation",
    )
    return parser
