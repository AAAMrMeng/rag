"""Configuration builders for RAG command-line entry points."""

from argparse import Namespace
from typing import Any, Dict

from .generation import build_generation_config


def _generation_config(args: Namespace) -> Dict[str, Any]:
    return build_generation_config(
        top_k=args.sampling_top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        thinking_token_budget=args.thinking_token_budget,
    )


def _shared_config(args: Namespace) -> Dict[str, Any]:
    return {
        "embedding_model": args.embedding_model,
        "embedding_tokenizer": args.embedding_tokenizer,
        "vllm_api_key": args.vllm_api_key,
        "embedding_endpoint": args.embedding_endpoint,
        "multimodal_endpoint": args.multimodal_endpoint,
        "db_path": args.db_path,
        "multimodal_model_name": args.multimodal_model_name,
        "generation_config": _generation_config(args),
    }


def init_index_config(args: Namespace) -> Dict[str, Any]:
    """Build only the configuration consumed by index construction."""
    config = _shared_config(args)
    config.update(
        {
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
        }
    )
    return config


def init_config(args: Namespace) -> Dict[str, Any]:
    """Build the complete configuration used by retrieval CLI workflows."""
    config = _shared_config(args)
    config.update(
        {
            "chat_model": args.chat_model,
            "chat_endpoint": args.chat_endpoint,
            "rerank_endpoint": args.rerank_endpoint,
            "rerank_model": args.rerank_model,
            "rerank_enabled": args.rerank,
            "retrieval_top_k": args.retrieval_top_k,
            "retrieval_mode": args.retrieval_mode,
            "hybrid_top_k": args.hybrid_top_k,
            "text_max_tokens": args.text_max_tokens,
        }
    )
    return config
