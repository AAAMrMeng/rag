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
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
    )


def _non_thinking_generation_config(args: Namespace) -> Dict[str, Any]:
    return build_generation_config(
        top_k=args.sampling_top_k,
        top_p=args.non_thinking_top_p,
        temperature=args.non_thinking_temperature,
        thinking_token_budget=None,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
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
        "non_thinking_generation_config": _non_thinking_generation_config(args),
    }


def init_index_config(args: Namespace) -> Dict[str, Any]:
    """Build only the configuration consumed by index construction."""
    if args.chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        raise ValueError("chunk_overlap must be non-negative and below chunk_size.")
    return {
        "embedding_model": args.embedding_model,
        "embedding_tokenizer": args.embedding_tokenizer,
        "vllm_api_key": args.vllm_api_key,
        "embedding_endpoint": args.embedding_endpoint,
        "multimodal_endpoint": args.multimodal_endpoint,
        "db_path": args.db_path,
        "multimodal_model_name": args.multimodal_model_name,
        "non_thinking_generation_config": _non_thinking_generation_config(args),
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
    }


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
    if config["retrieval_top_k"] <= 0 or config["hybrid_top_k"] <= 0:
        raise ValueError("retrieval top-k values must be greater than zero.")
    if config["text_max_tokens"] <= 0:
        raise ValueError("text_max_tokens must be greater than zero.")
    thinking_budget = config["generation_config"].get("thinking_token_budget", 0)
    if thinking_budget >= config["text_max_tokens"]:
        raise ValueError("thinking_token_budget must be below text_max_tokens.")
    for name in (
        "embedding_endpoint",
        "multimodal_endpoint",
        "chat_endpoint",
        "rerank_endpoint",
    ):
        if not config[name].startswith(("http://", "https://")):
            raise ValueError(f"{name} must be an HTTP(S) URL.")
    return config
