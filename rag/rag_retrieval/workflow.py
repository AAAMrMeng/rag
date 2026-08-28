"""CLI orchestration and compatibility exports for the retrieval package.

The implementation is split by responsibility across ``routing``, ``retriever``,
and ``synthesis``. Imports from this historical module remain supported.
"""

from typing import Any, Dict

from llama_index.core import VectorStoreIndex

from rag_common import log_message, log_section

from .constants import (
    DEFAULT_HYBRID_TOP_K,
    DEFAULT_RERANK_ENDPOINT,
    DEFAULT_RERANK_MODEL,
    DEFAULT_RETRIEVAL_MODE,
    DIRECT_CHAT_SYSTEM_PROMPT,
    QUERY_ROUTER_SYSTEM_PROMPT,
    RETRIEVAL_QUERY_MODES,
)
from .retriever import load_hybrid_index, rerank_nodes, retrieve_and_rerank
from .routing import classify_query_route
from .synthesis import query_with_llm, query_with_multimodal


def _query_from_config(
    index: VectorStoreIndex,
    question: str,
    config: Dict[str, Any],
) -> str:
    """Run one query with the shared CLI configuration."""
    return query_with_multimodal(
        index=index,
        question=question,
        retrieval_top_k=config["retrieval_top_k"],
        chat_endpoint=config["chat_endpoint"],
        chat_model=config["chat_model"],
        multimodal_endpoint=config["multimodal_endpoint"],
        multimodal_model_name=config["multimodal_model_name"],
        generation_config=config["generation_config"],
        text_max_tokens=config["text_max_tokens"],
        hybrid_top_k=config["hybrid_top_k"],
        rerank_endpoint=config["rerank_endpoint"],
        rerank_model=config["rerank_model"],
        retrieval_mode=config["retrieval_mode"],
        rerank_enabled=config["rerank_enabled"],
        vllm_api_key=config["vllm_api_key"],
        use_multimodal=True,
    )


def interactive_loop(
    index: VectorStoreIndex,
    args: Any,
    config: Dict[str, Any],
) -> None:
    """Read questions until the user requests termination."""
    log_message(
        "INFO",
        "Interactive mode enabled. Type 'quit', 'exit', or 'q' to stop.",
    )
    while True:
        question = input("\nEnter your question: ")
        if question.lower() in ["quit", "exit", "q"]:
            break
        response = _query_from_config(index, question, config)
        log_section("Response")
        print(response)


def single_query(
    index: VectorStoreIndex,
    args: Any,
    config: Dict[str, Any],
) -> None:
    """Run the original built-in non-interactive question."""
    question = "What does the document say about installation?"
    log_message("INFO", f"Running default question: {question}")
    response = _query_from_config(index, question, config)
    log_section("Response")
    print(response)


def run_query(args: Any, config: Dict[str, Any]) -> None:
    """Run the original interactive or single-query workflow."""
    log_section("Query")
    index = load_hybrid_index(config)
    if args.interactive:
        interactive_loop(index, args, config)
    else:
        single_query(index, args, config)


__all__ = [
    "classify_query_route",
    "interactive_loop",
    "load_hybrid_index",
    "query_with_llm",
    "query_with_multimodal",
    "rerank_nodes",
    "retrieve_and_rerank",
    "run_query",
    "single_query",
]
