"""Public package API for hybrid retrieval and answer synthesis."""

from .retriever import (
    RetrievalRun,
    load_hybrid_index,
    rerank_nodes,
    retrieve_and_rerank,
    retrieve_and_rerank_with_trace,
)
from .routing import classify_query_route
from .synthesis import query_with_llm, query_with_multimodal, query_with_multimodal_trace
from .trace import ContextBlockTrace, RAGResult, RAGTrace, RetrievedNodeTrace
from .workflow import interactive_loop, run_query, single_query

__all__ = [
    "classify_query_route",
    "interactive_loop",
    "load_hybrid_index",
    "ContextBlockTrace",
    "RAGResult",
    "RAGTrace",
    "RetrievalRun",
    "RetrievedNodeTrace",
    "query_with_llm",
    "query_with_multimodal",
    "query_with_multimodal_trace",
    "rerank_nodes",
    "retrieve_and_rerank",
    "retrieve_and_rerank_with_trace",
    "run_query",
    "single_query",
]
