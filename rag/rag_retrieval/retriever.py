"""Milvus index loading, retrieval, and cross-encoder reranking."""

import json
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Dict, List

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore

from rag_common import (
    COLLECTION_NAME,
    api_headers,
    api_url,
    create_milvus_vector_store,
    configured_timeout,
    ensure_metadata_schema,
    log_message,
    log_section,
    post_json,
    preview_text,
    setup_models,
)

from .constants import DEFAULT_RETRIEVAL_MODE, RETRIEVAL_QUERY_MODES
from rag_common.defaults import DEFAULT_RERANK_TIMEOUT
from .trace import RetrievedNodeTrace


@dataclass(frozen=True)
class RetrievalRun:
    """Selected runtime nodes plus their serializable retrieval trace."""

    nodes: List[NodeWithScore]
    candidates: List[RetrievedNodeTrace]
    selected: List[RetrievedNodeTrace]
    retrieval_latency_ms: float
    rerank_latency_ms: float
    rerank_attempted: bool
    rerank_fallback: bool
    errors: List[str]


def rerank_nodes(
    question: str,
    nodes: List[NodeWithScore],
    rerank_endpoint: str,
    rerank_model: str,
    top_n: int,
    vllm_api_key: str = "EMPTY",
) -> List[NodeWithScore]:
    """Rerank retrieval candidates through vLLM's cross-encoder endpoint."""
    if not nodes or top_n <= 0:
        return []

    payload = {
        "model": rerank_model,
        "query": question,
        "documents": [node.text for node in nodes],
        "top_n": min(top_n, len(nodes)),
    }
    response = post_json(
        api_url(rerank_endpoint, "rerank"),
        payload,
        api_headers(vllm_api_key),
        read_timeout=configured_timeout(
            "RAG_RERANK_TIMEOUT", DEFAULT_RERANK_TIMEOUT
        ),
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Rerank request failed: {response.status_code} "
            f"{preview_text(response.text, 240)}"
        )

    data = response.json()
    results = data.get("results")
    if not isinstance(results, list):
        raise ValueError(
            "Rerank response missing results: "
            f"{preview_text(json.dumps(data, ensure_ascii=False), 240)}"
        )

    ranked_nodes = []
    seen_indices = set()
    for result in sorted(
        results,
        key=lambda item: item.get("relevance_score", float("-inf")),
        reverse=True,
    ):
        index = result.get("index")
        score = result.get("relevance_score")
        if (
            not isinstance(index, int)
            or index < 0
            or index >= len(nodes)
            or index in seen_indices
            or not isinstance(score, (int, float))
        ):
            continue
        seen_indices.add(index)
        ranked_nodes.append(
            NodeWithScore(node=nodes[index].node, score=float(score))
        )

    if not ranked_nodes:
        raise ValueError(
            "Rerank response contained no valid ranked results: "
            f"{preview_text(json.dumps(data, ensure_ascii=False), 240)}"
        )
    return ranked_nodes[:top_n]


def retrieve_and_rerank(
    index: VectorStoreIndex,
    question: str,
    retrieval_top_k: int,
    hybrid_top_k: int,
    rerank_endpoint: str,
    rerank_model: str,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
    rerank_enabled: bool = True,
    vllm_api_key: str = "EMPTY",
) -> List[NodeWithScore]:
    """Retrieve in the selected mode and optionally apply reranking."""
    return retrieve_and_rerank_with_trace(
        index=index,
        question=question,
        retrieval_top_k=retrieval_top_k,
        hybrid_top_k=hybrid_top_k,
        rerank_endpoint=rerank_endpoint,
        rerank_model=rerank_model,
        retrieval_mode=retrieval_mode,
        rerank_enabled=rerank_enabled,
        vllm_api_key=vllm_api_key,
    ).nodes


def retrieve_and_rerank_with_trace(
    index: VectorStoreIndex,
    question: str,
    retrieval_top_k: int,
    hybrid_top_k: int,
    rerank_endpoint: str,
    rerank_model: str,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
    rerank_enabled: bool = True,
    vllm_api_key: str = "EMPTY",
) -> RetrievalRun:
    """Retrieve and rerank once while retaining candidates and timings."""
    if retrieval_top_k <= 0:
        raise ValueError("retrieval_top_k must be greater than zero.")
    if hybrid_top_k <= 0:
        raise ValueError("hybrid_top_k must be greater than zero.")
    if retrieval_mode not in RETRIEVAL_QUERY_MODES:
        raise ValueError(
            f"Unsupported retrieval_mode={retrieval_mode!r}; "
            f"expected one of {sorted(RETRIEVAL_QUERY_MODES)}."
        )

    candidate_top_k = (
        max(hybrid_top_k, retrieval_top_k)
        if rerank_enabled
        else retrieval_top_k
    )
    retriever = index.as_retriever(
        vector_store_query_mode=RETRIEVAL_QUERY_MODES[retrieval_mode],
        similarity_top_k=candidate_top_k,
    )
    retrieval_started = perf_counter()
    candidates = retriever.retrieve(question)
    retrieval_latency_ms = (perf_counter() - retrieval_started) * 1000
    candidate_trace = [
        RetrievedNodeTrace.from_node(candidate, position)
        for position, candidate in enumerate(candidates, start=1)
    ]

    log_section("Retrieval Summary")
    log_message("INFO", f"Question: {question}")
    log_message(
        "INFO",
        f"Retrieved {len(candidates)} candidate(s) with "
        f"mode={retrieval_mode} candidate_top_k={candidate_top_k}.",
    )
    score_label = "RRF" if retrieval_mode == "hybrid" else retrieval_mode.upper()
    for position, candidate in enumerate(candidates, start=1):
        score = candidate.score
        score_text = f"{score:.6f}" if isinstance(score, (int, float)) else "None"
        log_message(
            score_label,
            f"#{position} score={score_text} preview={preview_text(candidate.text)}",
        )

    if not rerank_enabled:
        selected_nodes = candidates[:retrieval_top_k]
        log_message(
            "INFO",
            f"Rerank disabled; using top {len(selected_nodes)} "
            f"{retrieval_mode} result(s) directly.",
        )
        return RetrievalRun(
            nodes=selected_nodes,
            candidates=candidate_trace,
            selected=[
                RetrievedNodeTrace.from_node(node, position)
                for position, node in enumerate(selected_nodes, start=1)
            ],
            retrieval_latency_ms=retrieval_latency_ms,
            rerank_latency_ms=0.0,
            rerank_attempted=False,
            rerank_fallback=False,
            errors=[],
        )

    rerank_succeeded = True
    rerank_error = ""
    rerank_started = perf_counter()
    try:
        ranked_nodes = rerank_nodes(
            question=question,
            nodes=candidates,
            rerank_endpoint=rerank_endpoint,
            rerank_model=rerank_model,
            top_n=retrieval_top_k,
            vllm_api_key=vllm_api_key,
        )
    except Exception as exc:
        rerank_succeeded = False
        rerank_error = f"{type(exc).__name__}: {exc}"
        ranked_nodes = candidates[:retrieval_top_k]
        log_message(
            "WARN",
            "Rerank failed; falling back to the original retrieval order: "
            f"{type(exc).__name__}: {exc}",
        )
    rerank_latency_ms = (perf_counter() - rerank_started) * 1000
    log_section("Rerank Summary")
    if rerank_succeeded:
        log_message(
            "INFO",
            f"Reranked {len(candidates)} {retrieval_mode} candidate(s) and kept "
            f"top {len(ranked_nodes)} result(s).",
        )
    else:
        log_message(
            "INFO",
            f"Using {len(ranked_nodes)} {retrieval_mode} result(s) after rerank fallback.",
        )
    return RetrievalRun(
        nodes=ranked_nodes,
        candidates=candidate_trace,
        selected=[
            RetrievedNodeTrace.from_node(node, position)
            for position, node in enumerate(ranked_nodes, start=1)
        ],
        retrieval_latency_ms=retrieval_latency_ms,
        rerank_latency_ms=rerank_latency_ms,
        rerank_attempted=True,
        rerank_fallback=not rerank_succeeded,
        errors=[rerank_error] if rerank_error else [],
    )


def load_hybrid_index(config: Dict[str, Any]) -> VectorStoreIndex:
    """Load the existing dense+BM25 Milvus collection."""
    setup_models(config, configure_transformations=False)
    ensure_metadata_schema(config["db_path"], COLLECTION_NAME)
    vector_store = create_milvus_vector_store(
        config["db_path"],
        overwrite=False,
    )

    if hasattr(vector_store, "client") and hasattr(vector_store, "collection_name"):
        try:
            vector_store.client.load_collection(vector_store.collection_name)
            log_message(
                "OK",
                f"Milvus collection '{vector_store.collection_name}' loaded.",
            )
        except Exception as exc:
            log_message("WARN", f"Failed to explicitly load collection: {exc}")

    index = VectorStoreIndex.from_vector_store(vector_store)
    log_message("OK", "Index loaded successfully.")
    return index
