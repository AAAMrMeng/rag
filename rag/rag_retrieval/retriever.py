"""Milvus index loading, retrieval, and cross-encoder reranking."""

import json
from typing import Any, Dict, List

import requests
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore
from llama_index.vector_stores.milvus import MilvusVectorStore

from rag_common import (
    COLLECTION_NAME,
    METADATA_FIELDS,
    METADATA_FIELD_TYPES,
    SPARSE_EMBEDDING_FIELD,
    ensure_metadata_schema,
    get_bm25_function,
    get_milvus_grpc_options,
    log_message,
    log_section,
    preview_text,
    setup_models,
)

from .constants import DEFAULT_RETRIEVAL_MODE, RETRIEVAL_QUERY_MODES
from .api_client import api_headers, api_url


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
    response = requests.post(
        api_url(rerank_endpoint, "rerank"),
        json=payload,
        headers=api_headers(vllm_api_key),
        timeout=None,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Rerank request failed: {response.status_code} {response.text}"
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
    candidates = retriever.retrieve(question)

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
        return selected_nodes

    ranked_nodes = rerank_nodes(
        question=question,
        nodes=candidates,
        rerank_endpoint=rerank_endpoint,
        rerank_model=rerank_model,
        top_n=retrieval_top_k,
        vllm_api_key=vllm_api_key,
    )
    log_section("Rerank Summary")
    log_message(
        "INFO",
        f"Reranked {len(candidates)} {retrieval_mode} candidate(s) and kept "
        f"top {len(ranked_nodes)} result(s).",
    )
    return ranked_nodes


def load_hybrid_index(config: Dict[str, Any]) -> VectorStoreIndex:
    """Load the existing dense+BM25 Milvus collection."""
    setup_models(config)
    ensure_metadata_schema(config["db_path"], COLLECTION_NAME, overwrite=False)
    vector_store = MilvusVectorStore(
        uri=config["db_path"],
        collection_name=COLLECTION_NAME,
        overwrite=False,
        enable_dense=True,
        enable_sparse=True,
        sparse_embedding_field=SPARSE_EMBEDDING_FIELD,
        sparse_embedding_function=get_bm25_function(),
        hybrid_ranker="RRFRanker",
        hybrid_ranker_params={"k": 60},
        scalar_field_names=list(METADATA_FIELDS),
        scalar_field_types=list(METADATA_FIELD_TYPES),
        output_fields=list(METADATA_FIELDS),
        use_async_client=False,
        grpc_options=get_milvus_grpc_options(),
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
