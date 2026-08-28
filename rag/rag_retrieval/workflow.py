"""Hybrid retrieval and answer-synthesis workflow for multimodal RAG.

This module owns Milvus index loading, dense+BM25 hybrid retrieval,
cross-encoder reranking, interactive/single-query orchestration, and text or
multimodal answer synthesis. Public function signatures match the original
script.
"""

import base64
import json
from io import BytesIO
from typing import Any, Dict, List, Optional

import requests
from PIL import Image
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import NodeWithScore
from llama_index.vector_stores.milvus import MilvusVectorStore

from rag_common import (
    COLLECTION_NAME,
    METADATA_FIELDS,
    METADATA_FIELD_TYPES,
    SPARSE_EMBEDDING_FIELD,
    apply_generation_config,
    ensure_metadata_schema,
    get_bm25_function,
    get_milvus_grpc_options,
    log_message,
    log_section,
    parse_image_paths,
    preview_text,
    setup_models,
)


DEFAULT_RERANK_ENDPOINT = "http://localhost:8001/v1"
DEFAULT_RERANK_MODEL = "models--BAAI--bge-reranker-v2-m3"
DEFAULT_HYBRID_TOP_K = 20
DEFAULT_RETRIEVAL_MODE = "hybrid"
RETRIEVAL_QUERY_MODES = {
    "dense": "default",
    "sparse": "sparse",
    "hybrid": "hybrid",
}

QUERY_ROUTER_SYSTEM_PROMPT = """You are a query-routing classifier for a technical knowledge-base assistant.
Decide whether the user's message should use technical document retrieval.

Return RETRIEVE for questions about technology, engineering, hardware, software, code,
debugging, configuration, products, specifications, standards, technical terminology,
or follow-up questions that may depend on technical context.

Return DIRECT for greetings, thanks, casual conversation, social chat, emotions, and
clearly non-technical requests that do not need the technical knowledge base.

When the intent is ambiguous, return RETRIEVE. Output exactly one word: RETRIEVE or DIRECT."""

DIRECT_CHAT_SYSTEM_PROMPT = """You are a friendly conversational assistant.
The user's message does not require the technical knowledge base. Reply directly,
naturally, and concisely in the user's language. Do not mention retrieval, routing,
classifiers, or the knowledge base."""


def classify_query_route(
    question: str,
    chat_endpoint: str,
    chat_model: str,
) -> str:
    """Classify a query as RETRIEVE or DIRECT, failing safely to RETRIEVE."""
    payload = {
        "model": chat_model,
        "messages": [
            {"role": "system", "content": QUERY_ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "temperature": 0.0,
        "max_tokens": 8,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        response = requests.post(
            f"{chat_endpoint.rstrip('/')}/chat/completions",
            json=payload,
            timeout=None,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"{response.status_code} {preview_text(response.text, 240)}"
            )
        data = response.json()
        choices = data.get("choices") or []
        content = (
            (choices[0].get("message") or {}).get("content", "")
            if choices
            else ""
        )
        normalized = str(content).strip().upper().rstrip(".。")
        if normalized in {"RETRIEVE", "DIRECT"}:
            log_message("ROUTE", f"Query classified as {normalized}.")
            return normalized
        log_message(
            "WARN",
            "Query router returned an unexpected result; defaulting to RETRIEVE: "
            f"{preview_text(str(content), 120)}",
        )
    except Exception as exc:
        log_message(
            "WARN",
            f"Query routing failed; defaulting to RETRIEVE: {exc}",
        )
    return "RETRIEVE"


def rerank_nodes(
    question: str,
    nodes: List[NodeWithScore],
    rerank_endpoint: str,
    rerank_model: str,
    top_n: int,
) -> List[NodeWithScore]:
    """Rerank hybrid candidates through vLLM's cross-encoder endpoint."""
    if not nodes or top_n <= 0:
        return []

    payload = {
        "model": rerank_model,
        "query": question,
        "documents": [node.text for node in nodes],
        "top_n": min(top_n, len(nodes)),
    }
    response = requests.post(
        f"{rerank_endpoint.rstrip('/')}/rerank",
        json=payload,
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
) -> List[NodeWithScore]:
    """Retrieve in the selected mode and optionally apply cross-encoder reranking."""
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
    vector_store_query_mode = RETRIEVAL_QUERY_MODES[retrieval_mode]
    retriever = index.as_retriever(
        vector_store_query_mode=vector_store_query_mode,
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
    ensure_metadata_schema(
        config["db_path"],
        COLLECTION_NAME,
        overwrite=False,
    )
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

    if hasattr(vector_store, "client") and hasattr(
        vector_store,
        "collection_name",
    ):
        try:
            vector_store.client.load_collection(vector_store.collection_name)
            log_message(
                "OK",
                f"Milvus collection '{vector_store.collection_name}' loaded.",
            )
        except Exception as exc:
            log_message(
                "WARN",
                f"Failed to explicitly load collection: {exc}",
            )

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context,
    )
    log_message("OK", "Index loaded successfully.")
    return index


def run_query(args: Any, config: Dict[str, Any]) -> None:
    """Run the original interactive or single-query workflow."""
    log_section("Query")
    index = load_hybrid_index(config)
    if args.interactive:
        interactive_loop(index, args, config)
    else:
        single_query(index, args, config)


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
        response = query_with_multimodal(
            index=index,
            question=question,
            retrieval_top_k=config["retrieval_top_k"],
            chat_endpoint=args.chat_endpoint,
            chat_model=args.chat_model,
            multimodal_endpoint=args.multimodal_endpoint,
            multimodal_model_name=args.multimodal_model_name,
            generation_config=config["generation_config"],
            text_max_tokens=config["text_max_tokens"],
            hybrid_top_k=config["hybrid_top_k"],
            rerank_endpoint=config["rerank_endpoint"],
            rerank_model=config["rerank_model"],
            retrieval_mode=config["retrieval_mode"],
            rerank_enabled=config["rerank_enabled"],
            use_multimodal=True,
        )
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
    response = query_with_multimodal(
        index=index,
        question=question,
        retrieval_top_k=config["retrieval_top_k"],
        chat_endpoint=args.chat_endpoint,
        chat_model=args.chat_model,
        multimodal_endpoint=args.multimodal_endpoint,
        multimodal_model_name=args.multimodal_model_name,
        generation_config=config["generation_config"],
        text_max_tokens=config["text_max_tokens"],
        hybrid_top_k=config["hybrid_top_k"],
        rerank_endpoint=config["rerank_endpoint"],
        rerank_model=config["rerank_model"],
        retrieval_mode=config["retrieval_mode"],
        rerank_enabled=config["rerank_enabled"],
        use_multimodal=True,
    )
    log_section("Response")
    print(response)


def query_with_llm(
    index: VectorStoreIndex,
    question: str,
    top_k: int,
    chat_endpoint: str,
    chat_model: str,
    generation_config: Dict[str, Any],
    text_max_tokens: int,
    text_context: Optional[str] = None,
    hybrid_top_k: int = DEFAULT_HYBRID_TOP_K,
    rerank_endpoint: str = DEFAULT_RERANK_ENDPOINT,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
    rerank_enabled: bool = True,
    system_prompt: Optional[str] = None,
    enable_thinking: bool = True,
):
    """Answer a question through the text-only model path."""
    if text_context is None:
        route = classify_query_route(
            question=question,
            chat_endpoint=chat_endpoint,
            chat_model=chat_model,
        )
        if route == "DIRECT":
            log_message("INFO", "Skipping retrieval for a non-technical query.")
            return query_with_llm(
                index=index,
                question=question,
                top_k=top_k,
                chat_endpoint=chat_endpoint,
                chat_model=chat_model,
                generation_config=generation_config,
                text_max_tokens=text_max_tokens,
                text_context="",
                system_prompt=DIRECT_CHAT_SYSTEM_PROMPT,
                enable_thinking=False,
            )
        nodes = retrieve_and_rerank(
            index=index,
            question=question,
            retrieval_top_k=top_k,
            hybrid_top_k=hybrid_top_k,
            rerank_endpoint=rerank_endpoint,
            rerank_model=rerank_model,
            retrieval_mode=retrieval_mode,
            rerank_enabled=rerank_enabled,
        )
        text_context = "\n\n".join(node.text for node in nodes)

    prompt = (
        "You are a retrieval-augmented assistant. Answer the user's question using the "
        "provided context. If the context is insufficient, say so explicitly. Keep the "
        "answer grounded in the retrieved content.\n\n"
        f"Context:\n{text_context}\n\nQuestion: {question}"
        if text_context
        else question
    )
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload = apply_generation_config(
        {
            "model": chat_model,
            "messages": messages,
            "max_tokens": text_max_tokens,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        },
        generation_config,
        include_thinking_budget=enable_thinking,
    )
    response = requests.post(
        f"{chat_endpoint}/chat/completions",
        json=payload,
        timeout=None,
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Text-only request failed: {response.status_code} {response.text}"
        )

    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise ValueError(
            "Text-only response missing choices: "
            f"{preview_text(json.dumps(data, ensure_ascii=False), 240)}"
        )

    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        content = content.strip()
        if content:
            return content
    elif isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_value = item.get("text")
                if isinstance(text_value, str) and text_value.strip():
                    text_parts.append(text_value.strip())
        if text_parts:
            return "\n".join(text_parts)

    finish_reason = choices[0].get("finish_reason")
    refusal = message.get("refusal")
    reasoning = message.get("reasoning_content")
    raise ValueError(
        "Text-only response contained no usable text. "
        f"finish_reason={finish_reason!r}, refusal={refusal!r}, "
        f"reasoning_present={bool(reasoning)}, "
        f"response={preview_text(json.dumps(data, ensure_ascii=False), 240)}"
    )


def query_with_multimodal(
    index: VectorStoreIndex,
    question: str,
    retrieval_top_k: int,
    chat_endpoint: str,
    chat_model: str,
    multimodal_endpoint: str,
    multimodal_model_name: str,
    generation_config: Dict[str, Any],
    text_max_tokens: int,
    max_images: int = 10,
    use_multimodal: bool = True,
    hybrid_top_k: int = DEFAULT_HYBRID_TOP_K,
    rerank_endpoint: str = DEFAULT_RERANK_ENDPOINT,
    rerank_model: str = DEFAULT_RERANK_MODEL,
    retrieval_mode: str = DEFAULT_RETRIEVAL_MODE,
    rerank_enabled: bool = True,
):
    """Retrieve selected evidence and synthesize a multimodal or text answer."""
    route = classify_query_route(
        question=question,
        chat_endpoint=chat_endpoint,
        chat_model=chat_model,
    )
    if route == "DIRECT":
        log_message("INFO", "Skipping retrieval for a non-technical query.")
        return query_with_llm(
            index=index,
            question=question,
            top_k=retrieval_top_k,
            chat_endpoint=chat_endpoint,
            chat_model=chat_model,
            generation_config=generation_config,
            text_max_tokens=text_max_tokens,
            text_context="",
            system_prompt=DIRECT_CHAT_SYSTEM_PROMPT,
            enable_thinking=False,
        )

    nodes = retrieve_and_rerank(
        index=index,
        question=question,
        retrieval_top_k=retrieval_top_k,
        hybrid_top_k=hybrid_top_k,
        rerank_endpoint=rerank_endpoint,
        rerank_model=rerank_model,
        retrieval_mode=retrieval_mode,
        rerank_enabled=rerank_enabled,
    )

    result_label = "reranked" if rerank_enabled else retrieval_mode
    log_message(
        "INFO",
        f"Using {len(nodes)} {result_label} node(s) for answer synthesis.",
    )
    for position, node in enumerate(nodes, start=1):
        metadata = node.node.metadata if hasattr(node, "node") else node.metadata
        image_paths = parse_image_paths(metadata.get("image_paths", "[]"))
        source_file = metadata.get("source_file", "unknown")
        node_type = metadata.get("type", "unknown")
        score = node.score
        score_text = f"{score:.6f}" if isinstance(score, (int, float)) else "None"
        log_message(
            "HIT",
            f"#{position} {result_label}_score={score_text} type={node_type} "
            f"images={len(image_paths)} source={source_file}",
        )
        print(f"      preview: {preview_text(node.text)}")

    all_image_paths = []
    text_context_parts = []
    for node in nodes:
        text_context_parts.append(node.text)
        metadata = node.node.metadata if hasattr(node, "node") else node.metadata
        paths = parse_image_paths(metadata.get("image_paths", "[]"))
        if paths:
            all_image_paths.extend(paths)

    unique_paths = list(set(all_image_paths))
    if len(unique_paths) > max_images:
        unique_paths = unique_paths[:max_images]
    log_message(
        "INFO",
        f"Collected {len(unique_paths)} unique image(s) for answer synthesis.",
    )
    text_context = "\n\n".join(text_context_parts)

    if unique_paths and use_multimodal:
        log_message(
            "INFO",
            f"Using multimodal answer path with {len(unique_paths)} image(s).",
        )
        image_urls = []
        for image_path in unique_paths:
            try:
                with Image.open(image_path) as image:
                    if image.mode != "RGB":
                        image = image.convert("RGB")
                    buffered = BytesIO()
                    image.save(buffered, format="JPEG")
                    image_base64 = base64.b64encode(
                        buffered.getvalue()
                    ).decode("utf-8")
                    image_urls.append(f"data:image/jpeg;base64,{image_base64}")
            except Exception as exc:
                log_message(
                    "WARN",
                    f"Failed to encode image {image_path}: {exc}",
                )

        if not image_urls:
            log_message(
                "WARN",
                "No images encoded successfully; falling back to text-only LLM.",
            )
            return query_with_llm(
                index,
                question,
                retrieval_top_k,
                chat_endpoint,
                chat_model,
                generation_config,
                text_max_tokens,
                text_context,
            )

        content = [
            {"type": "image_url", "image_url": {"url": image_url}}
            for image_url in image_urls
        ]
        prompt = (
            "You are a retrieval-augmented multimodal assistant. Answer the user's question "
            "using the provided text context and images. If the provided evidence is "
            "insufficient, say so explicitly. Keep the answer grounded in the retrieved "
            "content and visual evidence.\n\n"
            f"Context:\n{text_context}\n\nQuestion: {question}"
            if text_context
            else (
                "You are a retrieval-augmented multimodal assistant. Answer the user's "
                "question using the provided images. If the provided evidence is "
                "insufficient, say so explicitly. Keep the answer grounded in the visual "
                f"evidence.\n\nQuestion: {question}"
            )
        )
        content.append({"type": "text", "text": prompt})
        payload = apply_generation_config(
            {
                "model": multimodal_model_name,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 102400,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            generation_config,
        )
        try:
            response = requests.post(
                f"{multimodal_endpoint}/chat/completions",
                json=payload,
                timeout=None,
            )
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"].strip()
            log_message("WARN", f"Multimodal request failed: {response.text}")
            return query_with_llm(
                index,
                question,
                retrieval_top_k,
                chat_endpoint,
                chat_model,
                generation_config,
                text_max_tokens,
                text_context,
            )
        except Exception as exc:
            log_message("WARN", f"Multimodal request error: {exc}")
            return query_with_llm(
                index,
                question,
                retrieval_top_k,
                chat_endpoint,
                chat_model,
                generation_config,
                text_max_tokens,
                text_context,
            )

    log_message("INFO", "Using text-only answer path.")
    return query_with_llm(
        index,
        question,
        retrieval_top_k,
        chat_endpoint,
        chat_model,
        generation_config,
        text_max_tokens,
        text_context,
    )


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
