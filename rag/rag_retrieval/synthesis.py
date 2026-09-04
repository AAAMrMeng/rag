"""Text and multimodal answer synthesis for retrieved evidence."""

from typing import Any, Dict, List, Optional, Tuple

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore
from requests import Response

from rag_common import (
    apply_generation_config,
    api_headers,
    api_url,
    chat_response_text,
    configured_timeout,
    encode_image_data_url,
    log_message,
    parse_image_paths,
    post_json,
    preview_text,
)
from rag_common.defaults import DEFAULT_GENERATION_TIMEOUT

from .constants import (
    DEFAULT_HYBRID_TOP_K,
    DEFAULT_RERANK_ENDPOINT,
    DEFAULT_RERANK_MODEL,
    DEFAULT_RETRIEVAL_MODE,
    DIRECT_CHAT_SYSTEM_PROMPT,
    RAG_ANSWER_SYSTEM_PROMPT,
    RAG_MULTIMODAL_SYSTEM_PROMPT,
)
from .evidence import (
    EvidenceChunk,
    deduplicate_evidence,
    merge_source_evidence,
    prepare_evidence_chunk,
)
from .retriever import retrieve_and_rerank
from .routing import classify_query_route


NO_EVIDENCE_RESPONSE = "未在当前知识库中检索到足够信息，暂时无法基于文档回答该问题。"


def _response_text(response: Response, label: str) -> str:
    """Log completion termination metadata and extract its answer text."""
    data = response.json()
    choices = data.get("choices") if isinstance(data, dict) else None
    first_choice = choices[0] if isinstance(choices, list) and choices else {}
    finish_reason = (
        first_choice.get("finish_reason")
        if isinstance(first_choice, dict)
        else None
    )
    usage = data.get("usage") if isinstance(data, dict) else None
    completion_tokens = (
        usage.get("completion_tokens") if isinstance(usage, dict) else None
    )
    log_message(
        "GEN",
        f"{label} finish_reason={finish_reason!r} "
        f"completion_tokens={completion_tokens!r}.",
    )
    return chat_response_text(data, label)


def _request_text_answer(
    question: str,
    chat_endpoint: str,
    chat_model: str,
    generation_config: Dict[str, Any],
    text_max_tokens: int,
    text_context: str = "",
    system_prompt: Optional[str] = None,
    enable_thinking: bool = True,
    vllm_api_key: str = "EMPTY",
) -> str:
    """Request a text answer from the configured chat service."""
    prompt = (
        f"<evidence>\n{text_context}\n</evidence>\n\n"
        f"<question>\n{question}\n</question>"
        if text_context
        else question
    )
    messages = []
    if system_prompt is None:
        system_prompt = RAG_ANSWER_SYSTEM_PROMPT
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
    response = post_json(
        api_url(chat_endpoint, "chat/completions"),
        payload,
        api_headers(vllm_api_key),
        read_timeout=configured_timeout(
            "RAG_GENERATION_TIMEOUT", DEFAULT_GENERATION_TIMEOUT
        ),
    )
    if response.status_code != 200:
        raise RuntimeError(
            f"Text-only request failed: {response.status_code} "
            f"{preview_text(response.text, 240)}"
        )

    return _response_text(response, "Text-only")


def _request_direct_answer(
    question: str,
    chat_endpoint: str,
    chat_model: str,
    generation_config: Dict[str, Any],
    text_max_tokens: int,
    vllm_api_key: str,
) -> str:
    """Answer a query that the router marked as non-technical."""
    log_message("INFO", "Skipping retrieval for a non-technical query.")
    return _request_text_answer(
        question=question,
        chat_endpoint=chat_endpoint,
        chat_model=chat_model,
        generation_config=generation_config,
        text_max_tokens=text_max_tokens,
        system_prompt=DIRECT_CHAT_SYSTEM_PROMPT,
        enable_thinking=False,
        vllm_api_key=vllm_api_key,
    )


def _collect_evidence(
    nodes: List[NodeWithScore],
    result_label: str,
    max_images: int,
) -> Tuple[str, List[str]]:
    """Log selected nodes and collect their text and unique image paths."""
    evidence_chunks: List[EvidenceChunk] = []
    image_paths = []
    for position, node in enumerate(nodes, start=1):
        metadata = node.node.metadata
        node_image_paths = parse_image_paths(metadata.get("image_paths", "[]"))
        image_paths.extend(node_image_paths)
        source_file = metadata.get("source_file", "unknown")
        node_type = metadata.get("type", "unknown")
        score = node.score
        score_text = f"{score:.6f}" if isinstance(score, (int, float)) else "None"
        log_message(
            "HIT",
            f"#{position} {result_label}_score={score_text} type={node_type} "
            f"images={len(node_image_paths)} source={source_file}",
        )
        print(f"      preview: {preview_text(node.text)}")

        evidence_chunks.append(
            prepare_evidence_chunk(
                source_file=source_file,
                text=node.text,
                chunk_index=metadata.get("chunk_index"),
                chunk_start=metadata.get("chunk_start"),
                chunk_end=metadata.get("chunk_end"),
            )
        )

    deduplicated_chunks = deduplicate_evidence(evidence_chunks)
    source_order: List[str] = []
    source_parts: Dict[str, List[EvidenceChunk]] = {}
    for chunk in deduplicated_chunks:
        if chunk.source_file not in source_parts:
            source_order.append(chunk.source_file)
            source_parts[chunk.source_file] = []
        source_parts[chunk.source_file].append(chunk)

    text_context_parts: List[str] = []
    for source_file in source_order:
        text_context_parts.extend(merge_source_evidence(source_parts[source_file]))

    unique_paths = list(dict.fromkeys(image_paths))[:max_images]
    log_message(
        "INFO",
        f"Collected {len(unique_paths)} unique image(s) for answer synthesis.",
    )
    text_context = "\n\n".join(text_context_parts)
    log_message(
        "INFO",
        f"Prepared {len(text_context_parts)} non-overlapping context block(s) "
        f"with {len(text_context)} character(s).",
    )
    return text_context, unique_paths


def _encode_images(image_paths: List[str]) -> List[str]:
    """Encode readable images as JPEG data URLs for an OpenAI-style request."""
    image_urls = []
    for image_path in image_paths:
        try:
            image_urls.append(encode_image_data_url(image_path))
        except Exception as exc:
            log_message("WARN", f"Failed to encode image {image_path}: {exc}")
    return image_urls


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
    vllm_api_key: str = "EMPTY",
    non_thinking_generation_config: Optional[Dict[str, Any]] = None,
) -> str:
    """Answer a question through the text-only model path."""
    if text_context is None:
        route = classify_query_route(
            question=question,
            chat_endpoint=chat_endpoint,
            chat_model=chat_model,
            vllm_api_key=vllm_api_key,
        )
        if route == "DIRECT":
            return _request_direct_answer(
                question,
                chat_endpoint,
                chat_model,
                non_thinking_generation_config or generation_config,
                text_max_tokens,
                vllm_api_key,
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
            vllm_api_key=vllm_api_key,
        )
        if not nodes:
            log_message("WARN", "No evidence was retrieved for the technical query.")
            return NO_EVIDENCE_RESPONSE
        result_label = "selected" if rerank_enabled else retrieval_mode
        text_context, _ = _collect_evidence(nodes, result_label, max_images=0)

    return _request_text_answer(
        question=question,
        chat_endpoint=chat_endpoint,
        chat_model=chat_model,
        generation_config=(
            generation_config
            if enable_thinking
            else non_thinking_generation_config or generation_config
        ),
        text_max_tokens=text_max_tokens,
        text_context=text_context,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
        vllm_api_key=vllm_api_key,
    )


def query_with_multimodal(
    index: Optional[VectorStoreIndex],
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
    vllm_api_key: str = "EMPTY",
    non_thinking_generation_config: Optional[Dict[str, Any]] = None,
    route_override: Optional[str] = None,
) -> str:
    """Retrieve selected evidence and synthesize a multimodal or text answer."""
    route = route_override or classify_query_route(
        question=question,
        chat_endpoint=chat_endpoint,
        chat_model=chat_model,
        vllm_api_key=vllm_api_key,
    )
    if route not in {"DIRECT", "RETRIEVE"}:
        raise ValueError("route_override must be DIRECT or RETRIEVE.")
    if route == "DIRECT":
        return _request_direct_answer(
            question,
            chat_endpoint,
            chat_model,
            non_thinking_generation_config or generation_config,
            text_max_tokens,
            vllm_api_key,
        )

    if index is None:
        raise ValueError("A loaded index is required for RETRIEVE queries.")
    nodes = retrieve_and_rerank(
        index=index,
        question=question,
        retrieval_top_k=retrieval_top_k,
        hybrid_top_k=hybrid_top_k,
        rerank_endpoint=rerank_endpoint,
        rerank_model=rerank_model,
        retrieval_mode=retrieval_mode,
        rerank_enabled=rerank_enabled,
        vllm_api_key=vllm_api_key,
    )
    if not nodes:
        log_message("WARN", "No evidence was retrieved for the technical query.")
        return NO_EVIDENCE_RESPONSE

    result_label = "selected" if rerank_enabled else retrieval_mode
    log_message(
        "INFO",
        f"Using {len(nodes)} {result_label} node(s) for answer synthesis.",
    )
    text_context, image_paths = _collect_evidence(nodes, result_label, max_images)

    def request_text_fallback() -> str:
        return _request_text_answer(
            question=question,
            chat_endpoint=chat_endpoint,
            chat_model=chat_model,
            generation_config=generation_config,
            text_max_tokens=text_max_tokens,
            text_context=text_context,
            vllm_api_key=vllm_api_key,
        )

    if not image_paths or not use_multimodal:
        log_message("INFO", "Using text-only answer path.")
        return request_text_fallback()

    log_message(
        "INFO",
        f"Using multimodal answer path with {len(image_paths)} image(s).",
    )
    image_urls = _encode_images(image_paths)
    if not image_urls:
        log_message(
            "WARN",
            "No images encoded successfully; falling back to text-only LLM.",
        )
        return request_text_fallback()

    content = [
        {"type": "image_url", "image_url": {"url": image_url}}
        for image_url in image_urls
    ]
    prompt = (
        f"<evidence>\n{text_context}\n</evidence>\n\n"
        f"<question>\n{question}\n</question>"
        if text_context
        else f"<question>\n{question}\n</question>"
    )
    content.append({"type": "text", "text": prompt})
    payload = apply_generation_config(
        {
            "model": multimodal_model_name,
            "messages": [
                {"role": "system", "content": RAG_MULTIMODAL_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "max_tokens": text_max_tokens,
            "chat_template_kwargs": {"enable_thinking": True},
        },
        generation_config,
    )
    try:
        response = post_json(
            api_url(multimodal_endpoint, "chat/completions"),
            payload,
            api_headers(vllm_api_key),
            read_timeout=configured_timeout(
                "RAG_GENERATION_TIMEOUT", DEFAULT_GENERATION_TIMEOUT
            ),
        )
        if response.status_code == 200:
            return _response_text(response, "Multimodal")
        log_message(
            "WARN",
            f"Multimodal request failed: {preview_text(response.text, 240)}",
        )
    except Exception as exc:
        log_message("WARN", f"Multimodal request error: {exc}")
    return request_text_fallback()
