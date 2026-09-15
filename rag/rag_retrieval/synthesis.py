"""Text and multimodal answer synthesis for retrieved evidence."""

from time import perf_counter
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
from .retriever import retrieve_and_rerank_with_trace
from .routing import classify_query_route
from .trace import ContextBlockTrace, RAGResult, RAGTrace


NO_EVIDENCE_RESPONSE = "未在当前知识库中检索到足够信息，暂时无法基于文档回答该问题。"


def _response_text(
    response: Response, label: str, trace: Optional[RAGTrace] = None
) -> str:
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
    if trace is not None:
        trace.finish_reason = str(finish_reason or "")
        if isinstance(usage, dict):
            trace.token_usage = {
                key: int(value)
                for key, value in usage.items()
                if isinstance(value, int) and not isinstance(value, bool)
            }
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
    trace: Optional[RAGTrace] = None,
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

    return _response_text(response, "Text-only", trace)


def _request_direct_answer(
    question: str,
    chat_endpoint: str,
    chat_model: str,
    generation_config: Dict[str, Any],
    text_max_tokens: int,
    vllm_api_key: str,
    trace: Optional[RAGTrace] = None,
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
        trace=trace,
    )


def _collect_evidence_with_trace(
    nodes: List[NodeWithScore],
    result_label: str,
    max_images: int,
) -> Tuple[str, List[str], List[ContextBlockTrace]]:
    """Collect evidence and expose the exact merged blocks sent to generation."""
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

    context_blocks: List[ContextBlockTrace] = []
    for source_file in source_order:
        for text in merge_source_evidence(source_parts[source_file]):
            context_blocks.append(
                ContextBlockTrace(
                    context_id=f"ctx_{len(context_blocks) + 1}",
                    source_file=source_file,
                    text=text,
                )
            )

    unique_paths = list(dict.fromkeys(image_paths))[:max_images]
    log_message(
        "INFO",
        f"Collected {len(unique_paths)} unique image(s) for answer synthesis.",
    )
    text_context = "\n\n".join(block.text for block in context_blocks)
    log_message(
        "INFO",
        f"Prepared {len(context_blocks)} non-overlapping context block(s) "
        f"with {len(text_context)} character(s).",
    )
    return text_context, unique_paths, context_blocks


def _encode_images(image_paths: List[str]) -> Tuple[List[str], List[str]]:
    """Return paths and data URLs only for images that encoded successfully."""
    encoded_paths = []
    image_urls = []
    for image_path in image_paths:
        try:
            image_urls.append(encode_image_data_url(image_path))
            encoded_paths.append(image_path)
        except Exception as exc:
            log_message("WARN", f"Failed to encode image {image_path}: {exc}")
    return encoded_paths, image_urls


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
        return query_with_multimodal_trace(
            index=index,
            question=question,
            retrieval_top_k=top_k,
            chat_endpoint=chat_endpoint,
            chat_model=chat_model,
            multimodal_endpoint=chat_endpoint,
            multimodal_model_name=chat_model,
            generation_config=generation_config,
            text_max_tokens=text_max_tokens,
            max_images=0,
            use_multimodal=False,
            hybrid_top_k=hybrid_top_k,
            rerank_endpoint=rerank_endpoint,
            rerank_model=rerank_model,
            retrieval_mode=retrieval_mode,
            rerank_enabled=rerank_enabled,
            vllm_api_key=vllm_api_key,
            non_thinking_generation_config=non_thinking_generation_config,
            text_system_prompt=system_prompt,
            text_enable_thinking=enable_thinking,
        ).answer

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
    return query_with_multimodal_trace(
        index=index,
        question=question,
        retrieval_top_k=retrieval_top_k,
        chat_endpoint=chat_endpoint,
        chat_model=chat_model,
        multimodal_endpoint=multimodal_endpoint,
        multimodal_model_name=multimodal_model_name,
        generation_config=generation_config,
        text_max_tokens=text_max_tokens,
        max_images=max_images,
        use_multimodal=use_multimodal,
        hybrid_top_k=hybrid_top_k,
        rerank_endpoint=rerank_endpoint,
        rerank_model=rerank_model,
        retrieval_mode=retrieval_mode,
        rerank_enabled=rerank_enabled,
        vllm_api_key=vllm_api_key,
        non_thinking_generation_config=non_thinking_generation_config,
        route_override=route_override,
    ).answer


def query_with_multimodal_trace(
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
    generate_answer: bool = True,
    route_latency_ms: float = 0.0,
    index_load_latency_ms: float = 0.0,
    configuration: Optional[Dict[str, Any]] = None,
    text_system_prompt: Optional[str] = None,
    text_enable_thinking: bool = True,
) -> RAGResult:
    """Run the exact production path once and return its serializable trace."""
    total_started = perf_counter()
    trace = RAGTrace(
        query=question,
        retrieval_mode=retrieval_mode,
        route_latency_ms=route_latency_ms,
        index_load_latency_ms=index_load_latency_ms,
        configuration=dict(configuration or {}),
    )
    external_route_latency_ms = route_latency_ms if route_override is not None else 0.0

    def finish(answer: str, answer_mode: str) -> RAGResult:
        trace.answer = answer
        trace.answer_mode = answer_mode
        trace.total_latency_ms = (
            external_route_latency_ms
            + trace.index_load_latency_ms
            + (perf_counter() - total_started) * 1000
        )
        return RAGResult(answer=answer, trace=trace)

    if route_override is None:
        route_started = perf_counter()
        route = classify_query_route(
            question=question,
            chat_endpoint=chat_endpoint,
            chat_model=chat_model,
            vllm_api_key=vllm_api_key,
        )
        trace.route_latency_ms = (perf_counter() - route_started) * 1000
    else:
        route = route_override
    trace.route = route
    if route not in {"DIRECT", "RETRIEVE"}:
        raise ValueError("route_override must be DIRECT or RETRIEVE.")
    if route == "DIRECT":
        if generate_answer:
            generation_started = perf_counter()
            answer = _request_direct_answer(
                question,
                chat_endpoint,
                chat_model,
                non_thinking_generation_config or generation_config,
                text_max_tokens,
                vllm_api_key,
                trace=trace,
            )
            trace.generation_latency_ms = (perf_counter() - generation_started) * 1000
            answer_mode = "direct"
        else:
            answer = ""
            answer_mode = "routing_only"
        return finish(answer, answer_mode)

    if index is None:
        raise ValueError("A loaded index is required for RETRIEVE queries.")
    retrieval_run = retrieve_and_rerank_with_trace(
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
    nodes = retrieval_run.nodes
    trace.candidates = retrieval_run.candidates
    trace.selected_nodes = retrieval_run.selected
    trace.retrieval_latency_ms = retrieval_run.retrieval_latency_ms
    trace.rerank_latency_ms = retrieval_run.rerank_latency_ms
    trace.rerank_attempted = retrieval_run.rerank_attempted
    trace.rerank_fallback = retrieval_run.rerank_fallback
    trace.errors.extend(retrieval_run.errors)
    if not nodes:
        log_message("WARN", "No evidence was retrieved for the technical query.")
        answer = NO_EVIDENCE_RESPONSE if generate_answer else ""
        return finish(answer, "no_evidence")

    result_label = "selected" if rerank_enabled else retrieval_mode
    log_message(
        "INFO",
        f"Using {len(nodes)} {result_label} node(s) for answer synthesis.",
    )
    text_context, image_paths, context_blocks = _collect_evidence_with_trace(
        nodes, result_label, max_images
    )
    trace.context_blocks = context_blocks
    trace.image_paths = image_paths

    if not generate_answer:
        return finish("", "retrieval_only")

    def request_text_fallback() -> str:
        generation_started = perf_counter()
        response = _request_text_answer(
            question=question,
            chat_endpoint=chat_endpoint,
            chat_model=chat_model,
            generation_config=(
                generation_config
                if text_enable_thinking
                else non_thinking_generation_config or generation_config
            ),
            text_max_tokens=text_max_tokens,
            text_context=text_context,
            system_prompt=text_system_prompt,
            enable_thinking=text_enable_thinking,
            vllm_api_key=vllm_api_key,
            trace=trace,
        )
        trace.generation_latency_ms += (perf_counter() - generation_started) * 1000
        return response

    if not image_paths or not use_multimodal:
        log_message("INFO", "Using text-only answer path.")
        answer = request_text_fallback()
        return finish(answer, "text")

    log_message(
        "INFO",
        f"Using multimodal answer path with {len(image_paths)} image(s).",
    )
    trace.multimodal_attempted = True
    encoded_image_paths, image_urls = _encode_images(image_paths)
    trace.image_paths = encoded_image_paths
    if not image_urls:
        log_message(
            "WARN",
            "No images encoded successfully; falling back to text-only LLM.",
        )
        trace.multimodal_fallback = True
        trace.errors.append("No selected image could be encoded.")
        answer = request_text_fallback()
        return finish(answer, "text_fallback")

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
    multimodal_started = perf_counter()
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
            answer = _response_text(response, "Multimodal", trace)
            trace.generation_latency_ms = (perf_counter() - multimodal_started) * 1000
            return finish(answer, "multimodal")
        error = (
            f"Multimodal HTTP {response.status_code}: "
            f"{preview_text(response.text, 240)}"
        )
        trace.errors.append(error)
        log_message(
            "WARN",
            f"Multimodal request failed: {preview_text(response.text, 240)}",
        )
    except Exception as exc:
        trace.errors.append(f"Multimodal {type(exc).__name__}: {exc}")
        log_message("WARN", f"Multimodal request error: {exc}")
    trace.generation_latency_ms = (perf_counter() - multimodal_started) * 1000
    trace.multimodal_fallback = True
    answer = request_text_fallback()
    return finish(answer, "text_fallback")
