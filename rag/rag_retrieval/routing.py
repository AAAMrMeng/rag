"""Technical-query routing for the retrieval pipeline."""

from rag_common import (
    api_headers,
    api_url,
    configured_timeout,
    log_message,
    post_json,
    preview_text,
)
from rag_common.defaults import DEFAULT_ROUTING_TIMEOUT

from .constants import QUERY_ROUTER_SYSTEM_PROMPT


def classify_query_route(
    question: str,
    chat_endpoint: str,
    chat_model: str,
    vllm_api_key: str = "EMPTY",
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
        response = post_json(
            api_url(chat_endpoint, "chat/completions"),
            payload,
            api_headers(vllm_api_key),
            read_timeout=configured_timeout(
                "RAG_ROUTING_TIMEOUT", DEFAULT_ROUTING_TIMEOUT
            ),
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
        log_message("WARN", f"Query routing failed; defaulting to RETRIEVE: {exc}")
    return "RETRIEVE"
