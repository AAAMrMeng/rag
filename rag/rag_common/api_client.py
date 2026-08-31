"""Shared helpers for OpenAI-compatible HTTP APIs."""

import json
from typing import Any, Dict

from .console import preview_text


def api_url(base_url: str, path: str) -> str:
    """Join an API base URL and endpoint path without duplicate slashes."""
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def api_headers(api_key: str) -> Dict[str, str]:
    """Build authentication headers for OpenAI-compatible APIs."""
    normalized_key = api_key.strip()
    if not normalized_key:
        return {}
    return {"Authorization": f"Bearer {normalized_key}"}


def chat_response_text(data: Any, response_label: str) -> str:
    """Extract non-empty text from an OpenAI-compatible chat response."""
    choices = data.get("choices") if isinstance(data, dict) else None
    if (
        not isinstance(choices, list)
        or not choices
        or not isinstance(choices[0], dict)
    ):
        raise ValueError(
            f"{response_label} response missing choices: "
            f"{preview_text(json.dumps(data, ensure_ascii=False), 240)}"
        )

    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        message = {}
    content = message.get("content")
    if isinstance(content, str):
        content = content.strip()
        if content:
            return content
    elif isinstance(content, list):
        text_parts = [
            item["text"].strip()
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        ]
        if text_parts:
            return "\n".join(text_parts)

    finish_reason = choices[0].get("finish_reason")
    refusal = message.get("refusal")
    reasoning = message.get("reasoning_content")
    raise ValueError(
        f"{response_label} response contained no usable text. "
        f"finish_reason={finish_reason!r}, refusal={refusal!r}, "
        f"reasoning_present={bool(reasoning)}, "
        f"response={preview_text(json.dumps(data, ensure_ascii=False), 240)}"
    )
