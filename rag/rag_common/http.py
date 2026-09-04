"""Reliable HTTP helpers for local OpenAI-compatible model services."""

import time
import os
from typing import Any, Mapping

import requests

from .defaults import DEFAULT_CONNECT_TIMEOUT, DEFAULT_HTTP_RETRIES

RETRYABLE_STATUS_CODES = {429, 502, 503, 504}


def configured_timeout(name: str, default: float) -> float:
    """Read a positive timeout from the environment at request time."""
    value = os.getenv(name)
    try:
        timeout = default if value is None else float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if timeout <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return timeout


def post_json(
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    *,
    read_timeout: float,
    retries: int | None = None,
) -> requests.Response:
    """POST JSON with finite timeouts and bounded transient-error retries."""
    if read_timeout <= 0:
        raise ValueError("read_timeout must be greater than zero.")
    if retries is None:
        retry_value = os.getenv("RAG_HTTP_RETRIES")
        try:
            retries = (
                DEFAULT_HTTP_RETRIES if retry_value is None else int(retry_value)
            )
        except ValueError as exc:
            raise ValueError("RAG_HTTP_RETRIES must be an integer.") from exc
    if retries <= 0:
        raise ValueError("retries must be greater than zero.")

    response: requests.Response | None = None
    for attempt in range(retries):
        try:
            response = requests.post(
                url,
                json=dict(payload),
                headers=dict(headers),
                timeout=(
                    configured_timeout(
                        "RAG_CONNECT_TIMEOUT", DEFAULT_CONNECT_TIMEOUT
                    ),
                    read_timeout,
                ),
            )
            if response.status_code not in RETRYABLE_STATUS_CODES:
                return response
            if attempt < retries - 1:
                response.close()
        except (requests.Timeout, requests.ConnectionError):
            if attempt == retries - 1:
                raise
        if attempt < retries - 1:
            time.sleep(min(2**attempt, 4))

    if response is None:
        raise RuntimeError("HTTP request ended without a response.")
    return response
