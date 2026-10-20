"""OpenAI-compatible Chat Completions client with local-server support."""

from __future__ import annotations

import base64
import json
import random
import ssl
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib import error, request


class LLMError(RuntimeError):
    """Base error for model transport or response failures."""


class LLMHTTPError(LLMError):
    """HTTP error carrying a status code for fallback decisions."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


class LLMJSONError(LLMError):
    """The transport succeeded but the assistant did not return parseable JSON."""

    def __init__(self, raw_text: str, message: str) -> None:
        super().__init__(message)
        self.raw_text = raw_text


def normalize_chat_endpoint(base_url: str) -> str:
    value = base_url.strip().rstrip("/")
    if not value:
        raise ValueError("base_url cannot be empty")
    if value.endswith("/chat/completions"):
        return value
    if value.endswith("/v1"):
        return value + "/chat/completions"
    return value + "/v1/chat/completions"


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object even when a model wrapped it in prose or a code fence."""

    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        result = json.loads(stripped)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise LLMError("Model response does not contain a JSON object")


@dataclass(frozen=True)
class ClientConfig:
    base_url: str
    api_key: str
    model: str
    timeout: float = 120.0
    retries: int = 3
    retry_base_delay: float = 1.0
    response_format: str = "auto"
    max_tokens: int = 8192
    temperature: float = 0.1


@dataclass(frozen=True)
class RequestSettings:
    """Request parameters that affect model output and checkpoint reuse."""

    model: str
    service: str
    temperature: float
    max_tokens: int
    response_format: str


class OpenAICompatibleClient:
    """Minimal dependency-free client for hosted or local OpenAI-style APIs."""

    def __init__(self, config: ClientConfig) -> None:
        self.config = config
        self.endpoint = normalize_chat_endpoint(config.base_url)

    def describe_image(self, image_path: Path, mime_type: str, system: str, prompt: str) -> str:
        encoded = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                    },
                ],
            },
        ]
        return self.complete(messages)

    def complete_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        modes = [self.config.response_format]
        if self.config.response_format == "auto":
            modes = ["json_schema", "json_object", "none"]
        last_error: Exception | None = None
        for mode in modes:
            try:
                text = self.complete(messages, schema=schema, response_format=mode)
                try:
                    return extract_json_object(text), text
                except LLMError as exc:
                    raise LLMJSONError(text, str(exc)) from exc
            except LLMHTTPError as exc:
                last_error = exc
                if self.config.response_format != "auto" or exc.status not in {400, 404, 422}:
                    raise
        if last_error:
            raise last_error
        raise LLMError("No response format was attempted")

    def complete(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any] | None = None,
        response_format: str = "none",
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if response_format == "json_schema" and schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "qalist_case",
                    "strict": True,
                    "schema": schema,
                },
            }
        elif response_format == "json_object":
            payload["response_format"] = {"type": "json_object"}
        response = self._post(payload)
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected Chat Completions response: {response}") from exc
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") in {"text", "output_text"}
            ]
            return "\n".join(parts).strip()
        raise LLMError("Model returned non-text message content")

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        transient = {408, 409, 425, 429, 500, 502, 503, 504}
        for attempt in range(self.config.retries + 1):
            req = request.Request(self.endpoint, data=body, headers=headers, method="POST")
            try:
                with request.urlopen(req, timeout=self.config.timeout, context=ssl.create_default_context()) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    if not isinstance(data, dict):
                        raise LLMError("API returned a non-object JSON response")
                    return data
            except error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:4000]
                if exc.code not in transient or attempt >= self.config.retries:
                    raise LLMHTTPError(exc.code, detail) from exc
            except (error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt >= self.config.retries:
                    raise LLMError(f"Model request failed: {exc}") from exc
            delay = self.config.retry_base_delay * (2**attempt)
            time.sleep(delay + random.uniform(0, min(0.25, delay / 4)))
        raise LLMError("Model request exhausted retries")


def effective_request_settings(
    client: object, fallback: RequestSettings
) -> RequestSettings:
    """Use the actual HTTP client's settings; custom clients supply their own fallback."""

    if isinstance(client, OpenAICompatibleClient):
        return RequestSettings(
            model=client.config.model,
            service=client.endpoint,
            temperature=client.config.temperature,
            max_tokens=client.config.max_tokens,
            response_format=client.config.response_format,
        )
    return fallback
