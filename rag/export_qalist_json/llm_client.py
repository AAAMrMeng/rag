"""OpenAI-compatible Chat Completions client with local-server support."""

from __future__ import annotations

import base64
import json
import logging
import random
import ssl
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib import error, request

LOGGER = logging.getLogger(__name__)

_USAGE_LOG_ROOT = Path(__file__).resolve().parents[2] / "model_usage_logs"
DEFAULT_CLEANING_USAGE_LOG = _USAGE_LOG_ROOT / "cleaning" / "requests.jsonl"
DEFAULT_EVALUATION_USAGE_LOG = _USAGE_LOG_ROOT / "evaluation" / "requests.jsonl"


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


_usage_context: ContextVar[dict[str, str]] = ContextVar("qalist_usage_context", default={})


@contextmanager
def usage_context(**labels: str) -> Iterator[None]:
    """Attach case/stage labels to requests without changing model-client interfaces."""

    token = _usage_context.set({**_usage_context.get(), **labels})
    try:
        yield
    finally:
        _usage_context.reset(token)


def _token_count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


class UsageRecorder:
    """Append one JSONL record per HTTP attempt, including unsuccessful attempts."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.run_id = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._write_failures = 0

    def prepare(self) -> None:
        """Check log writability before sending a model request."""

        with self._lock:
            if self._write_failures:
                raise OSError(f"模型用量日志此前写入失败，停止后续模型请求：{self.path}")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8"):
                pass

    @property
    def write_failures(self) -> int:
        with self._lock:
            return self._write_failures

    def note_write_failure(self) -> None:
        with self._lock:
            self._write_failures += 1

    def record(
        self,
        *,
        client_role: str,
        model: str,
        call_id: str,
        request_attempt: int,
        response_format: str,
        status: str,
        usage: Any = None,
        response_id: Any = None,
        finish_reason: Any = None,
        http_status: int | None = None,
        error_type: str | None = None,
    ) -> None:
        raw_usage = usage if isinstance(usage, dict) else None
        details = raw_usage.get("completion_tokens_details") if raw_usage else None
        details = details if isinstance(details, dict) else {}
        output_tokens = _token_count(raw_usage.get("completion_tokens")) if raw_usage else None
        reasoning_tokens = _token_count(details.get("reasoning_tokens"))
        text_tokens = _token_count(details.get("text_tokens"))
        non_reasoning_tokens = (
            output_tokens - reasoning_tokens
            if output_tokens is not None
            and reasoning_tokens is not None
            and reasoning_tokens <= output_tokens
            else None
        )
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "call_id": call_id,
            "request_attempt": request_attempt,
            "case_uid": _usage_context.get().get("case_uid"),
            "stage": _usage_context.get().get("stage"),
            "client_role": client_role,
            "model": model,
            "response_format": response_format,
            "status": status,
            "http_status": http_status,
            "error_type": error_type,
            "response_id": response_id if isinstance(response_id, str) else None,
            "finish_reason": finish_reason if isinstance(finish_reason, str) else None,
            "input_tokens": _token_count(raw_usage.get("prompt_tokens")) if raw_usage else None,
            "output_tokens": output_tokens,
            "total_tokens": _token_count(raw_usage.get("total_tokens")) if raw_usage else None,
            "reasoning_tokens": reasoning_tokens,
            "output_text_tokens": text_tokens,
            "output_non_reasoning_tokens": non_reasoning_tokens,
            "raw_usage": raw_usage,
        }
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)
            self._records.append(record)

    def summary(self) -> dict[str, Any]:
        """Summarize this process's requests; absent provider fields stay unknown."""

        with self._lock:
            records = list(self._records)
        stages: dict[str, dict[str, Any]] = {}
        fields = (
            "input_tokens", "output_tokens", "total_tokens", "reasoning_tokens",
            "output_text_tokens", "output_non_reasoning_tokens",
        )
        for record in records:
            for name in ("total", record["stage"] or "unlabeled"):
                group = stages.setdefault(name, {"requests": 0, "successful": 0})
                group["requests"] += 1
                group["successful"] += record["status"] == "success"
                for field in fields:
                    group.setdefault(field, 0)
                    group.setdefault(f"{field}_reported_requests", 0)
                    value = record[field]
                    if value is not None:
                        group[field] += value
                        group[f"{field}_reported_requests"] += 1
        return {
            "run_id": self.run_id,
            "write_failures": self.write_failures,
            "stages": stages,
        }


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
    usage_recorder: UsageRecorder | None = None
    usage_client_role: str = "text"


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
        recorder = self.config.usage_recorder
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        transient = {408, 409, 425, 429, 500, 502, 503, 504}
        call_id = uuid.uuid4().hex
        response_format = payload.get("response_format", {}).get("type", "none")
        for attempt in range(self.config.retries + 1):
            if recorder is not None:
                recorder.prepare()
            req = request.Request(self.endpoint, data=body, headers=headers, method="POST")
            status = "request_error"
            usage: Any = None
            response_id: Any = None
            finish_reason: Any = None
            http_status: int | None = None
            error_type: str | None = None
            retry_error: LLMError | None = None
            try:
                with request.urlopen(req, timeout=self.config.timeout, context=ssl.create_default_context()) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    if not isinstance(data, dict):
                        status = "invalid_response"
                        raise LLMError("API returned a non-object JSON response")
                    status = "success"
                    usage = data.get("usage")
                    response_id = data.get("id")
                    choices = data.get("choices")
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        finish_reason = choices[0].get("finish_reason")
                    return data
            except error.HTTPError as exc:
                status = "http_error"
                http_status = exc.code
                error_type = "HTTPError"
                detail = exc.read().decode("utf-8", errors="replace")[:4000]
                if exc.code not in transient or attempt >= self.config.retries:
                    raise LLMHTTPError(exc.code, detail) from exc
                retry_error = LLMHTTPError(exc.code, detail)
            except (error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                error_type = type(exc).__name__
                if attempt >= self.config.retries:
                    raise LLMError(f"Model request failed: {exc}") from exc
                retry_error = LLMError(f"Model request failed: {exc}")
            except Exception as exc:
                error_type = type(exc).__name__
                raise
            finally:
                self._record_usage(
                    call_id, attempt, response_format, status,
                    usage=usage, response_id=response_id, finish_reason=finish_reason,
                    http_status=http_status, error_type=error_type,
                )
            if recorder is not None and recorder.write_failures and retry_error is not None:
                raise retry_error
            delay = self.config.retry_base_delay * (2**attempt)
            time.sleep(delay + random.uniform(0, min(0.25, delay / 4)))
        raise LLMError("Model request exhausted retries")

    def _record_usage(
        self, call_id: str, attempt: int, response_format: str, status: str,
        **kwargs: Any,
    ) -> None:
        recorder = self.config.usage_recorder
        if recorder is not None:
            try:
                recorder.record(
                    client_role=self.config.usage_client_role,
                    model=self.config.model,
                    call_id=call_id,
                    request_attempt=attempt + 1,
                    response_format=response_format,
                    status=status,
                    **kwargs,
                )
            except Exception:  # noqa: BLE001 - telemetry must not mask the model outcome
                recorder.note_write_failure()
                LOGGER.exception("模型用量日志写入失败：%s", recorder.path)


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
