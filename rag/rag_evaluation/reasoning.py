"""Provider-aware reasoning controls for OpenAI-compatible evaluator LLMs."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any, Mapping

REASONING_PROFILES = (
    "passthrough",
    "openai",
    "dashscope",
    "volcengine",
    "deepseek",
    "custom",
)
REASONING_MODES = (
    "default",
    "off",
    "on",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

_GRADED_MODES = frozenset(("minimal", "low", "medium", "high", "xhigh", "max"))
_RESERVED_REQUEST_KEYS = frozenset(
    (
        "messages",
        "model",
        "response_model",
        "response_format",
        "stream",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "extra_body",
    )
)
_SENSITIVE_KEYS = frozenset(
    (
        "api_key",
        "apikey",
        "authorization",
        "password",
        "secret",
        "access_token",
        "bearer_token",
    )
)


class ReasoningConfigurationError(ValueError):
    """Raised when a reasoning policy cannot be represented by its profile."""


@dataclass(frozen=True)
class ReasoningResolution:
    """Validated request settings resolved from a provider profile."""

    profile: str
    mode: str
    thinking_budget: int | None
    request_patch: dict[str, Any]
    extra_body_keys: frozenset[str]

    def factory_options(self) -> dict[str, Any]:
        if not self.request_patch:
            return {}
        patch = copy.deepcopy(self.request_patch)
        direct = {
            key: value for key, value in patch.items() if key not in self.extra_body_keys
        }
        extra_body = {
            key: value for key, value in patch.items() if key in self.extra_body_keys
        }
        if extra_body:
            direct["extra_body"] = extra_body
        return direct

    def public_dict(self) -> dict[str, Any]:
        return {
            "reasoning_profile": self.profile,
            "reasoning_mode": self.mode,
            "thinking_budget": self.thinking_budget,
            "resolved_request_patch": copy.deepcopy(self.request_patch),
        }


def _validate_custom_body(value: Mapping[str, Any] | None) -> dict[str, Any]:
    body = dict(value or {})
    non_string_keys = [key for key in body if not isinstance(key, str)]
    if non_string_keys:
        raise ReasoningConfigurationError(
            "--ragas-llm-extra-body keys must be strings"
        )
    try:
        json.dumps(body, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ReasoningConfigurationError(
            "--ragas-llm-extra-body must contain a JSON-serializable object"
        ) from exc

    reserved = sorted(_RESERVED_REQUEST_KEYS.intersection(body))
    if reserved:
        raise ReasoningConfigurationError(
            "--ragas-llm-extra-body cannot override evaluator-owned field(s): "
            + ", ".join(reserved)
        )

    def find_sensitive(item: Any, path: str = "") -> list[str]:
        matches: list[str] = []
        if isinstance(item, Mapping):
            for key, child in item.items():
                key_text = str(key)
                child_path = f"{path}.{key_text}" if path else key_text
                if key_text.lower() in _SENSITIVE_KEYS:
                    matches.append(child_path)
                matches.extend(find_sensitive(child, child_path))
        elif isinstance(item, list):
            for index, child in enumerate(item):
                matches.extend(find_sensitive(child, f"{path}[{index}]"))
        return matches

    sensitive = find_sensitive(body)
    if sensitive:
        raise ReasoningConfigurationError(
            "--ragas-llm-extra-body must not contain credentials because the resolved "
            "request policy is saved in the run manifest: " + ", ".join(sensitive)
        )
    return copy.deepcopy(body)


def resolve_reasoning_policy(
    *,
    profile: str,
    mode: str,
    thinking_budget: int | None = None,
    extra_body: Mapping[str, Any] | None = None,
) -> ReasoningResolution:
    """Resolve normalized reasoning controls into final request body fields."""
    if profile not in REASONING_PROFILES:
        raise ReasoningConfigurationError(
            f"unknown reasoning profile {profile!r}; choose from {REASONING_PROFILES}"
        )
    if mode not in REASONING_MODES:
        raise ReasoningConfigurationError(
            f"unknown reasoning mode {mode!r}; choose from {REASONING_MODES}"
        )
    if (
        thinking_budget is not None
        and (
            isinstance(thinking_budget, bool)
            or not isinstance(thinking_budget, int)
            or thinking_budget <= 0
        )
    ):
        raise ReasoningConfigurationError("Ragas thinking budget must be positive")

    custom_body = _validate_custom_body(extra_body)
    if profile != "custom" and custom_body:
        raise ReasoningConfigurationError(
            "--ragas-llm-extra-body is only valid with --ragas-llm-profile custom"
        )

    patch: dict[str, Any]
    extra_body_keys: frozenset[str] = frozenset()

    if profile == "passthrough":
        if mode != "default" or thinking_budget is not None:
            raise ReasoningConfigurationError(
                "the passthrough profile only supports reasoning mode 'default' and no "
                "thinking budget"
            )
        patch = {}
    elif profile == "openai":
        if thinking_budget is not None:
            raise ReasoningConfigurationError(
                "the openai profile does not support an exact thinking budget"
            )
        if mode == "default":
            patch = {}
        elif mode == "off":
            patch = {"reasoning_effort": "none"}
        elif mode in _GRADED_MODES - {"max"}:
            patch = {"reasoning_effort": mode}
        else:
            raise ReasoningConfigurationError(
                f"the openai profile cannot represent reasoning mode {mode!r}"
            )
    elif profile == "dashscope":
        if mode == "default":
            if thinking_budget is not None:
                raise ReasoningConfigurationError(
                    "dashscope thinking budget requires reasoning mode 'on'"
                )
            patch = {}
        elif mode == "off":
            if thinking_budget is not None:
                raise ReasoningConfigurationError(
                    "thinking budget cannot be combined with reasoning mode 'off'"
                )
            patch = {"enable_thinking": False}
        elif mode == "on":
            patch = {"enable_thinking": True}
            if thinking_budget is not None:
                patch["thinking_budget"] = thinking_budget
        elif mode in _GRADED_MODES:
            if thinking_budget is not None:
                raise ReasoningConfigurationError(
                    "dashscope reasoning_effort and thinking_budget cannot be combined; "
                    "choose one control"
                )
            patch = {"reasoning_effort": mode}
        else:  # pragma: no cover - guarded by REASONING_MODES.
            raise ReasoningConfigurationError(
                f"the dashscope profile cannot represent reasoning mode {mode!r}"
            )
        extra_body_keys = frozenset(patch)
    elif profile == "volcengine":
        if thinking_budget is not None:
            raise ReasoningConfigurationError(
                "the volcengine chat-completions profile does not support an exact "
                "thinking budget"
            )
        if mode == "default":
            patch = {}
        elif mode in ("off", "on"):
            patch = {
                "thinking": {"type": "disabled" if mode == "off" else "enabled"}
            }
        else:
            raise ReasoningConfigurationError(
                "the volcengine chat-completions profile supports only default, off, "
                "and on"
            )
        extra_body_keys = frozenset(patch)
    elif profile == "deepseek":
        if thinking_budget is not None:
            raise ReasoningConfigurationError(
                "the deepseek official Chat Completions API does not support an exact "
                "thinking budget"
            )
        if mode == "default":
            patch = {}
        elif mode in ("off", "on"):
            patch = {
                "thinking": {"type": "disabled" if mode == "off" else "enabled"}
            }
        elif mode in ("low", "high", "max"):
            patch = {
                "thinking": {"type": "enabled"},
                "reasoning_effort": mode,
            }
        else:
            raise ReasoningConfigurationError(
                "the deepseek official Chat Completions profile supports only default, "
                "off, on, low, high, and max"
            )
        extra_body_keys = frozenset(("thinking",)) if patch else frozenset()
    else:
        if thinking_budget is not None:
            raise ReasoningConfigurationError(
                "the custom profile requires provider-specific budgets inside "
                "--ragas-llm-extra-body"
            )
        if not custom_body:
            raise ReasoningConfigurationError(
                "the custom profile requires a non-empty --ragas-llm-extra-body object"
            )
        patch = custom_body
        extra_body_keys = frozenset(patch)

    return ReasoningResolution(
        profile=profile,
        mode=mode,
        thinking_budget=thinking_budget,
        request_patch=patch,
        extra_body_keys=extra_body_keys,
    )
