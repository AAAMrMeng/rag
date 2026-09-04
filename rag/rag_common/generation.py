"""Shared generation-request configuration."""

import math
from typing import Any, Dict, Optional


def validate_generation_config(config: Dict[str, Any]) -> None:
    """Validate sampling values before sending them to a model service."""
    top_k = config.get("top_k")
    top_p = config.get("top_p")
    temperature = config.get("temperature")
    presence_penalty = config.get("presence_penalty")
    repetition_penalty = config.get("repetition_penalty")
    thinking_budget = config.get("thinking_token_budget")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")
    if not isinstance(top_p, (int, float)) or not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be finite and in the interval (0, 1].")
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative.")
    if (
        not isinstance(presence_penalty, (int, float))
        or not math.isfinite(presence_penalty)
        or not -2 <= presence_penalty <= 2
    ):
        raise ValueError("presence_penalty must be finite and in [-2, 2].")
    if (
        not isinstance(repetition_penalty, (int, float))
        or not math.isfinite(repetition_penalty)
        or repetition_penalty <= 0
    ):
        raise ValueError("repetition_penalty must be finite and greater than zero.")
    if thinking_budget is not None and (
        not isinstance(thinking_budget, int)
        or isinstance(thinking_budget, bool)
        or thinking_budget < 0
    ):
        raise ValueError("thinking_token_budget must be a non-negative integer.")


def build_generation_config(
    top_k: int,
    top_p: float,
    temperature: float,
    thinking_token_budget: Optional[int] = 1024,
    presence_penalty: float = 1.5,
    repetition_penalty: float = 1.0,
) -> Dict[str, Any]:
    """Build shared sampling config for all model calls."""
    config = {
        "top_k": top_k,
        "top_p": top_p,
        "temperature": temperature,
        "presence_penalty": presence_penalty,
        "repetition_penalty": repetition_penalty,
    }
    if thinking_token_budget is not None and thinking_token_budget > 0:
        config["thinking_token_budget"] = thinking_token_budget
    validate_generation_config(config)
    return config


def apply_generation_config(
    payload: Dict[str, Any],
    generation_config: Dict[str, Any],
    include_thinking_budget: bool = True,
) -> Dict[str, Any]:
    """Attach shared sampling config to an OpenAI-compatible request payload."""
    validate_generation_config(generation_config)
    config_update = dict(generation_config)
    if not include_thinking_budget:
        config_update.pop("thinking_token_budget", None)
    payload.update(config_update)
    return payload
