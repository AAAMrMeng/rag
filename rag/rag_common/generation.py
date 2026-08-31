"""Shared generation-request configuration."""

from typing import Any, Dict, Optional


def build_generation_config(
    top_k: int,
    top_p: float,
    temperature: float,
    thinking_token_budget: Optional[int] = 1024,
) -> Dict[str, Any]:
    """Build shared sampling config for all model calls."""
    config = {
        "top_k": top_k,
        "top_p": top_p,
        "temperature": temperature,
    }
    if thinking_token_budget is not None and thinking_token_budget > 0:
        config["thinking_token_budget"] = thinking_token_budget
    return config


def apply_generation_config(
    payload: Dict[str, Any],
    generation_config: Dict[str, Any],
    include_thinking_budget: bool = True,
) -> Dict[str, Any]:
    """Attach shared sampling config to an OpenAI-compatible request payload."""
    config_update = dict(generation_config)
    if not include_thinking_budget:
        config_update.pop("thinking_token_budget", None)
    payload.update(config_update)
    return payload
