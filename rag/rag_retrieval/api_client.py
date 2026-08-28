"""Small helpers for OpenAI-compatible HTTP services."""

from typing import Dict


def api_url(base_url: str, path: str) -> str:
    """Join an API base URL and endpoint path without duplicate slashes."""
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def api_headers(api_key: str) -> Dict[str, str]:
    """Build authentication headers for vLLM-compatible APIs."""
    normalized_key = api_key.strip()
    if not normalized_key:
        return {}
    return {"Authorization": f"Bearer {normalized_key}"}
