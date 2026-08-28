"""Startup validation for Feishu credentials and local RAG services."""

from pathlib import Path
from typing import Dict

import requests

from rag_runtime import ServiceConfig

from .config import FeishuAppConfig

SUPPORTED_RETRIEVAL_MODES = {"dense", "sparse", "hybrid"}


def import_channel_class():
    """Load the high-level channel from either supported official package."""
    try:
        from lark_channel import FeishuChannel  # type: ignore

        return FeishuChannel
    except ImportError:
        try:
            from lark_oapi.channel import FeishuChannel  # type: ignore

            return FeishuChannel
        except ImportError as exc:
            raise RuntimeError(
                "Missing Feishu channel SDK. Install dependencies with: "
                "`python -m pip install -r feishu_longconn_bot/requirements.txt`."
            ) from exc


def get_served_models(endpoint: str) -> set[str]:
    """Return model identifiers advertised by an OpenAI-compatible service."""
    response = requests.get(
        f"{endpoint.rstrip('/')}/models",
        timeout=(3, 10),
    )
    response.raise_for_status()
    payload = response.json()
    return {
        item["id"]
        for item in payload.get("data", [])
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }


def check_feishu_credentials(config: FeishuAppConfig) -> None:
    """Verify that Feishu accepts the configured application credentials."""
    response = requests.post(
        f"{config.base_url.rstrip('/')}/open-apis/auth/v3/tenant_access_token/internal",
        json={"app_id": config.app_id, "app_secret": config.app_secret},
        timeout=(3, 10),
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") not in (0, None) or not payload.get(
        "tenant_access_token"
    ):
        raise RuntimeError(
            "Feishu rejected the configured app_id/app_secret: "
            f"code={payload.get('code')!r} msg={payload.get('msg')!r}"
        )
    print("[feishu-longconn][check] Feishu application credentials OK")


def run_rag_preflight(config: ServiceConfig) -> None:
    """Fail early when local RAG services or configuration are inconsistent."""
    if config.retrieval_mode not in SUPPORTED_RETRIEVAL_MODES:
        raise ValueError(
            f"RAG_RETRIEVAL_MODE must be one of "
            f"{sorted(SUPPORTED_RETRIEVAL_MODES)}, got {config.retrieval_mode!r}."
        )
    if config.retrieval_top_k <= 0 or config.hybrid_top_k <= 0:
        raise ValueError("RAG top-k values must be greater than zero.")
    if not Path(config.db_path).exists():
        raise FileNotFoundError(f"Milvus database does not exist: {config.db_path}")
    if not Path(config.embedding_tokenizer).exists():
        raise FileNotFoundError(
            f"Embedding tokenizer path does not exist: {config.embedding_tokenizer}"
        )

    checks = [
        ("embedding", config.embedding_endpoint, config.embedding_model),
        ("chat", config.chat_endpoint, config.chat_model),
        (
            "multimodal",
            config.multimodal_endpoint,
            config.multimodal_model_name,
        ),
    ]
    if config.rerank_enabled:
        checks.append(("reranker", config.rerank_endpoint, config.rerank_model))

    model_cache: Dict[str, set[str]] = {}
    for service_name, endpoint, expected_model in checks:
        if endpoint not in model_cache:
            model_cache[endpoint] = get_served_models(endpoint)
        served_models = model_cache[endpoint]
        if expected_model not in served_models:
            raise RuntimeError(
                f"{service_name} service at {endpoint} does not serve "
                f"{expected_model!r}; available models: {sorted(served_models)}"
            )
        print(
            f"[feishu-longconn][check] {service_name}: "
            f"endpoint={endpoint} model={expected_model} OK"
        )
