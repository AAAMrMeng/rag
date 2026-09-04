"""Configuration loading for the Feishu long-connection bot."""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PACKAGE_DIR / "config.toml"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value, got {value!r}.")


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return default if value is None else int(value)


def _toml_bool(section: Mapping[str, Any], key: str, default: bool) -> bool:
    value = section.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"[feishu].{key} must be a TOML boolean.")
    return value


def _string_value(
    section: Mapping[str, Any],
    key: str,
    env_name: str,
    default: str = "",
) -> str:
    env_value = os.getenv(env_name)
    if env_value is not None:
        return env_value.strip()
    value = section.get(key, default)
    return str(value).strip()


@dataclass(frozen=True)
class FeishuAppConfig:
    """Validated Feishu application and message-policy configuration."""

    app_id: str
    app_secret: str
    bot_name: str = ""
    base_url: str = "https://open.feishu.cn"
    require_mention: bool = True
    debug_full_message: bool = False
    reply_chunk_size: int = 3500
    dedup_ttl_seconds: int = 600
    max_concurrent_requests: int = 2
    send_retries: int = 3

    def validate(self) -> None:
        if not self.app_id:
            raise ValueError(
                "Missing Feishu app_id in config.toml or FEISHU_APP_ID."
            )
        if not self.app_secret:
            raise ValueError(
                "Missing Feishu app_secret in config.toml or FEISHU_APP_SECRET."
            )
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("Feishu base_url must be an HTTP(S) URL.")
        if self.reply_chunk_size <= 0:
            raise ValueError("reply_chunk_size must be greater than zero.")
        if self.dedup_ttl_seconds <= 0:
            raise ValueError("dedup_ttl_seconds must be greater than zero.")
        if self.require_mention and not self.bot_name:
            raise ValueError("bot_name is required when require_mention is true.")
        if self.max_concurrent_requests <= 0:
            raise ValueError("max_concurrent_requests must be greater than zero.")
        if self.send_retries <= 0:
            raise ValueError("send_retries must be greater than zero.")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> FeishuAppConfig:
    """Load TOML configuration, with environment variables taking precedence."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Feishu config file not found: {config_path}. "
            "Copy config.example.toml to config.toml first."
        )
    with config_path.open("rb") as file:
        payload = tomllib.load(file)
    section = payload.get("feishu")
    if not isinstance(section, dict):
        raise ValueError(f"Missing [feishu] table in {config_path}.")

    config = FeishuAppConfig(
        app_id=_string_value(section, "app_id", "FEISHU_APP_ID"),
        app_secret=_string_value(section, "app_secret", "FEISHU_APP_SECRET"),
        bot_name=_string_value(section, "bot_name", "FEISHU_BOT_NAME"),
        base_url=_string_value(
            section,
            "base_url",
            "FEISHU_BASE_URL",
            "https://open.feishu.cn",
        ),
        require_mention=_env_bool(
            "FEISHU_REQUIRE_MENTION",
            _toml_bool(section, "require_mention", True),
        ),
        debug_full_message=_env_bool(
            "FEISHU_DEBUG_FULL_MESSAGE",
            _toml_bool(section, "debug_full_message", False),
        ),
        reply_chunk_size=_env_int(
            "FEISHU_REPLY_CHUNK_SIZE",
            int(section.get("reply_chunk_size", 3500)),
        ),
        dedup_ttl_seconds=_env_int(
            "FEISHU_DEDUP_TTL_SECONDS",
            int(section.get("dedup_ttl_seconds", 600)),
        ),
        max_concurrent_requests=_env_int(
            "FEISHU_MAX_CONCURRENT_REQUESTS",
            int(section.get("max_concurrent_requests", 2)),
        ),
        send_retries=_env_int(
            "FEISHU_SEND_RETRIES",
            int(section.get("send_retries", 3)),
        ),
    )
    config.validate()
    return config
