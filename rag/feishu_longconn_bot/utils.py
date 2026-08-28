"""Message normalization and delivery helpers."""

import json
import threading
import time
from typing import Any, Dict, Iterable


def _to_debug_value(
    value: Any,
    depth: int = 0,
    seen: set[int] | None = None,
) -> Any:
    """Convert SDK objects into JSON-safe values without failing on cycles."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if depth >= 10:
        return repr(value)

    if seen is None:
        seen = set()
    value_id = id(value)
    if value_id in seen:
        return "<cycle>"
    seen.add(value_id)
    try:
        if isinstance(value, dict):
            return {
                str(key): _to_debug_value(item, depth + 1, seen)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple, set)):
            return [
                _to_debug_value(item, depth + 1, seen)
                for item in value
            ]

        for method_name in ("model_dump", "to_dict"):
            method = getattr(value, method_name, None)
            if callable(method):
                try:
                    converted = method()
                except Exception:
                    continue
                if converted is not value:
                    return _to_debug_value(converted, depth + 1, seen)

        attributes = getattr(value, "__dict__", None)
        if isinstance(attributes, dict):
            return {
                "__type__": f"{type(value).__module__}.{type(value).__qualname__}",
                **{
                    str(key): _to_debug_value(item, depth + 1, seen)
                    for key, item in attributes.items()
                },
            }
        return repr(value)
    finally:
        seen.discard(value_id)


def format_message_debug(message: Any) -> str:
    """Format the complete inbound SDK message for backend diagnostics."""
    payload = {
        "message_type": f"{type(message).__module__}.{type(message).__qualname__}",
        "message_repr": repr(message),
        "message": _to_debug_value(message),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


def _as_mention_list(mentions: Any) -> list[Any]:
    if not mentions:
        return []
    if isinstance(mentions, (list, tuple, set)):
        return list(mentions)
    return [mentions]


def _mention_field(mention: Any, field: str) -> Any:
    return (
        mention.get(field)
        if isinstance(mention, dict)
        else getattr(mention, field, None)
    )


def _select_bot_mentions(
    mentions: Any,
    bot_name: str = "",
) -> list[Any]:
    """Select only mentions whose displayed name matches the configured bot."""
    normalized_bot_name = bot_name.strip().casefold()
    if not normalized_bot_name:
        return []
    return [
        mention
        for mention in _as_mention_list(mentions)
        if isinstance(_mention_field(mention, "name"), str)
        and _mention_field(mention, "name").strip().casefold()
        == normalized_bot_name
    ]


def strip_bot_mention_keys(
    text: str,
    mentions: Any = None,
    bot_name: str = "",
) -> str:
    """Remove keys belonging to mentions whose name matches the configured bot."""
    for mention in _select_bot_mentions(mentions, bot_name):
        mention_key = _mention_field(mention, "key")
        if isinstance(mention_key, str) and mention_key.strip():
            text = text.replace(mention_key.strip(), " ")
    return " ".join(text.split())


def should_answer_message(message: Any, require_mention: bool = True) -> bool:
    """Answer direct messages and optionally require a bot mention in groups."""
    chat_type = str(getattr(message, "chat_type", "") or "").lower()
    if chat_type == "p2p":
        return True
    if not require_mention:
        return True
    return bool(getattr(message, "mentioned_bot", False))


def get_message_text(message: Any, bot_name: str = "") -> str:
    """Extract key-preserving raw text and remove the configured bot mention."""
    content = getattr(message, "content", None)
    raw_content = getattr(content, "raw", None)
    raw_text = (
        raw_content.get("text")
        if isinstance(raw_content, dict)
        else None
    )
    text = (
        raw_text
        if isinstance(raw_text, str)
        else getattr(message, "content_text", "") or ""
    )
    mentions = getattr(message, "mentions", None)
    return strip_bot_mention_keys(
        str(text),
        mentions=mentions,
        bot_name=bot_name,
    )


def split_reply(text: str, chunk_size: int) -> Iterable[str]:
    """Split a long answer without silently truncating it."""
    normalized = text.strip()
    if not normalized:
        yield "未生成有效回答，请稍后重试。"
        return
    for start in range(0, len(normalized), chunk_size):
        yield normalized[start:start + chunk_size]


class MessageDeduplicator:
    """Suppress duplicate long-connection deliveries for a bounded period."""

    def __init__(self, ttl_seconds: int = 600) -> None:
        self._ttl_seconds = ttl_seconds
        self._seen: Dict[str, float] = {}
        self._lock = threading.Lock()

    def accept(self, message_id: str) -> bool:
        if not message_id:
            return True
        now = time.monotonic()
        with self._lock:
            expired = [
                key
                for key, timestamp in self._seen.items()
                if now - timestamp >= self._ttl_seconds
            ]
            for key in expired:
                self._seen.pop(key, None)
            if message_id in self._seen:
                return False
            self._seen[message_id] = now
            return True
