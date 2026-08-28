"""Message normalization and delivery helpers."""

import re
import threading
import time
from typing import Any, Dict, Iterable


def strip_mentions(text: str) -> str:
    """Remove Feishu mention placeholders from normalized message text."""
    text = re.sub(r"@_[A-Za-z0-9_-]+", " ", text)
    text = re.sub(r"<at\b[^>]*>.*?</at>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def should_answer_message(message: Any, require_mention: bool = True) -> bool:
    """Answer direct messages and optionally require a bot mention in groups."""
    chat_type = str(getattr(message, "chat_type", "") or "").lower()
    if chat_type == "p2p":
        return True
    if not require_mention:
        return True
    return bool(getattr(message, "mentioned_bot", False))


def get_message_text(message: Any) -> str:
    """Extract the channel-normalized text from an inbound message."""
    text = getattr(message, "content_text", "") or ""
    return strip_mentions(str(text))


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
