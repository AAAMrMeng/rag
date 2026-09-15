"""Serializable execution traces for retrieval and answer generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    return str(value)


@dataclass(frozen=True)
class RetrievedNodeTrace:
    node_id: str
    rank: int
    score: float | None
    text: str
    source_file: str
    node_type: str
    image_paths: list[str]
    chunk_index: int | None
    chunk_start: int | None
    chunk_end: int | None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_node(cls, item: Any, rank: int) -> "RetrievedNodeTrace":
        node = getattr(item, "node", item)
        metadata = dict(getattr(node, "metadata", {}) or {})
        raw_paths = metadata.get("image_paths", [])
        if isinstance(raw_paths, str):
            try:
                import json

                parsed = json.loads(raw_paths)
                image_paths = [str(path) for path in parsed] if isinstance(parsed, list) else []
            except (TypeError, ValueError):
                image_paths = []
        elif isinstance(raw_paths, (list, tuple)):
            image_paths = [str(path) for path in raw_paths]
        else:
            image_paths = []
        score = getattr(item, "score", None)
        return cls(
            node_id=str(getattr(node, "node_id", getattr(node, "id_", "")) or ""),
            rank=rank,
            score=(
                float(score)
                if isinstance(score, (int, float)) and not isinstance(score, bool)
                else None
            ),
            text=str(getattr(item, "text", getattr(node, "text", "")) or ""),
            source_file=str(metadata.get("source_file", "") or ""),
            node_type=str(metadata.get("type", "") or ""),
            image_paths=image_paths,
            chunk_index=(
                metadata.get("chunk_index")
                if isinstance(metadata.get("chunk_index"), int)
                and not isinstance(metadata.get("chunk_index"), bool)
                else None
            ),
            chunk_start=(
                metadata.get("chunk_start")
                if isinstance(metadata.get("chunk_start"), int)
                and not isinstance(metadata.get("chunk_start"), bool)
                else None
            ),
            chunk_end=(
                metadata.get("chunk_end")
                if isinstance(metadata.get("chunk_end"), int)
                and not isinstance(metadata.get("chunk_end"), bool)
                else None
            ),
            metadata=_json_value(metadata),
        )


@dataclass(frozen=True)
class ContextBlockTrace:
    context_id: str
    source_file: str
    text: str


@dataclass
class RAGTrace:
    query: str
    route: str = ""
    retrieval_mode: str = ""
    candidates: list[RetrievedNodeTrace] = field(default_factory=list)
    selected_nodes: list[RetrievedNodeTrace] = field(default_factory=list)
    context_blocks: list[ContextBlockTrace] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    answer: str = ""
    answer_mode: str = ""
    route_latency_ms: float = 0.0
    index_load_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    rerank_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    rerank_attempted: bool = False
    rerank_fallback: bool = False
    multimodal_attempted: bool = False
    multimodal_fallback: bool = False
    errors: list[str] = field(default_factory=list)
    token_usage: dict[str, int] = field(default_factory=dict)
    finish_reason: str = ""
    configuration: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _json_value(asdict(self))


@dataclass(frozen=True)
class RAGResult:
    answer: str
    trace: RAGTrace

    def to_dict(self) -> dict[str, Any]:
        return {"answer": self.answer, "trace": self.trace.to_dict()}
