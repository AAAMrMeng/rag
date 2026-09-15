"""Versioned benchmark models used by the RAG evaluator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvaluationSample:
    """A route-aware result benchmark with no retrieved evidence annotations."""

    sample_id: str
    question: str
    expected_route: str
    answerability: str
    reference_answer: str
    category: str = "uncategorized"
    difficulty: str = "unspecified"
    query_type: str = "unspecified"
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
