"""Benchmark loading and strict schema-3.1 validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import EvaluationSample

DATASET_SCHEMA_VERSION = "3.1"


class DatasetValidationError(ValueError):
    pass


def _reject_unknown(raw: dict[str, Any], allowed: set[str], path: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise DatasetValidationError(
            f"{path} contains unknown field(s): {', '.join(unknown)}"
        )


def _nonempty(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(f"{path} must be a non-empty string")
    return value.strip()


def _string_list(value: Any, path: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise DatasetValidationError(f"{path} must be a list of non-empty strings")
    return tuple(item.strip() for item in value)


def parse_sample(raw: Any, index: int = 0) -> EvaluationSample:
    """Parse a result-level sample and reject all legacy retrieval annotations."""
    path = f"samples[{index}]"
    if not isinstance(raw, dict):
        raise DatasetValidationError(f"{path} must be an object")
    required = {
        "sample_id",
        "question",
        "expected_route",
        "answerability",
        "reference_answer",
    }
    missing = sorted(required - set(raw))
    if missing:
        raise DatasetValidationError(
            f"{path} is missing required field(s): {', '.join(missing)}"
        )
    _reject_unknown(
        raw,
        {
            "sample_id",
            "question",
            "expected_route",
            "answerability",
            "reference_answer",
            "category",
            "difficulty",
            "query_type",
            "tags",
            "metadata",
        },
        path,
    )
    expected_route = str(raw["expected_route"]).strip().upper()
    if expected_route not in {"DIRECT", "RETRIEVE"}:
        raise DatasetValidationError(
            f"{path}.expected_route must be DIRECT or RETRIEVE"
        )
    answerability = str(raw["answerability"]).strip().lower()
    if answerability not in {"answerable", "unanswerable"}:
        raise DatasetValidationError(
            f"{path}.answerability must be answerable or unanswerable"
        )
    reference_answer = str(raw["reference_answer"]).strip()
    if answerability == "answerable":
        if not reference_answer:
            raise DatasetValidationError(
                f"{path}.reference_answer is required for answerable samples"
            )
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, dict):
        raise DatasetValidationError(f"{path}.metadata must be an object")
    return EvaluationSample(
        sample_id=_nonempty(raw.get("sample_id"), f"{path}.sample_id"),
        question=_nonempty(raw.get("question"), f"{path}.question"),
        expected_route=expected_route,
        answerability=answerability,
        reference_answer=reference_answer,
        category=str(raw.get("category", "uncategorized")).strip()
        or "uncategorized",
        difficulty=str(raw.get("difficulty", "unspecified")).strip()
        or "unspecified",
        query_type=str(raw.get("query_type", "unspecified")).strip()
        or "unspecified",
        tags=_string_list(raw.get("tags", []), f"{path}.tags"),
        metadata=dict(metadata),
    )


def load_dataset(path: str | Path) -> list[EvaluationSample]:
    """Load a schema-3.1 JSON object or schema-less JSONL rows."""
    dataset_path = Path(path).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(dataset_path)
    if dataset_path.suffix.lower() == ".jsonl":
        rows: list[Any] = []
        for line_number, line in enumerate(
            dataset_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc
    else:
        try:
            payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"Invalid dataset JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise DatasetValidationError(
                "Dataset JSON must be an object with schema_version and samples"
            )
        _reject_unknown(payload, {"schema_version", "samples"}, "dataset")
        if payload.get("schema_version") != DATASET_SCHEMA_VERSION:
            raise DatasetValidationError(
                f"Unsupported dataset schema_version {payload.get('schema_version')!r}; "
                f"expected {DATASET_SCHEMA_VERSION!r}"
            )
        rows = payload.get("samples")
        if not isinstance(rows, list):
            raise DatasetValidationError("Top-level samples must be a list")
    samples = [parse_sample(row, index) for index, row in enumerate(rows)]
    sample_ids = [sample.sample_id for sample in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise DatasetValidationError("sample_id values must be unique")
    if not samples:
        raise DatasetValidationError("Dataset contains no samples")
    return samples
