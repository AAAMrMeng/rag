"""JSON state and metadata serialization helpers."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Set


def _write_json(path: str | os.PathLike[str], data: Any) -> None:
    """Atomically replace a JSON file after writing it completely."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(target)


def get_processed_files_state(state_file: str) -> Set[str]:
    """Load the set of source files already inserted into an index."""
    path = Path(state_file)
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data.get("processed_files", []))


def save_processed_files_state(state_file: str, processed_set: Set[str]) -> None:
    """Persist processed source paths deterministically."""
    _write_json(state_file, {"processed_files": sorted(processed_set)})


def serialize_image_paths(paths: List[str]) -> str:
    """Store image paths as a JSON string so the Milvus field type is stable."""
    return json.dumps(sorted(set(paths)), ensure_ascii=False)


def parse_image_paths(value: Any) -> List[str]:
    """Accept legacy list values and current JSON-string values."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def load_cache(cache_file: str) -> Dict[str, str]:
    """Load an image-description cache, returning an empty cache if absent."""
    path = Path(cache_file)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_cache(cache_file: str, cache: Dict[str, str]) -> None:
    """Atomically persist an image-description cache."""
    _write_json(cache_file, cache)
