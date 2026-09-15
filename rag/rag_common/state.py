"""JSON state and metadata serialization helpers."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Set

from kbase_storage import atomic_write_json, file_sha256


def get_processed_files_state(state_file: str) -> Set[str]:
    """Load the set of source files already inserted into an index."""
    path = Path(state_file)
    if not path.exists():
        return set()
    data = _read_json_object(path, "processed-file state")
    values = data.get("processed_files", [])
    if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
        raise RuntimeError(f"Invalid processed_files list in {path}.")
    return set(values)


def save_processed_files_state(state_file: str, processed_set: Set[str]) -> None:
    """Persist processed source paths deterministically."""
    atomic_write_json(state_file, {"processed_files": sorted(processed_set)})


def serialize_image_paths(paths: List[str]) -> str:
    """Store image paths as a JSON string so the Milvus field type is stable."""
    return json.dumps(sorted(set(paths)), ensure_ascii=False)


def parse_image_paths(value: Any) -> List[str]:
    """Accept legacy list values and current JSON-string values."""
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
        return (
            [item for item in parsed if isinstance(item, str)]
            if isinstance(parsed, list)
            else []
        )
    return []


def _read_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to read {label} {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Invalid {label} {path}: expected a JSON object.")
    return data


def load_cache(cache_file: str) -> Dict[str, Any]:
    """Load an image-description cache, returning an empty cache if absent."""
    path = Path(cache_file)
    if not path.exists():
        return {}
    return _read_json_object(path, "image-description cache")


def save_cache(cache_file: str, cache: Dict[str, Any]) -> None:
    """Atomically persist an image-description cache."""
    atomic_write_json(cache_file, cache)


def prune_image_description_cache(cache: Dict[str, Any]) -> bool:
    """Remove legacy, failed, or malformed entries; return whether it changed."""
    invalid_keys = [
        key
        for key, value in cache.items()
        if not isinstance(key, str)
        or not isinstance(value, dict)
        or value.get("status") != "success"
        or not isinstance(value.get("description"), str)
    ]
    for key in invalid_keys:
        cache.pop(key, None)
    return bool(invalid_keys)


def image_description_cache_key(
    image_path: str,
    model_name: str,
    prompt_version: str,
    generation_config: Mapping[str, Any] | None = None,
) -> str:
    """Build a cache key that changes with image bytes, model, or prompt."""
    identity = json.dumps(
        {
            "path": os.path.abspath(image_path),
            "sha256": file_sha256(image_path),
            "model": model_name,
            "prompt_version": prompt_version,
            "generation_config": dict(generation_config or {}),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def load_index_state(state_file: str) -> Dict[str, Any]:
    """Load the versioned index-build state."""
    path = Path(state_file)
    if not path.exists():
        return {"schema_version": 2, "files": {}}
    data = _read_json_object(path, "index-build state")
    files = data.get("files")
    if data.get("schema_version") != 2 or not isinstance(files, dict):
        return {"schema_version": 2, "files": {}}
    for key, value in files.items():
        valid = (
            isinstance(key, str)
            and isinstance(value, dict)
            and isinstance(value.get("content_sha256"), str)
            and isinstance(value.get("chunk_count"), int)
            and isinstance(value.get("node_ids"), list)
            and all(isinstance(node_id, str) for node_id in value["node_ids"])
            and isinstance(value.get("processing_signature"), str)
            and value.get("status") == "completed"
        )
        if not valid:
            raise RuntimeError(f"Invalid file record for {key!r} in {path}.")
    return data


def save_index_state(state_file: str, state: Mapping[str, Any]) -> None:
    """Atomically save versioned index-build state."""
    atomic_write_json(state_file, dict(state))
