"""Canonical content fingerprints for local RAG index paths."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from kbase_storage import file_sha256

def processed_files_path(path: str | Path) -> Path:
    """Return the index-build state sidecar associated with an index path."""
    return Path(f"{Path(path)}.processed_files.json")


def local_path_content_fingerprint(value: str | Path) -> dict[str, Any]:
    """Fingerprint stable index content while excluding runtime lock files."""
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    files = (
        [path]
        if path.is_file()
        else sorted(
            item
            for item in path.rglob("*")
            if item.is_file() and item.name.upper() != "LOCK"
        )
    )
    digest = hashlib.sha256()
    total_bytes = 0
    for item in files:
        relative = item.name if path.is_file() else item.relative_to(path).as_posix()
        size = item.stat().st_size
        total_bytes += size
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(size).encode("ascii"))
        digest.update(b"\0")
        with item.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    state_path = processed_files_path(path)
    return {
        "kind": "file" if path.is_file() else "directory",
        "file_count": len(files),
        "total_bytes": total_bytes,
        "sha256": digest.hexdigest(),
        "processed_files_sha256": (
            file_sha256(state_path) if state_path.is_file() else None
        ),
    }
