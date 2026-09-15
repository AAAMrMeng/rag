"""Build the final RAG result and calculate model-free result metadata."""

from __future__ import annotations

import json
import os
from typing import Any


def _normalized_path(value: str) -> str:
    return os.path.normcase(os.path.normpath(value.strip().replace("\\", "/")))


def _same_path(left: str, right: str) -> bool:
    left_norm = _normalized_path(left)
    right_norm = _normalized_path(right)
    if not left_norm or not right_norm:
        return False
    return (
        left_norm == right_norm
        or left_norm.endswith("/" + right_norm)
        or right_norm.endswith("/" + left_norm)
    )


def _node_image_paths(node: dict[str, Any]) -> list[str]:
    raw = node.get("image_paths")
    if raw is None and isinstance(node.get("metadata"), dict):
        raw = node["metadata"].get("image_paths", [])
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return []
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(path) for path in raw if str(path).strip()]


def build_final_result(trace: dict[str, Any]) -> dict[str, Any]:
    """Extract only the answer and chunks available to final answer generation.

    Text and images remain properties of the same chunk. Images are exposed only
    when the multimodal generation path was actually used.
    """
    selected = trace.get("selected_nodes", [])
    if not isinstance(selected, list):
        selected = []
    emitted_images = [
        str(path)
        for path in trace.get("image_paths", [])
        if isinstance(path, str) and path.strip()
    ]
    images_were_used = trace.get("answer_mode") == "multimodal"
    used_chunks: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for node in selected:
        if not isinstance(node, dict):
            continue
        node_id = str(node.get("node_id", "")).strip()
        position = (
            node.get("chunk_index"),
            node.get("chunk_start"),
            node.get("chunk_end"),
        )
        if any(value is not None for value in position):
            identity = (
                "position",
                str(node.get("source_file", "")),
                *position,
            )
        elif node_id:
            identity = ("node", node_id)
        else:
            identity = (
                "content",
                str(node.get("source_file", "")),
                str(node.get("text", "")),
            )
        if identity in seen:
            continue
        seen.add(identity)
        node_images = _node_image_paths(node)
        used_images = (
            list(
                dict.fromkeys(
                    path
                    for path in node_images
                    if any(_same_path(path, emitted) for emitted in emitted_images)
                )
            )
            if images_were_used
            else []
        )
        used_chunks.append(
            {
                "chunk_id": f"chunk_{len(used_chunks) + 1}",
                "source_file": str(node.get("source_file", "")),
                "chunk_index": node.get("chunk_index"),
                "chunk_start": node.get("chunk_start"),
                "chunk_end": node.get("chunk_end"),
                "text": str(node.get("text", "")),
                "image_paths": used_images,
            }
        )
    return {
        "answer": str(trace.get("answer", "")),
        "answer_mode": str(trace.get("answer_mode", "")),
        "used_chunks": used_chunks,
    }


def calculate_deterministic_metrics(
    final_result: dict[str, Any],
    trace: dict[str, Any],
    *,
    expected_route: str,
) -> dict[str, Any]:
    """Describe the final result and score the production routing decision."""
    chunks = final_result.get("used_chunks", [])
    sources = {
        str(chunk.get("source_file", ""))
        for chunk in chunks
        if str(chunk.get("source_file", "")).strip()
    }
    token_usage = trace.get("token_usage", {})
    if not isinstance(token_usage, dict):
        token_usage = {}
    answer_present = bool(str(final_result.get("answer", "")).strip())
    expected = str(expected_route).strip().upper()
    actual = str(trace.get("route", "")).strip().upper()
    return {
        "routing": {
            "expected_route": expected,
            "actual_route": actual or None,
            "correct": int(actual == expected),
        },
        "result": {
            "answer_present": int(answer_present),
            "used_chunk_count": len(chunks),
            "used_source_count": len(sources),
            "text_character_count": sum(
                len(str(chunk.get("text", ""))) for chunk in chunks
            ),
            "image_count": sum(
                len(chunk.get("image_paths", []))
                for chunk in chunks
                if isinstance(chunk.get("image_paths", []), list)
            ),
        },
        "operational": {
            "success": int(answer_present),
            "total_latency_ms": float(trace.get("total_latency_ms", 0.0) or 0.0),
            "generation_latency_ms": float(
                trace.get("generation_latency_ms", 0.0) or 0.0
            ),
            "route_latency_ms": float(trace.get("route_latency_ms", 0.0) or 0.0),
            "prompt_tokens": int(token_usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(token_usage.get("completion_tokens", 0) or 0),
            "total_tokens": int(token_usage.get("total_tokens", 0) or 0),
            "error_count": len(trace.get("errors", []))
            if isinstance(trace.get("errors", []), list)
            else 0,
        },
    }
