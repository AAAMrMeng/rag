"""Strict structural validation and image-reference resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import ImageAsset


def validate_and_resolve(
    response: dict[str, Any],
    images: list[ImageAsset],
    output_path: Path,
    absolute_image_paths: bool = False,
) -> tuple[list[dict[str, Any]] | None, list[str]]:
    """Validate model output and replace every image_ref with its exported path.

    ``None`` means invalid and is accompanied by errors. An empty list is valid and
    means the model intentionally discarded the source case.
    """

    errors: list[str] = []
    pairs = response.get("qa_pairs")
    if not isinstance(pairs, list):
        return None, ["qa_pairs 必须是数组"]
    if not pairs:
        return [], []
    image_map = {image.image_id: image for image in images}
    seen_images: list[str] = []
    cleaned_pairs: list[dict[str, Any]] = []

    for pair_index, pair in enumerate(pairs):
        if not isinstance(pair, dict) or set(pair) != {"question", "answer"}:
            errors.append(f"qa_pairs[{pair_index}] 必须且只能包含 question 和 answer")
            continue
        cleaned_pair: dict[str, list[dict[str, str]]] = {}
        for side in ("question", "answer"):
            items = pair.get(side)
            if not isinstance(items, list) or not items:
                errors.append(f"qa_pairs[{pair_index}].{side} 必须是非空数组")
                continue
            cleaned_items: list[dict[str, str]] = []
            for item_index, item in enumerate(items):
                location = f"qa_pairs[{pair_index}].{side}[{item_index}]"
                if not isinstance(item, dict):
                    errors.append(f"{location} 必须是对象")
                    continue
                if item.get("type") == "text" and set(item) == {"type", "text"}:
                    text = item.get("text")
                    if not isinstance(text, str) or not text.strip():
                        errors.append(f"{location}.text 必须是非空字符串")
                    elif "<示意图概要" in text or "<示意图 " in text:
                        errors.append(f"{location}.text 泄漏了图片概要/占位符")
                    else:
                        cleaned_items.append({"type": "text", "text": text.strip()})
                elif item.get("type") == "image_ref" and set(item) == {"type", "image_ref"}:
                    image_id = item.get("image_ref")
                    if image_id not in image_map:
                        errors.append(f"{location}.image_ref 引用了未知图片 {image_id!r}")
                    else:
                        seen_images.append(image_id)
                        image_path = image_map[image_id].path
                        if absolute_image_paths:
                            rendered = str(image_path.resolve())
                        else:
                            try:
                                rendered = str(image_path.resolve().relative_to(output_path.parent.resolve()))
                            except ValueError:
                                rendered = str(image_path.resolve())
                        cleaned_items.append({"type": "image", "image": rendered})
                else:
                    errors.append(f"{location} 必须是合法的 text 或 image_ref 内容项")
            cleaned_pair[side] = cleaned_items
        if all(cleaned_pair.get(side) for side in ("question", "answer")):
            cleaned_pairs.append(cleaned_pair)

    expected = set(image_map)
    actual = set(seen_images)
    for duplicate in sorted(image_id for image_id in actual if seen_images.count(image_id) > 1):
        errors.append(f"图片 {duplicate} 被引用了多次")
    for missing in sorted(expected - actual):
        errors.append(f"图片 {missing} 未被分配到任何 question 或 answer")
    if errors:
        return None, errors
    return cleaned_pairs, []
