"""Markdown discovery, image normalization, and chunk creation."""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from tqdm import tqdm

from rag_common import fit_progress_desc, preview_text, serialize_image_paths

from .image_description import generate_image_description

IMAGE_PATTERN = re.compile(
    r"!\[[^\]]*\]\((?P<markdown>.*?)\)"
    r"|<img\b[^>]*?\bsrc\s*=\s*(?P<quote>[\"'])(?P<html>.*?)(?P=quote)[^>]*>",
    re.IGNORECASE,
)
IMAGE_MARKER_PATTERN = re.compile(r"\[图(img_\d+):")


def find_md_files(directory: str) -> List[str]:
    """Recursively find Markdown files below ``directory`` deterministically."""
    root_path = Path(directory)
    if not root_path.is_dir():
        raise ValueError(f"Markdown input directory does not exist: {directory}")
    return sorted(
        str(path)
        for path in root_path.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".markdown"}
    )


def get_image_reference(match: re.Match[str]) -> str:
    """Return the path captured from a Markdown image or HTML img tag."""
    return match.group("markdown") or match.group("html")


def resolve_image_path(md_path: str, image_reference: str) -> str:
    """Resolve an image reference relative to its Markdown file."""
    path_only = image_reference.split("#", 1)[0].split("?", 1)[0]
    return os.path.abspath(os.path.join(os.path.dirname(md_path), path_only))


def parse_markdown_images(md_path: str) -> Tuple[str, List[str]]:
    """Read Markdown and return its content and resolved local image paths."""
    content = Path(md_path).read_text(encoding="utf-8")
    image_paths = [
        resolve_image_path(md_path, get_image_reference(match))
        for match in IMAGE_PATTERN.finditer(content)
    ]
    return content, list(dict.fromkeys(image_paths))


def process_single_md_file(
    md_path: str,
    multimodal_endpoint: str,
    multimodal_model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    generation_config: Dict[str, Any],
    description_cache: Dict[str, str],
    vllm_api_key: str = "EMPTY",
    splitter: Optional[SentenceSplitter] = None,
) -> List[Document]:
    """Convert one Markdown file into indexed document chunks."""
    raw_content, image_paths = parse_markdown_images(md_path)
    if splitter is None:
        splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    if not image_paths:
        text_nodes = splitter.get_nodes_from_documents([Document(text=raw_content)])
        return [
            Document(
                text=node.text,
                metadata={
                    "type": "text",
                    "source_file": md_path,
                    "image_paths": serialize_image_paths([]),
                },
            )
            for node in text_nodes
        ]

    image_descriptions = {}
    for image_path in tqdm(
        image_paths,
        desc=fit_progress_desc(
            f"Describing images in {os.path.basename(md_path)}"
        ),
        leave=False,
        dynamic_ncols=True,
    ):
        if not os.path.exists(image_path):
            tqdm.write(f"[WARN] Image not found: {image_path} (in {md_path})")
            continue
        if image_path in description_cache:
            description = description_cache[image_path]
        else:
            try:
                description = generate_image_description(
                    image_path,
                    multimodal_endpoint,
                    multimodal_model_name,
                    generation_config,
                    vllm_api_key=vllm_api_key,
                )
                description_cache[image_path] = description
                tqdm.write(
                    f"[INFO] Described image: {os.path.basename(image_path)} -> "
                    f"{preview_text(description, 200)}"
                )
            except Exception as exc:
                tqdm.write(f"[WARN] Failed to describe {image_path}: {exc}")
                description = "Image description unavailable"
                description_cache[image_path] = description
        image_descriptions[image_path] = description

    path_to_id = {
        image_path: f"img_{index}" for index, image_path in enumerate(image_paths)
    }
    id_to_path = {image_id: path for path, image_id in path_to_id.items()}

    def replace_image(match: re.Match[str]) -> str:
        image_path = resolve_image_path(md_path, get_image_reference(match))
        image_id = path_to_id.get(image_path)
        if image_id is None:
            return match.group(0)
        description = image_descriptions.get(image_path, "[描述缺失]")
        return f"[图{image_id}: {description}]"

    normalized_content = IMAGE_PATTERN.sub(replace_image, raw_content)
    text_nodes = splitter.get_nodes_from_documents(
        [Document(text=normalized_content)]
    )

    documents = []
    for node in text_nodes:
        image_ids = IMAGE_MARKER_PATTERN.findall(node.text)
        node_image_paths = [
            id_to_path[image_id]
            for image_id in image_ids
            if image_id in id_to_path
        ]
        documents.append(
            Document(
                text=node.text,
                metadata={
                    "type": "text_with_images",
                    "source_file": md_path,
                    "image_paths": serialize_image_paths(node_image_paths),
                },
            )
        )
    return documents
