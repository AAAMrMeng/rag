"""Public package API for the Markdown RAG index-building workflow."""

from .image_description import generate_image_description
from .sources import (
    IMAGE_PATTERN,
    find_md_files,
    get_image_reference,
    parse_markdown_images,
    process_single_md_file,
    resolve_image_path,
)
from .vector_store import setup_vector_store
from .workflow import build_index

__all__ = [
    "IMAGE_PATTERN",
    "build_index",
    "find_md_files",
    "generate_image_description",
    "get_image_reference",
    "parse_markdown_images",
    "process_single_md_file",
    "resolve_image_path",
    "setup_vector_store",
]
