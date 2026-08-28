"""Index-building workflow for Markdown-based multimodal RAG.

This module owns source discovery, Markdown/image normalization, image
description generation, chunk creation, and dense+sparse Milvus insertion.
The public ``build_index`` function preserves the original CLI workflow.
"""

import base64
import json
import os
import re
from io import BytesIO
from typing import Any, Dict, List, Tuple

import requests
from PIL import Image
from tqdm import tqdm
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.vector_stores.milvus import MilvusVectorStore

from rag_common import (
    COLLECTION_NAME,
    METADATA_FIELDS,
    METADATA_FIELD_TYPES,
    SPARSE_EMBEDDING_FIELD,
    apply_generation_config,
    ensure_metadata_schema,
    fit_progress_desc,
    get_bm25_function,
    get_milvus_grpc_options,
    get_processed_files_state,
    load_cache,
    log_message,
    log_section,
    preview_text,
    save_cache,
    save_processed_files_state,
    serialize_image_paths,
    setup_models,
)


IMAGE_PATTERN = re.compile(
    r'!\[[^\]]*\]\((?P<markdown>.*?)\)'
    r'|<img\b[^>]*?\bsrc\s*=\s*(?P<quote>["\'])(?P<html>.*?)(?P=quote)[^>]*>',
    re.IGNORECASE,
)


def find_md_files(directory: str) -> List[str]:
    """Recursively find Markdown files below ``directory``."""
    md_files = []
    for root, _, files in os.walk(directory):
        for filename in files:
            if filename.endswith((".md", ".markdown")):
                md_files.append(os.path.join(root, filename))
    return md_files


def get_image_reference(match: re.Match) -> str:
    """Return the path captured from a Markdown image or HTML img tag."""
    return match.group("markdown") or match.group("html")


def resolve_image_path(md_path: str, image_reference: str) -> str:
    """Resolve an image reference relative to its Markdown file."""
    path_only = image_reference.split("#")[0].split("?")[0]
    return os.path.abspath(os.path.join(os.path.dirname(md_path), path_only))


def parse_markdown_images(md_path: str) -> Tuple[str, List[str]]:
    """Read Markdown and return its content and resolved local image paths."""
    with open(md_path, "r", encoding="utf-8") as file:
        content = file.read()

    image_paths = []
    for match in IMAGE_PATTERN.finditer(content):
        image_paths.append(
            resolve_image_path(md_path, get_image_reference(match))
        )
    return content, image_paths


def generate_image_description(
    image_path: str,
    api_endpoint: str,
    model_name: str,
    generation_config: Dict[str, Any],
    retries: int = 3,
) -> str:
    """Call the multimodal service to generate a short image description."""
    with Image.open(image_path) as image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        buffered = BytesIO()
        image.save(buffered, format="JPEG")
        image_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        image_url = f"data:image/jpeg;base64,{image_base64}"

    payload = apply_generation_config(
        {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {
                            "type": "text",
                            "text": (
                                "Describe this image in one short sentence of no more than 20 words. "
                                "Give only a high-level summary. Do not enumerate labels, arrows, boxes, or text."
                            ),
                        },
                    ],
                }
            ],
            "max_tokens": 102400,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        generation_config,
        include_thinking_budget=False,
    )

    for attempt in range(retries):
        try:
            response = requests.post(
                f"{api_endpoint}/chat/completions",
                json=payload,
                timeout=None,
            )
            if response.status_code == 200:
                data = response.json()
                choices = data.get("choices") or []
                if not choices:
                    raise ValueError(
                        "Image description response missing choices: "
                        f"{preview_text(json.dumps(data, ensure_ascii=False), 240)}"
                    )

                message = choices[0].get("message") or {}
                content = message.get("content")
                if isinstance(content, str):
                    content = content.strip()
                    if content:
                        return content
                elif isinstance(content, list):
                    text_parts = []
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            text_value = item.get("text")
                            if isinstance(text_value, str) and text_value.strip():
                                text_parts.append(text_value.strip())
                    if text_parts:
                        return "\n".join(text_parts)

                finish_reason = choices[0].get("finish_reason")
                refusal = message.get("refusal")
                reasoning = message.get("reasoning_content")
                raise ValueError(
                    "Image description response contained no usable text. "
                    f"finish_reason={finish_reason!r}, refusal={refusal!r}, "
                    f"reasoning_present={bool(reasoning)}, "
                    f"response={preview_text(json.dumps(data, ensure_ascii=False), 240)}"
                )

            log_message(
                "WARN",
                f"Image description attempt {attempt + 1}/{retries} failed "
                f"with status {response.status_code}: {response.text}",
            )
            if attempt == retries - 1:
                raise RuntimeError(
                    f"Image description failed after {retries} attempts: {response.text}"
                )
        except requests.exceptions.RequestException as exc:
            log_message(
                "WARN",
                f"Image description attempt {attempt + 1}/{retries} request error: {exc}",
            )
            if attempt == retries - 1:
                raise
        except (ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            log_message(
                "WARN",
                f"Image description attempt {attempt + 1}/{retries} malformed response: {exc}",
            )
            if attempt == retries - 1:
                raise
    raise RuntimeError("Unexpected end of retry loop")


def process_single_md_file(
    md_path: str,
    multimodal_endpoint: str,
    multimodal_model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    generation_config: Dict[str, Any],
    description_cache: Dict[str, str],
) -> List[Document]:
    """Convert one Markdown file into indexed document chunks."""
    raw_content, image_paths = parse_markdown_images(md_path)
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

    path_to_id = {}
    id_to_path = {}
    for image_path in image_paths:
        if image_path not in path_to_id:
            image_id = f"img_{len(path_to_id)}"
            path_to_id[image_path] = image_id
            id_to_path[image_id] = image_path

    def replace_image(match: re.Match) -> str:
        image_path = resolve_image_path(md_path, get_image_reference(match))
        if image_path not in path_to_id:
            return match.group(0)
        image_id = path_to_id[image_path]
        description = image_descriptions.get(image_path, "[描述缺失]")
        return f"[图{image_id}: {description}]"

    normalized_content = IMAGE_PATTERN.sub(replace_image, raw_content)
    text_nodes = splitter.get_nodes_from_documents(
        [Document(text=normalized_content)]
    )

    documents = []
    for node in text_nodes:
        image_ids = re.findall(r'\[图(img_\d+):', node.text)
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
                    "image_paths": serialize_image_paths(
                        list(set(node_image_paths))
                    ),
                },
            )
        )
    return documents


def setup_vector_store(
    db_path: str,
    overwrite: bool = True,
) -> MilvusVectorStore:
    """Initialize the dense+sparse Milvus vector store used for indexing."""
    sample_embedding = Settings.embed_model.get_text_embedding("test")
    log_message("INFO", f"Embedding dimension: {len(sample_embedding)}")
    return MilvusVectorStore(
        uri=db_path,
        dim=len(sample_embedding),
        collection_name=COLLECTION_NAME,
        overwrite=overwrite,
        enable_dense=True,
        enable_sparse=True,
        sparse_embedding_field=SPARSE_EMBEDDING_FIELD,
        sparse_embedding_function=get_bm25_function(),
        hybrid_ranker="RRFRanker",
        hybrid_ranker_params={"k": 60},
        scalar_field_names=list(METADATA_FIELDS),
        scalar_field_types=list(METADATA_FIELD_TYPES),
        output_fields=list(METADATA_FIELDS),
        use_async_client=False,
        grpc_options=get_milvus_grpc_options(),
    )


def build_index(args: Any, config: Dict[str, Any]) -> None:
    """Build or resume the original Markdown RAG indexing workflow."""
    log_section("Build Index")
    cache = load_cache(args.cache_file)

    if args.markdown_file:
        markdown_files = [args.markdown_file]
    elif args.input_dir:
        markdown_files = find_md_files(args.input_dir)
    else:
        raise ValueError(
            "Either --markdown-file or --input-dir required when building index"
        )

    state_file = f"{os.path.abspath(args.db_path)}.processed_files.json"
    if args.rebuild:
        if os.path.exists(state_file):
            os.remove(state_file)
        processed_files = set()
        overwrite = True
        log_message(
            "INFO",
            "Rebuild mode enabled: existing collection and processed state will be reset.",
        )
    else:
        processed_files = get_processed_files_state(state_file)
        overwrite = False
        log_message(
            "INFO",
            f"Resume mode: {len(processed_files)} file(s) already processed.",
        )

    setup_models(config)
    ensure_metadata_schema(
        config["db_path"],
        COLLECTION_NAME,
        overwrite=overwrite,
    )
    vector_store = setup_vector_store(
        config["db_path"],
        overwrite=overwrite,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex([], storage_context=storage_context)

    pending_files = []
    skipped_count = 0
    for markdown_path in markdown_files:
        absolute_path = os.path.abspath(markdown_path)
        if absolute_path in processed_files:
            tqdm.write(f"[SKIP] Already processed: {markdown_path}")
            skipped_count += 1
            continue
        pending_files.append(markdown_path)

    log_message(
        "INFO",
        f"Discovered {len(markdown_files)} markdown file(s): "
        f"{len(pending_files)} pending, {skipped_count} already processed.",
    )

    for markdown_path in tqdm(
        pending_files,
        desc=fit_progress_desc("Processing markdown files"),
        dynamic_ncols=True,
    ):
        absolute_path = os.path.abspath(markdown_path)
        tqdm.write(f"[INFO] Indexing: {markdown_path}")
        try:
            documents = process_single_md_file(
                md_path=markdown_path,
                multimodal_endpoint=args.multimodal_endpoint,
                multimodal_model_name=args.multimodal_model_name,
                chunk_size=args.chunk_size,
                chunk_overlap=args.chunk_overlap,
                generation_config=config["generation_config"],
                description_cache=cache,
            )
        except Exception as exc:
            tqdm.write(f"[ERROR] Failed to process {markdown_path}: {exc}")
            continue

        if not documents:
            log_message(
                "WARN",
                f"No chunks generated from {markdown_path}; marking file as processed.",
            )
            processed_files.add(absolute_path)
            save_processed_files_state(state_file, processed_files)
            continue

        nodes = [
            TextNode(text=document.text, metadata=document.metadata)
            for document in documents
        ]
        index.insert_nodes(nodes)
        processed_files.add(absolute_path)
        save_processed_files_state(state_file, processed_files)
        log_message(
            "OK",
            f"Indexed {len(nodes)} chunk(s) from {markdown_path}",
        )

    save_cache(args.cache_file, cache)
    log_message("OK", "Index build completed.")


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
