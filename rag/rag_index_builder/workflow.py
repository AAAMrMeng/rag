"""Index-build orchestration and historical import compatibility."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from tqdm import tqdm

from rag_common import (
    COLLECTION_NAME,
    ensure_metadata_schema,
    fit_progress_desc,
    file_sha256,
    load_cache,
    log_message,
    log_section,
    prune_image_description_cache,
    save_cache,
    load_index_state,
    save_index_state,
    setup_models,
)

from .image_description import (
    IMAGE_DESCRIPTION_PROMPT_VERSION,
    generate_image_description,
)
from .sources import (
    IMAGE_PATTERN,
    find_md_files,
    get_image_reference,
    parse_markdown_images,
    process_single_md_file,
    resolve_image_path,
)
from .vector_store import setup_vector_store


def _source_files(args: Any) -> List[str]:
    if args.markdown_file:
        source = Path(args.markdown_file)
        if not source.is_file():
            raise ValueError(f"Markdown input file does not exist: {source}")
        return [str(source)]
    if args.input_dir:
        files = find_md_files(args.input_dir)
        if not files:
            raise ValueError(
                f"No Markdown files found below input directory: {args.input_dir}"
            )
        return files
    raise ValueError(
        "Either --markdown-file or --input-dir required when building index"
    )


def _pending_files(
    markdown_files: List[str],
    file_records: Dict[str, Any],
    processing_signature: str,
) -> List[str]:
    pending_files = []
    for markdown_path in markdown_files:
        absolute_path = os.path.abspath(markdown_path)
        record = file_records.get(absolute_path)
        unchanged = (
            isinstance(record, dict)
            and record.get("processing_signature") == processing_signature
            and record.get("status") == "completed"
            and record.get("content_sha256") == file_sha256(absolute_path)
        )
        if unchanged:
            tqdm.write(f"[SKIP] Already processed: {markdown_path}")
        else:
            pending_files.append(markdown_path)
    return pending_files


def _processing_signature(config: Dict[str, Any]) -> str:
    payload = {
        "schema_version": 3,
        "chunk_size": config["chunk_size"],
        "chunk_overlap": config["chunk_overlap"],
        "embedding_model": config["embedding_model"],
        "embedding_tokenizer": config.get("embedding_tokenizer"),
        "multimodal_model_name": config["multimodal_model_name"],
        "image_description_prompt_version": IMAGE_DESCRIPTION_PROMPT_VERSION,
        "image_description_generation_config": config[
            "non_thinking_generation_config"
        ],
    }
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def build_index(args: Any, config: Dict[str, Any]) -> None:
    """Build or resume the Markdown RAG indexing workflow."""
    log_section("Build Index")
    markdown_files = _source_files(args)
    cache = load_cache(args.cache_file)
    if prune_image_description_cache(cache):
        save_cache(args.cache_file, cache)
    state_file = f"{os.path.abspath(config['db_path'])}.processed_files.json"

    if args.rebuild:
        if os.path.exists(state_file):
            os.remove(state_file)
        state = {"schema_version": 2, "files": {}}
        overwrite = True
        log_message(
            "INFO",
            "Rebuild mode enabled: existing collection and processed state "
            "will be reset.",
        )
    else:
        state = load_index_state(state_file)
        overwrite = False
        log_message(
            "INFO",
            f"Resume mode: {len(state['files'])} file(s) already tracked.",
        )

    processing_signature = _processing_signature(config)
    pending_files = _pending_files(
        markdown_files,
        state["files"],
        processing_signature,
    )
    log_message(
        "INFO",
        f"Discovered {len(markdown_files)} markdown file(s): "
        f"{len(pending_files)} pending, "
        f"{len(markdown_files) - len(pending_files)} already processed.",
    )

    splitter = setup_models(config)
    if not overwrite:
        ensure_metadata_schema(
            config["db_path"],
            COLLECTION_NAME,
        )
    vector_store = setup_vector_store(config["db_path"], overwrite=overwrite)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex([], storage_context=storage_context)

    for markdown_path in tqdm(
        pending_files,
        desc=fit_progress_desc("Processing markdown files"),
        dynamic_ncols=True,
    ):
        absolute_path = os.path.abspath(markdown_path)
        cache_before = dict(cache)
        tqdm.write(f"[INFO] Indexing: {markdown_path}")
        try:
            documents = process_single_md_file(
                md_path=markdown_path,
                multimodal_endpoint=config["multimodal_endpoint"],
                multimodal_model_name=config["multimodal_model_name"],
                chunk_size=config["chunk_size"],
                chunk_overlap=config["chunk_overlap"],
                generation_config=config["non_thinking_generation_config"],
                description_cache=cache,
                vllm_api_key=config["vllm_api_key"],
                splitter=splitter,
            )
        except Exception as exc:
            tqdm.write(f"[ERROR] Failed to process {markdown_path}: {exc}")
            if cache != cache_before:
                save_cache(args.cache_file, cache)
            continue
        if cache != cache_before:
            save_cache(args.cache_file, cache)

        if not documents:
            log_message(
                "WARN",
                f"No chunks generated from {markdown_path}; "
                "marking file as processed.",
            )
            old_record = state["files"].get(absolute_path, {})
            old_node_ids = (
                old_record.get("node_ids", [])
                if isinstance(old_record, dict)
                else []
            )
            try:
                if old_node_ids:
                    vector_store.delete_nodes(old_node_ids)
            except Exception as exc:
                tqdm.write(f"[ERROR] Failed to clear old nodes for {markdown_path}: {exc}")
                continue
            state["files"][absolute_path] = {
                "content_sha256": file_sha256(absolute_path),
                "chunk_count": 0,
                "node_ids": [],
                "processing_signature": processing_signature,
                "status": "completed",
            }
            save_index_state(state_file, state)
            continue

        source_fingerprint = documents[0].metadata["source_fingerprint"]
        path_hash = hashlib.sha256(absolute_path.encode("utf-8")).hexdigest()[:16]
        nodes = [
            TextNode(
                id_=f"md::{path_hash}::{source_fingerprint}::{chunk_index}",
                text=document.text,
                metadata=document.metadata,
            )
            for chunk_index, document in enumerate(documents)
        ]
        old_record = state["files"].get(absolute_path, {})
        old_node_ids = (
            old_record.get("node_ids", []) if isinstance(old_record, dict) else []
        )
        try:
            if old_node_ids:
                vector_store.delete_nodes(old_node_ids)
            index.insert_nodes(nodes)
        except Exception as exc:
            tqdm.write(f"[ERROR] Failed to insert {markdown_path}: {exc}")
            continue
        state["files"][absolute_path] = {
            "content_sha256": source_fingerprint,
            "chunk_count": len(nodes),
            "node_ids": [node.node_id for node in nodes],
            "processing_signature": processing_signature,
            "status": "completed",
        }
        save_index_state(state_file, state)
        log_message("OK", f"Indexed {len(nodes)} chunk(s) from {markdown_path}")

    if not os.path.exists(args.cache_file):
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
