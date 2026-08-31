"""Index-build orchestration and historical import compatibility."""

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
    get_processed_files_state,
    load_cache,
    log_message,
    log_section,
    save_cache,
    save_processed_files_state,
    setup_models,
)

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
    processed_files: set[str],
) -> List[str]:
    pending_files = []
    for markdown_path in markdown_files:
        if os.path.abspath(markdown_path) in processed_files:
            tqdm.write(f"[SKIP] Already processed: {markdown_path}")
        else:
            pending_files.append(markdown_path)
    return pending_files


def build_index(args: Any, config: Dict[str, Any]) -> None:
    """Build or resume the Markdown RAG indexing workflow."""
    log_section("Build Index")
    markdown_files = _source_files(args)
    cache = load_cache(args.cache_file)
    state_file = f"{os.path.abspath(config['db_path'])}.processed_files.json"

    if args.rebuild:
        if os.path.exists(state_file):
            os.remove(state_file)
        processed_files = set()
        overwrite = True
        log_message(
            "INFO",
            "Rebuild mode enabled: existing collection and processed state "
            "will be reset.",
        )
    else:
        processed_files = get_processed_files_state(state_file)
        overwrite = False
        log_message(
            "INFO",
            f"Resume mode: {len(processed_files)} file(s) already processed.",
        )

    pending_files = _pending_files(markdown_files, processed_files)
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
                generation_config=config["generation_config"],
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
