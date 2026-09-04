#!/usr/bin/env python3
"""Build a Milvus vector index from cleaned QA cases.

Each QA case becomes one vector node. Text fields are stored directly, image
items are described by the configured multimodal model, and the original image
paths are retained in metadata for later multimodal answer synthesis.
"""

from __future__ import annotations

import argparse
import json
import os
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.vector_stores.milvus import MilvusVectorStore
from pymilvus import DataType
from tqdm import tqdm

from rag_common import (
    SafeOpenAILikeEmbedding,
    build_generation_config,
    fit_progress_desc,
    get_collection_field_names,
    get_milvus_connection_args,
    load_cache,
    image_description_cache_key,
    log_message,
    log_section,
    prune_image_description_cache,
    save_cache,
    serialize_image_paths,
)
from rag_index_builder import generate_image_description
from rag_index_builder.image_description import IMAGE_DESCRIPTION_PROMPT_VERSION
from rag_common.defaults import (
    DEFAULT_EMBEDDING_ENDPOINT,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_TOKENIZER,
    DEFAULT_MULTIMODAL_ENDPOINT,
    DEFAULT_MULTIMODAL_MODEL,
    DEFAULT_NON_THINKING_TEMPERATURE,
    DEFAULT_NON_THINKING_TOP_P,
    DEFAULT_SAMPLING_TOP_K,
    DEFAULT_VLLM_API_KEY,
)


SCRIPT_DIR = Path(__file__).resolve().parent
QA_COLLECTION_NAME = "qa_collection"
QA_METADATA_FIELDS = ("case_uid", "source_case_uids", "image_paths", "type")
QA_METADATA_FIELD_TYPES = (
    DataType.VARCHAR,
    DataType.VARCHAR,
    DataType.VARCHAR,
    DataType.VARCHAR,
)


def load_processed_case_state(state_file: str) -> Set[str]:
    """Load case_uids already inserted by this script."""
    if not os.path.exists(state_file):
        return set()
    with open(state_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return set(data.get("processed_case_uids", []))


def save_processed_case_state(state_file: str, processed_case_uids: Set[str]) -> None:
    """Persist case_uids already inserted by this script."""
    os.makedirs(os.path.dirname(os.path.abspath(state_file)), exist_ok=True)
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(
            {"processed_case_uids": sorted(processed_case_uids)},
            f,
            indent=2,
            ensure_ascii=False,
        )


def ensure_qa_metadata_schema(db_path: str, collection_name: str, overwrite: bool) -> None:
    """Refuse to append to an incompatible QA collection schema."""
    existing_fields = get_collection_field_names(db_path, collection_name)
    if not existing_fields:
        return
    missing_fields = [field for field in QA_METADATA_FIELDS if field not in existing_fields]
    if not missing_fields:
        return
    if overwrite:
        log_message(
            "INFO",
            f"Existing QA collection '{collection_name}' is missing metadata fields "
            f"{missing_fields}; rebuilding it because --rebuild-qa was provided.",
        )
        return
    raise RuntimeError(
        f"Existing QA collection '{collection_name}' is missing metadata fields "
        f"{missing_fields}. Re-run with --rebuild-qa to recreate the collection."
    )


def validate_model_path(model_name: str, flag_name: str) -> None:
    """Fail early when a configured local model path does not exist."""
    if model_name.startswith("/") and not os.path.exists(model_name):
        raise FileNotFoundError(
            f"{flag_name} points to a missing local path: {model_name}. "
            "Pass an existing local model directory or a valid Hugging Face repo id."
        )


def setup_models(args: Namespace) -> None:
    """Configure the embedding model used by LlamaIndex."""
    validate_model_path(args.embedding_tokenizer, "--embedding-tokenizer")
    Settings.embed_model = SafeOpenAILikeEmbedding(
        api_base=args.embedding_endpoint,
        api_key=args.vllm_api_key,
        model_name=args.embedding_model,
        tokenizer_name=args.embedding_tokenizer,
        timeout=120.0,
    )


def setup_qa_vector_store(args: Namespace, overwrite: bool) -> MilvusVectorStore:
    """Initialize the QA Milvus vector store."""
    sample_emb = Settings.embed_model.get_text_embedding("test")
    log_message("INFO", f"Embedding dimension: {len(sample_emb)}")
    return MilvusVectorStore(
        uri=args.db_path,
        dim=len(sample_emb),
        collection_name=args.qa_collection_name,
        overwrite=overwrite,
        upsert_mode=True,
        scalar_field_names=list(QA_METADATA_FIELDS),
        scalar_field_types=list(QA_METADATA_FIELD_TYPES),
        output_fields=list(QA_METADATA_FIELDS),
        connection_args=get_milvus_connection_args(args.db_path),
    )


def load_qa_cases(qa_json_path: str) -> List[Dict[str, Any]]:
    """Load cases from qalist.cleaned.json."""
    with open(qa_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"Expected top-level JSON object with a list field 'cases': {qa_json_path}")
    return [case for case in cases if isinstance(case, dict)]


def collect_text_and_images(items: Iterable[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """Split exported QA items into text content and image paths."""
    if not isinstance(items, (list, tuple)):
        raise ValueError("QA question and answer items must be lists.")
    text_parts: List[str] = []
    image_paths: List[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "text":
            text = (item.get("text") or "").strip()
            if text:
                text_parts.append(text)
        elif item_type == "image":
            image_path = (item.get("image") or "").strip()
            if image_path:
                image_paths.append(image_path)
    return "\n".join(text_parts), image_paths


def describe_qa_image(
    image_path: str,
    args: Namespace,
    generation_config: Dict[str, Any],
    description_cache: Dict[str, Any],
) -> str:
    """Generate or reuse a high-level image description for a QA image."""
    cache_key = image_description_cache_key(
        image_path,
        args.multimodal_model_name,
        IMAGE_DESCRIPTION_PROMPT_VERSION,
        generation_config,
    )
    cached = description_cache.get(cache_key)
    if (
        isinstance(cached, dict)
        and cached.get("status") == "success"
        and isinstance(cached.get("description"), str)
    ):
        return cached["description"]
    try:
        desc = generate_image_description(
            image_path=image_path,
            api_endpoint=args.multimodal_endpoint,
            model_name=args.multimodal_model_name,
            generation_config=generation_config,
            vllm_api_key=args.vllm_api_key,
        )
    except Exception as exc:  # noqa: BLE001
        log_message("WARN", f"Failed to describe QA image {image_path}: {exc}")
        raise
    else:
        description_cache[cache_key] = {
            "status": "success",
            "description": desc,
            "image_path": os.path.abspath(image_path),
            "model": args.multimodal_model_name,
            "prompt_version": IMAGE_DESCRIPTION_PROMPT_VERSION,
        }
    return desc


def build_image_lines(
    side: str,
    image_paths: Sequence[str],
    args: Namespace,
    generation_config: Dict[str, Any],
    description_cache: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    """Build image description lines and retain only existing image paths."""
    image_lines: List[str] = []
    existing_paths: List[str] = []
    for idx, image_path in enumerate(image_paths):
        if not os.path.exists(image_path):
            log_message("WARN", f"QA image not found: {image_path}")
            continue
        desc = describe_qa_image(image_path, args, generation_config, description_cache)
        image_lines.append(f"[{side} image {side}_img_{idx}: {desc}]")
        existing_paths.append(os.path.abspath(image_path))
    return image_lines, existing_paths


def build_qa_node(
    case: Dict[str, Any],
    args: Namespace,
    generation_config: Dict[str, Any],
    description_cache: Dict[str, Any],
) -> TextNode | None:
    """Convert one cleaned QA case into a vector node."""
    case_uid = str(case.get("case_uid") or "").strip()
    if not case_uid:
        log_message("WARN", "Skipping QA case without case_uid.")
        return None

    question_text, question_images = collect_text_and_images(case.get("questions", []))
    answer_text, answer_images = collect_text_and_images(case.get("answers", []))

    question_image_lines, question_existing_paths = build_image_lines(
        "question",
        question_images,
        args,
        generation_config,
        description_cache,
    )
    answer_image_lines, answer_existing_paths = build_image_lines(
        "answer",
        answer_images,
        args,
        generation_config,
        description_cache,
    )

    all_image_paths = question_existing_paths + answer_existing_paths
    image_lines = question_image_lines + answer_image_lines
    if not question_text and not answer_text and not all_image_paths:
        log_message("WARN", f"Skipping empty QA case: {case_uid}")
        return None

    text = (
        f"case_uid: {case_uid}\n\n"
        f"question:\n{question_text}\n\n"
        f"answer:\n{answer_text}\n\n"
        f"has_image: {bool(all_image_paths)}\n\n"
        f"images:\n" + "\n".join(image_lines)
    ).strip()
    return TextNode(
        id_=f"qa::{case_uid}",
        text=text,
        metadata={
            "type": "historical_qa",
            "case_uid": case_uid,
            "source_case_uids": json.dumps(case.get("source_case_uids", []), ensure_ascii=False),
            "image_paths": serialize_image_paths(all_image_paths),
        },
    )


def batched(items: Sequence[TextNode], batch_size: int) -> Iterable[Sequence[TextNode]]:
    """Yield non-empty fixed-size batches."""
    for start in range(0, len(items), batch_size):
        yield items[start:start + batch_size]


def build_qa_index(args: Namespace) -> None:
    """Build or append a QA vector index from cleaned QA cases."""
    log_section("Build QA Index")
    validate_model_path(args.multimodal_model_name, "--multimodal-model-name")
    setup_models(args)
    generation_config = build_generation_config(
        top_k=args.sampling_top_k,
        top_p=args.top_p,
        temperature=args.temperature,
        thinking_token_budget=None,
    )

    cases = load_qa_cases(args.qa_json_path)
    log_message("INFO", f"Loaded {len(cases)} QA case(s) from {args.qa_json_path}.")

    if args.rebuild_qa:
        if os.path.exists(args.qa_state_file):
            os.remove(args.qa_state_file)
        processed_case_uids: Set[str] = set()
        overwrite = True
        log_message("INFO", "Rebuild mode enabled: existing QA collection and state will be reset.")
    else:
        processed_case_uids = load_processed_case_state(args.qa_state_file)
        overwrite = False
        log_message("INFO", f"Append mode: {len(processed_case_uids)} case(s) already tracked as processed.")

    ensure_qa_metadata_schema(args.db_path, args.qa_collection_name, overwrite=overwrite)
    vector_store = setup_qa_vector_store(args, overwrite=overwrite)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex([], storage_context=storage_context)

    description_cache = load_cache(args.qa_cache_file)
    if prune_image_description_cache(description_cache):
        save_cache(args.qa_cache_file, description_cache)
    nodes: List[TextNode] = []
    skipped_existing = 0

    for case in tqdm(
        cases,
        desc=fit_progress_desc("Preparing QA cases"),
        dynamic_ncols=True,
    ):
        case_uid = str(case.get("case_uid") or "").strip()
        if case_uid in processed_case_uids:
            skipped_existing += 1
            continue
        try:
            node = build_qa_node(
                case, args, generation_config, description_cache
            )
        except Exception as exc:
            log_message(
                "ERROR",
                f"Failed to prepare QA case {case_uid}: "
                f"{type(exc).__name__}: {exc}",
            )
            save_cache(args.qa_cache_file, description_cache)
            continue
        if node is None:
            continue
        nodes.append(node)
        processed_case_uids.add(case_uid)

        if len(nodes) >= args.insert_batch_size:
            index.insert_nodes(nodes)
            save_processed_case_state(args.qa_state_file, processed_case_uids)
            save_cache(args.qa_cache_file, description_cache)
            log_message("OK", f"Inserted batch of {len(nodes)} QA node(s).")
            nodes = []

    for batch in batched(nodes, args.insert_batch_size):
        index.insert_nodes(list(batch))
        log_message("OK", f"Inserted final batch of {len(batch)} QA node(s).")

    save_processed_case_state(args.qa_state_file, processed_case_uids)
    save_cache(args.qa_cache_file, description_cache)
    log_message(
        "OK",
        f"QA index build completed for collection '{args.qa_collection_name}'. "
        f"processed={len(processed_case_uids)} skipped_existing={skipped_existing}",
    )


def get_parser() -> argparse.ArgumentParser:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Build a standalone Milvus vector index from cleaned QA cases."
    )
    parser.add_argument(
        "--qa-json-path",
        default=str(SCRIPT_DIR / "qalist.cleaned.json"),
        help="Path to qalist.cleaned.json exported from qalist.xlsx.",
    )
    parser.add_argument(
        "--qa-collection-name",
        default=QA_COLLECTION_NAME,
        help="Milvus collection name for historical QA cases.",
    )
    parser.add_argument(
        "--db-path",
        default=str(SCRIPT_DIR / "milvus_qa.db"),
        help="Path to Milvus database.",
    )
    parser.add_argument(
        "--rebuild-qa",
        action="store_true",
        help="Rebuild the QA collection and reset processed-case state.",
    )
    parser.add_argument(
        "--qa-cache-file",
        default=str(SCRIPT_DIR / "qa_image_descriptions_cache.json"),
        help="Cache file for QA image descriptions.",
    )
    parser.add_argument(
        "--qa-state-file",
        default=str(SCRIPT_DIR / "qa_processed_cases.json"),
        help="State file used to skip already inserted QA cases in append mode.",
    )
    parser.add_argument(
        "--insert-batch-size",
        type=int,
        default=64,
        help="Number of QA nodes inserted per batch.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="Served model name for embeddings.",
    )
    parser.add_argument(
        "--embedding-tokenizer",
        default=DEFAULT_EMBEDDING_TOKENIZER,
        help="Local tokenizer path for embedding token splitting.",
    )
    parser.add_argument(
        "--embedding-endpoint",
        default=DEFAULT_EMBEDDING_ENDPOINT,
        help="Base URL for embedding service.",
    )
    parser.add_argument(
        "--vllm-api-key",
        default=DEFAULT_VLLM_API_KEY,
        help="API key for vLLM-compatible services.",
    )
    parser.add_argument(
        "--multimodal-endpoint",
        default=DEFAULT_MULTIMODAL_ENDPOINT,
        help="vLLM multimodal service endpoint for image descriptions.",
    )
    parser.add_argument(
        "--multimodal-model-name",
        default=DEFAULT_MULTIMODAL_MODEL,
        help="Model name for multimodal image description.",
    )
    parser.add_argument(
        "--sampling-top-k",
        type=int,
        default=DEFAULT_SAMPLING_TOP_K,
        help="Shared sampling top-k for image description calls.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_NON_THINKING_TOP_P,
        help="Non-thinking top-p for image description calls.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_NON_THINKING_TEMPERATURE,
        help="Non-thinking temperature for image description calls.",
    )
    return parser


def main() -> None:
    args = get_parser().parse_args()
    if args.insert_batch_size <= 0:
        raise ValueError("--insert-batch-size must be positive.")
    build_qa_index(args)


if __name__ == "__main__":
    main()
