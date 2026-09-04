"""Public shared API for the RAG index-building and retrieval packages."""

from .api_client import api_headers, api_url, chat_response_text
from .cli import add_common_arguments, add_index_arguments
from .config import init_config, init_index_config
from .console import fit_progress_desc, log_message, log_section, preview_text
from .embedding import (
    MAX_EMBEDDING_TEXT_TOKENS,
    SafeOpenAILikeEmbedding,
    get_embedding_tokenizer,
    setup_models,
    split_text_by_token_limit,
)
from .generation import (
    apply_generation_config,
    build_generation_config,
    validate_generation_config,
)
from .http import configured_timeout, post_json
from .media import encode_image_data_url
from .milvus import (
    BM25_FUNCTION_NAME,
    COLLECTION_NAME,
    METADATA_FIELDS,
    METADATA_FIELD_TYPES,
    MILVUS_GRPC_OPTIONS,
    SPARSE_EMBEDDING_FIELD,
    create_milvus_vector_store,
    ensure_metadata_schema,
    get_bm25_function,
    get_collection_field_names,
    get_milvus_connection_args,
    get_milvus_grpc_options,
)
from .state import (
    file_sha256,
    get_processed_files_state,
    image_description_cache_key,
    load_index_state,
    load_cache,
    parse_image_paths,
    prune_image_description_cache,
    save_cache,
    save_index_state,
    save_processed_files_state,
    serialize_image_paths,
)

__all__ = [
    "BM25_FUNCTION_NAME",
    "COLLECTION_NAME",
    "MAX_EMBEDDING_TEXT_TOKENS",
    "MILVUS_GRPC_OPTIONS",
    "METADATA_FIELDS",
    "METADATA_FIELD_TYPES",
    "SPARSE_EMBEDDING_FIELD",
    "SafeOpenAILikeEmbedding",
    "api_headers",
    "api_url",
    "add_common_arguments",
    "add_index_arguments",
    "apply_generation_config",
    "build_generation_config",
    "chat_response_text",
    "create_milvus_vector_store",
    "configured_timeout",
    "encode_image_data_url",
    "ensure_metadata_schema",
    "file_sha256",
    "fit_progress_desc",
    "get_bm25_function",
    "get_collection_field_names",
    "get_embedding_tokenizer",
    "get_milvus_connection_args",
    "get_milvus_grpc_options",
    "get_processed_files_state",
    "image_description_cache_key",
    "init_config",
    "init_index_config",
    "load_cache",
    "load_index_state",
    "log_message",
    "log_section",
    "parse_image_paths",
    "post_json",
    "prune_image_description_cache",
    "preview_text",
    "save_cache",
    "save_index_state",
    "save_processed_files_state",
    "serialize_image_paths",
    "setup_models",
    "split_text_by_token_limit",
    "validate_generation_config",
]
