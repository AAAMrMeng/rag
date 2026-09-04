"""Milvus schema and connection helpers shared by RAG modules."""

from typing import Any, Dict, Set

from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.vector_stores.milvus.utils import BM25BuiltInFunction
from pymilvus import DataType, MilvusClient

COLLECTION_NAME = "llamacollection"
SPARSE_EMBEDDING_FIELD = "sparse_embedding"
BM25_FUNCTION_NAME = "text_to_sparse_bm25"
METADATA_FIELDS = (
    "source_file",
    "source_fingerprint",
    "image_paths",
    "type",
    "chunk_index",
    "chunk_start",
    "chunk_end",
)
METADATA_FIELD_TYPES = (
    DataType.VARCHAR,
    DataType.VARCHAR,
    DataType.VARCHAR,
    DataType.VARCHAR,
    DataType.INT64,
    DataType.INT64,
    DataType.INT64,
)
MILVUS_GRPC_OPTIONS = {
    "grpc.keepalive_time_ms": 300_000,
    "grpc.keepalive_timeout_ms": 20_000,
    "grpc.keepalive_permit_without_calls": False,
}


def get_milvus_grpc_options() -> Dict[str, Any]:
    """Return conservative gRPC keepalive options for Milvus Lite."""
    return dict(MILVUS_GRPC_OPTIONS)


def get_milvus_connection_args(db_path: str) -> Dict[str, Any]:
    """Return shared connection arguments for direct Milvus clients."""
    return {
        "uri": db_path,
        "grpc_options": get_milvus_grpc_options(),
    }


def get_bm25_function() -> BM25BuiltInFunction:
    """Build the shared Milvus BM25 sparse embedding function."""
    return BM25BuiltInFunction(
        input_field_names="text",
        output_field_names=SPARSE_EMBEDDING_FIELD,
        function_name=BM25_FUNCTION_NAME,
    )


def create_milvus_vector_store(
    db_path: str,
    overwrite: bool,
    dim: int | None = None,
) -> MilvusVectorStore:
    """Create the shared dense+sparse Milvus vector-store configuration."""
    arguments: Dict[str, Any] = {
        "uri": db_path,
        "collection_name": COLLECTION_NAME,
        "overwrite": overwrite,
        "upsert_mode": True,
        "enable_dense": True,
        "enable_sparse": True,
        "sparse_embedding_field": SPARSE_EMBEDDING_FIELD,
        "sparse_embedding_function": get_bm25_function(),
        "hybrid_ranker": "RRFRanker",
        "hybrid_ranker_params": {"k": 60},
        "scalar_field_names": list(METADATA_FIELDS),
        "scalar_field_types": list(METADATA_FIELD_TYPES),
        "output_fields": list(METADATA_FIELDS),
        "use_async_client": False,
    }
    if dim is not None:
        arguments["dim"] = dim
    return MilvusVectorStore(**arguments)


def get_collection_field_names(db_path: str, collection_name: str) -> Set[str]:
    """Return the set of field names for an existing Milvus collection."""
    client = MilvusClient(**get_milvus_connection_args(db_path))
    try:
        if collection_name not in client.list_collections():
            return set()
        schema = client.describe_collection(collection_name)
        return {
            field["name"]
            for field in schema.get("fields", [])
            if "name" in field
        }
    finally:
        client.close()


def ensure_metadata_schema(
    db_path: str,
    collection_name: str,
) -> None:
    """Refuse to append to a collection missing required scalar metadata."""
    existing_fields = get_collection_field_names(db_path, collection_name)
    if not existing_fields:
        return
    missing_fields = [
        field for field in METADATA_FIELDS if field not in existing_fields
    ]
    if not missing_fields:
        return
    raise RuntimeError(
        f"Existing Milvus collection '{collection_name}' is missing metadata fields "
        f"{missing_fields}. This usually means the collection was created by an older "
        "schema. Re-run with --rebuild to recreate the collection."
    )
