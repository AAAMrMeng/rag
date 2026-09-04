"""Dense+sparse Milvus vector-store construction."""

from llama_index.core import Settings
from llama_index.vector_stores.milvus import MilvusVectorStore

from rag_common import (
    create_milvus_vector_store,
    log_message,
)


def setup_vector_store(
    db_path: str,
    overwrite: bool = True,
) -> MilvusVectorStore:
    """Initialize the dense+sparse Milvus vector store used for indexing."""
    sample_embedding = Settings.embed_model.get_text_embedding("test")
    log_message("INFO", f"Embedding dimension: {len(sample_embedding)}")
    return create_milvus_vector_store(
        db_path,
        overwrite=overwrite,
        dim=len(sample_embedding),
    )
