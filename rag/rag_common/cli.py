"""Shared command-line options for the independent RAG modules."""

import argparse


def add_common_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add model, Milvus, chunking, retrieval, and generation options."""
    parser.add_argument(
        "--multimodal-endpoint",
        default="http://localhost:8002/v1",
        help="vLLM multi-modal service endpoint (for image description)",
    )
    parser.add_argument(
        "--multimodal-model-name",
        default="/data/zirui/models--nvidia--Qwen3.6-35B-A3B-NVFP4",
        help="Model name for multimodal service",
    )
    parser.add_argument(
        "--embedding-model",
        default="models--BAAI--bge-m3",
        help="Served model name for embeddings",
    )
    parser.add_argument(
        "--embedding-tokenizer",
        default="/data/zirui/models--BAAI--bge-m3",
        help="Local embedding tokenizer path used for safe token splitting",
    )
    parser.add_argument(
        "--chat-model",
        default="/data/zirui/models--nvidia--Qwen3.6-35B-A3B-NVFP4",
        help="Model name for chat",
    )
    parser.add_argument(
        "--vllm-api-key",
        default="EMPTY",
        help="API key for vLLM compatible services",
    )
    parser.add_argument(
        "--embedding-endpoint",
        default="http://localhost:8000/v1",
        help="Base URL for embedding service",
    )
    parser.add_argument(
        "--chat-endpoint",
        default="http://localhost:8002/v1",
        help="Base URL for chat service",
    )
    parser.add_argument(
        "--rerank-endpoint",
        default="http://localhost:8001/v1",
        help="Base URL for the vLLM rerank service",
    )
    parser.add_argument(
        "--rerank-model",
        default="models--BAAI--bge-reranker-v2-m3",
        help="Served model name for reranking",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable cross-encoder reranking",
    )
    parser.add_argument(
        "--db-path",
        default="./milvus_doc.db",
        help="Path to Milvus database",
    )
    parser.add_argument(
        "-c",
        "--chunk-size",
        type=int,
        default=1000,
        help="Chunk size for document splitting",
    )
    parser.add_argument(
        "-o",
        "--chunk-overlap",
        type=int,
        default=200,
        help="Chunk overlap for document splitting",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        "--retrieval-top-k",
        dest="retrieval_top_k",
        type=int,
        default=3,
        help="Number of reranked results used for answer synthesis",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=("dense", "sparse", "hybrid"),
        default="hybrid",
        help="Retrieval mode: dense vectors, BM25 sparse, or RRF hybrid",
    )
    parser.add_argument(
        "--candidate-top-k",
        "--hybrid-top-k",
        dest="hybrid_top_k",
        type=int,
        default=20,
        help="Number of candidates sent to the reranker in any retrieval mode",
    )
    parser.add_argument(
        "--sampling-top-k",
        type=int,
        default=20,
        help="Shared sampling top-k for all model generation calls",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Shared sampling top-p for all model generation calls",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Shared temperature for all model generation calls",
    )
    parser.add_argument(
        "--text-max-tokens",
        type=int,
        default=20480,
        help="Max output tokens for the text-only LLM path",
    )
    parser.add_argument(
        "--thinking-token-budget",
        type=int,
        default=1024,
        help="Max thinking/reasoning tokens to allow per generation request",
    )
    return parser
