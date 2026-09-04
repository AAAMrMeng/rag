"""Command-line interface for the Feishu long-connection bot."""

import argparse
import asyncio
import os

from rag_runtime import RAGService, ServiceConfig

from .bot import run_bot
from .config import DEFAULT_CONFIG_PATH, load_config
from .preflight import (
    check_feishu_credentials,
    import_channel_class,
    run_rag_preflight,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Feishu long-connection RAG bot")
    parser.add_argument(
        "--config",
        default=os.getenv("FEISHU_CONFIG_FILE", str(DEFAULT_CONFIG_PATH)),
        help="Path to the Feishu TOML configuration file",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate credentials, SDK, model services, and Milvus without connecting",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    feishu_config = load_config(args.config)
    rag_config = ServiceConfig.from_env()

    import_channel_class()
    check_feishu_credentials(feishu_config)
    run_rag_preflight(
        rag_config,
        require_index=rag_config.preload_index or args.check,
    )
    if args.check:
        rag = RAGService(rag_config)
        print("[feishu-longconn][check] loading Milvus index...")
        rag.get_index()
        print("[feishu-longconn][check] all checks passed")
        return

    try:
        asyncio.run(run_bot(feishu_config, rag_config))
    except KeyboardInterrupt:
        print("\n[feishu-longconn] stopped")
