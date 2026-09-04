"""Command-line entry point for index construction."""

import argparse

from rag_common import add_index_arguments, init_index_config
from rag_common.defaults import DEFAULT_IMAGE_CACHE_PATH

from .workflow import build_index


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a dense+BM25 Milvus index from Markdown and images",
    )
    add_index_arguments(parser)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild index and overwrite existing Milvus data",
    )
    parser.add_argument(
        "--cache-file",
        default=DEFAULT_IMAGE_CACHE_PATH,
        help="Cache file for image descriptions",
    )
    source_group = parser.add_mutually_exclusive_group(required=False)
    source_group.add_argument(
        "--markdown-file",
        help="Path to a single Markdown file",
    )
    source_group.add_argument(
        "--input-dir",
        default="/data/zirui/Kbase/md_cleaned",
        help="Path to directory containing Markdown files (recursive)",
    )
    return parser


def main() -> None:
    args = get_parser().parse_args()
    build_index(args, init_index_config(args))


if __name__ == "__main__":
    main()
