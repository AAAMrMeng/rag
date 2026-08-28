"""Command-line entry point for hybrid retrieval and answer synthesis."""

import argparse

from rag_common import add_common_arguments, init_config

from .workflow import run_query


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Query a dense+BM25 Milvus index",
    )
    add_common_arguments(parser)
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Enable interactive Q&A mode",
    )
    return parser


def main() -> None:
    args = get_parser().parse_args()
    run_query(args, init_config(args))


if __name__ == "__main__":
    main()
