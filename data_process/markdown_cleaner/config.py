"""Command-line configuration for MinerU Markdown cleaning."""

import argparse
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = PROJECT_ROOT / "md"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "md_cleaned"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Clean MinerU Markdown and export it with existing local rendering "
            "dependencies while preserving relative paths."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"MinerU Markdown root (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Cleaned output root (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory after cleaning succeeds",
    )
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted export and reuse completed Markdown files",
    )
    checkpoint_group.add_argument(
        "--restart",
        action="store_true",
        help="Discard an interrupted export and start it again",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)
