"""Command-line interface for the Markdown cleaner."""

import sys

from .config import parse_args
from .workflow import export_cleaned_tree


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        summary = export_cleaned_tree(
            args.input_dir,
            args.output_dir,
            overwrite=args.overwrite,
            resume=args.resume,
            restart=args.restart,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"[OK] Cleaned {summary.markdown_files} Markdown file(s).")
    print(
        f"[OK] Removed {summary.removed_blocks} noise block(s) and "
        f"{summary.removed_lines} source line(s)."
    )
    print(
        f"[OK] Copied {summary.copied_assets} existing local rendering "
        "dependency file(s)."
    )
    if summary.missing_assets:
        print(
            f"[WARN] Found {summary.missing_assets} missing local rendering "
            f"dependency reference(s). Report: {summary.missing_asset_report}"
        )
    print(
        f"[OK] Markdown characters: {summary.source_characters} -> "
        f"{summary.output_characters}."
    )
    print(f"[OK] Output: {summary.output_dir}")
    return 0
