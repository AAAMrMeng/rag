#!/usr/bin/env python3
"""将旧目录独有且未被新版本替换的 PDF 合并到新目录。"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import defaultdict
from pathlib import Path


REVISION_MARKER = "_REV_"


def document_id(path: Path) -> str:
    """从 Qualcomm PDF 文件名提取不含 revision 的稳定文档 ID。"""
    stem = path.stem
    prefix, marker, _ = stem.partition(REVISION_MARKER)
    return (prefix if marker else stem).casefold()


def pdf_files(directory: Path) -> list[Path]:
    """返回目录第一层中的 PDF，扩展名匹配不区分大小写。"""
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.casefold() == ".pdf"
        ),
        key=lambda path: path.name.casefold(),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_dir", type=Path, help="旧版 PDF 目录")
    parser.add_argument("new_dir", type=Path, help="新版 PDF 目录")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="实际执行复制；不指定时只预览将要复制和跳过的文件",
    )
    return parser.parse_args()


def validate_directories(old_dir: Path, new_dir: Path) -> None:
    for label, directory in (("旧目录", old_dir), ("新目录", new_dir)):
        if not directory.is_dir():
            raise ValueError(f"{label}不存在或不是目录：{directory}")
    if old_dir.resolve() == new_dir.resolve():
        raise ValueError("旧目录和新目录不能是同一个目录")


def main() -> int:
    args = parse_args()
    try:
        validate_directories(args.old_dir, args.new_dir)
    except ValueError as error:
        print(f"错误：{error}", file=sys.stderr)
        return 2

    old_pdfs = pdf_files(args.old_dir)
    new_pdfs = pdf_files(args.new_dir)

    new_by_id: dict[str, list[Path]] = defaultdict(list)
    new_names = {path.name.casefold() for path in new_pdfs}
    for path in new_pdfs:
        new_by_id[document_id(path)].append(path)

    already_present: list[Path] = []
    replaced: list[tuple[Path, list[Path]]] = []
    to_copy: list[Path] = []

    for old_pdf in old_pdfs:
        if old_pdf.name.casefold() in new_names:
            already_present.append(old_pdf)
            continue

        replacements = new_by_id.get(document_id(old_pdf))
        if replacements:
            replaced.append((old_pdf, replacements))
            continue

        to_copy.append(old_pdf)

    print(f"旧目录 PDF：{len(old_pdfs)}")
    print(f"新目录 PDF：{len(new_pdfs)}")
    print(f"同名已存在：{len(already_present)}")
    print(f"存在同 ID 新版本，跳过：{len(replaced)}")
    print(f"旧目录独有，待复制：{len(to_copy)}")

    if replaced:
        print("\n跳过的版本替换：")
        for old_pdf, replacements in replaced:
            replacement_names = ", ".join(path.name for path in replacements)
            print(f"  {old_pdf.name}")
            print(f"    -> {replacement_names}")

    if to_copy:
        heading = "\n正在复制：" if args.apply else "\n预览待复制："
        print(heading)
        for source in to_copy:
            destination = args.new_dir / source.name
            print(f"  {source.name}")
            if args.apply:
                # new_names 已做不区分大小写的冲突检查，copy2 同时保留时间戳。
                shutil.copy2(source, destination)

    if args.apply:
        print(f"\n完成：已复制 {len(to_copy)} 个 PDF 到 {args.new_dir}")
    else:
        print("\n当前为预览模式，未复制文件；确认后添加 --apply 执行。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
