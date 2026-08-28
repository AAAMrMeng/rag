#!/usr/bin/env python3
"""
从 PDF 中移除 ThunderSoft/导出类追踪叠加水印。

水印在内容流中表现为空属性的 Artifact 标记内嵌一张经仿射变换绘制的位图
（大号 Qualcomm、Confidential、时间戳、邮箱等均栅格在该图中），典型片段：

  /Artifact <<>> BDC
  q
  /GS0 gs
  <6 个数字> cm
  /Im0 Do
  Q
  EMC

不会匹配带 Type/Background、Pagination 等属性的 Artifact，避免误删幻灯片背景或页眉页脚版式。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import fitz

# 空字典 Artifact + 透明度 gs + 变换矩阵 + 绘制水印图
_WATERMARK_BLOCK = re.compile(
    rb"/Artifact\s*<<\s*>>\s*BDC\s*"
    rb"q\s*"
    rb"/GS\d+\s+gs\s*"
    rb"(?:[\d.eE+\-]+\s+){5}[\d.eE+\-]+\s+cm\s*"
    rb"/Im\d+\s+Do\s*"
    rb"Q\s*"
    rb"EMC\s*",
    re.DOTALL,
)


def strip_watermark_from_stream(data: bytes) -> tuple[bytes, int]:
    new_data, n = _WATERMARK_BLOCK.subn(b"", data)
    return new_data, n


def process_pdf(src: Path, dst: Path) -> int:
    doc = fitz.open(src)
    total = 0
    for page in doc:
        for xref in page.get_contents():
            raw = doc.xref_stream(xref)
            if not raw:
                continue
            new_raw, n = strip_watermark_from_stream(raw)
            if n:
                doc.update_stream(xref, new_raw)
                total += n
    doc.save(dst, garbage=4, deflate=True, clean=True)
    doc.close()
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description="移除 PDF 中斜向栅格追踪水印（Artifact<<>>+Im Do）")
    ap.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="PDF 路径；默认处理当前目录下全部 .pdf",
    )
    ap.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录（默认与源文件同目录，文件名加 _nowm）",
    )
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="直接覆盖源文件（请先自行备份）",
    )
    args = ap.parse_args()
    base = Path(__file__).resolve().parent
    paths = list(args.inputs) if args.inputs else sorted(base.glob("*.pdf"))
    paths = [p for p in paths if p.suffix.lower() == ".pdf" and not p.name.startswith(".")]
    if not paths:
        print("未找到 PDF。", file=sys.stderr)
        return 1

    out_dir = args.output_dir
    if args.in_place and out_dir is not None:
        print("不能同时使用 --in-place 与 --output-dir。", file=sys.stderr)
        return 1

    for src in paths:
        if not src.is_file():
            print(f"跳过（非文件）: {src}", file=sys.stderr)
            continue
        if args.in_place:
            dst = src
            tmp = src.with_suffix(src.suffix + ".tmp_nowm")
        elif out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            dst = out_dir / src.name
            tmp = dst
        else:
            dst = src.with_name(src.stem + "_nowm" + src.suffix)
            tmp = dst

        n = process_pdf(src, tmp if args.in_place else dst)
        if args.in_place and tmp != src:
            tmp.replace(src)
        print(f"{src.name}: 已移除 {n} 处水印内容块 -> {dst if not args.in_place else src}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
