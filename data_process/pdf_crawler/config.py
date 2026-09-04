"""Command-line configuration for the Qualcomm PDF crawler."""

import argparse
import math
from pathlib import Path

from .models import (
    DEFAULT_DOWNLOAD_TIMEOUT,
    TARGET_URL,
    VIEWER_CONTROL_STABILITY,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从 Qualcomm CreatePoint 检索并断点下载 PDF。"
    )
    parser.add_argument("--target-url", default=TARGET_URL, help="CreatePoint 搜索页 URL")
    parser.add_argument("--download-dir", type=Path, default=Path("qualcomm_pdfs"))
    parser.add_argument("--cache-file", type=Path, default=Path("pdf_links_cache.json"))
    parser.add_argument("--cookie-file", type=Path, default=Path("cookies.json"))
    parser.add_argument(
        "--viewer-cookie-header-file",
        type=Path,
        help="从文件导入 docs.qualcomm.com 的 Cookie 请求头并合并到 Cookie 文件",
    )
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--max-pages", type=int, default=55)
    parser.add_argument("--wait-time", type=int, default=30)
    parser.add_argument(
        "--download-timeout",
        type=int,
        default=DEFAULT_DOWNLOAD_TIMEOUT,
        help="等待 PDF 下载完成的最长秒数（默认 600）",
    )
    parser.add_argument("--scroll-delay", type=float, default=1.0)
    parser.add_argument("--download-delay", type=float, default=1.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--chrome-binary", type=Path)
    parser.add_argument("--chromedriver", type=Path)
    parser.add_argument(
        "--mode",
        choices=("ask", "crawl", "download"),
        default="ask",
        help="ask: 交互选择；crawl: 检索并下载；download: 仅下载缓存",
    )
    return parser


def parse_args() -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args()
    if (
        args.start_page < 1
        or args.max_pages < 1
        or args.wait_time < 1
        or args.download_timeout < 1
    ):
        parser.error(
            "--start-page、--max-pages、--wait-time 和 --download-timeout 必须大于 0"
        )
    if args.start_page > args.max_pages:
        parser.error("--start-page 不能大于 --max-pages")
    if args.wait_time < VIEWER_CONTROL_STABILITY:
        parser.error(
            f"--wait-time 不能小于查看器按钮稳定时间 "
            f"{VIEWER_CONTROL_STABILITY:g} 秒"
        )
    delays = (args.scroll_delay, args.download_delay)
    if not all(math.isfinite(delay) and delay >= 0 for delay in delays):
        parser.error("--scroll-delay 和 --download-delay 必须是有限的非负数")
    return args
