"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from .llm_client import ClientConfig, OpenAICompatibleClient
from .pipeline import ExportConfig, QalistExporter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Use an OpenAI-compatible LLM to clean qalist.xlsx into paired QA JSON."
    )
    parser.add_argument("--input", type=Path, default=Path("qalist.xlsx"))
    parser.add_argument("--output", type=Path, default=Path("qalist.llm.cleaned.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("qalist.llm.resume.json"))
    parser.add_argument("--image-dir", type=Path, default=Path("qalist_llm_images"))
    parser.add_argument("--base-url", default=os.getenv("QALIST_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("QALIST_API_KEY", ""))
    parser.add_argument("--model", default=os.getenv("QALIST_MODEL", ""))
    parser.add_argument("--vision-base-url", default=os.getenv("QALIST_VISION_BASE_URL", ""))
    parser.add_argument("--vision-api-key", default=os.getenv("QALIST_VISION_API_KEY", ""))
    parser.add_argument("--vision-model", default=os.getenv("QALIST_VISION_MODEL", ""))
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--api-retries", type=int, default=3)
    parser.add_argument("--semantic-retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument(
        "--response-format",
        choices=("auto", "json_schema", "json_object", "none"),
        default="auto",
    )
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--absolute-image-paths", action="store_true")
    parser.add_argument(
        "--include-all-qa-sheets",
        action="store_true",
        help="Also process non-numbered QA-like sheets such as historical backups.",
    )
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if not args.base_url:
        raise SystemExit("--base-url 或环境变量 QALIST_BASE_URL 必须提供")
    if not args.model:
        raise SystemExit("--model 或环境变量 QALIST_MODEL 必须提供")
    if args.api_retries < 0 or args.semantic_retries < 0:
        raise SystemExit("重试次数不能为负数")
    if args.max_cases is not None and args.max_cases < 1:
        raise SystemExit("--max-cases 必须大于 0")

    common = dict(
        timeout=args.timeout,
        retries=args.api_retries,
        response_format=args.response_format,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    text_client = OpenAICompatibleClient(
        ClientConfig(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            **common,
        )
    )
    vision_model = args.vision_model or args.model
    vision_base_url = args.vision_base_url or args.base_url
    vision_api_key = args.vision_api_key or args.api_key
    vision_client = OpenAICompatibleClient(
        ClientConfig(
            base_url=vision_base_url,
            api_key=vision_api_key,
            model=vision_model,
            **common,
        )
    )
    config = ExportConfig(
        input_path=args.input,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        image_dir=args.image_dir,
        model=args.model,
        vision_model=vision_model,
        semantic_retries=args.semantic_retries,
        absolute_image_paths=args.absolute_image_paths,
        fail_fast=args.fail_fast,
        max_cases=args.max_cases,
        include_all_qa_sheets=args.include_all_qa_sheets,
        text_service=text_client.endpoint,
        vision_service=vision_client.endpoint,
    )
    result = QalistExporter(config, text_client, vision_client).run()
    summary = result.get("run_summary", {})
    logging.info(
        "完成：计划 %(planned)s，导出 %(exported)s，丢弃 %(discarded)s，失败 %(failed)s",
        summary,
    )
    return 1 if summary.get("failed") else 0
