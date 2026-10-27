"""Command-line entry point for LLM-based cleaned-result evaluation."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from .evaluation import EvaluationConfig, QalistEvaluator
from .llm_client import (
    DEFAULT_EVALUATION_USAGE_LOG,
    ClientConfig,
    OpenAICompatibleClient,
    UsageRecorder,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate every cleaned qalist JSON case against the original xlsx with an "
            "OpenAI-compatible LLM and calculate usability metrics."
        )
    )
    parser.add_argument("--input", type=Path, default=Path("qalist.llm.cleaned.json"))
    parser.add_argument("--source-xlsx", type=Path)
    parser.add_argument("--output", type=Path, default=Path("qalist.llm.evaluation.json"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("qalist.llm.evaluation.resume.json")
    )
    parser.add_argument(
        "--usage-log", type=Path, default=DEFAULT_EVALUATION_USAGE_LOG,
        help="Append per-request token usage as JSONL (default: %(default)s).",
    )
    parser.add_argument("--image-dir", type=Path, default=Path("qalist_llm_images"))
    parser.add_argument(
        "--base-url",
        default=os.getenv("QALIST_EVAL_BASE_URL", os.getenv("QALIST_BASE_URL", "")),
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("QALIST_EVAL_API_KEY", os.getenv("QALIST_API_KEY", "")),
    )
    parser.add_argument(
        "--model", default=os.getenv("QALIST_EVAL_MODEL", os.getenv("QALIST_MODEL", ""))
    )
    parser.add_argument(
        "--vision-base-url",
        default=os.getenv(
            "QALIST_EVAL_VISION_BASE_URL", os.getenv("QALIST_VISION_BASE_URL", "")
        ),
    )
    parser.add_argument(
        "--vision-api-key",
        default=os.getenv(
            "QALIST_EVAL_VISION_API_KEY", os.getenv("QALIST_VISION_API_KEY", "")
        ),
    )
    parser.add_argument(
        "--vision-model",
        default=os.getenv(
            "QALIST_EVAL_VISION_MODEL", os.getenv("QALIST_VISION_MODEL", "")
        ),
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--api-retries", type=int, default=3)
    parser.add_argument("--semantic-retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--previous-max-tokens", type=int,
        help="旧断点使用自定义 max_tokens 时，提供原值以安全迁移续传签名。",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--response-format",
        choices=("auto", "json_schema", "json_object", "none"),
        default="auto",
    )
    parser.add_argument("--max-cases", type=int)
    parser.add_argument(
        "--include-all-qa-sheets",
        action="store_true",
        help="Use this when the cleaned file was generated with non-numbered QA sheets.",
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
        raise SystemExit(
            "--base-url 或环境变量 QALIST_EVAL_BASE_URL/QALIST_BASE_URL 必须提供"
        )
    if not args.model:
        raise SystemExit("--model 或环境变量 QALIST_EVAL_MODEL/QALIST_MODEL 必须提供")
    if args.api_retries < 0 or args.semantic_retries < 0:
        raise SystemExit("重试次数不能为负数")
    if args.max_cases is not None and args.max_cases < 1:
        raise SystemExit("--max-cases 必须大于 0")
    if args.previous_max_tokens is not None and args.previous_max_tokens < 1:
        raise SystemExit("--previous-max-tokens 必须大于 0")
    usage_path = args.usage_log
    protected_paths = [args.input, args.output, args.checkpoint]
    if args.source_xlsx is not None:
        protected_paths.append(args.source_xlsx)
    if usage_path.resolve() in {path.resolve() for path in protected_paths}:
        raise SystemExit("--usage-log 不能与输入、输出或断点文件共用路径")
    usage_recorder = UsageRecorder(usage_path)

    common = dict(
        timeout=args.timeout,
        retries=args.api_retries,
        response_format=args.response_format,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        usage_recorder=usage_recorder,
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
            usage_client_role="vision",
            **common,
        )
    )
    config = EvaluationConfig(
        input_path=args.input,
        source_path=args.source_xlsx,
        output_path=args.output,
        checkpoint_path=args.checkpoint,
        image_dir=args.image_dir,
        model=args.model,
        vision_model=vision_model,
        semantic_retries=args.semantic_retries,
        fail_fast=args.fail_fast,
        max_cases=args.max_cases,
        include_all_qa_sheets=args.include_all_qa_sheets,
        text_service=text_client.endpoint,
        vision_service=vision_client.endpoint,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        previous_max_tokens=args.previous_max_tokens,
        response_format=args.response_format,
        usage_log_path=usage_path,
    )
    try:
        result = QalistEvaluator(config, text_client, vision_client).run()
    finally:
        logging.info("模型用量日志 %s；本次运行汇总 %s", usage_path, usage_recorder.summary())
    summary = result["summary"]
    logging.info(
        (
            "评估完成：计划 %(planned_cases)s，成功 %(evaluated_cases)s，"
            "可用 %(usable_cases)s，不可用 %(unusable_cases)s，失败 %(failed_cases)s，"
            "可用率 %(usability_rate).2f%%，综合均分 %(average_score).2f，语义保持均分 "
            "%(average_semantic_fidelity_score).2f，RAG 适配均分 "
            "%(average_rag_readiness_score).2f，覆盖率 %(evaluation_coverage_rate).2f%%"
        ),
        summary,
    )
    return 1 if summary["failed_cases"] or usage_recorder.write_failures else 0
