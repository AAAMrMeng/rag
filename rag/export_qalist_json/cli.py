"""Command-line entry point."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from .llm_client import (
    DEFAULT_CLEANING_USAGE_LOG,
    ClientConfig,
    OpenAICompatibleClient,
    UsageRecorder,
)
from .pipeline import ExportConfig, QalistExporter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Use an OpenAI-compatible LLM to clean qalist.xlsx into paired QA JSON."
    )
    parser.add_argument("--input", type=Path, default=Path("qalist.xlsx"))
    parser.add_argument("--output", type=Path, default=Path("qalist.llm.cleaned.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("qalist.llm.resume.json"))
    parser.add_argument(
        "--usage-log", type=Path, default=DEFAULT_CLEANING_USAGE_LOG,
        help="Append per-request token usage as JSONL (default: %(default)s).",
    )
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
    parser.add_argument("--audit-retries", type=int, default=1)
    parser.add_argument("--max-repair-rounds", type=int, default=1)
    parser.add_argument(
        "--retry-review", action="store_true",
        help="Reprocess review_required cases while reusing completed/discarded cases.",
    )
    parser.add_argument(
        "--no-coverage-audit", action="store_true",
        help="Disable independent evidence/coverage audit (not recommended for production).",
    )
    parser.add_argument(
        "--audit-report", type=Path, default=Path("qalist.llm.audit.json"),
        help="Write per-case audit decisions and review queue to this JSON file.",
    )
    parser.add_argument("--baseline-cleaned", type=Path)
    parser.add_argument("--baseline-evaluation", type=Path)
    parser.add_argument("--baseline-evaluation-checkpoint", type=Path)
    parser.add_argument(
        "--reclean-evaluation-failures", action="store_true",
        help="Also re-clean baseline cases whose evaluation failed (default: leave for re-evaluation).",
    )
    parser.add_argument(
        "--extra-target-uids", type=Path,
        help="JSON array or newline list of additional raw case_uids to reprocess.",
    )
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument(
        "--previous-max-tokens", type=int,
        help="旧断点使用自定义 max_tokens 时，提供原值以安全迁移续传签名。",
    )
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
    if min(args.api_retries, args.semantic_retries, args.audit_retries, args.max_repair_rounds) < 0:
        raise SystemExit("重试次数不能为负数")
    if args.max_cases is not None and args.max_cases < 1:
        raise SystemExit("--max-cases 必须大于 0")
    if args.previous_max_tokens is not None and args.previous_max_tokens < 1:
        raise SystemExit("--previous-max-tokens 必须大于 0")
    baseline_paths = (
        args.baseline_cleaned,
        args.baseline_evaluation,
        args.baseline_evaluation_checkpoint,
    )
    if any(path is not None for path in baseline_paths) != all(
        path is not None for path in baseline_paths
    ):
        raise SystemExit("增量模式必须同时提供三个 --baseline-* 文件")
    if args.extra_target_uids and not args.baseline_cleaned:
        raise SystemExit("--extra-target-uids 只能用于增量模式")
    if args.reclean_evaluation_failures and not args.baseline_cleaned:
        raise SystemExit("--reclean-evaluation-failures 只能用于增量模式")
    destinations = [args.output, args.checkpoint, args.audit_report]
    if len({path.resolve() for path in destinations}) != len(destinations):
        raise SystemExit("--output、--checkpoint 和 --audit-report 必须使用不同路径")
    inputs = [args.input] + [path for path in baseline_paths if path is not None]
    if {path.resolve() for path in destinations} & {path.resolve() for path in inputs}:
        raise SystemExit("输出文件不能覆盖源 XLSX 或基线文件")
    usage_path = args.usage_log
    if usage_path.resolve() in {path.resolve() for path in destinations + inputs}:
        raise SystemExit("--usage-log 不能与输入、输出、断点或审计文件共用路径")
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
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        previous_max_tokens=args.previous_max_tokens,
        response_format=args.response_format,
        coverage_audit=not args.no_coverage_audit,
        audit_retries=args.audit_retries,
        max_repair_rounds=args.max_repair_rounds,
        audit_report_path=args.audit_report,
        baseline_cleaned_path=args.baseline_cleaned,
        baseline_evaluation_path=args.baseline_evaluation,
        baseline_evaluation_checkpoint_path=args.baseline_evaluation_checkpoint,
        extra_target_uids_path=args.extra_target_uids,
        retry_review=args.retry_review,
        reclean_evaluation_failures=args.reclean_evaluation_failures,
    )
    try:
        result = QalistExporter(config, text_client, vision_client).run()
    finally:
        logging.info("模型用量日志 %s；本次运行汇总 %s", usage_path, usage_recorder.summary())
    summary = result.get("run_summary", {})
    logging.info(
        "完成：计划 %(planned)s，导出 %(exported)s，QA 对 %(qa_pairs)s，丢弃 %(discarded)s，"
        "待复核 %(review_required)s，跳过 %(skipped)s，失败 %(failed)s，"
        "本次计划 case 导出率 %(planned_case_export_rate).2f%%",
        summary,
    )
    return 1 if summary.get("failed") or usage_recorder.write_failures else 0
