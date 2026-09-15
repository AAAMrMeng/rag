"""Command-line interface for Ragas evaluation and run comparison."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from .comparison import compare_runs, save_comparison
from .dataset import load_dataset
from .ragas_backend import RagasConfig, RagasDependencyError, RagasEvaluator
from .reasoning import REASONING_MODES, REASONING_PROFILES
from .runner import EvaluationConfig, EvaluationRunner, evaluate_saved_run

if TYPE_CHECKING:
    from rag_runtime import ServiceConfig


def _json_object(value: str) -> dict[str, object]:
    source = value
    if value.startswith("@"):
        path = Path(value[1:]).expanduser()
        try:
            source = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise argparse.ArgumentTypeError(
                f"cannot read Ragas LLM extra-body file {path}: {exc}"
            ) from exc
    try:
        payload = json.loads(source)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            f"Ragas LLM extra body is not valid JSON: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise argparse.ArgumentTypeError("Ragas LLM extra body must be a JSON object")
    return payload


def _add_ragas_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--ragas-llm-base-url",
        default=os.getenv("RAG_EVAL_RAGAS_LLM_BASE_URL", ""),
        help="OpenAI-compatible endpoint for the Ragas evaluator LLM",
    )
    parser.add_argument(
        "--ragas-llm-model",
        default=os.getenv("RAG_EVAL_RAGAS_LLM_MODEL", ""),
        help="Model used by Ragas LLM-based metrics",
    )
    parser.add_argument(
        "--ragas-llm-api-key",
        default=os.getenv("RAG_EVAL_RAGAS_LLM_API_KEY", ""),
        help="Evaluator LLM API key (prefer the environment variable)",
    )
    parser.add_argument(
        "--ragas-embedding-model",
        default=os.getenv("RAG_EVAL_RAGAS_EMBEDDING_MODEL", ""),
        help="Evaluator embedding model; defaults to the production embedding model",
    )
    parser.add_argument(
        "--ragas-embedding-base-url",
        default=os.getenv("RAG_EVAL_RAGAS_EMBEDDING_BASE_URL", ""),
        help="Evaluator embedding endpoint; defaults to the production embedding endpoint",
    )
    parser.add_argument(
        "--ragas-embedding-api-key",
        default=os.getenv("RAG_EVAL_RAGAS_EMBEDDING_API_KEY", ""),
        help="Evaluator embedding API key; defaults to the production vLLM API key",
    )
    parser.add_argument("--ragas-timeout", type=float, default=600.0)
    parser.add_argument("--ragas-retries", type=int, default=2)
    parser.add_argument("--ragas-max-tokens", type=int, default=4096)
    parser.add_argument(
        "--ragas-llm-profile",
        choices=REASONING_PROFILES,
        default=os.getenv("RAG_EVAL_RAGAS_LLM_PROFILE", "passthrough"),
        help="Provider profile used to translate normalized reasoning controls",
    )
    parser.add_argument(
        "--ragas-reasoning-mode",
        choices=REASONING_MODES,
        default=os.getenv("RAG_EVAL_RAGAS_REASONING_MODE", "default"),
        help="Normalized evaluator reasoning mode (default: provider/model default)",
    )
    parser.add_argument(
        "--ragas-thinking-budget",
        type=int,
        default=os.getenv("RAG_EVAL_RAGAS_THINKING_BUDGET") or None,
        help="Exact reasoning-token budget for profiles that support it",
    )
    parser.add_argument(
        "--ragas-llm-extra-body",
        type=_json_object,
        default=os.getenv("RAG_EVAL_RAGAS_LLM_EXTRA_BODY", "{}"),
        metavar="JSON|@FILE",
        help="Custom top-level request fields; valid only with profile=custom",
    )
    parser.add_argument(
        "--ragas-concise-prompt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Inject the concise/no-chain-of-thought system prompt into every Ragas "
            "LLM request (default: enabled)"
        ),
    )
    parser.add_argument(
        "--ragas-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate trace images with Ragas multimodal metrics (default: enabled)",
    )
    parser.add_argument("--ragas-max-images", type=int, default=10)


def _ragas_from_args(args: argparse.Namespace) -> RagasEvaluator:
    llm_base_url = args.ragas_llm_base_url or (
        "https://api.deepseek.com"
        if args.ragas_llm_profile == "deepseek"
        else ""
    )
    llm_api_key = args.ragas_llm_api_key or (
        os.getenv("DEEPSEEK_API_KEY", "")
        if args.ragas_llm_profile == "deepseek"
        else ""
    )
    if not llm_base_url or not args.ragas_llm_model:
        raise SystemExit(
            "Ragas requires --ragas-llm-base-url and --ragas-llm-model, or "
            "RAG_EVAL_RAGAS_LLM_BASE_URL and RAG_EVAL_RAGAS_LLM_MODEL"
        )
    embedding_base_url = args.ragas_embedding_base_url or getattr(
        args, "embedding_endpoint", ""
    )
    embedding_model = args.ragas_embedding_model or getattr(
        args, "embedding_model", ""
    )
    if not embedding_base_url or not embedding_model:
        raise SystemExit(
            "Ragas requires an evaluator embedding endpoint and model; provide "
            "--ragas-embedding-base-url and --ragas-embedding-model"
        )
    try:
        return RagasEvaluator(
            RagasConfig(
                base_url=llm_base_url,
                model=args.ragas_llm_model,
                api_key=llm_api_key,
                embedding_base_url=embedding_base_url,
                embedding_model=embedding_model,
                embedding_api_key=(
                    args.ragas_embedding_api_key
                    or getattr(args, "vllm_api_key", "")
                ),
                timeout=args.ragas_timeout,
                retries=args.ragas_retries,
                max_tokens=args.ragas_max_tokens,
                reasoning_profile=args.ragas_llm_profile,
                reasoning_mode=args.ragas_reasoning_mode,
                thinking_budget=args.ragas_thinking_budget,
                llm_extra_body=args.ragas_llm_extra_body,
                concise_prompt=args.ragas_concise_prompt,
                include_images=args.ragas_images,
                max_images=args.ragas_max_images,
            )
        )
    except (RagasDependencyError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


def _service_config(args: argparse.Namespace) -> ServiceConfig:
    from rag_common import init_config
    from rag_runtime import ServiceConfig

    config = init_config(args)
    return ServiceConfig(
        embedding_model=config["embedding_model"],
        embedding_tokenizer=config["embedding_tokenizer"],
        chat_model=config["chat_model"],
        multimodal_model_name=config["multimodal_model_name"],
        vllm_api_key=config["vllm_api_key"],
        embedding_endpoint=config["embedding_endpoint"],
        chat_endpoint=config["chat_endpoint"],
        multimodal_endpoint=config["multimodal_endpoint"],
        rerank_endpoint=config["rerank_endpoint"],
        rerank_model=config["rerank_model"],
        rerank_enabled=config["rerank_enabled"],
        preload_index=False,
        db_path=config["db_path"],
        retrieval_top_k=config["retrieval_top_k"],
        retrieval_mode=config["retrieval_mode"],
        hybrid_top_k=config["hybrid_top_k"],
        text_max_tokens=config["text_max_tokens"],
        thinking_token_budget=config["generation_config"]["thinking_token_budget"],
        sampling_top_k=config["generation_config"]["top_k"],
        top_p=config["generation_config"]["top_p"],
        temperature=config["generation_config"]["temperature"],
        presence_penalty=config["generation_config"]["presence_penalty"],
        repetition_penalty=config["generation_config"]["repetition_penalty"],
        non_thinking_top_p=config["non_thinking_generation_config"]["top_p"],
        non_thinking_temperature=config["non_thinking_generation_config"]["temperature"],
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the production document RAG pipeline with Ragas"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser(
        "run", help="Run RAG and evaluate the resulting production trace with Ragas"
    )
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--max-samples", type=int)
    run.add_argument("--multimodal", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument(
        "--ragas",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Ragas immediately; --no-ragas saves traces for later evaluation",
    )
    run.add_argument("--restart", action="store_true")
    run.add_argument("--fail-fast", action="store_true")
    try:
        from rag_common import add_common_arguments

        add_common_arguments(run)
    except ModuleNotFoundError:
        _add_fallback_rag_arguments(run)
    _add_ragas_arguments(run)

    evaluate = subparsers.add_parser(
        "evaluate", help="Evaluate saved production traces with Ragas"
    )
    evaluate.add_argument("--source-run", type=Path, required=True)
    evaluate.add_argument("--output-dir", type=Path, required=True)
    evaluate.add_argument("--restart", action="store_true")
    evaluate.add_argument("--fail-fast", action="store_true")
    _add_ragas_arguments(evaluate)

    compare = subparsers.add_parser("compare", help="Paired comparison of two completed runs")
    compare.add_argument("--run-a", type=Path, required=True)
    compare.add_argument("--run-b", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)

    validate = subparsers.add_parser("validate", help="Validate a benchmark without running RAG")
    validate.add_argument("--dataset", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        samples = load_dataset(args.dataset)
        print(json.dumps({"valid": True, "samples": len(samples)}, ensure_ascii=False))
        return 0
    if args.command == "compare":
        result = compare_runs(args.run_a, args.run_b)
        save_comparison(args.output, result)
        print(json.dumps(result["overall"], ensure_ascii=False, indent=2))
        return 0
    if args.command == "evaluate":
        result = evaluate_saved_run(
            args.source_run,
            args.output_dir,
            _ragas_from_args(args),
            restart=args.restart,
            fail_fast=args.fail_fast,
        )
    else:
        ragas_evaluator = _ragas_from_args(args) if args.ragas else None
        from rag_runtime import RAGService

        runner = EvaluationRunner(
            EvaluationConfig(
                dataset_path=args.dataset,
                output_dir=args.output_dir,
                max_samples=args.max_samples,
                use_multimodal=args.multimodal,
                use_ragas=args.ragas,
                fail_fast=args.fail_fast,
                restart=args.restart,
            ),
            RAGService(_service_config(args)),
            ragas_evaluator,
        )
        result = runner.run()
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 1 if result["summary"]["failed_cases"] else 0


def _add_fallback_rag_arguments(parser: argparse.ArgumentParser) -> None:
    """Keep validate/compare/help usable before optional RAG dependencies are installed."""
    parser.add_argument("--multimodal-endpoint", default="http://localhost:8002/v1")
    parser.add_argument(
        "--multimodal-model-name",
        default="/data/zirui/models--nvidia--Qwen3.6-35B-A3B-NVFP4",
    )
    parser.add_argument("--embedding-model", default="models--BAAI--bge-m3")
    parser.add_argument(
        "--embedding-tokenizer", default="/data/zirui/models--BAAI--bge-m3"
    )
    parser.add_argument("--vllm-api-key", default="EMPTY")
    parser.add_argument("--embedding-endpoint", default="http://localhost:8000/v1")
    parser.add_argument(
        "--db-path",
        default=str(Path(__file__).resolve().parents[1] / "milvus_doc.db"),
    )
    parser.add_argument("--sampling-top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--presence-penalty", type=float, default=1.5)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--non-thinking-temperature", type=float, default=0.7)
    parser.add_argument("--non-thinking-top-p", type=float, default=0.8)
    parser.add_argument("--thinking-token-budget", type=int, default=1024)
    parser.add_argument(
        "--chat-model",
        default="/data/zirui/models--nvidia--Qwen3.6-35B-A3B-NVFP4",
    )
    parser.add_argument("--chat-endpoint", default="http://localhost:8002/v1")
    parser.add_argument("--rerank-endpoint", default="http://localhost:8001/v1")
    parser.add_argument("--rerank-model", default="models--BAAI--bge-reranker-v2-m3")
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--retrieval-top-k", "--top-k", dest="retrieval_top_k", type=int, default=3
    )
    parser.add_argument(
        "--retrieval-mode", choices=("dense", "sparse", "hybrid"), default="hybrid"
    )
    parser.add_argument(
        "--hybrid-top-k", "--candidate-top-k", dest="hybrid_top_k", type=int, default=20
    )
    parser.add_argument("--text-max-tokens", type=int, default=4096)
