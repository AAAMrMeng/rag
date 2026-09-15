"""Ragas-backed live execution, checkpointing, and aggregation."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .aggregation import aggregate_results
from .dataset import DATASET_SCHEMA_VERSION, load_dataset, parse_sample
from .fingerprint import local_path_content_fingerprint
from .metrics import build_final_result, calculate_deterministic_metrics
from .models import EvaluationSample
from .ragas_backend import RagasEvaluator
from .report import write_report
from .scoring import SCORE_VERSION, score_case
from kbase_storage import atomic_write_json, read_json, read_jsonl, write_jsonl

CHECKPOINT_VERSION = "4.0"


class RAGServiceProtocol(Protocol):
    def ask_with_trace(self, question: str, **kwargs: Any) -> Any: ...


@dataclass(frozen=True)
class EvaluationConfig:
    dataset_path: Path
    output_dir: Path
    max_samples: int | None = None
    use_multimodal: bool = True
    use_ragas: bool = True
    fail_fast: bool = False
    restart: bool = False

    def validate(self) -> None:
        if self.max_samples is not None and self.max_samples <= 0:
            raise ValueError("max_samples must be positive")


def _hash_json(value: Any) -> str:
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _sample_signature(sample: EvaluationSample, run_signature: str) -> str:
    return _hash_json({"sample": sample.to_dict(), "run_signature": run_signature})


def _path_fingerprint(value: str | Path) -> dict[str, Any]:
    """Fingerprint an index without depending on filesystem timestamps."""
    path = Path(value).expanduser().resolve()
    if not path.exists():
        return {"path": str(path), "exists": False, "sha256": None}
    content = local_path_content_fingerprint(path)
    return {
        "path": str(path),
        "exists": True,
        "file_count": content["file_count"],
        "total_bytes": content["total_bytes"],
        "sha256": content["sha256"],
        "processed_files_sha256": content["processed_files_sha256"],
    }


def _git_state() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]

    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", "-c", f"safe.directory={repo_root}", "-C", str(repo_root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return completed.stdout.strip()

    try:
        return {
            "commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
        }
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _code_fingerprint() -> dict[str, Any]:
    rag_root = Path(__file__).resolve().parents[1]
    paths = [rag_root / "rag_runtime.py"]
    for directory in (rag_root / "rag_retrieval", rag_root / "rag_evaluation"):
        paths.extend(sorted(directory.glob("*.py")))
    digest = hashlib.sha256()
    existing = [path for path in paths if path.is_file()]
    for path in existing:
        digest.update(path.relative_to(rag_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return {"file_count": len(existing), "sha256": digest.hexdigest()}


def _public_rag_config(rag_service: RAGServiceProtocol) -> dict[str, Any]:
    rag_config = getattr(rag_service, "config", None)
    if rag_config is None:
        return {}
    raw_rag_config = asdict(rag_config) if is_dataclass(rag_config) else vars(rag_config)
    return {
        key: value
        for key, value in raw_rag_config.items()
        if not any(
            marker in key.lower()
            for marker in ("api_key", "password", "secret", "authorization")
        )
    }


class EvaluationRunner:
    def __init__(
        self,
        config: EvaluationConfig,
        rag_service: RAGServiceProtocol,
        ragas_evaluator: RagasEvaluator | None = None,
    ) -> None:
        config.validate()
        if config.use_ragas and ragas_evaluator is None:
            raise ValueError("Ragas evaluation requires a RagasEvaluator")
        self.config = config
        self.rag_service = rag_service
        self.ragas_evaluator = ragas_evaluator

    def _manifest(self, samples: list[EvaluationSample]) -> dict[str, Any]:
        safe_rag_config = _public_rag_config(self.rag_service)
        index_fingerprint = (
            _path_fingerprint(safe_rag_config["db_path"])
            if safe_rag_config.get("db_path")
            else None
        )
        ragas = self.ragas_evaluator.manifest() if self.ragas_evaluator is not None else None
        return {
            "checkpoint_version": CHECKPOINT_VERSION,
            "dataset_schema_version": DATASET_SCHEMA_VERSION,
            "score_version": SCORE_VERSION,
            "dataset_path": str(self.config.dataset_path.resolve()),
            "dataset_hash": _hash_json([sample.to_dict() for sample in samples]),
            "use_multimodal": self.config.use_multimodal,
            "use_ragas": self.config.use_ragas,
            "git": _git_state(),
            "code_fingerprint": _code_fingerprint(),
            "index_fingerprint": index_fingerprint,
            "rag": safe_rag_config,
            "ragas": ragas,
        }

    def run(self) -> dict[str, Any]:
        samples = load_dataset(self.config.dataset_path)
        if self.config.max_samples is not None:
            samples = samples[: self.config.max_samples]
        output_dir = self.config.output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = output_dir / "checkpoint.json"
        manifest = self._manifest(samples)
        run_signature = _hash_json(manifest)
        if self.config.restart:
            checkpoint = {
                "version": CHECKPOINT_VERSION,
                "run_signature": run_signature,
                "cases": {},
            }
        else:
            checkpoint = read_json(
                checkpoint_path,
                {
                    "version": CHECKPOINT_VERSION,
                    "run_signature": run_signature,
                    "cases": {},
                },
            )
            if checkpoint.get("version") != CHECKPOINT_VERSION:
                raise RuntimeError("Evaluation checkpoint version is incompatible; use --restart")
            if checkpoint.get("run_signature") != run_signature:
                raise RuntimeError("Evaluation configuration or dataset changed; use --restart")
            if not isinstance(checkpoint.get("cases"), dict):
                raise RuntimeError("Evaluation checkpoint is malformed")
        atomic_write_json(
            output_dir / "manifest.json", {**manifest, "run_signature": run_signature}
        )
        atomic_write_json(checkpoint_path, checkpoint)

        for position, sample in enumerate(samples, start=1):
            signature = _sample_signature(sample, run_signature)
            previous = checkpoint["cases"].get(sample.sample_id)
            if (
                isinstance(previous, dict)
                and previous.get("status") == "completed"
                and previous.get("signature") == signature
            ):
                continue
            print(f"[rag-evaluation] {position}/{len(samples)} {sample.sample_id}")
            checkpoint["cases"][sample.sample_id] = {
                "status": "processing",
                "signature": signature,
            }
            atomic_write_json(checkpoint_path, checkpoint)
            try:
                rag_result = self.rag_service.ask_with_trace(
                    sample.question,
                    use_multimodal=self.config.use_multimodal,
                    generate_answer=True,
                )
                trace = rag_result.trace.to_dict()
                final_result = build_final_result(trace)
                deterministic = calculate_deterministic_metrics(
                    final_result,
                    trace,
                    expected_route=sample.expected_route,
                )
                ragas_metrics = None
                scoring_metrics = None
                evaluation_complete = False
                if self.config.use_ragas:
                    assert self.ragas_evaluator is not None
                    ragas_metrics = self.ragas_evaluator.evaluate(sample, trace)
                    scoring_metrics = ragas_metrics["scoring_metrics"]
                    evaluation_complete = bool(ragas_metrics["complete"])
                score = score_case(
                    deterministic,
                    scoring_metrics,
                    require_evaluation=True,
                    evaluation_complete=evaluation_complete,
                )
                result = {
                    "sample": sample.to_dict(),
                    "rag_result": final_result,
                    "deterministic_metrics": deterministic,
                    "evaluation_complete": evaluation_complete,
                    "ragas_metrics": ragas_metrics,
                    "score": score,
                }
                checkpoint["cases"][sample.sample_id] = {
                    "status": "completed",
                    "signature": signature,
                    "trace": trace,
                    "result": result,
                }
            except Exception as exc:
                checkpoint["cases"][sample.sample_id] = {
                    "status": "failed",
                    "signature": signature,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                atomic_write_json(checkpoint_path, checkpoint)
                if self.config.fail_fast:
                    raise
                continue
            atomic_write_json(checkpoint_path, checkpoint)

        ordered_records = [checkpoint["cases"].get(sample.sample_id, {}) for sample in samples]
        results = [
            record["result"]
            for record in ordered_records
            if record.get("status") == "completed"
        ]
        failures = [
            {
                "sample_id": sample.sample_id,
                "error_type": record.get("error_type", "Incomplete"),
                "error": record.get("error", "Sample did not complete"),
            }
            for sample, record in zip(samples, ordered_records)
            if record.get("status") != "completed"
        ]
        summary = _public_summary(results, failures)
        write_jsonl(output_dir / "results.jsonl", results)
        write_jsonl(
            output_dir / "traces.jsonl",
            (
                {
                    "sample_id": record["result"]["sample"]["sample_id"],
                    "trace": record["trace"],
                }
                for record in ordered_records
                if record.get("status") == "completed"
            ),
        )
        _write_evaluation_outputs(output_dir, results, failures, summary)
        return {"summary": summary, "results": results, "failures": failures}


def _public_summary(
    results: list[dict[str, Any]], failures: list[dict[str, Any]]
) -> dict[str, Any]:
    summary = aggregate_results(results, failures)
    summary["planned_cases"] = summary.pop("planned_samples")
    summary["completed_cases"] = summary.pop("completed_samples")
    summary["failed_cases"] = summary.pop("failed_samples")
    return summary


def _write_evaluation_outputs(
    output_dir: Path,
    results: list[dict[str, Any]],
    failures: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    write_jsonl(
        output_dir / "ragas_metrics.jsonl",
        (
            {"sample_id": row["sample"]["sample_id"], "ragas": row["ragas_metrics"]}
            for row in results
            if row.get("ragas_metrics") is not None
        ),
    )
    write_jsonl(output_dir / "failures.jsonl", failures)
    atomic_write_json(
        output_dir / "summary.json",
        {"generated_at": datetime.now(timezone.utc).isoformat(), "summary": summary},
    )
    write_report(output_dir / "report.md", summary, results)


def evaluate_saved_run(
    source_run: str | Path,
    output_dir: str | Path,
    ragas_evaluator: RagasEvaluator,
    *,
    restart: bool = False,
    fail_fast: bool = False,
) -> dict[str, Any]:
    """Evaluate saved production traces with Ragas without rerunning RAG."""
    source = Path(source_run).resolve()
    output = Path(output_dir).resolve()
    source_rows = read_jsonl(source / "results.jsonl")
    if not source_rows:
        raise ValueError("Source run contains no completed results")
    traces_path = source / "traces.jsonl"
    if not traces_path.is_file():
        raise ValueError("Source run does not contain traces.jsonl")
    source_traces = {
        row["sample_id"]: row["trace"] for row in read_jsonl(traces_path)
    }
    output.mkdir(parents=True, exist_ok=True)
    evaluator_manifest = ragas_evaluator.manifest()
    signature = _hash_json(
        {
            "source_results": _hash_json(source_rows),
            "source_traces": _hash_json(source_traces),
            "evaluator": evaluator_manifest,
            "score_version": SCORE_VERSION,
        }
    )
    checkpoint_path = output / "evaluation_checkpoint.json"
    if restart:
        checkpoint = {"version": CHECKPOINT_VERSION, "signature": signature, "cases": {}}
    else:
        checkpoint = read_json(
            checkpoint_path,
            {"version": CHECKPOINT_VERSION, "signature": signature, "cases": {}},
        )
        if (
            checkpoint.get("version") != CHECKPOINT_VERSION
            or checkpoint.get("signature") != signature
        ):
            raise RuntimeError("Ragas evaluation checkpoint is incompatible; use --restart")
    atomic_write_json(checkpoint_path, checkpoint)

    for row in source_rows:
        sample_id = row["sample"]["sample_id"]
        if checkpoint["cases"].get(sample_id, {}).get("status") == "completed":
            continue
        sample = parse_sample(row["sample"])
        try:
            trace = source_traces.get(sample_id)
            if trace is None:
                raise ValueError(f"Saved production trace is missing for {sample_id}")
            final_result = build_final_result(trace)
            deterministic = calculate_deterministic_metrics(
                final_result,
                trace,
                expected_route=sample.expected_route,
            )
            ragas_metrics = ragas_evaluator.evaluate(sample, trace)
            scoring_metrics = ragas_metrics["scoring_metrics"]
            evaluation_complete = bool(ragas_metrics["complete"])
            updated = {
                "sample": sample.to_dict(),
                "rag_result": final_result,
                "deterministic_metrics": deterministic,
            }
            updated["evaluation_complete"] = evaluation_complete
            updated["ragas_metrics"] = ragas_metrics
            updated["score"] = score_case(
                deterministic,
                scoring_metrics,
                require_evaluation=True,
                evaluation_complete=evaluation_complete,
            )
            checkpoint["cases"][sample_id] = {"status": "completed", "result": updated}
        except Exception as exc:
            checkpoint["cases"][sample_id] = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            atomic_write_json(checkpoint_path, checkpoint)
            if fail_fast:
                raise
            continue
        atomic_write_json(checkpoint_path, checkpoint)

    records = [
        checkpoint["cases"].get(row["sample"]["sample_id"], {})
        for row in source_rows
    ]
    results = [
        record["result"] for record in records if record.get("status") == "completed"
    ]
    failures = [
        {
            "sample_id": row["sample"]["sample_id"],
            "error_type": record.get("error_type", "Incomplete"),
            "error": record.get("error", "Sample did not complete"),
        }
        for row, record in zip(source_rows, records)
        if record.get("status") != "completed"
    ]
    summary = _public_summary(results, failures)
    write_jsonl(output / "results.jsonl", results)
    write_jsonl(
        output / "traces.jsonl",
        (
            {"sample_id": row["sample"]["sample_id"], "trace": source_traces[row["sample"]["sample_id"]]}
            for row in results
            if row["sample"]["sample_id"] in source_traces
        ),
    )
    _write_evaluation_outputs(output, results, failures, summary)
    atomic_write_json(
        output / "manifest.json",
        {
            "source_run": str(source),
            "run_signature": signature,
            "evaluator": evaluator_manifest,
            "score_version": SCORE_VERSION,
        },
    )
    return {"summary": summary, "results": results, "failures": failures}
