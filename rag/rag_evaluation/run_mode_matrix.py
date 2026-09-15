"""Run the RAG evaluator across retrieval and reranking mode combinations."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from kbase_storage import atomic_write_json, read_json

from .fingerprint import local_path_content_fingerprint, processed_files_path


@dataclass(frozen=True)
class ModeSpec:
    name: str
    retrieval_mode: str
    rerank: bool


MODE_SPECS = (
    ModeSpec("dense", "dense", False),
    ModeSpec("sparse", "sparse", False),
    ModeSpec("hybrid", "hybrid", False),
    ModeSpec("dense_rerank", "dense", True),
    ModeSpec("sparse_rerank", "sparse", True),
    ModeSpec("hybrid_rerank", "hybrid", True),
)

_CONTROLLED_OPTIONS = {
    "--dataset",
    "--output-dir",
    "--retrieval-mode",
    "--rerank",
    "--no-rerank",
    "--restart",
}
_SECRET_OPTIONS = {
    "--ragas-llm-api-key",
    "--ragas-llm-extra-body",
    "--ragas-embedding-api-key",
    "--vllm-api-key",
}
_TERMINAL_STATUSES = frozenset(("completed", "failed", "dry_run"))
_DEFAULT_DB_PATH = str(Path(__file__).resolve().parents[1] / "milvus_doc.db")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_passthrough(values: Sequence[str]) -> list[str]:
    args = list(values)
    if args and args[0] == "--":
        args.pop(0)
    for value in args:
        option = value.split("=", 1)[0]
        if option in _CONTROLLED_OPTIONS:
            raise ValueError(
                f"{option} is controlled by the matrix runner and must not be "
                "included after --"
            )
    return args


def _extract_option(values: Sequence[str], option: str) -> tuple[list[str], str | None]:
    """Remove an option from passthrough arguments and return its final value."""
    remaining: list[str] = []
    found: str | None = None
    index = 0
    while index < len(values):
        value = values[index]
        if value == option:
            if index + 1 >= len(values):
                raise ValueError(f"{option} requires a value")
            found = values[index + 1]
            if not found:
                raise ValueError(f"{option} requires a non-empty value")
            index += 2
            continue
        prefix = f"{option}="
        if value.startswith(prefix):
            found = value[len(prefix) :]
            if not found:
                raise ValueError(f"{option} requires a non-empty value")
            index += 1
            continue
        remaining.append(value)
        index += 1
    return remaining, found


def _build_command(
    python: str,
    dataset: Path,
    output_dir: Path,
    mode: ModeSpec,
    passthrough: Sequence[str],
    restart: bool,
    db_path: str | None = None,
) -> list[str]:
    command = [
        python,
        "-m",
        "rag_evaluation",
        "run",
        "--dataset",
        str(dataset),
        "--output-dir",
        str(output_dir),
        "--retrieval-mode",
        mode.retrieval_mode,
        "--rerank" if mode.rerank else "--no-rerank",
    ]
    if restart:
        command.append("--restart")
    command.extend(passthrough)
    if db_path is not None:
        command.extend(("--db-path", db_path))
    return command


def _redacted(command: Sequence[str]) -> list[str]:
    result: list[str] = []
    hide_next = False
    for value in command:
        if hide_next:
            result.append("***")
            hide_next = False
            continue
        option, separator, _ = value.partition("=")
        if option in _SECRET_OPTIONS:
            if separator:
                result.append(f"{option}=***")
            else:
                result.append(value)
                hide_next = True
            continue
        result.append(value)
    return result


def _compact_evaluation_summary(output_dir: Path) -> dict[str, object] | None:
    payload = read_json(output_dir / "summary.json", None)
    if not isinstance(payload, dict):
        return None
    summary = payload.get("summary", payload)
    if not isinstance(summary, dict):
        return None
    names = (
        "planned_cases",
        "completed_cases",
        "failed_cases",
        "coverage_rate",
        "pass_rate",
        "strict_pass_rate",
        "overall_score_mean",
        "hard_failure_counts",
    )
    return {name: summary.get(name) for name in names}


class _ProcessRegistry:
    """Track child process groups so an interrupted matrix can stop all workers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: set[subprocess.Popen[str]] = set()
        self._stopping = False

    def add(self, process: subprocess.Popen[str]) -> None:
        with self._lock:
            stopping = self._stopping
            self._processes.add(process)
        if stopping:
            # This process started in the narrow race after terminate_all()
            # captured its worker set. The matrix is already stopping, so kill
            # it immediately rather than allowing it to miss the grace timeout.
            self._signal(process, signal.SIGKILL)

    def remove(self, process: subprocess.Popen[str]) -> None:
        with self._lock:
            self._processes.discard(process)

    @staticmethod
    def _signal(process: subprocess.Popen[str], sig: signal.Signals) -> None:
        if process.poll() is not None:
            return
        try:
            if os.name == "posix":
                os.killpg(process.pid, sig)
            elif sig == signal.SIGTERM:
                process.terminate()
            else:
                process.kill()
        except ProcessLookupError:
            return

    def terminate_all(self, grace_seconds: float = 10.0) -> None:
        with self._lock:
            self._stopping = True
            processes = list(self._processes)
        for process in processes:
            self._signal(process, signal.SIGTERM)
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline:
            if all(process.poll() is not None for process in processes):
                return
            time.sleep(0.1)
        for process in processes:
            self._signal(process, signal.SIGKILL)


def _run_one(
    command: Sequence[str],
    log_path: Path,
    *,
    label: str | None = None,
    registry: _ProcessRegistry | None = None,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    child_environment = os.environ.copy()
    child_environment["PYTHONUNBUFFERED"] = "1"
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=child_environment,
        )
        if registry is not None:
            registry.add(process)
        assert process.stdout is not None
        try:
            for line in process.stdout:
                prefix = f"[rag-evaluation-matrix][{label}] " if label else ""
                print(prefix + line, end="", flush=True)
                log.write(line)
                log.flush()
            return process.wait()
        except BaseException:
            _ProcessRegistry._signal(process, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                _ProcessRegistry._signal(process, signal.SIGKILL)
                process.wait()
            raise
        finally:
            if registry is not None:
                registry.remove(process)


def _is_server_uri(value: str) -> bool:
    return value.lower().startswith(("http://", "https://"))


def _ignore_runtime_lock_files(directory: str, names: list[str]) -> list[str]:
    return [
        name
        for name in names
        if name.upper() == "LOCK" and (Path(directory) / name).is_file()
    ]


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _install_snapshot(staging: Path, destination: Path) -> None:
    if not destination.exists() and not destination.is_symlink():
        staging.rename(destination)
        return
    backup = destination.with_name(f".{destination.name}.old-{uuid.uuid4().hex}")
    destination.rename(backup)
    try:
        staging.rename(destination)
    except Exception:
        backup.rename(destination)
        raise
    else:
        _remove_path(backup)


def _prepare_index_paths(
    *,
    source_value: str,
    isolation: str,
    parallel_modes: int,
    output_root: Path,
    restart: bool,
    dry_run: bool,
) -> tuple[dict[str, str], str, dict[str, Any] | None]:
    """Resolve a safe database URI/path for each matrix subprocess."""
    if _is_server_uri(source_value):
        if isolation == "copy":
            raise ValueError("index isolation 'copy' requires a local Milvus path")
        return (
            {mode.name: source_value for mode in MODE_SPECS},
            "server",
            None,
        )

    if isolation == "server":
        raise ValueError(
            "index isolation 'server' requires an HTTP(S) Milvus server URI"
        )
    source = Path(source_value).expanduser().resolve()
    if not source.exists():
        raise ValueError(f"Milvus source path does not exist: {source}")
    if not source.is_file() and not source.is_dir():
        raise ValueError(f"Milvus source path must be a file or directory: {source}")
    if source.is_dir() and output_root.resolve().is_relative_to(source):
        raise ValueError(
            "matrix output root must not be inside the Milvus source directory"
        )

    effective = "copy" if isolation == "copy" or parallel_modes > 1 else "shared-local"
    if effective == "shared-local":
        return (
            {mode.name: str(source) for mode in MODE_SPECS},
            effective,
            local_path_content_fingerprint(source),
        )

    snapshot_root = output_root / ".index-snapshots"
    if source.is_relative_to(snapshot_root.resolve()):
        raise ValueError(
            "Milvus source path must not be inside this matrix output's "
            ".index-snapshots directory"
        )
    paths = {
        mode.name: str((snapshot_root / mode.name / source.name).resolve())
        for mode in MODE_SPECS
    }
    if dry_run:
        return paths, effective, None

    snapshot_root.mkdir(parents=True, exist_ok=True)
    source_fingerprint = local_path_content_fingerprint(source)
    for position, mode in enumerate(MODE_SPECS, start=1):
        destination = snapshot_root / mode.name
        snapshot_path = destination / source.name
        metadata_path = destination / "snapshot.json"
        metadata = read_json(metadata_path, None)
        reusable = (
            not restart
            and isinstance(metadata, dict)
            and metadata.get("source_path") == str(source)
            and metadata.get("source_fingerprint") == source_fingerprint
            and snapshot_path.exists()
        )
        if reusable:
            if local_path_content_fingerprint(snapshot_path) != source_fingerprint:
                raise ValueError(
                    f"Milvus snapshot is incomplete or modified for {mode.name}; "
                    "use --restart"
                )
            print(
                f"[rag-evaluation-matrix] index snapshot {position}/{len(MODE_SPECS)} "
                f"{mode.name}: reused",
                flush=True,
            )
            continue
        if destination.exists() and not restart:
            raise ValueError(
                f"Milvus snapshot does not match the current source for {mode.name}; "
                "use --restart"
            )

        staging = snapshot_root / f".{mode.name}.tmp-{uuid.uuid4().hex}"
        staging.mkdir(parents=True)
        staging_snapshot = staging / source.name
        print(
            f"[rag-evaluation-matrix] index snapshot {position}/{len(MODE_SPECS)} "
            f"{mode.name}: copying {source}",
            flush=True,
        )
        try:
            if source.is_dir():
                shutil.copytree(
                    source,
                    staging_snapshot,
                    ignore=_ignore_runtime_lock_files,
                )
            else:
                shutil.copy2(source, staging_snapshot)
            source_state_path = processed_files_path(source)
            if source_state_path.is_file():
                shutil.copy2(
                    source_state_path,
                    processed_files_path(staging_snapshot),
                )
            if local_path_content_fingerprint(staging_snapshot) != source_fingerprint:
                raise RuntimeError(
                    f"Milvus snapshot verification failed for {mode.name}"
                )
            atomic_write_json(
                staging / "snapshot.json",
                {
                    "source_path": str(source),
                    "source_fingerprint": source_fingerprint,
                    "snapshot_path": str(snapshot_path),
                    "created_at": _utc_now(),
                },
            )
            _install_snapshot(staging, destination)
        except Exception:
            _remove_path(staging)
            raise

    if local_path_content_fingerprint(source) != source_fingerprint:
        raise RuntimeError(
            "Milvus source changed while snapshots were being prepared; retry with "
            "--restart after index updates finish"
        )
    return paths, effective, source_fingerprint


def _execution_order() -> list[ModeSpec]:
    """Interleave rerank and non-rerank modes to use both worker classes."""
    result: list[ModeSpec] = []
    for retrieval_mode in ("dense", "sparse", "hybrid"):
        result.extend(
            mode for mode in MODE_SPECS if mode.retrieval_mode == retrieval_mode
        )
    return result


def _execute_mode(
    command: Sequence[str],
    log_path: Path,
    mode_name: str,
    registry: _ProcessRegistry,
    prefix_output: bool,
) -> dict[str, Any]:
    started = time.monotonic()
    try:
        returncode = _run_one(
            command,
            log_path,
            label=mode_name if prefix_output else None,
            registry=registry,
        )
        launch_error = None
    except OSError as exc:
        returncode = 127
        launch_error = {"type": type(exc).__name__, "message": str(exc)}
    return {
        "returncode": returncode,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "launch_error": launch_error,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run dense, sparse, and hybrid retrieval, each with and without reranking"
        )
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used for every evaluation subprocess",
    )
    parser.add_argument(
        "--db-path",
        help=(
            "Source Milvus Lite path or HTTP(S) server URI; may also be supplied "
            "after -- for backward compatibility"
        ),
    )
    parser.add_argument(
        "--parallel-modes",
        type=int,
        default=1,
        help="Maximum number of matrix modes running at once (default: 1)",
    )
    parser.add_argument(
        "--index-isolation",
        choices=("auto", "copy", "server"),
        default="auto",
        help=(
            "Milvus isolation: auto copies a local index when parallel, copy always "
            "copies it, and server requires an HTTP(S) URI"
        ),
    )
    parser.add_argument(
        "--max-rerank-workers",
        type=int,
        default=1,
        help=(
            "Maximum concurrently running rerank-enabled modes; this conservative "
            "mode-level limit defaults to 1"
        ),
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Restart every mode instead of resuming its existing checkpoint",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help=(
            "After the first failed mode, cancel pending modes and terminate other "
            "running modes; default is to continue"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print and record commands without executing them",
    )
    parser.add_argument(
        "rag_args",
        nargs=argparse.REMAINDER,
        help="Arguments after -- are passed to every rag_evaluation run",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        passthrough = _normalize_passthrough(args.rag_args)
        passthrough, passthrough_db_path = _extract_option(passthrough, "--db-path")
    except ValueError as exc:
        parser.error(str(exc))
    if args.db_path == "":
        parser.error("--db-path requires a non-empty value")
    if args.db_path and passthrough_db_path:
        parser.error("--db-path cannot be provided both before and after --")
    if not 1 <= args.parallel_modes <= len(MODE_SPECS):
        parser.error(f"--parallel-modes must be between 1 and {len(MODE_SPECS)}")
    if not 1 <= args.max_rerank_workers <= args.parallel_modes:
        parser.error(
            "--max-rerank-workers must be positive and no greater than "
            "--parallel-modes"
        )

    dataset = args.dataset.expanduser().resolve()
    if not dataset.is_file():
        parser.error(f"dataset does not exist: {dataset}")
    output_root = args.output_root.expanduser().resolve()
    source_db_path = args.db_path or passthrough_db_path or _DEFAULT_DB_PATH
    try:
        mode_db_paths, effective_isolation, index_fingerprint = _prepare_index_paths(
            source_value=source_db_path,
            isolation=args.index_isolation,
            parallel_modes=args.parallel_modes,
            output_root=output_root,
            restart=args.restart,
            dry_run=args.dry_run,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    output_root.mkdir(parents=True, exist_ok=True)

    summary_path = output_root / "matrix_summary.json"
    records: dict[str, dict[str, Any]] = {}
    commands: dict[str, list[str]] = {}
    for mode in MODE_SPECS:
        output_dir = output_root / mode.name
        log_path = output_root / "logs" / f"{mode.name}.log"
        command = _build_command(
            args.python,
            dataset,
            output_dir,
            mode,
            passthrough,
            args.restart,
            mode_db_paths[mode.name],
        )
        commands[mode.name] = command
        records[mode.name] = {
            "name": mode.name,
            "retrieval_mode": mode.retrieval_mode,
            "rerank": mode.rerank,
            "status": "pending",
            "returncode": None,
            "elapsed_seconds": None,
            "started_at": None,
            "finished_at": None,
            "output_dir": str(output_dir),
            "log_path": None if args.dry_run else str(log_path),
            "db_path": mode_db_paths[mode.name],
            "command": _redacted(command),
            "launch_error": None,
            "execution_error": None,
            "evaluation_summary": None,
        }

    matrix: dict[str, object] = {
        "started_at": _utc_now(),
        "finished_at": None,
        "dataset": str(dataset),
        "output_root": str(output_root),
        "restart": bool(args.restart),
        "dry_run": bool(args.dry_run),
        "parallel_modes": args.parallel_modes,
        "max_rerank_workers": args.max_rerank_workers,
        "requested_index_isolation": args.index_isolation,
        "effective_index_isolation": effective_isolation,
        "source_db_path": source_db_path,
        "source_index_fingerprint": index_fingerprint,
        "modes": [records[mode.name] for mode in MODE_SPECS],
        "complete": False,
        "failed_modes": [],
        "cancelled_modes": [],
    }
    execution_order = _execution_order()
    atomic_write_json(summary_path, matrix)

    if args.dry_run:
        for position, mode in enumerate(execution_order, start=1):
            record = records[mode.name]
            record["status"] = "dry_run"
            record["returncode"] = 0
            record["elapsed_seconds"] = 0.0
            record["started_at"] = _utc_now()
            record["finished_at"] = record["started_at"]
            print(
                f"[rag-evaluation-matrix] {position}/{len(MODE_SPECS)} {mode.name}",
                flush=True,
            )
            print(
                "[rag-evaluation-matrix] command: "
                + " ".join(json.dumps(part) for part in record["command"]),
                flush=True,
            )
        matrix["finished_at"] = _utc_now()
        matrix["complete"] = True
        matrix["failed_modes"] = []
        atomic_write_json(summary_path, matrix)
        print(f"[rag-evaluation-matrix] summary: {summary_path}", flush=True)
        return 0

    pending = list(execution_order)
    active: dict[Future[dict[str, Any]], ModeSpec] = {}
    active_rerank = 0
    registry = _ProcessRegistry()
    stop_requested = False
    interrupted = False
    executor = ThreadPoolExecutor(
        max_workers=args.parallel_modes,
        thread_name_prefix="rag-evaluation-mode",
    )
    try:
        while pending or active:
            while not stop_requested and len(active) < args.parallel_modes:
                eligible_index = next(
                    (
                        index
                        for index, candidate in enumerate(pending)
                        if not candidate.rerank
                        or active_rerank < args.max_rerank_workers
                    ),
                    None,
                )
                if eligible_index is None:
                    break
                mode = pending.pop(eligible_index)
                record = records[mode.name]
                record["status"] = "running"
                record["started_at"] = _utc_now()
                position = execution_order.index(mode) + 1
                print(
                    f"[rag-evaluation-matrix] {position}/{len(MODE_SPECS)} "
                    f"{mode.name} started",
                    flush=True,
                )
                print(
                    "[rag-evaluation-matrix] command: "
                    + " ".join(json.dumps(part) for part in record["command"]),
                    flush=True,
                )
                future = executor.submit(
                    _execute_mode,
                    commands[mode.name],
                    Path(record["log_path"]),
                    mode.name,
                    registry,
                    args.parallel_modes > 1,
                )
                active[future] = mode
                if mode.rerank:
                    active_rerank += 1
                atomic_write_json(summary_path, matrix)

            if not active:
                break
            completed, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in completed:
                mode = active.pop(future)
                if mode.rerank:
                    active_rerank -= 1
                record = records[mode.name]
                try:
                    execution = future.result()
                except Exception as exc:  # noqa: BLE001 - isolate mode failures.
                    execution = {
                        "returncode": 127,
                        "elapsed_seconds": None,
                        "launch_error": None,
                        "execution_error": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                        },
                    }
                returncode = int(execution["returncode"])
                record["returncode"] = returncode
                record["elapsed_seconds"] = execution["elapsed_seconds"]
                record["launch_error"] = execution.get("launch_error")
                record["execution_error"] = execution.get("execution_error")
                record["status"] = "completed" if returncode == 0 else "failed"
                record["finished_at"] = _utc_now()
                record["evaluation_summary"] = _compact_evaluation_summary(
                    Path(record["output_dir"])
                )
                print(
                    f"[rag-evaluation-matrix] {mode.name} {record['status']} "
                    f"(returncode={returncode}, elapsed={record['elapsed_seconds']}s)",
                    flush=True,
                )
                if record["launch_error"]:
                    print(
                        f"[rag-evaluation-matrix] failed to launch {mode.name}: "
                        f"{record['launch_error']['message']}",
                        file=sys.stderr,
                        flush=True,
                    )
                if returncode != 0 and args.stop_on_error:
                    stop_requested = True

            if stop_requested:
                for mode in pending:
                    records[mode.name]["status"] = "cancelled"
                    records[mode.name]["finished_at"] = _utc_now()
                pending.clear()
                registry.terminate_all()
            atomic_write_json(summary_path, matrix)
    except KeyboardInterrupt:
        interrupted = True
        stop_requested = True
        for mode in pending:
            records[mode.name]["status"] = "cancelled"
            records[mode.name]["finished_at"] = _utc_now()
        pending.clear()
        for mode in active.values():
            records[mode.name]["status"] = "interrupted"
            records[mode.name]["finished_at"] = _utc_now()
        registry.terminate_all()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    statuses = [records[mode.name]["status"] for mode in MODE_SPECS]
    failed = any(status == "failed" for status in statuses)
    matrix["finished_at"] = _utc_now()
    matrix["complete"] = all(status in _TERMINAL_STATUSES for status in statuses)
    matrix["failed_modes"] = [
        mode.name for mode in MODE_SPECS if records[mode.name]["status"] == "failed"
    ]
    matrix["cancelled_modes"] = [
        mode.name
        for mode in MODE_SPECS
        if records[mode.name]["status"] in ("cancelled", "interrupted")
    ]
    atomic_write_json(summary_path, matrix)
    print(f"[rag-evaluation-matrix] summary: {summary_path}", flush=True)
    if interrupted:
        return 130
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
