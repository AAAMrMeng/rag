import json
import signal
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rag_evaluation.run_mode_matrix import (
    MODE_SPECS,
    _ProcessRegistry,
    _build_command,
    _extract_option,
    main,
    _normalize_passthrough,
    _prepare_index_paths,
    _redacted,
    _run_one,
)


class ModeMatrixTests(unittest.TestCase):
    def test_child_process_output_is_unbuffered(self):
        process = Mock()
        process.stdout = []
        process.wait.return_value = 0
        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "rag_evaluation.run_mode_matrix.subprocess.Popen",
                return_value=process,
            ) as popen:
                returncode = _run_one(
                    ["python3", "-m", "rag_evaluation"],
                    Path(directory) / "child.log",
                )

        self.assertEqual(returncode, 0)
        self.assertEqual(popen.call_args.kwargs["env"]["PYTHONUNBUFFERED"], "1")

    def test_process_registered_after_shutdown_is_killed_immediately(self):
        registry = _ProcessRegistry()
        registry.terminate_all(grace_seconds=0)
        process = Mock()
        process.pid = 12345
        process.poll.return_value = None

        with patch("rag_evaluation.run_mode_matrix.os.killpg") as killpg:
            registry.add(process)

        killpg.assert_called_once_with(12345, signal.SIGKILL)

    def test_defines_all_six_mode_combinations(self):
        combinations = {(mode.retrieval_mode, mode.rerank) for mode in MODE_SPECS}
        self.assertEqual(
            combinations,
            {
                ("dense", False),
                ("sparse", False),
                ("hybrid", False),
                ("dense", True),
                ("sparse", True),
                ("hybrid", True),
            },
        )

    def test_builds_isolated_mode_command_and_passes_common_arguments(self):
        command = _build_command(
            "python3",
            Path("dataset.json"),
            Path("runs/matrix/dense"),
            MODE_SPECS[0],
            ["--max-samples", "2", "--no-ragas-images"],
            True,
        )
        self.assertIn("--retrieval-mode", command)
        self.assertIn("dense", command)
        self.assertIn("--no-rerank", command)
        self.assertIn("--restart", command)
        self.assertEqual(command[-3:], ["--max-samples", "2", "--no-ragas-images"])

    def test_rejects_arguments_owned_by_matrix(self):
        with self.assertRaisesRegex(ValueError, "--output-dir"):
            _normalize_passthrough(["--", "--output-dir", "elsewhere"])

    def test_extracts_db_path_from_legacy_passthrough_position(self):
        remaining, value = _extract_option(
            ["--max-samples", "2", "--db-path=/tmp/index.db", "--fail-fast"],
            "--db-path",
        )
        self.assertEqual(value, "/tmp/index.db")
        self.assertEqual(remaining, ["--max-samples", "2", "--fail-fast"])

    def test_redacts_api_keys_in_both_cli_forms(self):
        command = [
            "python3",
            "--ragas-llm-api-key",
            "secret-one",
            "--vllm-api-key=secret-two",
            "--ragas-llm-extra-body",
            '{"private_vendor_value":"secret-three"}',
        ]
        redacted = _redacted(command)
        self.assertNotIn("secret-one", redacted)
        self.assertNotIn("--vllm-api-key=secret-two", redacted)
        self.assertFalse(any("secret-three" in value for value in redacted))
        self.assertIn("--vllm-api-key=***", redacted)

    def test_launch_failure_is_recorded_and_remaining_modes_continue(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            dataset.write_text("{}", encoding="utf-8")
            database = root / "milvus.db"
            database.write_text("test-index", encoding="utf-8")
            output = root / "matrix"
            with patch(
                "rag_evaluation.run_mode_matrix._run_one",
                side_effect=OSError("cannot start"),
            ) as run_one:
                returncode = main(
                    [
                        "--dataset",
                        str(dataset),
                        "--output-root",
                        str(output),
                        "--db-path",
                        str(database),
                    ]
                )
            summary = json.loads(
                (output / "matrix_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(returncode, 1)
            self.assertEqual(run_one.call_count, 6)
            self.assertEqual(len(summary["failed_modes"]), 6)
            self.assertEqual(summary["modes"][0]["launch_error"]["type"], "OSError")

    def test_parallel_scheduler_bounds_total_and_rerank_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            dataset.write_text("{}", encoding="utf-8")
            database = root / "milvus.db"
            database.write_text("test-index", encoding="utf-8")
            output = root / "matrix"
            lock = threading.Lock()
            active = 0
            active_rerank = 0
            maximum_active = 0
            maximum_rerank = 0

            def fake_run(command, log_path, **kwargs):
                nonlocal active, active_rerank, maximum_active, maximum_rerank
                rerank = "--rerank" in command
                with lock:
                    active += 1
                    active_rerank += int(rerank)
                    maximum_active = max(maximum_active, active)
                    maximum_rerank = max(maximum_rerank, active_rerank)
                time.sleep(0.02)
                with lock:
                    active -= 1
                    active_rerank -= int(rerank)
                return 0

            with patch("rag_evaluation.run_mode_matrix._run_one", side_effect=fake_run):
                returncode = main(
                    [
                        "--dataset",
                        str(dataset),
                        "--output-root",
                        str(output),
                        "--db-path",
                        str(database),
                        "--parallel-modes",
                        "2",
                        "--max-rerank-workers",
                        "1",
                    ]
                )

            summary = json.loads(
                (output / "matrix_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(returncode, 0)
            self.assertEqual(maximum_active, 2)
            self.assertEqual(maximum_rerank, 1)
            self.assertEqual(summary["effective_index_isolation"], "copy")
            self.assertTrue(summary["complete"])
            self.assertTrue(
                all(record["status"] == "completed" for record in summary["modes"])
            )

    def test_parallel_stop_on_error_cancels_pending_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            dataset.write_text("{}", encoding="utf-8")
            database = root / "milvus.db"
            database.write_text("test-index", encoding="utf-8")
            output = root / "matrix"
            started: list[str] = []

            def fake_run(command, log_path, **kwargs):
                mode_name = kwargs["label"]
                started.append(mode_name)
                if mode_name == "dense":
                    return 1
                time.sleep(0.03)
                return 0

            with patch("rag_evaluation.run_mode_matrix._run_one", side_effect=fake_run):
                returncode = main(
                    [
                        "--dataset",
                        str(dataset),
                        "--output-root",
                        str(output),
                        "--db-path",
                        str(database),
                        "--parallel-modes",
                        "2",
                        "--stop-on-error",
                    ]
                )

            summary = json.loads(
                (output / "matrix_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(returncode, 1)
            self.assertEqual(set(started), {"dense", "dense_rerank"})
            self.assertEqual(summary["failed_modes"], ["dense"])
            self.assertEqual(len(summary["cancelled_modes"]), 4)
            self.assertFalse(summary["complete"])


class MatrixIndexIsolationTests(unittest.TestCase):
    def test_rejects_output_root_inside_source_without_creating_it(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "milvus.db"
            source.mkdir()
            output = source / "matrix-output"

            with self.assertRaisesRegex(ValueError, "must not be inside"):
                _prepare_index_paths(
                    source_value=str(source),
                    isolation="auto",
                    parallel_modes=2,
                    output_root=output,
                    restart=False,
                    dry_run=False,
                )

            self.assertFalse(output.exists())

    def test_parallel_local_index_gets_verified_per_mode_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "milvus.db"
            (source / "collections").mkdir(parents=True)
            (source / "collections" / "data.bin").write_bytes(b"index-data")
            (source / "LOCK").write_bytes(b"runtime-lock")
            source_state = Path(f"{source}.processed_files.json")
            source_state.write_bytes(b"build-state")
            output = root / "matrix"
            output.mkdir()

            paths, isolation, fingerprint = _prepare_index_paths(
                source_value=str(source),
                isolation="auto",
                parallel_modes=2,
                output_root=output,
                restart=False,
                dry_run=False,
            )

            self.assertEqual(isolation, "copy")
            self.assertEqual(len(set(paths.values())), len(MODE_SPECS))
            self.assertIsNotNone(fingerprint)
            for mode in MODE_SPECS:
                snapshot = Path(paths[mode.name])
                self.assertEqual(
                    (snapshot / "collections" / "data.bin").read_bytes(),
                    b"index-data",
                )
                self.assertFalse((snapshot / "LOCK").exists())
                self.assertEqual(
                    Path(f"{snapshot}.processed_files.json").read_bytes(),
                    b"build-state",
                )
                self.assertTrue((snapshot.parent / "snapshot.json").is_file())

            created_at = json.loads(
                (Path(paths[MODE_SPECS[0].name]).parent / "snapshot.json").read_text(
                    encoding="utf-8"
                )
            )["created_at"]
            (source / "LOCK").write_bytes(b"changed-runtime-lock")
            resumed_paths, _, _ = _prepare_index_paths(
                source_value=str(source),
                isolation="auto",
                parallel_modes=2,
                output_root=output,
                restart=False,
                dry_run=False,
            )
            self.assertEqual(paths, resumed_paths)
            self.assertEqual(
                json.loads(
                    (
                        Path(paths[MODE_SPECS[0].name]).parent / "snapshot.json"
                    ).read_text(encoding="utf-8")
                )["created_at"],
                created_at,
            )

            source_state.write_bytes(b"changed-build-state")
            with self.assertRaisesRegex(ValueError, "use --restart"):
                _prepare_index_paths(
                    source_value=str(source),
                    isolation="auto",
                    parallel_modes=2,
                    output_root=output,
                    restart=False,
                    dry_run=False,
                )

            source_state.write_bytes(b"build-state")
            (source / "collections" / "data.bin").write_bytes(b"changed-index")
            with self.assertRaisesRegex(ValueError, "use --restart"):
                _prepare_index_paths(
                    source_value=str(source),
                    isolation="auto",
                    parallel_modes=2,
                    output_root=output,
                    restart=False,
                    dry_run=False,
                )

    def test_serial_auto_reuses_local_path_without_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "milvus.db"
            source.write_bytes(b"index")
            paths, isolation, fingerprint = _prepare_index_paths(
                source_value=str(source),
                isolation="auto",
                parallel_modes=1,
                output_root=Path(directory) / "matrix",
                restart=False,
                dry_run=False,
            )
            self.assertEqual(isolation, "shared-local")
            self.assertEqual(set(paths.values()), {str(source.resolve())})
            self.assertIsNotNone(fingerprint)

    def test_server_uri_is_shared_without_copying(self):
        paths, isolation, fingerprint = _prepare_index_paths(
            source_value="http://127.0.0.1:19530",
            isolation="server",
            parallel_modes=3,
            output_root=Path("unused"),
            restart=False,
            dry_run=False,
        )
        self.assertEqual(isolation, "server")
        self.assertEqual(set(paths.values()), {"http://127.0.0.1:19530"})
        self.assertIsNone(fingerprint)


if __name__ == "__main__":
    unittest.main()
