import json
import tempfile
import unittest
from pathlib import Path

from rag_evaluation.dataset import DatasetValidationError, load_dataset
from rag_evaluation.metrics import build_final_result, calculate_deterministic_metrics


def sample_payload():
    return {
        "sample_id": "s1",
        "question": "What is required?",
        "expected_route": "RETRIEVE",
        "answerability": "answerable",
        "reference_answer": "Feature X must be enabled.",
        "category": "config",
    }


def write_dataset(path: Path, samples: list[dict], version: str = "3.1") -> None:
    path.write_text(
        json.dumps({"schema_version": version, "samples": samples}),
        encoding="utf-8",
    )


class DatasetTests(unittest.TestCase):
    def test_loads_result_level_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            write_dataset(path, [sample_payload()])
            sample = load_dataset(path)[0]
        self.assertEqual(sample.reference_answer, "Feature X must be enabled.")
        self.assertEqual(sample.expected_route, "RETRIEVE")
        self.assertFalse(hasattr(sample, "relevant_sources"))

    def test_rejects_legacy_schema_and_retrieval_fields(self):
        legacy_fields = {
            "relevant_sources": [],
            "required_images": [],
            "retrieval_trace": {},
        }
        for name, value in legacy_fields.items():
            raw = sample_payload()
            raw[name] = value
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "data.json"
                write_dataset(path, [raw])
                with self.assertRaisesRegex(DatasetValidationError, name):
                    load_dataset(path)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            write_dataset(path, [sample_payload()], version="3.0")
            with self.assertRaisesRegex(DatasetValidationError, "schema_version"):
                load_dataset(path)

    def test_requires_a_valid_expected_route(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            raw = sample_payload()
            del raw["expected_route"]
            write_dataset(path, [raw])
            with self.assertRaisesRegex(DatasetValidationError, "expected_route"):
                load_dataset(path)

            raw["expected_route"] = "SEARCH"
            write_dataset(path, [raw])
            with self.assertRaisesRegex(DatasetValidationError, "DIRECT or RETRIEVE"):
                load_dataset(path)

    def test_rejects_duplicate_ids_and_missing_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.json"
            write_dataset(path, [sample_payload(), sample_payload()])
            with self.assertRaisesRegex(DatasetValidationError, "unique"):
                load_dataset(path)
            raw = sample_payload()
            raw["reference_answer"] = ""
            write_dataset(path, [raw])
            with self.assertRaisesRegex(DatasetValidationError, "reference_answer"):
                load_dataset(path)

    def test_unanswerable_sample_may_have_no_reference(self):
        raw = sample_payload()
        raw.update(answerability="unanswerable", reference_answer="")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.json"
            write_dataset(path, [raw])
            sample = load_dataset(path)[0]
        self.assertEqual(sample.answerability, "unanswerable")


class ResultMetricTests(unittest.TestCase):
    def test_builds_only_final_selected_chunks_and_keeps_images_inside_chunk(self):
        trace = {
            "candidates": [{"source_file": "noise.md", "text": "candidate only"}],
            "selected_nodes": [
                {
                    "node_id": "n1",
                    "source_file": "doc.md",
                    "text": "Feature X must be enabled.",
                    "image_paths": ["/root/diagram.jpg", "/root/not-emitted.jpg"],
                    "chunk_index": 4,
                    "chunk_start": 100,
                    "chunk_end": 200,
                }
            ],
            "context_blocks": [{"context_id": "ctx_1", "text": "merged text"}],
            "image_paths": ["/root/diagram.jpg"],
            "answer": "Feature X must be enabled.",
            "answer_mode": "multimodal",
        }
        result = build_final_result(trace)
        self.assertEqual(result["used_chunks"][0]["chunk_id"], "chunk_1")
        self.assertEqual(
            result["used_chunks"][0]["image_paths"], ["/root/diagram.jpg"]
        )
        self.assertNotIn("candidate only", json.dumps(result))
        self.assertNotIn("context_blocks", result)

    def test_text_generation_does_not_treat_chunk_images_as_used(self):
        trace = {
            "selected_nodes": [
                {
                    "node_id": "n1",
                    "source_file": "doc.md",
                    "text": "Text",
                    "image_paths": ["/root/diagram.jpg"],
                }
            ],
            "image_paths": ["/root/diagram.jpg"],
            "answer": "Answer",
            "answer_mode": "text",
        }
        result = build_final_result(trace)
        self.assertEqual(result["used_chunks"][0]["image_paths"], [])

    def test_deduplicates_final_chunks_and_calculates_result_metadata(self):
        node = {
            "node_id": "n1",
            "source_file": "doc.md",
            "text": "Feature X must be enabled.",
            "image_paths": [],
            "chunk_index": 0,
            "chunk_start": 0,
            "chunk_end": 100,
        }
        duplicate = {**node, "node_id": "n2"}
        trace = {
            "selected_nodes": [node, duplicate],
            "answer": "Feature X must be enabled.",
            "answer_mode": "text",
            "route": "RETRIEVE",
            "route_latency_ms": 2,
            "total_latency_ms": 42,
            "generation_latency_ms": 10,
            "token_usage": {"total_tokens": 12},
            "errors": [],
        }
        result = build_final_result(trace)
        metrics = calculate_deterministic_metrics(
            result, trace, expected_route="RETRIEVE"
        )
        self.assertEqual(len(result["used_chunks"]), 1)
        self.assertEqual(metrics["routing"]["actual_route"], "RETRIEVE")
        self.assertEqual(metrics["routing"]["correct"], 1)
        self.assertEqual(metrics["result"]["used_chunk_count"], 1)
        self.assertEqual(metrics["result"]["used_source_count"], 1)
        self.assertEqual(metrics["operational"]["total_latency_ms"], 42.0)
        self.assertEqual(metrics["operational"]["route_latency_ms"], 2.0)
        self.assertEqual(metrics["operational"]["total_tokens"], 12)
        self.assertNotIn("retrieval", metrics)
        self.assertNotIn("multimodal", metrics)

    def test_route_mismatch_is_recorded(self):
        trace = {"route": "DIRECT", "answer": "No retrieval needed."}
        result = build_final_result(trace)
        metrics = calculate_deterministic_metrics(
            result, trace, expected_route="RETRIEVE"
        )
        self.assertEqual(metrics["routing"]["correct"], 0)


if __name__ == "__main__":
    unittest.main()
