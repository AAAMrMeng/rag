import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rag_evaluation.comparison import compare_runs
from rag_evaluation.runner import EvaluationConfig, EvaluationRunner, evaluate_saved_run
from kbase_storage import read_jsonl, write_jsonl


class FakeTrace:
    def __init__(self):
        self.value = {
            "query": "What is required?",
            "route": "RETRIEVE",
            "candidates": [{"source_file": "noise.md", "text": "candidate noise"}],
            "selected_nodes": [
                {
                    "node_id": "n1",
                    "source_file": "/root/doc.md",
                    "text": "Feature X is required.",
                    "image_paths": [],
                    "chunk_index": 0,
                    "chunk_start": 0,
                    "chunk_end": 100,
                }
            ],
            "context_blocks": [
                {
                    "context_id": "ctx_1",
                    "source_file": "/root/doc.md",
                    "text": "Feature X is required.",
                }
            ],
            "image_paths": [],
            "answer": "Feature X is required.",
            "answer_mode": "text",
            "errors": [],
            "total_latency_ms": 10.0,
        }

    def to_dict(self):
        return dict(self.value)


class FakeService:
    config = None

    def __init__(self):
        self.calls = 0

    def ask_with_trace(self, question, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        return SimpleNamespace(answer="Feature X is required.", trace=FakeTrace())


class FakeRagasEvaluator:
    def __init__(self):
        self.traces = []

    def manifest(self):
        return {"method": "ragas", "ragas_version": "test"}

    def evaluate(self, sample, trace):
        self.traces.append(trace)
        return {
            "method": "ragas",
            "complete": True,
            "metrics": {
                "faithfulness": {"status": "success", "value": 1.0, "reason": None}
            },
            "scoring_metrics": {
                "context": 1.0,
                "faithfulness": 1.0,
                "correctness": 1.0,
                "completeness": 1.0,
                "relevance": 1.0,
                "answerability": 1.0,
                "conversation_quality": None,
                "multimodal": None,
                "noise_robustness": 1.0,
            },
        }


def write_dataset(path):
    path.write_text(
        json.dumps(
            {
                "schema_version": "3.1",
                "samples": [
                    {
                        "sample_id": "s1",
                        "question": "What is required?",
                        "expected_route": "RETRIEVE",
                        "answerability": "answerable",
                        "reference_answer": "Feature X is required.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


class RunnerTests(unittest.TestCase):
    def test_ragas_run_consumes_full_trace_and_resume_skips_service(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            output = root / "run"
            write_dataset(dataset)
            service = FakeService()
            evaluator = FakeRagasEvaluator()
            config = EvaluationConfig(dataset, output)
            first = EvaluationRunner(config, service, evaluator).run()
            second = EvaluationRunner(config, service, evaluator).run()

            self.assertEqual(service.calls, 1)
            self.assertTrue(service.kwargs["generate_answer"])
            self.assertEqual(len(evaluator.traces), 1)
            self.assertEqual(evaluator.traces[0]["context_blocks"][0]["context_id"], "ctx_1")
            self.assertEqual(first["summary"]["completed_cases"], 1)
            self.assertEqual(second["summary"]["coverage_rate"], 1.0)
            row = read_jsonl(output / "results.jsonl")[0]
            self.assertEqual(row["deterministic_metrics"]["routing"]["correct"], 1)
            self.assertEqual(first["summary"]["routing"]["accuracy"], 1.0)
            self.assertIn("rag_result", row)
            self.assertIn("ragas_metrics", row)
            self.assertNotIn("trace", row)
            self.assertTrue((output / "traces.jsonl").is_file())
            self.assertTrue((output / "ragas_metrics.jsonl").is_file())

    def test_run_can_save_trace_without_immediate_ragas_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            output = root / "run"
            write_dataset(dataset)
            result = EvaluationRunner(
                EvaluationConfig(dataset, output, use_ragas=False), FakeService()
            ).run()

            self.assertIsNone(result["results"][0]["ragas_metrics"])
            self.assertFalse(result["results"][0]["score"]["scoring_complete"])
            self.assertIn(
                "ragas_not_evaluated",
                result["results"][0]["score"]["hard_failures"],
            )

    def test_saved_run_evaluation_uses_trace_and_keeps_only_current_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            source = root / "source"
            output = root / "evaluated"
            write_dataset(dataset)
            EvaluationRunner(
                EvaluationConfig(dataset, source, use_ragas=False), FakeService()
            ).run()
            rows = read_jsonl(source / "results.jsonl")
            rows[0]["old_backend_data"] = {"legacy": True}
            write_jsonl(source / "results.jsonl", rows)
            dataset.unlink()

            evaluator = FakeRagasEvaluator()
            result = evaluate_saved_run(source, output, evaluator)

            self.assertEqual(result["summary"]["completed_cases"], 1)
            self.assertTrue(result["results"][0]["score"]["scoring_complete"])
            self.assertEqual(len(evaluator.traces), 1)
            self.assertIn("candidates", evaluator.traces[0])
            self.assertNotIn("old_backend_data", result["results"][0])
            self.assertTrue((output / "evaluation_checkpoint.json").is_file())


class ComparisonTests(unittest.TestCase):
    def test_paired_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row_a = {
                "sample": {"sample_id": "s1"},
                "score": {"overall_score": 50, "domain_scores": {"correctness": 0.5}},
            }
            row_b = {
                "sample": {"sample_id": "s1"},
                "score": {"overall_score": 80, "domain_scores": {"correctness": 0.8}},
            }
            (root / "a").mkdir()
            (root / "b").mkdir()
            write_jsonl(root / "a/results.jsonl", [row_a])
            write_jsonl(root / "b/results.jsonl", [row_b])
            result = compare_runs(root / "a", root / "b")
            self.assertEqual(result["overall"]["mean_delta_b_minus_a"], 30.0)


if __name__ == "__main__":
    unittest.main()
