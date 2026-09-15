import unittest

from rag_evaluation.aggregation import aggregate_results


def result_row(expected_route: str, actual_route: str) -> dict:
    correct = int(expected_route == actual_route)
    return {
        "sample": {
            "sample_id": f"{expected_route.lower()}-{actual_route.lower()}",
            "category": "test",
            "difficulty": "easy",
            "query_type": "conversational"
            if expected_route == "DIRECT"
            else "factoid",
        },
        "deterministic_metrics": {
            "routing": {
                "expected_route": expected_route,
                "actual_route": actual_route,
                "correct": correct,
            },
            "result": {"answer_present": 1},
            "operational": {
                "success": 1,
                "total_latency_ms": 1,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "error_count": 0,
            },
        },
        "ragas_metrics": None,
        "score": {
            "overall_score": 100.0 if correct else 59.0,
            "passed": bool(correct),
            "domain_scores": {"routing": float(correct)},
            "hard_failures": [] if correct else ["route_mismatch"],
        },
    }


class AggregationTests(unittest.TestCase):
    def test_reports_route_accuracy_by_expected_route_and_confusion(self):
        summary = aggregate_results(
            [
                result_row("DIRECT", "DIRECT"),
                result_row("RETRIEVE", "DIRECT"),
            ],
            [],
        )
        routing = summary["routing"]
        self.assertEqual(routing["accuracy"], 0.5)
        self.assertEqual(routing["by_expected_route"]["DIRECT"]["accuracy"], 1.0)
        self.assertEqual(
            routing["by_expected_route"]["RETRIEVE"]["accuracy"], 0.0
        )
        self.assertEqual(routing["confusion_matrix"]["DIRECT"]["DIRECT"], 1)
        self.assertEqual(routing["confusion_matrix"]["RETRIEVE"]["DIRECT"], 1)


if __name__ == "__main__":
    unittest.main()
