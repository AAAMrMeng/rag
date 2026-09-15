import unittest

from rag_evaluation.scoring import score_case


class ScoringTests(unittest.TestCase):
    @staticmethod
    def deterministic(success=1, expected_route="RETRIEVE", actual_route=None):
        actual_route = actual_route or expected_route
        return {
            "routing": {
                "expected_route": expected_route,
                "actual_route": actual_route,
                "correct": int(expected_route == actual_route),
            },
            "result": {"answer_present": success},
            "operational": {"success": success},
        }

    @staticmethod
    def perfect_metrics():
        return {
            "context": 1.0,
            "faithfulness": 1.0,
            "correctness": 1.0,
            "completeness": 1.0,
            "relevance": 1.0,
            "answerability": 1.0,
            "conversation_quality": None,
            "multimodal": None,
            "noise_robustness": 1.0,
        }

    def test_answer_without_ragas_evaluation_is_not_a_pass(self):
        result = score_case(
            self.deterministic(), None, require_evaluation=True
        )
        self.assertFalse(result["passed"])
        self.assertFalse(result["scoring_complete"])
        self.assertIn("ragas_not_evaluated", result["hard_failures"])

    def test_perfect_ragas_result_passes(self):
        result = score_case(
            self.deterministic(), self.perfect_metrics(), require_evaluation=True
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["evaluation_profile"], "retrieval")
        self.assertEqual(result["domain_scores"]["routing"], 1.0)
        self.assertEqual(result["domain_scores"]["context"], 1.0)
        self.assertNotIn("retrieval", result["domain_scores"])

    def test_incomplete_ragas_evaluation_cannot_pass(self):
        result = score_case(
            self.deterministic(),
            self.perfect_metrics(),
            require_evaluation=True,
            evaluation_complete=False,
        )
        self.assertIn("ragas_evaluation_incomplete", result["hard_failures"])

    def test_low_faithfulness_caps_composite(self):
        metrics = self.perfect_metrics()
        metrics["faithfulness"] = 0.5
        result = score_case(self.deterministic(), metrics)
        self.assertFalse(result["passed"])
        self.assertLessEqual(result["overall_score"], 59)

    def test_direct_route_uses_only_conversation_quality(self):
        metrics = self.perfect_metrics()
        metrics.update(conversation_quality=0.9, faithfulness=0.1)
        result = score_case(
            self.deterministic(expected_route="DIRECT"),
            metrics,
            require_evaluation=True,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["evaluation_profile"], "direct_conversation")
        self.assertEqual(result["overall_score"], 90.0)
        self.assertEqual(result["domain_scores"]["conversation_quality"], 0.9)
        self.assertIsNone(result["domain_scores"]["faithfulness"])
        self.assertNotIn("low_faithfulness", result["hard_failures"])

    def test_route_mismatch_is_a_hard_failure(self):
        result = score_case(
            self.deterministic(actual_route="DIRECT"), self.perfect_metrics()
        )
        self.assertFalse(result["passed"])
        self.assertIn("route_mismatch", result["hard_failures"])
        self.assertLessEqual(result["overall_score"], 59)


if __name__ == "__main__":
    unittest.main()
