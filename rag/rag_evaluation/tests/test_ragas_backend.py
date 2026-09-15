import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from rag_evaluation.dataset import load_dataset
from rag_evaluation.ragas_backend import (
    RAGAS_CONCISE_SYSTEM_PROMPT,
    RAGAS_DEFAULT_PROMPT_POLICY_VERSION,
    RAGAS_PROMPT_POLICY_VERSION,
    RagasConfig,
    _async_cosine_similarity,
    _llm_factory_options,
    _prompt_policy_version,
    build_ragas_inputs,
    ragas_scoring_metrics,
)


def make_sample():
    payload = {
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
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "dataset.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return load_dataset(path)[0]


class RagasInputTests(unittest.TestCase):
    def test_all_llm_calls_receive_concise_system_prompt(self):
        config = RagasConfig(
            base_url="https://example.test/v1",
            model="judge",
            embedding_base_url="https://embedding.example.test/v1",
            embedding_model="embedding",
            max_tokens=32768,
        )
        options = _llm_factory_options(config)
        self.assertEqual(options["system_prompt"], RAGAS_CONCISE_SYSTEM_PROMPT)
        self.assertIn("do not output chain-of-thought", options["system_prompt"])
        self.assertIn("every field required", options["system_prompt"])
        self.assertEqual(options["max_tokens"], 32768)
        self.assertEqual(options["temperature"], 0.0)
        self.assertEqual(options["top_p"], 0.1)
        self.assertEqual(_prompt_policy_version(config), RAGAS_PROMPT_POLICY_VERSION)

    def test_concise_system_prompt_can_be_disabled(self):
        config = RagasConfig(
            base_url="https://example.test/v1",
            model="judge",
            embedding_base_url="https://embedding.example.test/v1",
            embedding_model="embedding",
            concise_prompt=False,
        )
        options = _llm_factory_options(config)
        self.assertNotIn("system_prompt", options)
        self.assertEqual(options["max_tokens"], 4096)
        self.assertEqual(
            _prompt_policy_version(config), RAGAS_DEFAULT_PROMPT_POLICY_VERSION
        )

    def test_semantic_similarity_uses_async_embeddings_on_one_event_loop(self):
        class AsyncEmbeddings:
            def __init__(self):
                self.active = 0
                self.max_active = 0
                self.loop_ids = []

            async def aembed_text(self, text):
                self.loop_ids.append(id(asyncio.get_running_loop()))
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                await asyncio.sleep(0)
                self.active -= 1
                return [1.0, 0.0] if text == "reference" else [0.6, 0.8]

        embeddings = AsyncEmbeddings()
        value = asyncio.run(
            _async_cosine_similarity(embeddings, "reference", "response")
        )
        self.assertAlmostEqual(value, 0.6)
        self.assertEqual(embeddings.max_active, 2)
        self.assertEqual(len(set(embeddings.loop_ids)), 1)

    def test_semantic_similarity_handles_zero_vector(self):
        class AsyncEmbeddings:
            async def aembed_text(self, text):
                return [0.0, 0.0] if text == "reference" else [1.0, 0.0]

        value = asyncio.run(
            _async_cosine_similarity(AsyncEmbeddings(), "reference", "response")
        )
        self.assertEqual(value, 0.0)

    def test_uses_only_final_context(self):
        trace = {
            "answer": "Feature X is required.",
            "candidates": [{"source_file": "noise.md", "text": "candidate-only noise"}],
            "context_blocks": [
                {
                    "context_id": "ctx_1",
                    "source_file": "/root/docs/doc.md",
                    "text": "final prompt context",
                }
            ],
            "image_paths": ["/root/docs/images/diagram.jpg"],
        }
        inputs = build_ragas_inputs(make_sample(), trace)
        self.assertEqual(inputs["retrieved_contexts"], ["final prompt context"])
        self.assertNotIn("candidate-only noise", inputs["retrieved_contexts"])
        self.assertNotIn("retrieved_context_ids", inputs)
        self.assertNotIn("reference_context_ids", inputs)

    def test_maps_successful_ragas_metrics_to_common_domains(self):
        def metric(value):
            return {"status": "success", "value": value, "reason": None}

        evaluation = {
            "metrics": {
                "context_precision": metric(0.8),
                "context_recall": metric(0.6),
                "faithfulness": metric(0.9),
                "factual_correctness_f1": metric(0.7),
                "factual_correctness_recall": metric(0.4),
                "response_relevancy": metric(0.95),
                "answerability": metric(1.0),
                "noise_sensitivity_relevant": metric(0.2),
            }
        }
        result = ragas_scoring_metrics(evaluation)
        self.assertNotIn("retrieval", result)
        self.assertEqual(result["context"], 0.7)
        self.assertEqual(result["faithfulness"], 0.9)
        self.assertEqual(result["correctness"], 0.7)
        self.assertEqual(result["noise_robustness"], 0.8)
        self.assertIsNone(result["conversation_quality"])

    def test_unanswerable_does_not_use_generic_relevancy(self):
        evaluation = {
            "metrics": {
                "response_relevancy": {"status": "success", "value": 0.1},
                "answerability": {"status": "success", "value": 1.0},
            }
        }
        result = ragas_scoring_metrics(evaluation, answerability="unanswerable")
        self.assertIsNone(result["relevance"])
        self.assertEqual(result["answerability"], 1.0)

    def test_direct_route_maps_only_conversation_quality(self):
        evaluation = {
            "metrics": {
                "conversation_quality": {"status": "success", "value": 0.75},
                "faithfulness": {"status": "success", "value": 0.1},
            }
        }
        result = ragas_scoring_metrics(evaluation, expected_route="DIRECT")
        self.assertEqual(result["conversation_quality"], 0.75)
        self.assertIsNone(result["faithfulness"])
        self.assertIsNone(result["context"])
        self.assertIsNone(result["answerability"])


if __name__ == "__main__":
    unittest.main()
