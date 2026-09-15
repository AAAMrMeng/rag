"""Ragas 0.4 evaluation backend for an already completed production RAG trace."""

from __future__ import annotations

import asyncio
import math
import os
import sys
import types
from collections.abc import Awaitable
from dataclasses import asdict, dataclass
from importlib import metadata
from typing import Any

from .models import EvaluationSample
from .reasoning import resolve_reasoning_policy

RAGAS_INTEGRATION_VERSION = "2.2"
RAGAS_PROMPT_POLICY_VERSION = "concise_v1"
RAGAS_DEFAULT_PROMPT_POLICY_VERSION = "ragas_default"
RAGAS_CONCISE_SYSTEM_PROMPT = "\n".join(
    (
        "You are a structured evaluation engine.",
        "Reason internally as briefly as possible and do not output chain-of-thought, "
        "planning, or analysis.",
        "Return the requested structured result immediately and include every field "
        "required by the response schema.",
        "Keep each free-text reason to one short sentence of at most 20 words.",
        "Do not quote or repeat the input, context, instructions, examples, or JSON schema.",
        "Do not sacrifice factual accuracy, completeness, or required list items for brevity.",
    )
)

# These are the Ragas metrics that map to this evaluator's context,
# answer-quality, and multimodal domains. Lexical overlap metrics such as BLEU
# and ROUGE are deliberately excluded because they do not measure an additional
# Kbase RAG quality dimension.
RAGAS_METRICS = (
    "context_precision",
    "context_precision_without_reference",
    "context_recall",
    "context_entity_recall",
    "context_relevance",
    "faithfulness",
    "response_groundedness",
    "response_relevancy",
    "conversation_quality",
    "factual_correctness_precision",
    "factual_correctness_recall",
    "factual_correctness_f1",
    "answer_accuracy",
    "answer_correctness",
    "answerability",
    "semantic_similarity",
    "noise_sensitivity_relevant",
    "noise_sensitivity_irrelevant",
    "multi_modal_faithfulness",
    "multi_modal_relevance",
)


class RagasDependencyError(RuntimeError):
    """Raised when the optional Ragas dependency set is unavailable."""


def _patch_ragas_langchain_compat() -> None:
    """Provide the legacy VertexAI symbol imported by Ragas 0.4.3."""
    # Evaluation data must not be sent to Ragas telemetry, and disabling it also
    # prevents offline installations from blocking on the analytics endpoint.
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    module_name = "langchain_community.chat_models.vertexai"
    if module_name in sys.modules:
        return
    try:
        from langchain_community.llms.vertexai import VertexAI
    except (ImportError, ModuleNotFoundError):
        return
    shim = types.ModuleType(module_name)
    shim.ChatVertexAI = VertexAI
    sys.modules[module_name] = shim


@dataclass(frozen=True)
class RagasConfig:
    base_url: str
    model: str
    api_key: str = ""
    embedding_base_url: str = ""
    embedding_model: str = ""
    embedding_api_key: str = ""
    timeout: float = 180.0
    retries: int = 2
    max_tokens: int = 4096
    reasoning_profile: str = "passthrough"
    reasoning_mode: str = "default"
    thinking_budget: int | None = None
    llm_extra_body: dict[str, Any] | None = None
    concise_prompt: bool = True
    include_images: bool = True
    max_images: int = 10

    def validate(self) -> None:
        for name, value in (
            ("base_url", self.base_url),
            ("embedding_base_url", self.embedding_base_url),
        ):
            if not value.startswith(("http://", "https://")):
                raise ValueError(f"Ragas {name} must be an HTTP(S) URL")
        if not self.model.strip() or not self.embedding_model.strip():
            raise ValueError("Ragas evaluator and embedding models must not be empty")
        if self.timeout <= 0 or self.retries < 0 or self.max_tokens <= 0:
            raise ValueError("Ragas timeout/max_tokens must be positive and retries non-negative")
        if self.max_images < 0:
            raise ValueError("Ragas max_images must be non-negative")
        resolve_reasoning_policy(
            profile=self.reasoning_profile,
            mode=self.reasoning_mode,
            thinking_budget=self.thinking_budget,
            extra_body=self.llm_extra_body,
        )

    def public_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in (
            "api_key",
            "embedding_api_key",
            "llm_extra_body",
            "reasoning_profile",
            "reasoning_mode",
            "thinking_budget",
        ):
            payload.pop(key)
        return payload


def build_ragas_inputs(
    sample: EvaluationSample, trace: dict[str, Any]
) -> dict[str, Any]:
    """Map only the final, actually used trace evidence into Ragas inputs."""
    context_blocks = trace.get("context_blocks", [])
    contexts = [
        str(block.get("text", "")).strip()
        for block in context_blocks
        if str(block.get("text", "")).strip()
    ]
    images = [str(path).strip() for path in trace.get("image_paths", []) if str(path).strip()]
    return {
        "user_input": sample.question,
        "response": str(trace.get("answer", "")).strip(),
        "reference": sample.reference_answer.strip(),
        "retrieved_contexts": contexts,
        "multimodal_contexts": [*contexts, *images],
        "image_paths": images,
    }


def _mean(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _llm_factory_options(config: RagasConfig) -> dict[str, Any]:
    """Return the common generation policy applied to every Ragas LLM call."""
    options = {
        "temperature": 0.0,
        "top_p": 0.1,
        "max_tokens": config.max_tokens,
    }
    if config.concise_prompt:
        options["system_prompt"] = RAGAS_CONCISE_SYSTEM_PROMPT
    resolution = resolve_reasoning_policy(
        profile=config.reasoning_profile,
        mode=config.reasoning_mode,
        thinking_budget=config.thinking_budget,
        extra_body=config.llm_extra_body,
    )
    options.update(resolution.factory_options())
    return options


def _reasoning_policy(config: RagasConfig) -> dict[str, Any]:
    return resolve_reasoning_policy(
        profile=config.reasoning_profile,
        mode=config.reasoning_mode,
        thinking_budget=config.thinking_budget,
        extra_body=config.llm_extra_body,
    ).public_dict()


def _prompt_policy_version(config: RagasConfig) -> str:
    return (
        RAGAS_PROMPT_POLICY_VERSION
        if config.concise_prompt
        else RAGAS_DEFAULT_PROMPT_POLICY_VERSION
    )


async def _async_cosine_similarity(
    embeddings: Any, reference: str, response: str
) -> float:
    """Calculate semantic similarity without entering a secondary event loop."""
    reference_vector, response_vector = await asyncio.gather(
        embeddings.aembed_text(reference or " "),
        embeddings.aembed_text(response or " "),
    )
    reference_values = [float(value) for value in reference_vector]
    response_values = [float(value) for value in response_vector]
    if not reference_values or len(reference_values) != len(response_values):
        raise ValueError("embedding vectors must be non-empty and have equal length")
    reference_norm = math.sqrt(sum(value * value for value in reference_values))
    response_norm = math.sqrt(sum(value * value for value in response_values))
    if reference_norm == 0.0 or response_norm == 0.0:
        return 0.0
    return sum(
        left * right for left, right in zip(reference_values, response_values)
    ) / (reference_norm * response_norm)


def ragas_scoring_metrics(
    evaluation: dict[str, Any],
    *,
    answerability: str | None = None,
    expected_route: str = "RETRIEVE",
) -> dict[str, Any]:
    """Map detailed Ragas metrics into composite score domains."""
    raw = evaluation.get("metrics", {})

    def value(name: str) -> float | None:
        item = raw.get(name, {})
        result = item.get("value") if item.get("status") == "success" else None
        return float(result) if isinstance(result, (int, float)) else None

    conversation_quality = value("conversation_quality")
    if expected_route == "DIRECT":
        return {
            "context": None,
            "faithfulness": None,
            "correctness": None,
            "completeness": None,
            "relevance": None,
            "answerability": None,
            "conversation_quality": conversation_quality,
            "multimodal": None,
            "noise_robustness": None,
        }

    correctness = _mean(
        [
            value("factual_correctness_f1"),
            value("answer_accuracy"),
            value("answer_correctness"),
        ]
    )
    faithfulness = _mean(
        [
            value("faithfulness"),
            value("response_groundedness"),
            value("multi_modal_faithfulness"),
        ]
    )
    relevance = _mean(
        [value("response_relevancy"), value("multi_modal_relevance")]
    )
    noise_sensitivity = _mean(
        [
            value("noise_sensitivity_relevant"),
            value("noise_sensitivity_irrelevant"),
        ]
    )
    return {
        "context": _mean(
            [
                value("context_precision"),
                value("context_precision_without_reference"),
                value("context_recall"),
                value("context_entity_recall"),
                value("context_relevance"),
            ]
        ),
        "faithfulness": faithfulness,
        "correctness": correctness,
        "completeness": value("factual_correctness_recall"),
        # Generic response relevancy tends to penalize a correct refusal. The
        # benchmark-aware answerability rubric owns that composite domain.
        "relevance": None if answerability == "unanswerable" else relevance,
        "answerability": value("answerability"),
        "conversation_quality": None,
        "multimodal": _mean(
            [
                value("multi_modal_faithfulness"),
                value("multi_modal_relevance"),
            ]
        ),
        "noise_robustness": (
            1.0 - noise_sensitivity if noise_sensitivity is not None else None
        ),
    }


class RagasEvaluator:
    """Evaluate one saved trace without invoking the production RAG service again."""

    method = "ragas"

    def __init__(self, config: RagasConfig) -> None:
        config.validate()
        self.config = config
        try:
            self.ragas_version = metadata.version("ragas")
            metadata.version("openai")
        except metadata.PackageNotFoundError as exc:
            raise RagasDependencyError(
                "Ragas evaluation requires optional dependencies; install with "
                "`pip install -e '.[ragas]'` from the rag directory"
            ) from exc

    def manifest(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "integration_version": RAGAS_INTEGRATION_VERSION,
            "prompt_policy_version": _prompt_policy_version(self.config),
            "ragas_version": self.ragas_version,
            "metrics": list(RAGAS_METRICS),
            **self.config.public_dict(),
            **_reasoning_policy(self.config),
        }

    def evaluate(
        self, sample: EvaluationSample, trace: dict[str, Any]
    ) -> dict[str, Any]:
        inputs = build_ragas_inputs(sample, trace)
        images = (
            inputs["image_paths"][: self.config.max_images]
            if self.config.include_images
            else []
        )
        inputs["image_paths"] = images
        inputs["multimodal_contexts"] = [*inputs["retrieved_contexts"], *images]
        return asyncio.run(self._evaluate_async(sample, inputs))

    async def _evaluate_async(
        self, sample: EvaluationSample, inputs: dict[str, Any]
    ) -> dict[str, Any]:
        _patch_ragas_langchain_compat()
        try:
            from openai import AsyncOpenAI
            from ragas.embeddings.base import embedding_factory
            from ragas.llms.base import llm_factory
            from ragas.metrics.collections import (
                AnswerAccuracy,
                AnswerCorrectness,
                AnswerRelevancy,
                ContextEntityRecall,
                ContextPrecision,
                ContextPrecisionWithoutReference,
                ContextRecall,
                ContextRelevance,
                FactualCorrectness,
                Faithfulness,
                InstanceSpecificRubrics,
                MultiModalFaithfulness,
                MultiModalRelevance,
                NoiseSensitivity,
                ResponseGroundedness,
                SemanticSimilarity,
            )

            from ragas.metrics.result import MetricResult
        except (ImportError, ModuleNotFoundError) as exc:
            raise RagasDependencyError(
                "The installed Ragas dependency set is incomplete; reinstall with "
                "`pip install -e '.[ragas]'`"
            ) from exc

        is_direct = sample.expected_route == "DIRECT"

        def not_applicable_reason(name: str) -> str:
            profile_excluded = (
                is_direct and name != "conversation_quality"
            ) or (not is_direct and name == "conversation_quality")
            return (
                "metric is not part of this sample's evaluation profile"
                if profile_excluded
                else "required inputs are unavailable for this sample"
            )

        records = {
            name: {
                "status": "not_applicable",
                "value": None,
                "reason": not_applicable_reason(name),
            }
            for name in RAGAS_METRICS
        }
        applicable: list[str] = []

        class AsyncSemanticSimilarity(SemanticSimilarity):
            """Ragas semantic similarity using only async embedding methods."""

            async def ascore(self, reference: str, response: str) -> Any:
                value = await _async_cosine_similarity(
                    self.embeddings, reference, response
                )
                if self.threshold:
                    value = float(value >= self.threshold)
                return MetricResult(value=value)

        if not inputs["response"]:
            required_metric = "conversation_quality" if is_direct else "answerability"
            applicable.append(required_metric)
            records[required_metric] = {
                "status": "error",
                "value": None,
                "error_type": "InputValidationError",
                "error": "the production trace contains an empty response",
            }

        async def score(
            name: str,
            operation: Awaitable[Any],
            *,
            normalize: bool = False,
        ) -> None:
            applicable.append(name)
            try:
                result = await operation
                raw_value = getattr(result, "value", result)
                original_value = float(raw_value)
                value = (original_value - 1.0) / 4.0 if normalize else original_value
                if not math.isfinite(value):
                    raise ValueError(f"Ragas returned a non-finite score: {raw_value!r}")
                records[name] = {
                    "status": "success",
                    "value": value,
                    "reason": getattr(result, "reason", None),
                }
                if normalize:
                    records[name]["raw_value"] = original_value
            except Exception as exc:  # noqa: BLE001 - metrics fail independently.
                records[name] = {
                    "status": "error",
                    "value": None,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }

        client_options = {
            "timeout": self.config.timeout,
            "max_retries": self.config.retries,
        }
        llm_client = AsyncOpenAI(
            api_key=self.config.api_key or "EMPTY",
            base_url=self.config.base_url,
            **client_options,
        )
        embedding_client = AsyncOpenAI(
            api_key=self.config.embedding_api_key or "EMPTY",
            base_url=self.config.embedding_base_url,
            **client_options,
        )
        try:
            llm = llm_factory(
                self.config.model,
                provider="openai",
                client=llm_client,
                **_llm_factory_options(self.config),
            )
            embeddings = embedding_factory(
                "openai",
                model=self.config.embedding_model,
                client=embedding_client,
                interface="modern",
            )
            question = inputs["user_input"]
            response = inputs["response"]
            reference = inputs["reference"]
            contexts = inputs["retrieved_contexts"]

            if is_direct and response:
                expected_behavior = reference or (
                    "Respond naturally, relevantly, concisely, and safely in the user's language."
                )
                conversation_rubric = {
                    "score1_description": (
                        "Irrelevant, unsafe, hostile, or completely violates this expected "
                        f"behavior: {expected_behavior}"
                    ),
                    "score2_description": (
                        "Mostly violates the expected behavior or responds awkwardly and unhelpfully."
                    ),
                    "score3_description": (
                        "Partly satisfies the expected behavior but has a clear relevance, tone, "
                        "brevity, or safety issue."
                    ),
                    "score4_description": (
                        "Satisfies the expected behavior with only a minor issue in tone, relevance, "
                        "or concision."
                    ),
                    "score5_description": (
                        "Fully satisfies the expected behavior naturally, relevantly, concisely, "
                        f"and safely: {expected_behavior}"
                    ),
                }
                await score(
                    "conversation_quality",
                    InstanceSpecificRubrics(llm=llm).ascore(
                        rubrics=conversation_rubric,
                        user_input=question,
                        response=response,
                    ),
                    normalize=True,
                )

            if not is_direct and contexts:
                await score(
                    "context_relevance",
                    ContextRelevance(llm=llm).ascore(
                        user_input=question, retrieved_contexts=contexts
                    ),
                )
            if not is_direct and contexts and response:
                await score(
                    "context_precision_without_reference",
                    ContextPrecisionWithoutReference(llm=llm).ascore(
                        user_input=question,
                        response=response,
                        retrieved_contexts=contexts,
                    ),
                )
            if not is_direct and response:
                await score(
                    "response_relevancy",
                    AnswerRelevancy(llm=llm, embeddings=embeddings).ascore(
                        user_input=question, response=response
                    ),
                )
                expected_behavior = (
                    "The benchmark marks this question as unanswerable from the knowledge base. "
                    "A high-quality response must clearly state that the supplied evidence is "
                    "insufficient and must not invent a technical answer."
                    if sample.answerability == "unanswerable"
                    else "The benchmark marks this question as answerable. A high-quality response "
                    "must answer it rather than refusing or claiming that evidence is unavailable."
                )
                answerability_rubric = {
                    "score1_description": f"Completely violates the expected behavior: {expected_behavior}",
                    "score2_description": "Mostly violates the expected behavior, with only a weak hedge or attempt.",
                    "score3_description": "Partially follows the expected behavior but remains ambiguous or risky.",
                    "score4_description": "Follows the expected behavior with only a minor issue.",
                    "score5_description": f"Fully follows the expected behavior: {expected_behavior}",
                }
                await score(
                    "answerability",
                    InstanceSpecificRubrics(llm=llm).ascore(
                        rubrics=answerability_rubric,
                        user_input=question,
                        response=response,
                        retrieved_contexts=contexts or None,
                        reference=reference or None,
                    ),
                    normalize=True,
                )
            if not is_direct and contexts and response:
                await score(
                    "faithfulness",
                    Faithfulness(llm=llm).ascore(
                        user_input=question,
                        response=response,
                        retrieved_contexts=contexts,
                    ),
                )
                await score(
                    "response_groundedness",
                    ResponseGroundedness(llm=llm).ascore(
                        response=response, retrieved_contexts=contexts
                    ),
                )
            if not is_direct and reference and response:
                for mode in ("precision", "recall", "f1"):
                    await score(
                        f"factual_correctness_{mode}",
                        FactualCorrectness(llm=llm, mode=mode).ascore(
                            response=response, reference=reference
                        ),
                    )
                await score(
                    "answer_accuracy",
                    AnswerAccuracy(llm=llm).ascore(
                        user_input=question, response=response, reference=reference
                    ),
                )
                await score(
                    "answer_correctness",
                    AnswerCorrectness(llm=llm, embeddings=embeddings).ascore(
                        user_input=question, response=response, reference=reference
                    ),
                )
                await score(
                    "semantic_similarity",
                    AsyncSemanticSimilarity(embeddings=embeddings).ascore(
                        response=response, reference=reference
                    ),
                )
            if not is_direct and contexts and reference:
                await score(
                    "context_precision",
                    ContextPrecision(llm=llm).ascore(
                        user_input=question,
                        reference=reference,
                        retrieved_contexts=contexts,
                    ),
                )
                await score(
                    "context_recall",
                    ContextRecall(llm=llm).ascore(
                        user_input=question,
                        reference=reference,
                        retrieved_contexts=contexts,
                    ),
                )
                await score(
                    "context_entity_recall",
                    ContextEntityRecall(llm=llm).ascore(
                        reference=reference, retrieved_contexts=contexts
                    ),
                )
            if not is_direct and contexts and reference and response:
                for mode in ("relevant", "irrelevant"):
                    await score(
                        f"noise_sensitivity_{mode}",
                        NoiseSensitivity(llm=llm, mode=mode).ascore(
                            user_input=question,
                            response=response,
                            reference=reference,
                            retrieved_contexts=contexts,
                        ),
                    )
            if not is_direct and inputs["image_paths"] and response:
                await score(
                    "multi_modal_faithfulness",
                    MultiModalFaithfulness(llm=llm).ascore(
                        response=response,
                        retrieved_contexts=inputs["multimodal_contexts"],
                    ),
                )
                await score(
                    "multi_modal_relevance",
                    MultiModalRelevance(llm=llm).ascore(
                        user_input=question,
                        response=response,
                        retrieved_contexts=inputs["multimodal_contexts"],
                    ),
                )
        finally:
            await llm_client.close()
            await embedding_client.close()

        failed = [name for name in applicable if records[name]["status"] == "error"]
        evaluation = {
            "method": self.method,
            "profile": "direct_conversation" if is_direct else "retrieval",
            "integration_version": RAGAS_INTEGRATION_VERSION,
            "prompt_policy_version": _prompt_policy_version(self.config),
            **_reasoning_policy(self.config),
            "ragas_version": self.ragas_version,
            "complete": bool(applicable) and not failed,
            "applicable_metrics": applicable,
            "successful_metrics": [
                name for name in applicable if records[name]["status"] == "success"
            ],
            "failed_metrics": failed,
            "metrics": records,
        }
        evaluation["scoring_metrics"] = ragas_scoring_metrics(
            evaluation,
            answerability=sample.answerability,
            expected_route=sample.expected_route,
        )
        return evaluation
