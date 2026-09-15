"""Ragas score domains, hard gates, and composite scoring."""

from __future__ import annotations

from typing import Any

SCORE_VERSION = "4.0"


def score_case(
    deterministic: dict[str, Any],
    scoring_metrics: dict[str, Any] | None,
    *,
    require_evaluation: bool = False,
    evaluation_complete: bool = True,
) -> dict[str, Any]:
    """Combine Ragas domains with deterministic execution health."""
    routing = deterministic.get("routing", {})
    expected_route = str(routing.get("expected_route", "")).upper()
    route_correct = float(routing.get("correct", 0))
    is_direct = expected_route == "DIRECT"
    domains: dict[str, float | None] = {
        "routing": route_correct,
        "context": None,
        "faithfulness": None,
        "correctness": None,
        "completeness": None,
        "relevance": None,
        "answerability": None,
        "conversation_quality": None,
        "multimodal": None,
        "noise_robustness": None,
        "operational": float(deterministic["operational"]["success"]),
    }
    if scoring_metrics is not None:
        applicable_domains = (
            {"conversation_quality"}
            if is_direct
            else set(domains) - {"routing", "conversation_quality", "operational"}
        )
        for name in applicable_domains:
            domains[name] = scoring_metrics.get(name)

    weights = (
        {"conversation_quality": 1.0}
        if is_direct
        else {
            "context": 0.10,
            "faithfulness": 0.25,
            "correctness": 0.25,
            "completeness": 0.15,
            "relevance": 0.10,
            "answerability": 0.20,
            "multimodal": 0.05,
            "noise_robustness": 0.05,
        }
    )
    applicable = [
        (float(domains[name]), weight)
        for name, weight in weights.items()
        if domains[name] is not None
    ]
    overall = (
        sum(value * weight for value, weight in applicable)
        / sum(weight for _, weight in applicable)
        if applicable
        else 0.0
    )

    hard_failures: list[str] = []
    if require_evaluation and scoring_metrics is None:
        hard_failures.append("ragas_not_evaluated")
    elif require_evaluation and not evaluation_complete:
        hard_failures.append("ragas_evaluation_incomplete")
    if deterministic["operational"]["success"] != 1:
        hard_failures.append("execution_failure")
    if route_correct != 1.0:
        hard_failures.append("route_mismatch")
    if scoring_metrics is not None and not is_direct:
        answerability = scoring_metrics.get("answerability")
        if answerability is not None and float(answerability) < 0.5:
            hard_failures.append("inappropriate_refusal_behavior")
        faithfulness = scoring_metrics.get("faithfulness")
        if faithfulness is not None and float(faithfulness) < 0.8:
            hard_failures.append("low_faithfulness")

    hard_failures = list(dict.fromkeys(hard_failures))
    if hard_failures:
        overall = min(overall, 0.59)
    return {
        "score_version": SCORE_VERSION,
        "evaluation_profile": "direct_conversation" if is_direct else "retrieval",
        "domain_scores": domains,
        "overall_score": round(overall * 100, 2),
        "passed": not hard_failures and overall >= 0.8,
        "scoring_complete": (
            not require_evaluation
            or (scoring_metrics is not None and evaluation_complete)
        ),
        "hard_failures": hard_failures,
    }
