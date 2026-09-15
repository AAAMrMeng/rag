"""Aggregate metrics, confidence intervals, slices, and failure taxonomy."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def bootstrap_ci(values: list[float], iterations: int = 1000) -> list[float] | None:
    if not values:
        return None
    if len(values) == 1:
        return [round(values[0], 6), round(values[0], 6)]
    rng = random.Random(20260904)
    means = sorted(
        sum(rng.choice(values) for _ in values) / len(values)
        for _ in range(iterations)
    )
    return [
        round(means[int(iterations * 0.025)], 6),
        round(means[min(iterations - 1, int(iterations * 0.975))], 6),
    ]


def _summary_for(rows: list[dict[str, Any]]) -> dict[str, Any]:
    overall = [float(row["score"]["overall_score"]) for row in rows]
    domain_names = sorted(
        {name for row in rows for name in row["score"]["domain_scores"]}
    )
    domains = {}
    for name in domain_names:
        values = [
            float(row["score"]["domain_scores"][name])
            for row in rows
            if row["score"]["domain_scores"].get(name) is not None
        ]
        domains[name] = {
            "mean": round(_mean(values), 6) if values else None,
            "count": len(values),
            "ci95": bootstrap_ci(values),
        }
    latencies = sorted(
        float(row["deterministic_metrics"]["operational"]["total_latency_ms"])
        for row in rows
    )
    token_fields = ("prompt_tokens", "completion_tokens", "total_tokens")
    token_usage = {
        name: {
            "total": sum(
                int(row["deterministic_metrics"]["operational"].get(name, 0))
                for row in rows
            ),
            "mean": round(
                sum(
                    int(row["deterministic_metrics"]["operational"].get(name, 0))
                    for row in rows
                )
                / len(rows),
                3,
            )
            if rows
            else None,
        }
        for name in token_fields
    }
    operational = {
        "recorded_error_count": sum(
            int(row["deterministic_metrics"]["operational"].get("error_count", 0))
            for row in rows
        ),
        "empty_answer_count": sum(
            not row["deterministic_metrics"]["result"].get("answer_present", 0)
            for row in rows
        ),
    }
    routing_records = [
        row["deterministic_metrics"].get("routing", {}) for row in rows
    ]
    routing_records = [
        record for record in routing_records if record.get("expected_route")
    ]

    def routing_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(records)
        correct = sum(int(record.get("correct", 0)) for record in records)
        return {
            "samples": total,
            "correct": correct,
            "accuracy": round(correct / total, 6) if total else None,
        }

    routing_by_expected = {
        expected: routing_summary(
            [
                record
                for record in routing_records
                if record.get("expected_route") == expected
            ]
        )
        for expected in ("DIRECT", "RETRIEVE")
    }
    routing_confusion = {
        expected: {
            actual: sum(
                record.get("expected_route") == expected
                and (record.get("actual_route") or "MISSING") == actual
                for record in routing_records
            )
            for actual in ("DIRECT", "RETRIEVE", "MISSING")
        }
        for expected in ("DIRECT", "RETRIEVE")
    }

    def percentile(fraction: float) -> float | None:
        if not latencies:
            return None
        return round(latencies[min(len(latencies) - 1, int((len(latencies) - 1) * fraction))], 3)

    ragas_names = sorted(
        {
            name
            for row in rows
            for name in (row.get("ragas_metrics") or {}).get("metrics", {})
        }
    )
    ragas_metrics = {}
    for name in ragas_names:
        records = [
            (row.get("ragas_metrics") or {}).get("metrics", {}).get(name, {})
            for row in rows
        ]
        values = [
            float(record["value"])
            for record in records
            if record.get("status") == "success"
            and isinstance(record.get("value"), (int, float))
        ]
        ragas_metrics[name] = {
            "mean": round(_mean(values), 6) if values else None,
            "count": len(values),
            "ci95": bootstrap_ci(values),
            "error_count": sum(record.get("status") == "error" for record in records),
            "not_applicable_count": sum(
                record.get("status") == "not_applicable" for record in records
            ),
        }

    return {
        "samples": len(rows),
        "passed": sum(row["score"]["passed"] for row in rows),
        "pass_rate": round(sum(row["score"]["passed"] for row in rows) / len(rows), 6) if rows else 0.0,
        "overall_score_mean": round(_mean(overall), 3) if overall else None,
        "overall_score_ci95": bootstrap_ci(overall),
        "domain_scores": domains,
        "latency_ms": {
            "p50": percentile(0.50),
            "p95": percentile(0.95),
            "p99": percentile(0.99),
        },
        "token_usage": token_usage,
        "operational": operational,
        "routing": {
            **routing_summary(routing_records),
            "by_expected_route": routing_by_expected,
            "confusion_matrix": routing_confusion,
        },
        "ragas_metrics": ragas_metrics,
        "hard_failure_counts": dict(
            sorted(Counter(failure for row in rows for failure in row["score"]["hard_failures"]).items())
        ),
    }


def aggregate_results(
    rows: list[dict[str, Any]], failures: list[dict[str, Any]]
) -> dict[str, Any]:
    summary = _summary_for(rows)
    planned = len(rows) + len(failures)
    summary.update(
        {
            "planned_samples": planned,
            "completed_samples": len(rows),
            "failed_samples": len(failures),
            "coverage_rate": round(len(rows) / planned, 6) if planned else 0.0,
            "strict_pass_rate": round(sum(row["score"]["passed"] for row in rows) / planned, 6) if planned else 0.0,
        }
    )
    slices = {}
    for field in ("category", "difficulty", "query_type"):
        values = sorted({str(row["sample"].get(field, "")) for row in rows})
        slices[field] = {
            value: _summary_for(
                [row for row in rows if str(row["sample"].get(field, "")) == value]
            )
            for value in values
        }
    summary["slices"] = slices
    return summary
