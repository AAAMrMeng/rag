"""Human-readable Markdown reports for evaluation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _percent(value: Any) -> str:
    return "N/A" if value is None else f"{float(value) * 100:.2f}%"


def write_report(path: str | Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    routing = summary.get("routing", {})
    by_expected = routing.get("by_expected_route", {})
    confusion = routing.get("confusion_matrix", {})
    lines = [
        "# RAG Evaluation Report",
        "",
        f"- Planned samples: {summary['planned_cases']}",
        f"- Completed samples: {summary['completed_cases']}",
        f"- Failed samples: {summary['failed_cases']}",
        f"- Coverage: {_percent(summary['coverage_rate'])}",
        f"- Pass rate: {_percent(summary['pass_rate'])}",
        f"- Strict pass rate: {_percent(summary['strict_pass_rate'])}",
        f"- Mean overall score: {summary.get('overall_score_mean')}",
        "",
        "## Routing",
        "",
        f"- Accuracy: {_percent(routing.get('accuracy'))}",
        f"- Correct: {routing.get('correct', 0)} / {routing.get('samples', 0)}",
        "",
        "| Expected route | Actual DIRECT | Actual RETRIEVE | Missing | Accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for expected in ("DIRECT", "RETRIEVE"):
        counts = confusion.get(expected, {})
        expected_summary = by_expected.get(expected, {})
        lines.append(
            f"| {expected} | {counts.get('DIRECT', 0)} | "
            f"{counts.get('RETRIEVE', 0)} | {counts.get('MISSING', 0)} | "
            f"{_percent(expected_summary.get('accuracy'))} |"
        )
    lines.extend(
        [
        "",
        "## Domain scores",
        "",
        "| Domain | Mean | Samples | 95% CI |",
        "| --- | ---: | ---: | --- |",
        ]
    )
    for name, item in summary.get("domain_scores", {}).items():
        ci = item.get("ci95")
        ci_text = "N/A" if ci is None else f"{ci[0]:.3f}–{ci[1]:.3f}"
        mean = item.get("mean")
        lines.append(
            f"| {name} | {'N/A' if mean is None else f'{mean:.3f}'} | {item['count']} | {ci_text} |"
        )
    ragas_metrics = summary.get("ragas_metrics", {})
    if ragas_metrics:
        lines.extend(
            [
                "",
                "## Ragas metrics",
                "",
                "| Metric | Mean | Samples | Errors | N/A | 95% CI |",
                "| --- | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for name, item in ragas_metrics.items():
            ci = item.get("ci95")
            ci_text = "N/A" if ci is None else f"{ci[0]:.3f}–{ci[1]:.3f}"
            mean = item.get("mean")
            lines.append(
                f"| {name} | {'N/A' if mean is None else f'{mean:.3f}'} | "
                f"{item['count']} | {item['error_count']} | "
                f"{item['not_applicable_count']} | {ci_text} |"
            )
    lines.extend(["", "## Latency", ""])
    latency = summary.get("latency_ms", {})
    lines.append(
        f"P50 {latency.get('p50')} ms · P95 {latency.get('p95')} ms · P99 {latency.get('p99')} ms"
    )
    operational = summary.get("operational", {})
    tokens = summary.get("token_usage", {}).get("total_tokens", {})
    lines.extend(
        [
            "",
            "## Operational signals",
            "",
            f"- Empty answers: {operational.get('empty_answer_count', 0)}",
            f"- Recorded trace errors: {operational.get('recorded_error_count', 0)}",
            (
                f"- Answer-generation tokens: {tokens.get('total', 0)} "
                f"(mean {tokens.get('mean')} per completed sample)"
            ),
        ]
    )
    lines.extend(["", "## Hard failures", ""])
    failures = summary.get("hard_failure_counts", {})
    if failures:
        lines.extend(f"- `{name}`: {count}" for name, count in failures.items())
    else:
        lines.append("None.")
    lines.extend(["", "## Lowest-scoring samples", ""])
    for row in sorted(results, key=lambda item: item["score"]["overall_score"])[:20]:
        lines.append(
            f"- `{row['sample']['sample_id']}` — {row['score']['overall_score']:.2f}; "
            f"hard failures: {', '.join(row['score']['hard_failures']) or 'none'}"
        )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
