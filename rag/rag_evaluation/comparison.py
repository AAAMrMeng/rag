"""Paired comparison of two evaluation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .aggregation import bootstrap_ci
from kbase_storage import atomic_write_json, read_jsonl


def compare_runs(run_a: str | Path, run_b: str | Path) -> dict[str, Any]:
    a_path = Path(run_a)
    b_path = Path(run_b)
    a_rows = {row["sample"]["sample_id"]: row for row in read_jsonl(a_path / "results.jsonl")}
    b_rows = {row["sample"]["sample_id"]: row for row in read_jsonl(b_path / "results.jsonl")}
    common = sorted(set(a_rows) & set(b_rows))
    if not common:
        raise ValueError("The two runs have no common sample_id values")
    domain_names = sorted(
        set.intersection(
            *(
                set(a_rows[sample_id]["score"]["domain_scores"])
                & set(b_rows[sample_id]["score"]["domain_scores"])
                for sample_id in common
            )
        )
    )

    def paired(values: list[tuple[float, float]]) -> dict[str, Any]:
        deltas = [right - left for left, right in values]
        return {
            "samples": len(values),
            "run_a_mean": round(sum(left for left, _ in values) / len(values), 6),
            "run_b_mean": round(sum(right for _, right in values) / len(values), 6),
            "mean_delta_b_minus_a": round(sum(deltas) / len(deltas), 6),
            "mean_delta_ci95": bootstrap_ci(deltas),
            "wins_b": sum(delta > 1e-12 for delta in deltas),
            "ties": sum(abs(delta) <= 1e-12 for delta in deltas),
            "losses_b": sum(delta < -1e-12 for delta in deltas),
        }

    overall_values = [
        (
            float(a_rows[sample_id]["score"]["overall_score"]),
            float(b_rows[sample_id]["score"]["overall_score"]),
        )
        for sample_id in common
    ]
    domains = {}
    for name in domain_names:
        values = []
        for sample_id in common:
            left = a_rows[sample_id]["score"]["domain_scores"].get(name)
            right = b_rows[sample_id]["score"]["domain_scores"].get(name)
            if left is not None and right is not None:
                values.append((float(left), float(right)))
        domains[name] = paired(values) if values else None
    return {
        "run_a": str(a_path.resolve()),
        "run_b": str(b_path.resolve()),
        "common_samples": len(common),
        "only_run_a": sorted(set(a_rows) - set(b_rows)),
        "only_run_b": sorted(set(b_rows) - set(a_rows)),
        "overall": paired(overall_values),
        "domains": domains,
    }


def save_comparison(output: str | Path, comparison: dict[str, Any]) -> None:
    atomic_write_json(output, comparison)
