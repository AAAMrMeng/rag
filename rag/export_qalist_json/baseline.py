"""Safely select old usable cases and targeted repair cases from a verified baseline."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kbase_storage import read_json
from .models import RawCase, evaluation_case_fingerprint


@dataclass(frozen=True)
class BaselineSelection:
    preserved_cases: dict[str, dict[str, Any]]
    target_uids: frozenset[str]
    evaluation_retry_uids: frozenset[str]
    signature: str


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_extra_uids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    content = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        values = json.loads(content)
        if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
            raise ValueError("额外目标文件必须是 case_uid 字符串 JSON 数组")
        return set(values)
    return {
        line.strip() for line in content.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def load_baseline_selection(
    source_path: Path,
    raw_cases: list[RawCase],
    cleaned_path: Path,
    evaluation_path: Path,
    evaluation_checkpoint_path: Path,
    extra_uids_path: Path | None = None,
    reclean_evaluation_failures: bool = False,
) -> BaselineSelection:
    """Require the original evaluation checkpoint to prove baseline file freshness."""

    cleaned = read_json(cleaned_path, None)
    evaluation = read_json(evaluation_path, None)
    checkpoint = read_json(evaluation_checkpoint_path, None)
    if not all(isinstance(value, dict) for value in (cleaned, evaluation, checkpoint)):
        raise ValueError("基线清洗、评估和评估断点必须是 JSON 对象")
    source = source_path.resolve()
    if Path(cleaned.get("source_file", "")).resolve() != source:
        raise ValueError("基线清洗文件的 source_file 与当前源文件不一致")
    if Path(evaluation.get("source_file", "")).resolve() != source:
        raise ValueError("基线评估的 source_file 与当前源文件不一致")
    if Path(evaluation.get("evaluated_file", "")).resolve() != cleaned_path.resolve():
        raise ValueError("基线评估不是针对指定的清洗文件")
    if checkpoint.get("source_fingerprint") != _fingerprint(source_path):
        raise ValueError("原始 XLSX 已改变，不能沿用基线评估")
    if checkpoint.get("evaluated_fingerprint") != _fingerprint(cleaned_path):
        raise ValueError("基线清洗文件已改变，不能沿用基线评估")
    if checkpoint.get("source_file") != str(source):
        raise ValueError("评估断点的原始文件路径不一致")
    if checkpoint.get("evaluated_file") != str(cleaned_path.resolve()):
        raise ValueError("评估断点的清洗文件路径不一致")

    raw_map = {case.case_uid: case for case in raw_cases}
    base_cases = cleaned.get("cases")
    evaluated_cases = evaluation.get("cases")
    if not isinstance(base_cases, list) or not isinstance(evaluated_cases, list):
        raise ValueError("基线文件缺少 cases 数组")
    base_map: dict[str, dict[str, Any]] = {}
    for case in base_cases:
        if not isinstance(case, dict) or not isinstance(case.get("case_uid"), str):
            raise ValueError("基线清洗文件存在无效 case_uid")
        uid = case["case_uid"]
        if uid in base_map:
            raise ValueError(f"基线清洗文件存在重复 case_uid: {uid}")
        if uid not in raw_map or case.get("source") != raw_map[uid].source_metadata():
            raise ValueError(f"基线清洗 case 与原始来源不匹配: {uid}")
        if not isinstance(case.get("qa_pairs"), list) or not case["qa_pairs"]:
            raise ValueError(f"基线清洗 case 没有非空 qa_pairs: {uid}")
        base_map[uid] = case
    if checkpoint.get("planned_case_uids") != list(base_map):
        raise ValueError("评估断点计划列表与基线清洗文件不一致")
    state_cases = checkpoint.get("cases")
    if not isinstance(state_cases, dict):
        raise ValueError("评估断点缺少 cases 对象")
    processing_signature = checkpoint.get("processing_signature")
    if not isinstance(processing_signature, str) or not processing_signature:
        raise ValueError("评估断点缺少处理签名")

    def verified_entry(uid: str) -> dict[str, Any]:
        entry = state_cases.get(uid)
        if (
            not isinstance(entry, dict)
            or entry.get("processing_signature") != processing_signature
            or entry.get("source_hash")
            != evaluation_case_fingerprint(base_map[uid], raw_map[uid])
        ):
            raise ValueError(f"基线评估断点存在过期 case: {uid}")
        return entry

    preserved: dict[str, dict[str, Any]] = {}
    targets: set[str] = set()
    evaluation_retry_uids: set[str] = set()
    seen_eval: set[str] = set()
    for result in evaluated_cases:
        if not isinstance(result, dict) or not isinstance(result.get("case_uid"), str):
            raise ValueError("基线评估存在无效 case_uid")
        uid = result["case_uid"]
        if uid in seen_eval or uid not in base_map:
            raise ValueError(f"基线评估 case 重复或不在清洗结果中: {uid}")
        seen_eval.add(uid)
        state_entry = verified_entry(uid)
        if state_entry.get("status") != "completed" or state_entry.get("result") != result:
            raise ValueError(f"基线评估结果与断点不一致: {uid}")
        if result.get("usable") is True:
            preserved[uid] = base_map[uid]
        elif any(
            issue.get("origin") == "cleaning_error"
            and issue.get("severity") in {"major", "critical"}
            for issue in result.get("issues", [])
            if isinstance(issue, dict)
        ):
            targets.add(uid)
    failures = evaluation.get("failures")
    if not isinstance(failures, list):
        raise ValueError("基线评估缺少 failures 数组")
    for failure in failures:
        uid = failure.get("case_uid") if isinstance(failure, dict) else None
        if uid not in base_map or verified_entry(uid).get("status") != "failed":
            raise ValueError(f"基线评估失败项与断点不一致: {uid}")
        evaluation_retry_uids.add(uid)
        if reclean_evaluation_failures:
            targets.add(uid)
    if seen_eval | {failure["case_uid"] for failure in failures} != set(base_map):
        raise ValueError("基线评估未覆盖全部基线清洗 case")

    extra_uids = _read_extra_uids(extra_uids_path)
    unknown = extra_uids - set(raw_map)
    if unknown:
        raise ValueError("额外目标中有原始工作簿不存在的 case_uid: " + ", ".join(sorted(unknown)))
    targets.update(extra_uids)
    evaluation_retry_uids.difference_update(targets)
    for uid in extra_uids:
        preserved.pop(uid, None)
    signature_material = {
        "cleaned_fingerprint": _fingerprint(cleaned_path),
        "evaluation_fingerprint": _fingerprint(evaluation_path),
        "evaluation_checkpoint_fingerprint": _fingerprint(evaluation_checkpoint_path),
        "targets": sorted(targets),
        "evaluation_retry_uids": sorted(evaluation_retry_uids),
    }
    signature = hashlib.sha256(
        json.dumps(signature_material, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return BaselineSelection(
        preserved, frozenset(targets), frozenset(evaluation_retry_uids), signature
    )
