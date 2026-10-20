"""Report QA usability against the complete raw-case denominator without model calls."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from kbase_storage import atomic_write_json, read_json
from .baseline import _fingerprint
from .evaluation import EVALUATION_PROCESSING_SIGNATURE_VERSION
from .models import evaluation_case_fingerprint, raw_case_fingerprint
from .xlsx_reader import QalistWorkbookReader


def build_report(
    cleaned_path: Path,
    cleaning_checkpoint_path: Path,
    evaluation_path: Path,
    evaluation_checkpoint_path: Path,
    include_all_qa_sheets: bool = False,
) -> dict[str, Any]:
    cleaned = read_json(cleaned_path, None)
    checkpoint = read_json(cleaning_checkpoint_path, None)
    evaluation = read_json(evaluation_path, None)
    eval_checkpoint = read_json(evaluation_checkpoint_path, None)
    if not all(isinstance(value, dict) for value in (cleaned, checkpoint, evaluation, eval_checkpoint)):
        raise ValueError("清洗结果、清洗断点、评估结果和评估断点必须是 JSON 对象")
    source_path = Path(cleaned.get("source_file", ""))
    if not source_path.is_file():
        raise ValueError("清洗结果的源 XLSX 不存在")
    if Path(checkpoint.get("input_file", "")).resolve() != source_path.resolve():
        raise ValueError("清洗断点与清洗结果的源文件不一致")
    if checkpoint.get("input_fingerprint") != _fingerprint(source_path):
        raise ValueError("源 XLSX 与清洗断点时的内容不同")
    if Path(evaluation.get("source_file", "")).resolve() != source_path.resolve():
        raise ValueError("评估结果的源文件不一致")
    if Path(evaluation.get("evaluated_file", "")).resolve() != cleaned_path.resolve():
        raise ValueError("评估结果不是针对指定清洗文件")
    if eval_checkpoint.get("source_fingerprint") != _fingerprint(source_path):
        raise ValueError("源 XLSX 与评估断点时的内容不同")
    if eval_checkpoint.get("evaluated_fingerprint") != _fingerprint(cleaned_path):
        raise ValueError("清洗结果与评估断点时的内容不同")
    cleaned_cases = cleaned.get("cases")
    if not isinstance(cleaned_cases, list):
        raise ValueError("清洗结果缺少 cases 数组")
    evaluated_plan = eval_checkpoint.get("planned_case_uids")
    cleaned_uids = [case["case_uid"] for case in cleaned_cases]
    if not isinstance(evaluated_plan, list) or evaluated_plan != cleaned_uids[:len(evaluated_plan)]:
        raise ValueError("评估断点的计划列表与清洗结果不一致")
    planned = checkpoint.get("planned_case_uids")
    entries = checkpoint.get("cases")
    results = evaluation.get("cases")
    failures = evaluation.get("failures")
    if (
        not isinstance(planned, list) or not isinstance(entries, dict)
        or not isinstance(cleaned_cases, list) or not isinstance(results, list)
        or not isinstance(failures, list)
    ):
        raise ValueError("输入 JSON 缺少预期的 case 数组或断点对象")
    if any(not isinstance(uid, str) for uid in planned) or len(planned) != len(set(planned)):
        raise ValueError("清洗断点的原始 case_uid 列表无效或重复")
    with tempfile.TemporaryDirectory(prefix="qalist-report-images-") as image_dir:
        source_cases = QalistWorkbookReader(
            source_path, Path(image_dir), include_all_qa_sheets=include_all_qa_sheets
        ).extract()
    source_uids = [case.case_uid for case in source_cases]
    if planned != source_uids[:len(planned)]:
        raise ValueError("清洗断点的 case_uid 与当前 XLSX 或工作表范围不一致")
    raw_map = {case.case_uid: case for case in source_cases}
    cleaning_signature = checkpoint.get("processing_signature")
    evaluation_signature = eval_checkpoint.get("processing_signature")
    if not isinstance(cleaning_signature, str) or not cleaning_signature:
        raise ValueError("清洗断点缺少处理签名")
    if not isinstance(evaluation_signature, str) or not evaluation_signature:
        raise ValueError("评估断点缺少处理签名")

    def cleaning_entry_current(uid: str) -> bool:
        entry = entries.get(uid)
        return (
            isinstance(entry, dict)
            and entry.get("processing_signature") == cleaning_signature
            and entry.get("source_hash") == raw_case_fingerprint(raw_map[uid])
        )

    raw_uids = set(planned)
    cleaned_map = {case["case_uid"]: case for case in cleaned_cases}
    if len(cleaned_map) != len(cleaned_cases) or set(cleaned_map) - raw_uids:
        raise ValueError("清洗结果的 case_uid 重复或不在原始计划中")
    result_map = {case["case_uid"]: case for case in results}
    failure_uids = {failure["case_uid"] for failure in failures}
    if (
        len(result_map) != len(results) or len(failure_uids) != len(failures)
        or result_map.keys() & failure_uids
        or (set(result_map) | failure_uids) - set(cleaned_map)
        or (set(result_map) | failure_uids) - set(evaluated_plan)
    ):
        raise ValueError("评估结果的 case_uid 重复、冲突或不在清洗结果中")
    eval_entries = eval_checkpoint.get("cases", {})
    if not isinstance(eval_entries, dict):
        raise ValueError("评估断点缺少 cases 对象")

    def evaluation_entry_current(uid: str) -> bool:
        entry = eval_entries.get(uid)
        return (
            isinstance(entry, dict)
            and entry.get("processing_signature") == evaluation_signature
            and entry.get("source_hash")
            == evaluation_case_fingerprint(cleaned_map[uid], raw_map[uid])
        )

    if any(
        not evaluation_entry_current(uid)
        or eval_entries[uid].get("status") != "completed"
        or eval_entries[uid].get("result") != result
        for uid, result in result_map.items()
    ) or any(
        not evaluation_entry_current(uid)
        or eval_entries[uid].get("status") != "failed"
        for uid in failure_uids
    ):
        raise ValueError("评估结果与当前评估断点不一致或存在过期 case")
    if any(
        not cleaning_entry_current(uid)
        or entries[uid].get("status") != "completed"
        or entries[uid].get("result") != case
        for uid, case in cleaned_map.items()
    ):
        raise ValueError("清洗结果与当前清洗断点不一致或存在过期 case")
    completed_uids = {
        uid for uid in planned
        if cleaning_entry_current(uid) and entries[uid].get("status") == "completed"
    }
    if completed_uids != set(cleaned_map):
        raise ValueError("当前清洗断点中已完成的 case 与正式清洗结果不一致")
    statuses = Counter(
        entries[uid].get("status", "pending") if cleaning_entry_current(uid) else "pending"
        for uid in planned
    )
    usable_uids = {uid for uid, result in result_map.items() if result.get("usable") is True}
    raw_total = len(source_uids)
    evaluated = len(result_map)
    exported = len(cleaned_map)
    usable = len(usable_uids)
    return {
        "source_file": str(source_path.resolve()),
        "raw_cases": raw_total,
        "cleaned_cases": exported,
        "cleaned_qa_pairs": sum(len(case["qa_pairs"]) for case in cleaned_cases),
        "cleaning_status_counts": dict(statuses),
        "cleaning_full_coverage": len(planned) == raw_total,
        "raw_cases_not_processed": raw_total - len(planned),
        "evaluation_planned_cases": len(evaluated_plan),
        "evaluated_cases": evaluated,
        "evaluation_failed_cases": len(failure_uids),
        "usable_cases": usable,
        "usable_case_qa_pairs": sum(
            len(cleaned_map[uid]["qa_pairs"]) for uid in usable_uids
        ),
        "raw_case_usable_rate": round(usable / raw_total * 100, 2) if raw_total else 0.0,
        "evaluated_case_usable_rate": round(usable / evaluated * 100, 2)
        if evaluated else 0.0,
        "evaluation_full_coverage": (
            evaluated == len(evaluated_plan) == exported and not failure_uids
        ),
        "note": (
            "未处理、待复核或评估失败 case 暂不计可用；该比例是当前模型评估下界。"
            if (
                len(planned) < raw_total
                or evaluated < exported
                or any(statuses.get(status, 0) for status in (
                    "pending", "processing", "review_required", "failed", "skipped"
                ))
            )
            else "可用率以原始 case 为单位；QA 对数量不代表逐对人工验收。"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleaned", type=Path, required=True)
    parser.add_argument("--cleaning-checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--evaluation-checkpoint", type=Path, required=True)
    parser.add_argument("--include-all-qa-sheets", action="store_true")
    parser.add_argument("--baseline-cleaned", type=Path)
    parser.add_argument("--baseline-cleaning-checkpoint", type=Path)
    parser.add_argument("--baseline-evaluation", type=Path)
    parser.add_argument("--baseline-evaluation-checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = build_report(
        args.cleaned, args.cleaning_checkpoint, args.evaluation,
        args.evaluation_checkpoint, args.include_all_qa_sheets,
    )
    baseline_paths = (
        args.baseline_cleaned, args.baseline_cleaning_checkpoint,
        args.baseline_evaluation, args.baseline_evaluation_checkpoint,
    )
    if any(path is not None for path in baseline_paths):
        if not all(path is not None for path in baseline_paths):
            parser.error("比较模式必须同时提供四个 --baseline-* 文件")
        baseline_report = build_report(*baseline_paths, args.include_all_qa_sheets)
        old_plan = read_json(args.baseline_cleaning_checkpoint, {})["planned_case_uids"]
        new_plan = read_json(args.cleaning_checkpoint, {})["planned_case_uids"]
        old_eval_state = read_json(args.baseline_evaluation_checkpoint, {})
        new_eval_state = read_json(args.evaluation_checkpoint, {})
        if (
            baseline_report["source_file"] != report["source_file"]
            or old_plan != new_plan
            or not baseline_report["cleaning_full_coverage"]
            or not report["cleaning_full_coverage"]
        ):
            raise ValueError("A/B 比较必须使用同一原始 case 集合及顺序")
        if any(
            state.get("processing_signature_version") != EVALUATION_PROCESSING_SIGNATURE_VERSION
            for state in (old_eval_state, new_eval_state)
        ):
            raise ValueError("A/B 比较需要两侧均使用包含模型请求参数的新版评估签名")
        if (
            not old_eval_state.get("processing_signature")
            or old_eval_state.get("processing_signature") != new_eval_state.get("processing_signature")
        ):
            raise ValueError("A/B 比较必须使用相同的评估模型、提示词和评分口径")
        old_eval = read_json(args.baseline_evaluation, {})
        new_eval = read_json(args.evaluation, {})
        old_usable = {
            case["case_uid"] for case in old_eval["cases"] if case.get("usable") is True
        }
        new_usable = {
            case["case_uid"] for case in new_eval["cases"] if case.get("usable") is True
        }
        report["comparison_to_baseline"] = {
            "baseline_usable_cases": len(old_usable),
            "baseline_raw_case_usable_rate": baseline_report["raw_case_usable_rate"],
            "usable_case_delta": len(new_usable) - len(old_usable),
            "raw_case_usable_rate_delta_pp": round(
                report["raw_case_usable_rate"] - baseline_report["raw_case_usable_rate"], 2
            ),
            "gained_case_uids": sorted(new_usable - old_usable),
            "lost_case_uids": sorted(old_usable - new_usable),
        }
    if args.output is not None:
        destinations = {
            args.cleaned.resolve(), args.cleaning_checkpoint.resolve(),
            args.evaluation.resolve(), args.evaluation_checkpoint.resolve(),
            Path(report["source_file"]).resolve(),
        }
        destinations.update(path.resolve() for path in baseline_paths if path is not None)
        if args.output.resolve() in destinations:
            raise SystemExit("报告输出不能覆盖输入文件")
        atomic_write_json(args.output, report)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
