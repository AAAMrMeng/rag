from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from export_qalist_json.evaluation import EVALUATION_PROCESSING_SIGNATURE_VERSION
from export_qalist_json.models import (
    RawCase, evaluation_case_fingerprint, raw_case_fingerprint,
)
from export_qalist_json.report import build_report, main


class ReportTests(unittest.TestCase):
    def _report(self, paths):
        raw_cases = [RawCase(f"QA_r{row}_{row}", "QA", row, row, {}) for row in (2, 3, 4)]
        with patch("export_qalist_json.report.QalistWorkbookReader") as reader:
            reader.return_value.extract.return_value = raw_cases
            return build_report(*paths)

    def _fixture(self, root: Path):
        source = root / "source.xlsx"
        source.write_bytes(b"source")
        cleaned_path = root / "cleaned.json"
        cases = [
            {
                "case_uid": f"QA_r{row}_{row}",
                "source": {"sheet": "QA", "row_start": row, "row_end": row},
                "qa_pairs": [{
                    "question": [{"type": "text", "text": "问题"}],
                    "answer": [{"type": "text", "text": "回答"}],
                }],
            }
            for row in (2, 3)
        ]
        raw_cases = [RawCase(f"QA_r{row}_{row}", "QA", row, row, {}) for row in (2, 3, 4)]
        raw_map = {case.case_uid: case for case in raw_cases}
        cleaned_path.write_text(json.dumps({
            "source_file": str(source), "cases": cases
        }), encoding="utf-8")
        cleaning_checkpoint = root / "cleaning.resume.json"
        cleaning_signature = "current-cleaner"
        cleaning_checkpoint.write_text(json.dumps({
            "input_file": str(source),
            "input_fingerprint": hashlib.sha256(source.read_bytes()).hexdigest(),
            "processing_signature": cleaning_signature,
            "planned_case_uids": [cases[0]["case_uid"], cases[1]["case_uid"], "QA_r4_4"],
            "cases": {
                case["case_uid"]: {
                    "status": "completed", "result": case,
                    "processing_signature": cleaning_signature,
                    "source_hash": raw_case_fingerprint(raw_map[case["case_uid"]]),
                }
                for case in cases
            } | {"QA_r4_4": {
                "status": "discarded",
                "processing_signature": cleaning_signature,
                "source_hash": raw_case_fingerprint(raw_map["QA_r4_4"]),
            }},
        }), encoding="utf-8")
        evaluation_path = root / "evaluation.json"
        result = {"case_uid": cases[0]["case_uid"], "usable": True}
        evaluation_path.write_text(json.dumps({
            "source_file": str(source), "evaluated_file": str(cleaned_path),
            "cases": [result], "failures": [{"case_uid": cases[1]["case_uid"], "error": "bad"}],
        }), encoding="utf-8")
        eval_checkpoint = root / "evaluation.resume.json"
        evaluation_signature = "same-judge"
        eval_checkpoint.write_text(json.dumps({
            "processing_signature_version": EVALUATION_PROCESSING_SIGNATURE_VERSION,
            "processing_signature": evaluation_signature,
            "source_fingerprint": hashlib.sha256(source.read_bytes()).hexdigest(),
            "evaluated_fingerprint": hashlib.sha256(cleaned_path.read_bytes()).hexdigest(),
            "planned_case_uids": [case["case_uid"] for case in cases],
            "cases": {
                cases[0]["case_uid"]: {
                    "status": "completed", "result": result,
                    "processing_signature": evaluation_signature,
                    "source_hash": evaluation_case_fingerprint(cases[0], raw_map[cases[0]["case_uid"]]),
                },
                cases[1]["case_uid"]: {
                    "status": "failed",
                    "processing_signature": evaluation_signature,
                    "source_hash": evaluation_case_fingerprint(cases[1], raw_map[cases[1]["case_uid"]]),
                },
            },
        }), encoding="utf-8")
        return cleaned_path, cleaning_checkpoint, evaluation_path, eval_checkpoint

    def test_fixed_raw_denominator_and_failure_are_reported_separately(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            report = self._report(paths)
            self.assertEqual(report["raw_cases"], 3)
            self.assertEqual(report["usable_cases"], 1)
            self.assertEqual(report["raw_case_usable_rate"], 33.33)
            self.assertEqual(report["evaluation_failed_cases"], 1)
            self.assertFalse(report["evaluation_full_coverage"])

    def test_rejects_evaluation_of_stale_cleaned_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            paths[0].write_text(paths[0].read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "清洗结果与评估断点时的内容不同"):
                self._report(paths)

    def test_rejects_stale_cleaning_result_after_signature_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            state = json.loads(paths[1].read_text(encoding="utf-8"))
            state["processing_signature"] = "new-cleaner"
            paths[1].write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "过期 case"):
                self._report(paths)

    def test_rejects_mixed_evaluation_signatures_in_ab_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            state = json.loads(paths[3].read_text(encoding="utf-8"))
            state["processing_signature"] = "new-judge"
            state["cases"]["QA_r2_2"]["processing_signature"] = "new-judge"
            paths[3].write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "过期 case"):
                self._report(paths)

    def test_stale_unexported_cleaning_entry_counts_as_pending(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            state = json.loads(paths[1].read_text(encoding="utf-8"))
            state["cases"]["QA_r4_4"]["processing_signature"] = "old-cleaner"
            paths[1].write_text(json.dumps(state), encoding="utf-8")
            report = self._report(paths)
            self.assertEqual(report["cleaning_status_counts"], {"completed": 2, "pending": 1})

    def test_rejects_checkpoint_completed_before_output_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            state = json.loads(paths[1].read_text(encoding="utf-8"))
            state["cases"]["QA_r4_4"].update({
                "status": "completed",
                "result": {
                    "case_uid": "QA_r4_4",
                    "source": {"sheet": "QA", "row_start": 4, "row_end": 4},
                    "qa_pairs": [{
                        "question": [{"type": "text", "text": "问题"}],
                        "answer": [{"type": "text", "text": "回答"}],
                    }],
                },
            })
            paths[1].write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "已完成的 case 与正式清洗结果不一致"):
                self._report(paths)

    def test_partial_cleaning_keeps_full_workbook_denominator(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            raw_cases = [RawCase(f"QA_r{row}_{row}", "QA", row, row, {}) for row in (2, 3, 4, 5)]
            with patch("export_qalist_json.report.QalistWorkbookReader") as reader:
                reader.return_value.extract.return_value = raw_cases
                report = build_report(*paths)
            self.assertEqual(report["raw_cases"], 4)
            self.assertEqual(report["raw_case_usable_rate"], 25.0)
            self.assertFalse(report["cleaning_full_coverage"])
            self.assertEqual(report["raw_cases_not_processed"], 1)

    def test_ab_comparison_requires_same_scope_and_judge(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            raw_cases = [RawCase(f"QA_r{row}_{row}", "QA", row, row, {}) for row in (2, 3, 4)]
            argv = [
                "--cleaned", str(paths[0]),
                "--cleaning-checkpoint", str(paths[1]),
                "--evaluation", str(paths[2]),
                "--evaluation-checkpoint", str(paths[3]),
                "--baseline-cleaned", str(paths[0]),
                "--baseline-cleaning-checkpoint", str(paths[1]),
                "--baseline-evaluation", str(paths[2]),
                "--baseline-evaluation-checkpoint", str(paths[3]),
            ]
            with patch("export_qalist_json.report.QalistWorkbookReader") as reader:
                reader.return_value.extract.return_value = raw_cases
                output = io.StringIO()
                with redirect_stdout(output):
                    self.assertEqual(main(argv), 0)
            comparison = json.loads(output.getvalue())["comparison_to_baseline"]
            self.assertEqual(comparison["usable_case_delta"], 0)
            self.assertEqual(comparison["gained_case_uids"], [])
            self.assertEqual(comparison["lost_case_uids"], [])

    def test_ab_comparison_rejects_legacy_signature_without_request_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            state = json.loads(paths[3].read_text(encoding="utf-8"))
            state.pop("processing_signature_version")
            paths[3].write_text(json.dumps(state), encoding="utf-8")
            argv = [
                "--cleaned", str(paths[0]),
                "--cleaning-checkpoint", str(paths[1]),
                "--evaluation", str(paths[2]),
                "--evaluation-checkpoint", str(paths[3]),
                "--baseline-cleaned", str(paths[0]),
                "--baseline-cleaning-checkpoint", str(paths[1]),
                "--baseline-evaluation", str(paths[2]),
                "--baseline-evaluation-checkpoint", str(paths[3]),
            ]
            raw_cases = [RawCase(f"QA_r{row}_{row}", "QA", row, row, {}) for row in (2, 3, 4)]
            with patch("export_qalist_json.report.QalistWorkbookReader") as reader:
                reader.return_value.extract.return_value = raw_cases
                with self.assertRaisesRegex(ValueError, "新版评估签名"):
                    main(argv)


if __name__ == "__main__":
    unittest.main()
