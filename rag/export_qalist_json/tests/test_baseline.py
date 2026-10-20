from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from export_qalist_json.baseline import load_baseline_selection
from export_qalist_json.models import RawCase, evaluation_case_fingerprint
from export_qalist_json.pipeline import ExportConfig, QalistExporter
from export_qalist_json.tests.test_pipeline import FakeClient


class BaselineTests(unittest.TestCase):
    def _fixture(self, root: Path):
        source = root / "source.xlsx"
        source.write_bytes(b"current source")
        cases = [
            RawCase(f"QA_r{row}_{row}", "QA", row, row, {
                "问题描述": [f"问题 {row}"], "回复内容": [f"答案 {row}"]
            })
            for row in (2, 3, 4, 5)
        ]
        baseline = root / "baseline.json"
        clean_cases = [
            {
                "case_uid": case.case_uid,
                "source": case.source_metadata(),
                "qa_pairs": [{
                    "question": [{"type": "text", "text": case.fields["问题描述"][0]}],
                    "answer": [{"type": "text", "text": case.fields["回复内容"][0]}],
                }],
            }
            for case in cases[:2]
        ]
        baseline.write_text(json.dumps({
            "source_file": str(source), "cases": clean_cases
        }), encoding="utf-8")
        eval_path = root / "evaluation.json"
        good = {"case_uid": cases[0].case_uid, "usable": True, "issues": []}
        bad = {
            "case_uid": cases[1].case_uid,
            "usable": False,
            "issues": [{"origin": "cleaning_error", "severity": "major"}],
        }
        eval_path.write_text(json.dumps({
            "source_file": str(source), "evaluated_file": str(baseline),
            "cases": [good, bad], "failures": [],
        }), encoding="utf-8")
        checkpoint = root / "evaluation.resume.json"
        signature = "current-judge"
        checkpoint.write_text(json.dumps({
            "source_file": str(source), "evaluated_file": str(baseline),
            "source_fingerprint": hashlib.sha256(source.read_bytes()).hexdigest(),
            "evaluated_fingerprint": hashlib.sha256(baseline.read_bytes()).hexdigest(),
            "processing_signature": signature,
            "planned_case_uids": [case["case_uid"] for case in clean_cases],
            "cases": {
                cases[0].case_uid: {
                    "status": "completed", "result": good,
                    "processing_signature": signature,
                    "source_hash": evaluation_case_fingerprint(clean_cases[0], cases[0]),
                },
                cases[1].case_uid: {
                    "status": "completed", "result": bad,
                    "processing_signature": signature,
                    "source_hash": evaluation_case_fingerprint(clean_cases[1], cases[1]),
                },
            },
        }), encoding="utf-8")
        extras = root / "extra.txt"
        extras.write_text(cases[2].case_uid + "\n", encoding="utf-8")
        return source, cases, baseline, eval_path, checkpoint, extras, clean_cases

    def test_preserves_only_usable_cases_and_targets_cleaning_errors_and_extra_uids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, cases, baseline, evaluation, checkpoint, extras, clean_cases = self._fixture(root)
            selection = load_baseline_selection(
                source, cases, baseline, evaluation, checkpoint, extras
            )
            self.assertEqual(set(selection.preserved_cases), {cases[0].case_uid})
            self.assertEqual(selection.target_uids, {cases[1].case_uid, cases[2].case_uid})

            responses = [
                {"qa_pairs": clean_cases[1]["qa_pairs"]},
                {"qa_pairs": [{
                    "question": [{"type": "text", "text": "问题 4"}],
                    "answer": [{"type": "text", "text": "答案 4"}],
                }]},
            ]
            client = FakeClient(responses)
            config = ExportConfig(
                input_path=source,
                output_path=root / "repaired.json",
                checkpoint_path=root / "repaired.resume.json",
                image_dir=root / "images",
                model="test", vision_model="test", coverage_audit=False,
            )
            result = QalistExporter(config, client).process_cases(cases, selection)
            self.assertEqual(client.clean_calls, 2)
            self.assertEqual(result["run_summary"]["exported"], 3)
            self.assertEqual(result["run_summary"]["skipped"], 1)
            self.assertEqual(result["cases"][0], clean_cases[0])

    def test_rejects_stale_evaluation_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, cases, baseline, evaluation, checkpoint, _, _ = self._fixture(root)
            source.write_bytes(b"changed source")
            with self.assertRaisesRegex(ValueError, "原始 XLSX 已改变"):
                load_baseline_selection(source, cases, baseline, evaluation, checkpoint)

    def test_rejects_mixed_evaluation_signatures_after_interrupted_restart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, cases, baseline, evaluation, checkpoint, _, _ = self._fixture(root)
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
            state["processing_signature"] = "new-judge"
            state["cases"][cases[0].case_uid]["processing_signature"] = "new-judge"
            checkpoint.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "过期 case"):
                load_baseline_selection(source, cases, baseline, evaluation, checkpoint)

    def test_rejects_stale_per_case_source_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, cases, baseline, evaluation, checkpoint, _, _ = self._fixture(root)
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
            state["cases"][cases[0].case_uid]["source_hash"] = "old-case-hash"
            checkpoint.write_text(json.dumps(state), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "过期 case"):
                load_baseline_selection(source, cases, baseline, evaluation, checkpoint)

    def test_evaluation_failures_default_to_reevaluation_not_recleaning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, cases, baseline, evaluation, checkpoint, _, _ = self._fixture(root)
            payload = json.loads(evaluation.read_text(encoding="utf-8"))
            payload["cases"] = payload["cases"][:1]
            payload["failures"] = [{"case_uid": cases[1].case_uid, "error": "judge failed"}]
            evaluation.write_text(json.dumps(payload), encoding="utf-8")
            state = json.loads(checkpoint.read_text(encoding="utf-8"))
            state["cases"][cases[1].case_uid].update(
                {"status": "failed", "result": None}
            )
            checkpoint.write_text(json.dumps(state), encoding="utf-8")

            deferred = load_baseline_selection(
                source, cases, baseline, evaluation, checkpoint
            )
            self.assertEqual(deferred.target_uids, set())
            self.assertEqual(deferred.evaluation_retry_uids, {cases[1].case_uid})
            reclean = load_baseline_selection(
                source, cases, baseline, evaluation, checkpoint,
                reclean_evaluation_failures=True,
            )
            self.assertEqual(reclean.target_uids, {cases[1].case_uid})
            self.assertEqual(reclean.evaluation_retry_uids, set())


if __name__ == "__main__":
    unittest.main()
