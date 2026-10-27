"""End-to-end orchestration for image understanding, cleaning, and resume."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from kbase_storage import atomic_write_json, read_json
from .baseline import BaselineSelection, load_baseline_selection
from .coverage_audit import (
    AUDIT_SYSTEM_PROMPT,
    AUDIT_VERSION,
    COPIED_QUESTION_ATTRIBUTION_ERROR,
    MODEL_AUDIT_SCHEMA,
    audit_decision,
    build_audit_instruction,
    build_audit_repair_instruction,
    build_targeted_repair_instruction,
    build_unattributed_question_repair_instruction,
    validate_audit_response,
)
from .llm_client import LLMJSONError, RequestSettings, effective_request_settings, usage_context
from .models import RawCase, raw_case_fingerprint
from .prompts import (
    CLEANING_SYSTEM_PROMPT,
    IMAGE_INSTRUCTION,
    IMAGE_PROMPT_VERSION,
    IMAGE_SYSTEM_PROMPT,
    MODEL_RESPONSE_SCHEMA,
    PROMPT_VERSION,
    build_cleaning_instruction,
    build_repair_instruction,
)
from .validation import validate_and_resolve
from .xlsx_reader import QalistWorkbookReader

LOGGER = logging.getLogger(__name__)
SCHEMA_VERSION = "1.0"
CHECKPOINT_VERSION = 1
PROCESSING_SIGNATURE_VERSION = 2
LEGACY_DEFAULT_MAX_TOKENS = 8192


class ModelClient(Protocol):
    def describe_image(self, image_path: Path, mime_type: str, system: str, prompt: str) -> str: ...

    def complete_json(
        self, messages: list[dict[str, Any]], schema: dict[str, Any]
    ) -> tuple[dict[str, Any], str]: ...


@dataclass(frozen=True)
class ExportConfig:
    input_path: Path
    output_path: Path
    checkpoint_path: Path
    image_dir: Path
    model: str
    vision_model: str
    semantic_retries: int = 2
    absolute_image_paths: bool = False
    fail_fast: bool = False
    max_cases: int | None = None
    include_all_qa_sheets: bool = False
    text_service: str = ""
    vision_service: str = ""
    temperature: float = 0.1
    max_tokens: int = 8192
    previous_max_tokens: int | None = None
    response_format: str = "auto"
    coverage_audit: bool = True
    audit_retries: int = 1
    max_repair_rounds: int = 1
    audit_report_path: Path | None = None
    baseline_cleaned_path: Path | None = None
    baseline_evaluation_path: Path | None = None
    baseline_evaluation_checkpoint_path: Path | None = None
    extra_target_uids_path: Path | None = None
    retry_review: bool = False
    reclean_evaluation_failures: bool = False


class QalistExporter:
    """Stateful exporter with durable image, candidate, audit, and case progress."""

    def __init__(
        self,
        config: ExportConfig,
        text_client: ModelClient,
        vision_client: ModelClient | None = None,
    ) -> None:
        self.config = config
        self.text_client = text_client
        self.vision_client = vision_client or text_client
        self._text_settings = effective_request_settings(
            self.text_client,
            RequestSettings(
                config.model, config.text_service, config.temperature,
                config.max_tokens, config.response_format,
            ),
        )
        self._vision_settings = effective_request_settings(
            self.vision_client,
            RequestSettings(
                config.vision_model, config.vision_service, config.temperature,
                config.max_tokens, config.response_format,
            ),
        )
        if min(config.semantic_retries, config.audit_retries, config.max_repair_rounds) < 0:
            raise ValueError("重试或修复轮数不能为负数")
        if config.max_cases is not None and config.max_cases < 1:
            raise ValueError("max_cases 必须大于 0")
        if config.previous_max_tokens is not None and config.previous_max_tokens < 1:
            raise ValueError("previous_max_tokens 必须大于 0")
        destinations = [config.output_path, config.checkpoint_path]
        if config.audit_report_path is not None:
            destinations.append(config.audit_report_path)
        inputs = [config.input_path]
        inputs.extend(
            path for path in (
                config.baseline_cleaned_path,
                config.baseline_evaluation_path,
                config.baseline_evaluation_checkpoint_path,
                config.extra_target_uids_path,
            ) if path is not None
        )
        resolved_destinations = [path.resolve() for path in destinations]
        if len(set(resolved_destinations)) != len(resolved_destinations):
            raise ValueError("清洗输出、断点和审计报告必须使用不同路径")
        if set(resolved_destinations) & {path.resolve() for path in inputs}:
            raise ValueError("清洗输出、断点和审计报告不能覆盖源文件或基线文件")

    def run(self) -> dict[str, Any]:
        reader = QalistWorkbookReader(
            self.config.input_path,
            self.config.image_dir,
            include_all_qa_sheets=self.config.include_all_qa_sheets,
        )
        all_cases = reader.extract()
        cases = all_cases
        if self.config.max_cases is not None:
            cases = cases[: self.config.max_cases]
        baseline = None
        if self.config.baseline_cleaned_path is not None:
            if (
                self.config.baseline_evaluation_path is None
                or self.config.baseline_evaluation_checkpoint_path is None
            ):
                raise ValueError("增量修复必须同时提供基线评估及其断点文件")
            if self.config.output_path.parent.resolve() != self.config.baseline_cleaned_path.parent.resolve():
                raise ValueError("增量输出必须与基线清洗文件位于同一目录，以保持图片相对路径有效")
            baseline = load_baseline_selection(
                self.config.input_path,
                all_cases,
                self.config.baseline_cleaned_path,
                self.config.baseline_evaluation_path,
                self.config.baseline_evaluation_checkpoint_path,
                self.config.extra_target_uids_path,
                self.config.reclean_evaluation_failures,
            )
        return self.process_cases(cases, baseline)

    def process_cases(
        self, cases: list[RawCase], baseline: BaselineSelection | None = None
    ) -> dict[str, Any]:
        state = self._load_state()
        baseline_signature = baseline.signature if baseline is not None else ""
        signature = self._processing_signature(baseline_signature)
        self._migrate_legacy_signature(state, signature, baseline_signature)
        state["input_file"] = str(self.config.input_path.resolve())
        state["input_fingerprint"] = self._file_fingerprint()
        state["processing_signature_version"] = PROCESSING_SIGNATURE_VERSION
        state["processing_signature"] = signature
        state["planned_case_uids"] = [case.case_uid for case in cases]
        active_hashes = {case.case_uid: raw_case_fingerprint(case) for case in cases}
        atomic_write_json(self.config.checkpoint_path, state)

        failed = 0
        for index, case in enumerate(cases, start=1):
            source_hash = active_hashes[case.case_uid]
            previous = state["cases"].get(case.case_uid, {})
            if baseline is not None and case.case_uid not in baseline.target_uids:
                preserved = baseline.preserved_cases.get(case.case_uid)
                entry = {
                    "status": "completed" if preserved is not None else "skipped",
                    "source_hash": source_hash,
                    "processing_signature": state["processing_signature"],
                    "attempts": int(previous.get("attempts", 0)),
                    "result": preserved,
                    "error": None,
                    "reason": (
                        "基线评估可用，原样保留" if preserved is not None
                        else "旧评估失败，需先重评或显式重清洗"
                        if case.case_uid in baseline.evaluation_retry_uids
                        else "非本次增量修复目标"
                    ),
                    "audit_history": [],
                    "candidate": None,
                }
                state["cases"][case.case_uid] = entry
                atomic_write_json(self.config.checkpoint_path, state)
                self._write_output(cases, state, active_hashes)
                continue
            reusable = (
                previous.get("source_hash") == source_hash
                and previous.get("processing_signature") == state["processing_signature"]
                and previous.get("status") in {"completed", "discarded", "review_required"}
                and (not self.config.retry_review or previous.get("status") != "review_required")
                and (
                    previous.get("status") != "completed"
                    or isinstance(previous.get("result"), dict)
                )
            )
            if reusable:
                LOGGER.info("[%d/%d] resume skip %s", index, len(cases), case.case_uid)
                continue
            LOGGER.info("[%d/%d] processing %s", index, len(cases), case.case_uid)
            entry = {
                "status": "processing",
                "source_hash": source_hash,
                "processing_signature": state["processing_signature"],
                "attempts": int(previous.get("attempts", 0)) + 1,
            }
            state["cases"][case.case_uid] = entry
            atomic_write_json(self.config.checkpoint_path, state)
            try:
                with usage_context(case_uid=case.case_uid):
                    outcome = self._process_one(case, state)
                entry.update({**outcome, "error": None})
            except Exception as exc:  # noqa: BLE001 - each case must be checkpointed
                failed += 1
                entry.update({"status": "failed", "result": None, "error": str(exc)})
                LOGGER.exception("Failed case %s", case.case_uid)
                atomic_write_json(self.config.checkpoint_path, state)
                self._write_output(cases, state, active_hashes)
                if self.config.fail_fast:
                    raise
                continue
            atomic_write_json(self.config.checkpoint_path, state)
            self._write_output(cases, state, active_hashes)

        payload = self._write_output(cases, state, active_hashes)
        payload["run_summary"] = {
            "planned": len(cases),
            "exported": len(payload["cases"]),
            "discarded": sum(
                state["cases"].get(case.case_uid, {}).get("status") == "discarded"
                for case in cases
            ),
            "review_required": sum(
                state["cases"].get(case.case_uid, {}).get("status") == "review_required"
                for case in cases
            ),
            "skipped": sum(
                state["cases"].get(case.case_uid, {}).get("status") == "skipped"
                for case in cases
            ),
            "failed": sum(
                state["cases"].get(case.case_uid, {}).get("status") == "failed"
                for case in cases
            ),
            "qa_pairs": sum(len(case["qa_pairs"]) for case in payload["cases"]),
            "planned_case_export_rate": round(
                len(payload["cases"]) / len(cases) * 100, 2
            ) if cases else 0.0,
        }
        if failed:
            LOGGER.warning("Run finished with %d newly failed cases", failed)
        return payload

    def _process_one(self, case: RawCase, state: dict[str, Any]) -> dict[str, Any]:
        summaries: dict[str, str] = {}
        for image in case.images:
            cache_key = self._image_cache_key(image.sha256)
            summary = state["image_descriptions"].get(cache_key)
            if not summary:
                with usage_context(stage="image_summary"):
                    summary = self.vision_client.describe_image(
                        image.path,
                        image.mime_type,
                        IMAGE_SYSTEM_PROMPT,
                        IMAGE_INSTRUCTION,
                    ).strip()
                if not summary:
                    raise ValueError(f"图片 {image.source_cell} 的概要为空")
                state["image_descriptions"][cache_key] = summary
                atomic_write_json(self.config.checkpoint_path, state)
            summaries[image.image_id] = summary

        case_payload = {
            "case_uid": case.case_uid,
            "source": case.source_metadata(),
            "raw_fields": self._fields_with_image_summaries(case, summaries),
        }
        audit_history: list[dict[str, Any]] = []
        feedback: str | None = None
        for repair_round in range(self.config.max_repair_rounds + 1):
            response, pairs = self._clean_candidate(case, case_payload, summaries, feedback)
            candidate = {"qa_pairs": response["qa_pairs"]}
            state["cases"][case.case_uid].update(
                {"candidate": candidate, "audit_history": list(audit_history)}
            )
            atomic_write_json(self.config.checkpoint_path, state)
            result = (
                {
                    "case_uid": case.case_uid,
                    "source": case.source_metadata(),
                    "qa_pairs": pairs,
                }
                if pairs else None
            )
            if not self.config.coverage_audit:
                return {
                    "status": "completed" if result else "discarded",
                    "result": result,
                    "candidate": candidate,
                    "audit_history": [],
                    "reason": "覆盖审计已关闭",
                }
            audit, audit_error, repairable_invalid_audit = self._audit_candidate(
                case_payload, candidate
            )
            audit_history.append(
                {"round": repair_round, "audit": audit, "error": audit_error}
            )
            state["cases"][case.case_uid]["audit_history"] = list(audit_history)
            atomic_write_json(self.config.checkpoint_path, state)
            if audit is None:
                if repairable_invalid_audit and repair_round < self.config.max_repair_rounds:
                    feedback = build_unattributed_question_repair_instruction(
                        candidate, audit_error or ""
                    )
                    continue
                return {
                    "status": "review_required",
                    "result": None,
                    "candidate": candidate,
                    "audit_history": audit_history,
                    "reason": "覆盖审计未通过校验，需人工复核",
                }
            decision = audit_decision(audit)
            if pairs and not audit["answerable_intents"] and decision == "pass":
                decision = "repair"
            if decision == "pass":
                return {
                    "status": "completed" if result else "discarded",
                    "result": result,
                    "candidate": candidate,
                    "audit_history": audit_history,
                    "reason": audit["reason"],
                }
            if decision == "repair" and repair_round < self.config.max_repair_rounds:
                feedback = build_targeted_repair_instruction(candidate, audit)
                continue
            return {
                "status": "review_required",
                "result": None,
                "candidate": candidate,
                "audit_history": audit_history,
                "reason": audit["reason"],
            }
        raise AssertionError("不可达的修复轮次")

    def _clean_candidate(
        self,
        case: RawCase,
        case_payload: dict[str, Any],
        summaries: dict[str, str],
        feedback: str | None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        instruction = build_cleaning_instruction(case_payload, summaries)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": CLEANING_SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]
        if feedback is not None:
            messages.append(
                {
                    "role": "user",
                    "content": feedback,
                }
            )
        validation_errors: list[str] = []
        raw_response = ""
        for semantic_attempt in range(self.config.semantic_retries + 1):
            try:
                with usage_context(stage="clean_candidate"):
                    response, raw_response = self.text_client.complete_json(
                        messages, MODEL_RESPONSE_SCHEMA
                    )
                pairs, validation_errors = validate_and_resolve(
                    response,
                    case.images,
                    self.config.output_path,
                    self.config.absolute_image_paths,
                )
            except LLMJSONError as exc:
                raw_response = exc.raw_text
                pairs = None
                validation_errors = [str(exc)]
            if pairs is not None:
                return response, pairs
            if semantic_attempt < self.config.semantic_retries:
                messages.extend(
                    [
                        {"role": "assistant", "content": raw_response},
                        {
                            "role": "user",
                            "content": build_repair_instruction(raw_response, validation_errors),
                        },
                    ]
                )
        raise ValueError("模型输出未通过校验: " + "; ".join(validation_errors))

    def _audit_candidate(
        self, case_payload: dict[str, Any], candidate: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None, bool]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AUDIT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_audit_instruction(case_payload, candidate),
            },
        ]
        raw_response = ""
        errors: list[str] = []
        repairable_invalid_audit = False
        for attempt in range(self.config.audit_retries + 1):
            try:
                with usage_context(stage="coverage_audit"):
                    response, raw_response = self.text_client.complete_json(
                        messages, MODEL_AUDIT_SCHEMA
                    )
                audit, errors = validate_audit_response(
                    response, case_payload, candidate
                )
                repairable_invalid_audit = any(
                    COPIED_QUESTION_ATTRIBUTION_ERROR in error for error in errors
                )
            except LLMJSONError as exc:
                raw_response = exc.raw_text
                audit = None
                errors = [str(exc)]
                repairable_invalid_audit = False
            if audit is not None:
                return audit, None, False
            if attempt < self.config.audit_retries:
                messages.extend(
                    [
                        {"role": "assistant", "content": raw_response},
                        {
                            "role": "user",
                            "content": build_audit_repair_instruction(raw_response, errors),
                        },
                    ]
                )
        return None, "; ".join(errors), repairable_invalid_audit

    @staticmethod
    def _fields_with_image_summaries(
        case: RawCase, summaries: dict[str, str]
    ) -> dict[str, list[str]]:
        markers: dict[str, str] = {}
        for image in case.images:
            replacement = (
                f'<示意图概要 image_id="{image.image_id}" source_cell="{image.source_cell}">'
                f"{summaries[image.image_id]}</示意图概要>"
            )
            markers[
                f'<示意图 image_id="{image.image_id}" source_cell="{image.source_cell}"/>'
            ] = replacement
            markers[f'<示意图 image_id="{image.image_id}"/>'] = replacement
        return {
            header: [markers.get(value, value) for value in values]
            for header, values in case.fields.items()
        }

    def _load_state(self) -> dict[str, Any]:
        default = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "input_file": str(self.config.input_path.resolve()),
            "input_fingerprint": "",
            "processing_signature_version": PROCESSING_SIGNATURE_VERSION,
            "processing_signature": "",
            "planned_case_uids": [],
            "cases": {},
            "image_descriptions": {},
        }
        state = read_json(self.config.checkpoint_path, default)
        if not isinstance(state, dict) or state.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError(f"不兼容的断点文件: {self.config.checkpoint_path}")
        state.setdefault("cases", {})
        state.setdefault("image_descriptions", {})
        return state

    def _write_output(
        self,
        cases: list[RawCase],
        state: dict[str, Any],
        active_hashes: dict[str, str],
    ) -> dict[str, Any]:
        exported = []
        for case in cases:
            entry = state["cases"].get(case.case_uid, {})
            if (
                entry.get("status") == "completed"
                and isinstance(entry.get("result"), dict)
                and entry.get("source_hash") == active_hashes[case.case_uid]
                and entry.get("processing_signature") == state["processing_signature"]
            ):
                exported.append(entry["result"])
        payload = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "source_file": str(self.config.input_path.resolve()),
            "cases": exported,
        }
        previous_output = read_json(self.config.output_path, None)
        if (
            isinstance(previous_output, dict)
            and set(previous_output) == {"schema_version", "generated_at", "source_file", "cases"}
            and previous_output.get("schema_version") == SCHEMA_VERSION
            and previous_output.get("source_file") == payload["source_file"]
            and previous_output.get("cases") == exported
            and isinstance(previous_output.get("generated_at"), str)
        ):
            payload = previous_output
        else:
            atomic_write_json(self.config.output_path, payload)
        if self.config.audit_report_path is not None:
            audit_cases = []
            for case in cases:
                entry = state["cases"].get(case.case_uid, {})
                if (
                    entry.get("source_hash") != active_hashes[case.case_uid]
                    or entry.get("processing_signature") != state["processing_signature"]
                ):
                    entry = {}
                audit_cases.append(
                    {
                        "case_uid": case.case_uid,
                        "source": case.source_metadata(),
                        "status": entry.get("status", "pending"),
                        "reason": entry.get("reason"),
                        "error": entry.get("error"),
                        "audit_history": entry.get("audit_history", []),
                        "candidate": entry.get("candidate")
                        if entry.get("status") == "review_required" else None,
                    }
                )
            atomic_write_json(
                self.config.audit_report_path,
                {
                    "audit_version": AUDIT_VERSION,
                    "source_file": str(self.config.input_path.resolve()),
                    "cases": audit_cases,
                },
            )
        return payload

    def _file_fingerprint(self) -> str:
        digest = hashlib.sha256()
        with self.config.input_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _processing_signature(
        self, baseline_signature: str = "", legacy_limits: tuple[int, int] | None = None
    ) -> str:
        text_settings = self._text_settings
        vision_settings = self._vision_settings
        signature_data = {
            "schema": SCHEMA_VERSION,
            "prompt": PROMPT_VERSION,
            "image_prompt": IMAGE_PROMPT_VERSION,
            "processing_signature_version": PROCESSING_SIGNATURE_VERSION,
            "model": text_settings.model,
            "vision_model": vision_settings.model,
            "absolute_image_paths": self.config.absolute_image_paths,
            "include_all_qa_sheets": self.config.include_all_qa_sheets,
            "text_service": text_settings.service,
            "vision_service": vision_settings.service,
            "temperature": text_settings.temperature,
            "response_format": text_settings.response_format,
            "vision_temperature": vision_settings.temperature,
            "output_parent": str(self.config.output_path.resolve().parent),
            "image_dir": str(self.config.image_dir.resolve()),
            "coverage_audit": self.config.coverage_audit,
            "audit_version": AUDIT_VERSION,
            "audit_retries": self.config.audit_retries,
            "max_repair_rounds": self.config.max_repair_rounds,
            "baseline_signature": baseline_signature,
        }
        if legacy_limits is not None:
            signature_data["max_tokens"] = legacy_limits[0]
            signature_data["vision_max_tokens"] = legacy_limits[1]
        material = json.dumps(
            signature_data,
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(material).hexdigest()

    def _migrate_legacy_signature(
        self, state: dict[str, Any], signature: str, baseline_signature: str
    ) -> None:
        previous = state.get("processing_signature")
        if (
            not isinstance(previous, str)
            or not previous
            or previous == signature
            or state.get("processing_signature_version") != PROCESSING_SIGNATURE_VERSION
        ):
            return
        candidates = {
            (self._text_settings.max_tokens, self._vision_settings.max_tokens),
            (LEGACY_DEFAULT_MAX_TOKENS, LEGACY_DEFAULT_MAX_TOKENS),
        }
        if self.config.previous_max_tokens is not None:
            candidates.add((self.config.previous_max_tokens, self.config.previous_max_tokens))
        if not any(
            previous == self._processing_signature(baseline_signature, legacy_limits=limits)
            for limits in candidates
        ):
            return
        for entry in state["cases"].values():
            if isinstance(entry, dict) and entry.get("processing_signature") == previous:
                entry["processing_signature"] = signature
        LOGGER.info("已将旧版 max_tokens 处理签名迁移至当前断点签名")

    def _image_cache_key(self, image_sha256: str) -> str:
        material = "\0".join(
            (
                image_sha256,
                self._vision_settings.model,
                self._vision_settings.service,
                IMAGE_PROMPT_VERSION,
                str(PROCESSING_SIGNATURE_VERSION),
                repr(self._vision_settings.temperature),
                str(self._vision_settings.max_tokens),
            )
        ).encode("utf-8")
        return hashlib.sha256(material).hexdigest()
