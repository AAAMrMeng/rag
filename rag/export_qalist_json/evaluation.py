"""LLM-based case usability evaluation with durable resume and aggregation."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from kbase_storage import atomic_write_json, read_json
from .evaluation_prompts import (
    DIMENSION_NAMES,
    EVALUATION_PROMPT_VERSION,
    DIMENSION_SYSTEM_PROMPT,
    ISSUE_SYSTEM_PROMPT,
    ISSUE_EXCERPT_SYSTEM_PROMPT,
    ISSUE_RECONCILIATION_SYSTEM_PROMPT,
    ISSUE_VERIFICATION_SYSTEM_PROMPT,
    ISSUE_CODES,
    ISSUE_ORIGINS,
    ISSUE_SCOPES,
    ISSUE_SIDES,
    MODEL_DIMENSION_SCHEMA,
    MODEL_ISSUE_SCHEMA,
    MODEL_ISSUE_EXCERPT_SCHEMA,
    MODEL_ISSUE_RECONCILIATION_SCHEMA,
    MODEL_ISSUE_VERIFICATION_SCHEMA,
    RAG_READINESS_DIMENSIONS,
    SEMANTIC_FIDELITY_DIMENSIONS,
    build_dimension_instruction,
    build_dimension_repair_instruction,
    build_issue_instruction,
    build_issue_repair_instruction,
    build_issue_excerpt_instruction,
    build_issue_excerpt_repair_instruction,
    build_issue_reconciliation_instruction,
    build_issue_reconciliation_repair_instruction,
    build_issue_verification_instruction,
    build_issue_verification_repair_instruction,
)
from .llm_client import LLMJSONError, RequestSettings, effective_request_settings, usage_context
from .models import RawCase, evaluation_case_fingerprint
from .prompts import IMAGE_INSTRUCTION, IMAGE_PROMPT_VERSION, IMAGE_SYSTEM_PROMPT
from .xlsx_reader import QalistWorkbookReader

LOGGER = logging.getLogger(__name__)
EVALUATION_SCHEMA_VERSION = "2.2"
EVALUATION_SCORE_VERSION = "1.1"
EVALUATION_CHECKPOINT_VERSION = 1
EVALUATION_PROCESSING_SIGNATURE_VERSION = 3
LEGACY_DEFAULT_MAX_TOKENS = 4096
SEVERITY_SCORE_CAPS = {"critical": 40, "major": 70}


class EvaluationModelClient(Protocol):
    def describe_image(
        self, image_path: Path, mime_type: str, system: str, prompt: str
    ) -> str: ...

    def complete_json(
        self, messages: list[dict[str, Any]], schema: dict[str, Any]
    ) -> tuple[dict[str, Any], str]: ...


@dataclass(frozen=True)
class EvaluationConfig:
    input_path: Path
    output_path: Path
    checkpoint_path: Path
    image_dir: Path
    model: str
    vision_model: str
    source_path: Path | None = None
    semantic_retries: int = 2
    fail_fast: bool = False
    max_cases: int | None = None
    include_all_qa_sheets: bool = False
    text_service: str = ""
    vision_service: str = ""
    temperature: float = 0.0
    max_tokens: int = 4096
    previous_max_tokens: int | None = None
    response_format: str = "auto"
    usage_log_path: Path | None = None


class QalistEvaluator:
    """Evaluate cleaned cases against the original workbook and aggregate usability."""

    def __init__(
        self,
        config: EvaluationConfig,
        text_client: EvaluationModelClient,
        vision_client: EvaluationModelClient | None = None,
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
        if config.previous_max_tokens is not None and config.previous_max_tokens < 1:
            raise ValueError("previous_max_tokens 必须大于 0")

    def run(self) -> dict[str, Any]:
        payload = read_json(self.config.input_path, None)
        cleaned_cases, source_from_payload = self._validate_input(payload)
        source_path = self.config.source_path or source_from_payload
        if source_path is None:
            raise ValueError("评估需要 --source-xlsx，或输入 JSON 中可用的 source_file")
        source_path = Path(source_path)
        if self.config.source_path is None and not source_path.is_absolute():
            source_path = self.config.input_path.parent / source_path
        if (
            self.config.usage_log_path is not None
            and self.config.usage_log_path.resolve() == source_path.resolve()
        ):
            raise ValueError("模型用量日志不能与原始工作簿共用路径")
        reader = QalistWorkbookReader(
            source_path,
            self.config.image_dir,
            include_all_qa_sheets=self.config.include_all_qa_sheets,
        )
        raw_cases = reader.extract()
        if self.config.max_cases is not None:
            cleaned_cases = cleaned_cases[: self.config.max_cases]
        return self.process_cases(cleaned_cases, raw_cases, source_path)

    def process_cases(
        self,
        cleaned_cases: list[dict[str, Any]],
        raw_cases: list[RawCase],
        source_path: Path,
    ) -> dict[str, Any]:
        self._validate_case_uids(cleaned_cases)
        source_path = Path(source_path)
        raw_map = {case.case_uid: case for case in raw_cases}
        active_hashes = {
            case["case_uid"]: evaluation_case_fingerprint(
                case, raw_map.get(case["case_uid"])
            )
            for case in cleaned_cases
        }
        state = self._load_state()
        signature = self._processing_signature(source_path)
        self._migrate_legacy_signature(state, signature, source_path)
        state.update(
            {
                "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
                "evaluation_prompt_version": EVALUATION_PROMPT_VERSION,
                "evaluation_score_version": EVALUATION_SCORE_VERSION,
                "evaluated_file": str(self.config.input_path.resolve()),
                "evaluated_fingerprint": self._file_fingerprint(self.config.input_path),
                "source_file": str(source_path.resolve()),
                "source_fingerprint": self._file_fingerprint(source_path),
                "processing_signature_version": EVALUATION_PROCESSING_SIGNATURE_VERSION,
                "processing_signature": signature,
                "planned_case_uids": [case["case_uid"] for case in cleaned_cases],
            }
        )
        atomic_write_json(self.config.checkpoint_path, state)

        for index, cleaned_case in enumerate(cleaned_cases, start=1):
            case_uid = cleaned_case["case_uid"]
            raw_case = raw_map.get(case_uid)
            source_hash = active_hashes[case_uid]
            previous = state["cases"].get(case_uid, {})
            reusable = (
                previous.get("source_hash") == source_hash
                and previous.get("processing_signature") == signature
                and previous.get("status") == "completed"
            )
            if reusable:
                LOGGER.info("[%d/%d] evaluation resume skip %s", index, len(cleaned_cases), case_uid)
                continue

            LOGGER.info("[%d/%d] evaluating %s", index, len(cleaned_cases), case_uid)
            entry = {
                "status": "processing",
                "source_hash": source_hash,
                "processing_signature": signature,
                "attempts": int(previous.get("attempts", 0)) + 1,
            }
            state["cases"][case_uid] = entry
            atomic_write_json(self.config.checkpoint_path, state)
            try:
                with usage_context(case_uid=case_uid):
                    result = self._evaluate_one(cleaned_case, raw_case, state)
                entry.update({"status": "completed", "result": result, "error": None})
            except Exception as exc:  # noqa: BLE001 - each case must remain resumable
                entry.update({"status": "failed", "result": None, "error": str(exc)})
                LOGGER.exception("Evaluation failed for case %s", case_uid)
                atomic_write_json(self.config.checkpoint_path, state)
                self._write_output(cleaned_cases, source_path, state, active_hashes)
                if self.config.fail_fast:
                    raise
                continue
            atomic_write_json(self.config.checkpoint_path, state)
            self._write_output(cleaned_cases, source_path, state, active_hashes)

        return self._write_output(cleaned_cases, source_path, state, active_hashes)

    def _evaluate_one(
        self,
        cleaned_case: dict[str, Any],
        raw_case: RawCase | None,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        summaries: dict[str, str] = {}
        if raw_case is not None:
            for image in raw_case.images:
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
                        raise ValueError(f"图片 {image.source_cell} 的评估概要为空")
                    state["image_descriptions"][cache_key] = summary
                    atomic_write_json(self.config.checkpoint_path, state)
                summaries[image.image_id] = summary

        original_case_payload = self._original_case_payload(raw_case, summaries)
        evaluation_payload = {
            "case_uid": cleaned_case["case_uid"],
            "original_case": original_case_payload,
            "cleaned_case": cleaned_case,
        }
        entry = state["cases"][cleaned_case["case_uid"]]
        confirmed_issues: list[dict[str, Any]] = []
        for cross_round in range(2):
            dimensions = self._score_dimensions(evaluation_payload)
            entry["dimension_assessment"] = dimensions
            atomic_write_json(self.config.checkpoint_path, state)
            issues, confirmed_issues = self._diagnose_issues(
                evaluation_payload, original_case_payload, cleaned_case, state,
                confirmed_issues, cross_round,
            )
            entry["issue_assessment"] = issues
            atomic_write_json(self.config.checkpoint_path, state)
            response = {
                "dimensions": dimensions["dimensions"],
                "issues": issues["issues"],
                "reason": f"维度评分：{dimensions['reason']}；问题诊断：{issues['reason']}",
            }
            result, errors = validate_evaluation_response(
                response,
                qa_pair_count=len(cleaned_case["qa_pairs"]),
                original_case=original_case_payload,
                cleaned_case=cleaned_case,
            )
            entry.setdefault("cross_check_history", []).append({
                "round": cross_round,
                "dimension_assessment": dimensions,
                "issue_assessment": issues,
                "errors": errors,
            })
            atomic_write_json(self.config.checkpoint_path, state)
            if result is not None:
                return {
                    "case_uid": cleaned_case["case_uid"],
                    "source": cleaned_case.get("source", {}),
                    **result,
                }
        raise ValueError("独立维度与 issue 判定重判后仍不一致，需人工复核: " + "; ".join(errors))

    def _score_dimensions(self, evaluation_payload: dict[str, Any]) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": DIMENSION_SYSTEM_PROMPT},
            {"role": "user", "content": build_dimension_instruction(evaluation_payload)},
        ]
        errors: list[str] = []
        for attempt in range(self.config.semantic_retries + 1):
            try:
                with usage_context(stage="dimension_score"):
                    response, raw_response = self.text_client.complete_json(
                        messages, MODEL_DIMENSION_SCHEMA
                    )
                result, errors = validate_dimension_response(response)
            except LLMJSONError as exc:
                raw_response = exc.raw_text
                result = None
                errors = [str(exc)]
            if result is not None:
                return result
            if attempt < self.config.semantic_retries:
                messages.extend([
                    {"role": "assistant", "content": raw_response},
                    {"role": "user", "content": build_dimension_repair_instruction(raw_response, errors)},
                ])
        raise ValueError("维度评分输出未通过校验: " + "; ".join(errors))

    def _diagnose_issues(
        self,
        evaluation_payload: dict[str, Any],
        original_case_payload: dict[str, Any],
        cleaned_case: dict[str, Any],
        state: dict[str, Any],
        confirmed_issues: list[dict[str, Any]],
        cross_round: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": ISSUE_SYSTEM_PROMPT},
            {"role": "user", "content": build_issue_instruction(evaluation_payload)},
        ]
        raw_response = ""
        validation_errors: list[str] = []
        for semantic_attempt in range(self.config.semantic_retries + 1):
            try:
                with usage_context(stage="issue_diagnosis"):
                    response, raw_response = self.text_client.complete_json(
                        messages, MODEL_ISSUE_SCHEMA
                    )
                result, validation_errors = validate_issue_response(
                    response,
                    qa_pair_count=len(cleaned_case["qa_pairs"]),
                    original_case=original_case_payload,
                    cleaned_case=cleaned_case,
                )
            except LLMJSONError as exc:
                raw_response = exc.raw_text
                result = None
                validation_errors = [str(exc)]
            if result is not None:
                claims = [
                    {"issue_index": index, "issue": issue}
                    for index, issue in enumerate(result["issues"])
                ]
                judgments: list[dict[str, Any]] = []
                if claims:
                    judgments = self._verify_issues(
                        original_case_payload, cleaned_case, claims
                    )
                    state["cases"][cleaned_case["case_uid"]].setdefault(
                        "issue_verification_history", []
                    ).append(
                        {
                            "cross_round": cross_round,
                            "evaluation_attempt": semantic_attempt,
                            "claims": claims,
                            "judgments": judgments,
                        }
                    )
                    atomic_write_json(self.config.checkpoint_path, state)
                    uncertain = [
                        item for item in judgments if item["verdict"] == "uncertain"
                    ]
                    if uncertain:
                        raise ValueError(
                            "评估问题的完整语境复核不确定，需人工复核: "
                            + "; ".join(
                                f"issues[{item['issue_index']}] {item['reason']}"
                                for item in uncertain
                            )
                        )
                supported_current = [
                    claims[item["issue_index"]]
                    for item in judgments if item["verdict"] == "supported"
                ]
                confirmed_issues, retention_errors = self._reconcile_supported_issues(
                    original_case_payload, cleaned_case, state, confirmed_issues,
                    supported_current, cross_round, semantic_attempt,
                )
                validation_errors = [
                    f"issues[{item['issue_index']}] 完整语境复核不支持该问题: {item['reason']}"
                    for item in judgments if item["verdict"] == "unsupported"
                ] + retention_errors
                if not validation_errors:
                    return result, confirmed_issues
            if semantic_attempt < self.config.semantic_retries:
                messages.extend(
                    [
                        {"role": "assistant", "content": raw_response},
                        {
                            "role": "user",
                            "content": build_issue_repair_instruction(
                                raw_response, validation_errors
                            ),
                        },
                    ]
                )
        raise ValueError("issue 诊断输出未通过校验: " + "; ".join(validation_errors))

    def _verify_issues(
        self,
        original_case: dict[str, Any],
        cleaned_case: dict[str, Any],
        claims: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": ISSUE_VERIFICATION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_issue_verification_instruction(
                    original_case, cleaned_case, claims
                ),
            },
        ]
        errors: list[str] = []
        for attempt in range(self.config.semantic_retries + 1):
            try:
                with usage_context(stage="issue_verification"):
                    response, raw_response = self.text_client.complete_json(
                        messages, MODEL_ISSUE_VERIFICATION_SCHEMA
                    )
                judgments, errors = validate_issue_verification_response(
                    response, [claim["issue_index"] for claim in claims]
                )
            except LLMJSONError as exc:
                raw_response = exc.raw_text
                judgments = None
                errors = [str(exc)]
            if judgments is not None:
                return judgments
            if attempt < self.config.semantic_retries:
                messages.extend(
                    [
                        {"role": "assistant", "content": raw_response},
                        {
                            "role": "user",
                            "content": build_issue_verification_repair_instruction(
                                raw_response, errors
                            ),
                        },
                    ]
                )
        raise ValueError("评估问题复核未通过校验: " + "; ".join(errors))

    def _reconcile_supported_issues(
        self,
        original_case: dict[str, Any],
        cleaned_case: dict[str, Any],
        state: dict[str, Any],
        confirmed_issues: list[dict[str, Any]],
        supported_current: list[dict[str, Any]],
        cross_round: int,
        semantic_attempt: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Match supported issues one-to-one before reviewing deletions."""

        case_uid = cleaned_case["case_uid"]
        unmatched_prior = set(range(len(confirmed_issues)))
        unmatched_current = {claim["issue_index"] for claim in supported_current}
        current_by_index = {
            claim["issue_index"]: claim["issue"] for claim in supported_current
        }
        exact_matches: list[dict[str, int]] = []
        for prior_index, prior in enumerate(confirmed_issues):
            for issue_index in sorted(unmatched_current):
                if _issue_identity(prior) == _issue_identity(current_by_index[issue_index]):
                    unmatched_prior.remove(prior_index)
                    unmatched_current.remove(issue_index)
                    exact_matches.append({
                        "claim_index": prior_index, "issue_index": issue_index,
                    })
                    break

        excerpt_prior = [
            {"claim_index": index, "issue": confirmed_issues[index]}
            for index in sorted(unmatched_prior)
            if any(
                _issue_core_identity(confirmed_issues[index])
                == _issue_core_identity(current_by_index[issue_index])
                for issue_index in unmatched_current
            )
        ]
        excerpt_current = [
            claim for claim in supported_current
            if claim["issue_index"] in unmatched_current
            and any(
                _issue_core_identity(claim["issue"])
                == _issue_core_identity(prior["issue"])
                for prior in excerpt_prior
            )
        ]
        excerpt_judgments: list[dict[str, Any]] = []
        if excerpt_prior:
            excerpt_judgments = self._compare_excerpt_variants(
                original_case, cleaned_case, excerpt_prior, excerpt_current
            )
            state["cases"][case_uid].setdefault("issue_excerpt_history", []).append({
                "cross_round": cross_round,
                "evaluation_attempt": semantic_attempt,
                "prior_claims": excerpt_prior,
                "current_supported_issues": excerpt_current,
                "judgments": excerpt_judgments,
            })
            atomic_write_json(self.config.checkpoint_path, state)
            for item in excerpt_judgments:
                if item["verdict"] == "uncertain":
                    raise ValueError(
                        "issue 摘录等价核对不确定，需人工复核: "
                        f"claim[{item['claim_index']}] {item['reason']}"
                    )
                if item["verdict"] == "equivalent":
                    unmatched_prior.remove(item["claim_index"])
                    unmatched_current.remove(item["replacement_issue_index"])

        removed_claims = [
            {"claim_index": index, "issue": confirmed_issues[index]}
            for index in sorted(unmatched_prior)
        ]
        removal_judgments: list[dict[str, Any]] = []
        if removed_claims:
            removal_judgments = self._reconcile_confirmed_issues(
                original_case, cleaned_case, removed_claims, supported_current,
            )
        state["cases"][case_uid].setdefault("issue_reconciliation_history", []).append({
            "cross_round": cross_round,
            "evaluation_attempt": semantic_attempt,
            "prior_claims": removed_claims,
            "current_supported_issues": supported_current,
            "exact_matches": exact_matches,
            "excerpt_judgments": excerpt_judgments,
            "new_supported_issue_indices": sorted(unmatched_current),
            "judgments": removal_judgments,
        })
        atomic_write_json(self.config.checkpoint_path, state)
        still_valid: list[dict[str, Any]] = []
        retention_errors: list[str] = []
        for item in removal_judgments:
            prior = confirmed_issues[item["claim_index"]]
            if item["verdict"] == "uncertain":
                raise ValueError(
                    "已确认评估问题的删除核对不确定，需人工复核: "
                    f"claim[{item['claim_index']}] {item['reason']}"
                )
            if item["verdict"] == "still_valid":
                still_valid.append(prior)
                retention_errors.append(
                    "重判遗漏了先前已获支持的 issue "
                    f"{json.dumps(prior, ensure_ascii=False)}: {item['reason']}"
                )
        updated = [claim["issue"] for claim in supported_current] + still_valid
        state["cases"][case_uid]["supported_issue_ledger"] = updated
        atomic_write_json(self.config.checkpoint_path, state)
        return updated, retention_errors

    def _compare_excerpt_variants(
        self,
        original_case: dict[str, Any],
        cleaned_case: dict[str, Any],
        prior_claims: list[dict[str, Any]],
        current_supported_issues: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": ISSUE_EXCERPT_SYSTEM_PROMPT},
            {"role": "user", "content": build_issue_excerpt_instruction(
                original_case, cleaned_case, prior_claims, current_supported_issues,
            )},
        ]
        errors: list[str] = []
        for attempt in range(self.config.semantic_retries + 1):
            try:
                with usage_context(stage="issue_excerpt_comparison"):
                    response, raw_response = self.text_client.complete_json(
                        messages, MODEL_ISSUE_EXCERPT_SCHEMA
                    )
                judgments, errors = validate_issue_excerpt_response(
                    response, prior_claims, current_supported_issues
                )
            except LLMJSONError as exc:
                raw_response = exc.raw_text
                judgments = None
                errors = [str(exc)]
            if judgments is not None:
                return judgments
            if attempt < self.config.semantic_retries:
                messages.extend([
                    {"role": "assistant", "content": raw_response},
                    {"role": "user", "content": build_issue_excerpt_repair_instruction(
                        raw_response, errors
                    )},
                ])
        raise ValueError("issue 摘录等价核对未通过校验: " + "; ".join(errors))

    def _reconcile_confirmed_issues(
        self,
        original_case: dict[str, Any],
        cleaned_case: dict[str, Any],
        prior_claims: list[dict[str, Any]],
        current_supported_issues: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": ISSUE_RECONCILIATION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_issue_reconciliation_instruction(
                    original_case, cleaned_case, prior_claims, current_supported_issues
                ),
            },
        ]
        errors: list[str] = []
        for attempt in range(self.config.semantic_retries + 1):
            try:
                with usage_context(stage="issue_reconciliation"):
                    response, raw_response = self.text_client.complete_json(
                        messages, MODEL_ISSUE_RECONCILIATION_SCHEMA
                    )
                judgments, errors = validate_issue_reconciliation_response(
                    response, prior_claims
                )
            except LLMJSONError as exc:
                raw_response = exc.raw_text
                judgments = None
                errors = [str(exc)]
            if judgments is not None:
                return judgments
            if attempt < self.config.semantic_retries:
                messages.extend(
                    [
                        {"role": "assistant", "content": raw_response},
                        {
                            "role": "user",
                            "content": build_issue_reconciliation_repair_instruction(
                                raw_response, errors
                            ),
                        },
                    ]
                )
        raise ValueError("已确认评估问题的重判核对未通过校验: " + "; ".join(errors))

    def _original_case_payload(
        self, raw_case: RawCase | None, summaries: dict[str, str]
    ) -> dict[str, Any]:
        if raw_case is None:
            return {"found": False, "raw_fields": {}, "image_registry": []}
        markers: dict[str, str] = {}
        registry: list[dict[str, Any]] = []
        for image in raw_case.images:
            summary = summaries[image.image_id]
            replacement = (
                f'<示意图概要 image_id="{image.image_id}" source_cell="{image.source_cell}">'
                f"{summary}</示意图概要>"
            )
            markers[
                f'<示意图 image_id="{image.image_id}" source_cell="{image.source_cell}"/>'
            ] = replacement
            markers[f'<示意图 image_id="{image.image_id}"/>'] = replacement
            candidates = [str(image.path.resolve())]
            try:
                candidates.append(
                    str(image.path.resolve().relative_to(self.config.input_path.parent.resolve()))
                )
            except ValueError:
                pass
            registry.append(
                {
                    "image_id": image.image_id,
                    "source_header": image.source_header,
                    "source_cell": image.source_cell,
                    "summary": summary,
                    "cleaned_reference_candidates": list(dict.fromkeys(candidates)),
                }
            )
        fields = {
            header: [markers.get(value, value) for value in values]
            for header, values in raw_case.fields.items()
        }
        return {
            "found": True,
            "source": raw_case.source_metadata(),
            "raw_fields": fields,
            "image_registry": registry,
        }

    def _load_state(self) -> dict[str, Any]:
        default = {
            "checkpoint_version": EVALUATION_CHECKPOINT_VERSION,
            "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
            "evaluation_prompt_version": EVALUATION_PROMPT_VERSION,
            "evaluation_score_version": EVALUATION_SCORE_VERSION,
            "evaluated_file": "",
            "evaluated_fingerprint": "",
            "source_file": "",
            "source_fingerprint": "",
            "processing_signature_version": EVALUATION_PROCESSING_SIGNATURE_VERSION,
            "processing_signature": "",
            "planned_case_uids": [],
            "cases": {},
            "image_descriptions": {},
        }
        state = read_json(self.config.checkpoint_path, default)
        if (
            not isinstance(state, dict)
            or state.get("checkpoint_version") != EVALUATION_CHECKPOINT_VERSION
        ):
            raise ValueError(f"不兼容的评估断点文件: {self.config.checkpoint_path}")
        state.setdefault("cases", {})
        state.setdefault("image_descriptions", {})
        return state

    def _write_output(
        self,
        cleaned_cases: list[dict[str, Any]],
        source_path: Path,
        state: dict[str, Any],
        active_hashes: dict[str, str],
    ) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        for case in cleaned_cases:
            case_uid = case["case_uid"]
            entry = state["cases"].get(case_uid, {})
            if (
                entry.get("source_hash") != active_hashes[case_uid]
                or entry.get("processing_signature") != state["processing_signature"]
            ):
                continue
            if entry.get("status") == "completed" and isinstance(entry.get("result"), dict):
                results.append(entry["result"])
            elif entry.get("status") == "failed":
                failures.append({"case_uid": case_uid, "error": str(entry.get("error", ""))})
        payload = {
            "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
            "evaluation_prompt_version": EVALUATION_PROMPT_VERSION,
            "evaluation_score_version": EVALUATION_SCORE_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "evaluated_file": str(self.config.input_path.resolve()),
            "source_file": str(source_path.resolve()),
            "summary": build_evaluation_summary(len(cleaned_cases), results, failures),
            "cases": results,
            "failures": failures,
        }
        atomic_write_json(self.config.output_path, payload)
        return payload

    def _processing_signature(
        self, source_path: Path, legacy_limits: tuple[int, int] | None = None
    ) -> str:
        text_settings = self._text_settings
        vision_settings = self._vision_settings
        signature_data = {
            "evaluation_schema": EVALUATION_SCHEMA_VERSION,
            "evaluation_prompt": EVALUATION_PROMPT_VERSION,
            "evaluation_score": EVALUATION_SCORE_VERSION,
            "processing_signature_version": EVALUATION_PROCESSING_SIGNATURE_VERSION,
            "cleaning_image_prompt": IMAGE_PROMPT_VERSION,
            "model": text_settings.model,
            "vision_model": vision_settings.model,
            "include_all_qa_sheets": self.config.include_all_qa_sheets,
            "text_service": text_settings.service,
            "vision_service": vision_settings.service,
            "temperature": text_settings.temperature,
            "response_format": text_settings.response_format,
            "vision_temperature": vision_settings.temperature,
            "source_file": str(source_path.resolve()),
            "image_dir": str(self.config.image_dir.resolve()),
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
        self, state: dict[str, Any], signature: str, source_path: Path
    ) -> None:
        previous = state.get("processing_signature")
        if (
            not isinstance(previous, str)
            or not previous
            or previous == signature
            or state.get("processing_signature_version") != EVALUATION_PROCESSING_SIGNATURE_VERSION
        ):
            return
        candidates = {
            (self._text_settings.max_tokens, self._vision_settings.max_tokens),
            (LEGACY_DEFAULT_MAX_TOKENS, LEGACY_DEFAULT_MAX_TOKENS),
        }
        if self.config.previous_max_tokens is not None:
            candidates.add((self.config.previous_max_tokens, self.config.previous_max_tokens))
        if not any(
            previous == self._processing_signature(source_path, legacy_limits=limits)
            for limits in candidates
        ):
            return
        for entry in state["cases"].values():
            if isinstance(entry, dict) and entry.get("processing_signature") == previous:
                entry["processing_signature"] = signature
        LOGGER.info("已将旧版 max_tokens 评估签名迁移至当前断点签名")

    def _image_cache_key(self, image_sha256: str) -> str:
        material = "\0".join(
            (
                image_sha256,
                self._vision_settings.model,
                self._vision_settings.service,
                EVALUATION_PROMPT_VERSION,
                IMAGE_PROMPT_VERSION,
                str(EVALUATION_PROCESSING_SIGNATURE_VERSION),
                repr(self._vision_settings.temperature),
                str(self._vision_settings.max_tokens),
            )
        ).encode("utf-8")
        return hashlib.sha256(material).hexdigest()

    @staticmethod
    def _file_fingerprint(path: Path) -> str:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _validate_input(payload: Any) -> tuple[list[dict[str, Any]], Path | None]:
        if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
            raise ValueError("被评估 JSON 必须是包含 cases 数组的对象")
        cases = payload["cases"]
        for index, case in enumerate(cases):
            if not isinstance(case, dict) or not isinstance(case.get("case_uid"), str):
                raise ValueError(f"cases[{index}] 缺少有效 case_uid")
            source = case.get("source")
            if (
                not isinstance(source, dict)
                or not isinstance(source.get("sheet"), str)
                or not isinstance(source.get("row_start"), int)
                or not isinstance(source.get("row_end"), int)
            ):
                raise ValueError(f"cases[{index}] 缺少有效 source 元数据")
            if not isinstance(case.get("qa_pairs"), list) or not case["qa_pairs"]:
                raise ValueError(f"cases[{index}] 必须包含非空 qa_pairs")
        source_value = payload.get("source_file")
        source_path = Path(source_value) if isinstance(source_value, str) and source_value else None
        return cases, source_path

    @staticmethod
    def _validate_case_uids(cleaned_cases: list[dict[str, Any]]) -> None:
        case_uids = [case.get("case_uid") for case in cleaned_cases]
        duplicates = sorted(uid for uid, count in Counter(case_uids).items() if count > 1)
        if duplicates:
            raise ValueError("被评估 JSON 存在重复 case_uid: " + ", ".join(duplicates))


def validate_dimension_response(response: Any) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate the blind dimension assessment without consulting issues."""

    if not isinstance(response, dict) or set(response) != {"dimensions", "reason"}:
        return None, ["维度评分必须且只能包含 dimensions、reason"]
    errors: list[str] = []
    dimensions = response["dimensions"]
    cleaned_dimensions: dict[str, int] = {}
    if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSION_NAMES):
        errors.append("dimensions 必须完整包含十二个固定维度")
    else:
        for name in DIMENSION_NAMES:
            value = dimensions[name]
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 5:
                errors.append(f"dimensions.{name} 必须是 0 到 5 的整数")
            elif name not in {"technical_fidelity", "image_fidelity"} and value == 0:
                errors.append(f"dimensions.{name} 不适用 0 分")
            else:
                cleaned_dimensions[name] = value
    reason = response["reason"]
    if not isinstance(reason, str) or not reason.strip():
        errors.append("reason 必须是非空字符串")
    if errors:
        return None, errors
    return {"dimensions": cleaned_dimensions, "reason": reason.strip()}, []


def validate_issue_response(
    response: Any,
    qa_pair_count: int | None = None,
    original_case: dict[str, Any] | None = None,
    cleaned_case: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate issue structure and evidence without consulting dimension scores."""

    if not isinstance(response, dict) or set(response) != {"issues", "reason"}:
        return None, ["issue 诊断必须且只能包含 issues、reason"]
    errors: list[str] = []
    issues = response["issues"]
    reason = response["reason"]
    cleaned_issues: list[dict[str, Any]] = []
    issue_fields = {
        "severity", "code", "scope", "origin", "qa_pair_index", "side",
        "original_excerpt", "cleaned_excerpt", "description",
    }
    if not isinstance(issues, list):
        errors.append("issues 必须是数组")
    else:
        for index, issue in enumerate(issues):
            if not isinstance(issue, dict) or set(issue) != issue_fields:
                errors.append(f"issues[{index}] 结构不合法")
                continue
            issue_error_count = len(errors)
            severity = issue.get("severity")
            code = issue.get("code")
            scope = issue.get("scope")
            origin = issue.get("origin")
            qa_pair_index = issue.get("qa_pair_index")
            side = issue.get("side")
            original_excerpt = issue.get("original_excerpt")
            cleaned_excerpt = issue.get("cleaned_excerpt")
            description = issue.get("description")
            if not isinstance(severity, str) or severity not in {"critical", "major", "minor"}:
                errors.append(f"issues[{index}].severity 不合法")
            if code not in ISSUE_CODES:
                errors.append(f"issues[{index}].code 不在固定 taxonomy 中")
            if scope not in ISSUE_SCOPES:
                errors.append(f"issues[{index}].scope 不合法")
            if origin not in ISSUE_ORIGINS:
                errors.append(f"issues[{index}].origin 不合法")
            if side not in ISSUE_SIDES:
                errors.append(f"issues[{index}].side 不合法")
            if side == "case":
                if qa_pair_index is not None:
                    errors.append(f"issues[{index}] 为 case 级时 qa_pair_index 必须为 null")
            elif isinstance(qa_pair_index, bool) or not isinstance(qa_pair_index, int):
                errors.append(f"issues[{index}].qa_pair_index 必须是非负整数")
            elif qa_pair_index < 0:
                errors.append(f"issues[{index}].qa_pair_index 必须是非负整数")
            elif qa_pair_count is not None and qa_pair_index >= qa_pair_count:
                errors.append(f"issues[{index}].qa_pair_index 超出 cleaned_case.qa_pairs")
            if not isinstance(original_excerpt, str):
                errors.append(f"issues[{index}].original_excerpt 必须是字符串")
            if not isinstance(cleaned_excerpt, str):
                errors.append(f"issues[{index}].cleaned_excerpt 必须是字符串")
            if (
                isinstance(original_excerpt, str)
                and isinstance(cleaned_excerpt, str)
                and not original_excerpt.strip()
                and not cleaned_excerpt.strip()
            ):
                errors.append(f"issues[{index}] 至少需要一个非空证据摘录")
            if (
                isinstance(original_excerpt, str)
                and original_excerpt.strip()
                and original_case is not None
                and not _contains_text(original_case, original_excerpt)
            ):
                errors.append(f"issues[{index}].original_excerpt 不存在于 original_case")
            if (
                isinstance(cleaned_excerpt, str)
                and cleaned_excerpt.strip()
                and cleaned_case is not None
                and not _contains_text(cleaned_case, cleaned_excerpt)
            ):
                errors.append(f"issues[{index}].cleaned_excerpt 不存在于 cleaned_case")
            if not isinstance(description, str) or not description.strip():
                errors.append(f"issues[{index}].description 必须是非空字符串")
            if len(errors) == issue_error_count:
                cleaned_issues.append({
                    "severity": severity,
                    "code": code,
                    "scope": scope,
                    "origin": origin,
                    "qa_pair_index": qa_pair_index,
                    "side": side,
                    "original_excerpt": original_excerpt,
                    "cleaned_excerpt": cleaned_excerpt,
                    "description": description.strip(),
                })
    if not isinstance(reason, str) or not reason.strip():
        errors.append("reason 必须是非空字符串")
    if errors:
        return None, errors
    return {"issues": cleaned_issues, "reason": reason.strip()}, []


def validate_evaluation_response(
    response: dict[str, Any],
    qa_pair_count: int | None = None,
    original_case: dict[str, Any] | None = None,
    cleaned_case: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Cross-check independent judgments and deterministically derive scores."""

    if not isinstance(response, dict) or set(response) != {"dimensions", "issues", "reason"}:
        return None, ["模型评估结果必须且只能包含 dimensions、issues、reason"]
    dimension_result, dimension_errors = validate_dimension_response({
        "dimensions": response["dimensions"], "reason": response["reason"],
    })
    issue_result, issue_errors = validate_issue_response(
        {"issues": response["issues"], "reason": response["reason"]},
        qa_pair_count=qa_pair_count,
        original_case=original_case,
        cleaned_case=cleaned_case,
    )
    errors = dimension_errors + issue_errors
    if errors:
        return None, errors
    assert dimension_result is not None and issue_result is not None
    cleaned_dimensions = dimension_result["dimensions"]
    cleaned_issues = issue_result["issues"]
    reason = response["reason"]

    semantic_dimensions_pass, rag_dimensions_pass = _dimension_gate_status(
        cleaned_dimensions
    )
    severe_issues = [
        issue for issue in cleaned_issues if issue["severity"] in SEVERITY_SCORE_CAPS
    ]
    semantic_severe = any(
        issue["scope"] in {"semantic_fidelity", "both"} for issue in severe_issues
    )
    rag_severe = any(
        issue["scope"] in {"rag_readiness", "both"} for issue in severe_issues
    )
    if not semantic_dimensions_pass and not semantic_severe:
        errors.append("语义保持硬维度未通过时必须有对应 major/critical issue")
    if not rag_dimensions_pass and not rag_severe:
        errors.append("RAG 适配硬维度未通过时必须有对应 major/critical issue")
    for index, issue in enumerate(cleaned_issues):
        if issue["severity"] not in SEVERITY_SCORE_CAPS:
            continue
        if issue["scope"] in {"semantic_fidelity", "both"} and semantic_dimensions_pass:
            errors.append(f"issues[{index}] 的严重语义问题未反映到语义硬维度")
        if issue["scope"] in {"rag_readiness", "both"} and rag_dimensions_pass:
            errors.append(f"issues[{index}] 的严重 RAG 问题未反映到 RAG 硬维度")
    if errors:
        return None, errors
    score, semantic_fidelity_score, rag_readiness_score = calculate_evaluation_scores(
        cleaned_dimensions, cleaned_issues
    )
    severe = any(issue["severity"] in SEVERITY_SCORE_CAPS for issue in cleaned_issues)
    usable = (
        not severe
        and semantic_dimensions_pass
        and rag_dimensions_pass
        and score >= 80
        and semantic_fidelity_score >= 80
        and rag_readiness_score >= 80
    )
    return {
        "usable": usable,
        "score": score,
        "semantic_fidelity_score": semantic_fidelity_score,
        "rag_readiness_score": rag_readiness_score,
        "dimensions": cleaned_dimensions,
        "issues": cleaned_issues,
        "reason": reason.strip(),
    }, []


def _contains_text(value: Any, excerpt: str) -> bool:
    if isinstance(value, str):
        return excerpt in value
    if isinstance(value, dict):
        return any(_contains_text(item, excerpt) for item in value.values())
    if isinstance(value, list):
        return any(_contains_text(item, excerpt) for item in value)
    return False


def _issue_identity(issue: dict[str, Any]) -> tuple[Any, ...]:
    """Match the eight requested classification and evidence-location fields."""

    return tuple(
        issue[key]
        for key in (
            "code", "severity", "scope", "origin", "qa_pair_index", "side",
            "original_excerpt", "cleaned_excerpt",
        )
    )


def _issue_core_identity(issue: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        issue[key]
        for key in ("code", "severity", "scope", "origin", "qa_pair_index", "side")
    )


def validate_issue_verification_response(
    response: Any, expected_indices: list[int]
) -> tuple[list[dict[str, Any]] | None, list[str]]:
    """Validate independent judgments without treating claims as source evidence."""

    if not isinstance(response, dict) or set(response) != {"judgments"}:
        return None, ["复核响应必须且只能包含 judgments"]
    judgments = response["judgments"]
    if not isinstance(judgments, list):
        return None, ["judgments 必须是数组"]
    errors: list[str] = []
    by_index: dict[int, dict[str, Any]] = {}
    for position, item in enumerate(judgments):
        if not isinstance(item, dict) or set(item) != {"issue_index", "verdict", "reason"}:
            errors.append(f"judgments[{position}] 结构不合法")
            continue
        index = item["issue_index"]
        if type(index) is not int or index not in expected_indices or index in by_index:
            errors.append(f"judgments[{position}].issue_index 缺失、重复或越界")
            continue
        if not isinstance(item["verdict"], str) or item["verdict"] not in {
            "supported", "unsupported", "uncertain"
        }:
            errors.append(f"judgments[{position}].verdict 不合法")
            continue
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            errors.append(f"judgments[{position}].reason 必须为非空字符串")
            continue
        by_index[index] = item
    if set(by_index) != set(expected_indices):
        errors.append("复核结果未覆盖所有 issue")
    if errors:
        return None, errors
    return [by_index[index] for index in expected_indices], []


def validate_issue_excerpt_response(
    response: Any,
    prior_claims: list[dict[str, Any]],
    current_supported_issues: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]] | None, list[str]]:
    """Check one-to-one excerpt equivalence only for equal six-field cores."""

    if not isinstance(response, dict) or set(response) != {"judgments"}:
        return None, ["摘录等价核对响应必须且只能包含 judgments"]
    judgments = response["judgments"]
    if not isinstance(judgments, list):
        return None, ["judgments 必须是数组"]
    expected = {claim["claim_index"]: claim["issue"] for claim in prior_claims}
    supported = {
        claim["issue_index"]: claim["issue"] for claim in current_supported_issues
    }
    errors: list[str] = []
    by_index: dict[int, dict[str, Any]] = {}
    used_replacements: set[int] = set()
    for position, item in enumerate(judgments):
        if not isinstance(item, dict) or set(item) != {
            "claim_index", "verdict", "replacement_issue_index", "reason"
        }:
            errors.append(f"judgments[{position}] 结构不合法")
            continue
        index = item["claim_index"]
        if type(index) is not int or index not in expected or index in by_index:
            errors.append(f"judgments[{position}].claim_index 缺失、重复或越界")
            continue
        verdict = item["verdict"]
        if not isinstance(verdict, str) or verdict not in {"equivalent", "changed", "uncertain"}:
            errors.append(f"judgments[{position}].verdict 不合法")
            continue
        replacement = item["replacement_issue_index"]
        if verdict == "equivalent":
            if (
                type(replacement) is not int
                or replacement not in supported
                or replacement in used_replacements
            ):
                errors.append(f"judgments[{position}].replacement_issue_index 无效或重复")
                continue
            prior = expected[index]
            current = supported[replacement]
            if _issue_core_identity(prior) != _issue_core_identity(current):
                errors.append(f"judgments[{position}] 等价 issue 的六个分类定位字段不一致")
                continue
            used_replacements.add(replacement)
        elif replacement is not None:
            errors.append(f"judgments[{position}].replacement_issue_index 必须为 null")
            continue
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            errors.append(f"judgments[{position}].reason 必须为非空字符串")
            continue
        by_index[index] = item
    if set(by_index) != set(expected):
        errors.append("摘录等价核对结果未覆盖所有先前获支持的 issue")
    if errors:
        return None, errors
    return [by_index[claim["claim_index"]] for claim in prior_claims], []


def validate_issue_reconciliation_response(
    response: Any,
    prior_claims: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]] | None, list[str]]:
    """Require an explicit deletion verdict for every unmatched prior issue."""

    if not isinstance(response, dict) or set(response) != {"judgments"}:
        return None, ["删除核对响应必须且只能包含 judgments"]
    judgments = response["judgments"]
    if not isinstance(judgments, list):
        return None, ["judgments 必须是数组"]
    expected = {claim["claim_index"] for claim in prior_claims}
    errors: list[str] = []
    by_index: dict[int, dict[str, Any]] = {}
    for position, item in enumerate(judgments):
        if not isinstance(item, dict) or set(item) != {"claim_index", "verdict", "reason"}:
            errors.append(f"judgments[{position}] 结构不合法")
            continue
        index = item["claim_index"]
        if type(index) is not int or index not in expected or index in by_index:
            errors.append(f"judgments[{position}].claim_index 缺失、重复或越界")
            continue
        if not isinstance(item["verdict"], str) or item["verdict"] not in {
            "retracted", "still_valid", "uncertain"
        }:
            errors.append(f"judgments[{position}].verdict 不合法")
            continue
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            errors.append(f"judgments[{position}].reason 必须为非空字符串")
            continue
        by_index[index] = item
    if set(by_index) != expected:
        errors.append("删除核对结果未覆盖所有先前获支持的 issue")
    if errors:
        return None, errors
    return [by_index[claim["claim_index"]] for claim in prior_claims], []


def _dimension_gate_status(dimensions: dict[str, int]) -> tuple[bool, bool]:
    semantic_pass = (
        dimensions["evidence_grounding"] >= 4
        and dimensions["semantic_completeness"] >= 4
        and dimensions["qa_alignment"] >= 4
        and all(
            dimensions[name] == 0 or dimensions[name] >= 4
            for name in ("technical_fidelity", "image_fidelity")
        )
    )
    rag_pass = (
        all(
            dimensions[name] >= 4
            for name in (
                "qa_alignment",
                "answer_substance",
                "noise_control",
                "self_containment",
                "retrieval_specificity",
                "chunk_atomicity",
                "context_completeness",
            )
        )
        and dimensions["language_quality"] >= 4
    )
    return semantic_pass, rag_pass


def _rounded_score(value: float) -> int:
    return int(value + 0.5)


def calculate_evaluation_scores(
    dimensions: dict[str, int], issues: list[dict[str, Any]]
) -> tuple[int, int, int]:
    """Return deterministic overall, semantic-fidelity, and RAG-readiness scores."""

    semantic_pass, rag_pass = _dimension_gate_status(dimensions)

    def domain_score(names: tuple[str, ...], gate_pass: bool) -> int:
        applicable = [dimensions[name] for name in names if dimensions[name] > 0]
        base = _rounded_score(sum(applicable) * 20 / len(applicable))
        return max(80, base) if gate_pass else base

    semantic_score = domain_score(SEMANTIC_FIDELITY_DIMENSIONS, semantic_pass)
    rag_score = domain_score(RAG_READINESS_DIMENSIONS, rag_pass)
    overall_cap = 100
    semantic_cap = 100
    rag_cap = 100
    for issue in issues:
        cap = SEVERITY_SCORE_CAPS.get(issue["severity"])
        if cap is None:
            continue
        overall_cap = min(overall_cap, cap)
        if issue["scope"] in {"semantic_fidelity", "both"}:
            semantic_cap = min(semantic_cap, cap)
        if issue["scope"] in {"rag_readiness", "both"}:
            rag_cap = min(rag_cap, cap)
    semantic_score = min(semantic_score, semantic_cap)
    rag_score = min(rag_score, rag_cap)
    harmonic = (
        _rounded_score(2 * semantic_score * rag_score / (semantic_score + rag_score))
        if semantic_score + rag_score
        else 0
    )
    return min(harmonic, overall_cap), semantic_score, rag_score


def build_evaluation_summary(
    planned: int,
    results: list[dict[str, Any]],
    failures: list[dict[str, str]],
) -> dict[str, Any]:
    """Build deterministic aggregate metrics from completed case evaluations."""

    evaluated = len(results)
    usable = sum(result.get("usable") is True for result in results)
    unusable = evaluated - usable
    score_average = (
        round(sum(result["score"] for result in results) / evaluated, 2)
        if evaluated
        else 0.0
    )
    semantic_fidelity_average = (
        round(
            sum(result["semantic_fidelity_score"] for result in results) / evaluated,
            2,
        )
        if evaluated
        else 0.0
    )
    rag_readiness_average = (
        round(sum(result["rag_readiness_score"] for result in results) / evaluated, 2)
        if evaluated
        else 0.0
    )
    dimension_averages: dict[str, float] = {}
    for name in DIMENSION_NAMES:
        values = [result["dimensions"][name] for result in results if result["dimensions"][name] > 0]
        dimension_averages[name] = round(sum(values) / len(values), 2) if values else 0.0
    issue_counts = Counter(
        issue["code"] for result in results for issue in result.get("issues", [])
    )
    return {
        "planned_cases": planned,
        "evaluated_cases": evaluated,
        "usable_cases": usable,
        "unusable_cases": unusable,
        "failed_cases": len(failures),
        "usability_rate": round(usable * 100 / evaluated, 2) if evaluated else 0.0,
        "strict_usability_rate": round(usable * 100 / planned, 2) if planned else 0.0,
        "evaluation_coverage_rate": round(evaluated * 100 / planned, 2) if planned else 0.0,
        "average_score": score_average,
        "average_semantic_fidelity_score": semantic_fidelity_average,
        "average_rag_readiness_score": rag_readiness_average,
        "dimension_averages": dimension_averages,
        "issue_counts": dict(sorted(issue_counts.items())),
    }
