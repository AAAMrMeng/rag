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
from .llm_client import LLMJSONError
from .models import RawCase
from .prompts import (
    CLEANING_SYSTEM_PROMPT,
    IMAGE_INSTRUCTION,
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


class QalistExporter:
    """Stateful exporter whose durable checkpoint is updated after every model step."""

    def __init__(
        self,
        config: ExportConfig,
        text_client: ModelClient,
        vision_client: ModelClient | None = None,
    ) -> None:
        self.config = config
        self.text_client = text_client
        self.vision_client = vision_client or text_client

    def run(self) -> dict[str, Any]:
        reader = QalistWorkbookReader(
            self.config.input_path,
            self.config.image_dir,
            include_all_qa_sheets=self.config.include_all_qa_sheets,
        )
        cases = reader.extract()
        if self.config.max_cases is not None:
            cases = cases[: self.config.max_cases]
        return self.process_cases(cases)

    def process_cases(self, cases: list[RawCase]) -> dict[str, Any]:
        state = self._load_state()
        state["input_file"] = str(self.config.input_path.resolve())
        state["input_fingerprint"] = self._file_fingerprint()
        state["processing_signature"] = self._processing_signature()
        state["planned_case_uids"] = [case.case_uid for case in cases]
        atomic_write_json(self.config.checkpoint_path, state)

        failed = 0
        for index, case in enumerate(cases, start=1):
            source_hash = self._case_hash(case)
            previous = state["cases"].get(case.case_uid, {})
            reusable = (
                previous.get("source_hash") == source_hash
                and previous.get("processing_signature") == state["processing_signature"]
                and previous.get("status") in {"completed", "discarded"}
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
                result = self._process_one(case, state)
                if result is None:
                    entry.update({"status": "discarded", "result": None, "error": None})
                else:
                    entry.update({"status": "completed", "result": result, "error": None})
            except Exception as exc:  # noqa: BLE001 - each case must be checkpointed
                failed += 1
                entry.update({"status": "failed", "result": None, "error": str(exc)})
                LOGGER.exception("Failed case %s", case.case_uid)
                atomic_write_json(self.config.checkpoint_path, state)
                self._write_output(cases, state)
                if self.config.fail_fast:
                    raise
                continue
            atomic_write_json(self.config.checkpoint_path, state)
            self._write_output(cases, state)

        payload = self._write_output(cases, state)
        payload["run_summary"] = {
            "planned": len(cases),
            "exported": len(payload["cases"]),
            "discarded": sum(
                state["cases"].get(case.case_uid, {}).get("status") == "discarded"
                for case in cases
            ),
            "failed": sum(
                state["cases"].get(case.case_uid, {}).get("status") == "failed"
                for case in cases
            ),
        }
        if failed:
            LOGGER.warning("Run finished with %d newly failed cases", failed)
        return payload

    def _process_one(self, case: RawCase, state: dict[str, Any]) -> dict[str, Any] | None:
        summaries: dict[str, str] = {}
        for image in case.images:
            cache_key = self._image_cache_key(image.sha256)
            summary = state["image_descriptions"].get(cache_key)
            if not summary:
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
        instruction = build_cleaning_instruction(case_payload, summaries)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": CLEANING_SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]
        validation_errors: list[str] = []
        raw_response = ""
        for semantic_attempt in range(self.config.semantic_retries + 1):
            try:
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
                if not pairs:
                    return None
                return {
                    "case_uid": case.case_uid,
                    "source": case.source_metadata(),
                    "qa_pairs": pairs,
                }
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

    def _write_output(self, cases: list[RawCase], state: dict[str, Any]) -> dict[str, Any]:
        exported = []
        for case in cases:
            entry = state["cases"].get(case.case_uid, {})
            if entry.get("status") == "completed" and isinstance(entry.get("result"), dict):
                exported.append(entry["result"])
        payload = {
            "schema_version": SCHEMA_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "source_file": str(self.config.input_path.resolve()),
            "cases": exported,
        }
        atomic_write_json(self.config.output_path, payload)
        return payload

    def _file_fingerprint(self) -> str:
        digest = hashlib.sha256()
        with self.config.input_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _processing_signature(self) -> str:
        material = json.dumps(
            {
                "schema": SCHEMA_VERSION,
                "prompt": PROMPT_VERSION,
                "model": self.config.model,
                "vision_model": self.config.vision_model,
                "absolute_image_paths": self.config.absolute_image_paths,
                "include_all_qa_sheets": self.config.include_all_qa_sheets,
                "text_service": self.config.text_service,
                "vision_service": self.config.vision_service,
                "output_parent": str(self.config.output_path.resolve().parent),
                "image_dir": str(self.config.image_dir.resolve()),
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(material).hexdigest()

    def _image_cache_key(self, image_sha256: str) -> str:
        material = "\0".join(
            (
                image_sha256,
                self.config.vision_model,
                self.config.vision_service,
                PROMPT_VERSION,
            )
        ).encode("utf-8")
        return hashlib.sha256(material).hexdigest()

    @staticmethod
    def _case_hash(case: RawCase) -> str:
        payload = {
            "uid": case.case_uid,
            "source": case.source_metadata(),
            "fields": case.fields,
            "images": [image.sha256 for image in case.images],
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
