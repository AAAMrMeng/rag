"""Internal data models used by the exporter."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ImageAsset:
    """An image extracted from one workbook cell or drawing anchor."""

    image_id: str
    path: Path
    mime_type: str
    sha256: str
    source_header: str
    source_cell: str


@dataclass
class RawCase:
    """One workbook case before semantic cleaning."""

    case_uid: str
    sheet: str
    row_start: int
    row_end: int
    fields: dict[str, list[str]]
    images: list[ImageAsset] = field(default_factory=list)
    category: str = ""
    external_case_id: str = ""

    def source_metadata(self) -> dict[str, Any]:
        source: dict[str, Any] = {
            "sheet": self.sheet,
            "row_start": self.row_start,
            "row_end": self.row_end,
        }
        if self.category:
            source["category"] = self.category
        if self.external_case_id:
            source["external_case_id"] = self.external_case_id
        return source


def raw_case_content(case: RawCase) -> dict[str, Any]:
    """Stable source content shared by cleaning and evaluation checkpoints."""

    return {
        "uid": case.case_uid,
        "source": case.source_metadata(),
        "fields": case.fields,
        "images": [image.sha256 for image in case.images],
    }


def raw_case_fingerprint(case: RawCase) -> str:
    return hashlib.sha256(
        json.dumps(raw_case_content(case), ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def evaluation_case_fingerprint(
    cleaned_case: dict[str, Any], raw_case: RawCase | None
) -> str:
    payload = {
        "cleaned_case": cleaned_case,
        "raw_case": raw_case_content(raw_case) if raw_case is not None else None,
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
