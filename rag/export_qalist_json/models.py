"""Internal data models used by the exporter."""

from __future__ import annotations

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
