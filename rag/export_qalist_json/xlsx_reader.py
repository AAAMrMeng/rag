"""Small OOXML reader tailored for QA workbooks, including WPS cell images."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import posixpath
import re
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

from .models import ImageAsset, RawCase

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
XDR_NS = "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
WPS_IMAGE_NS = "http://www.wps.cn/officeDocument/2017/etCustomData"

NS = {
    "m": MAIN_NS,
    "r": REL_NS,
    "pr": PKG_REL_NS,
    "xdr": XDR_NS,
    "a": DRAWING_NS,
    "etc": WPS_IMAGE_NS,
}

QUESTION_HEADER = "问题描述"
ANSWER_HEADER = "回复内容"
EXTRA_ANSWER_HEADER = "补充回复"
CATEGORY_HEADER = "子分类"
CASE_ID_HEADER = "CASE ID"
DISPIMG_RE = re.compile(r"DISPIMG\(\s*[\"']([^\"']+)[\"']", re.IGNORECASE)
CELL_RE = re.compile(r"([A-Z]+)(\d+)$")
ACTIVE_QA_SHEET_RE = re.compile(r"^0\d(?:\s|[._-])")


class WorkbookFormatError(ValueError):
    """Raised when the input is not a readable QA workbook."""


def _resolve_part(source_part: str, target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    return posixpath.normpath(posixpath.join(posixpath.dirname(source_part), target))


def _relationships(zf: zipfile.ZipFile, source_part: str) -> dict[str, tuple[str, str]]:
    rel_part = posixpath.join(
        posixpath.dirname(source_part),
        "_rels",
        posixpath.basename(source_part) + ".rels",
    )
    if rel_part not in zf.namelist():
        return {}
    root = ET.fromstring(zf.read(rel_part))
    result: dict[str, tuple[str, str]] = {}
    for rel in root.findall(f"{{{PKG_REL_NS}}}Relationship"):
        if rel.attrib.get("TargetMode") == "External":
            continue
        result[rel.attrib["Id"]] = (
            _resolve_part(source_part, rel.attrib["Target"]),
            rel.attrib.get("Type", ""),
        )
    return result


def _column_index(cell_ref: str) -> int:
    match = CELL_RE.fullmatch(cell_ref)
    if not match:
        raise WorkbookFormatError(f"Invalid cell reference: {cell_ref}")
    value = 0
    for char in match.group(1):
        value = value * 26 + ord(char) - ord("A") + 1
    return value - 1


def _cell_ref(row: int, col: int) -> str:
    letters = ""
    number = col + 1
    while number:
        number, rem = divmod(number - 1, 26)
        letters = chr(ord("A") + rem) + letters
    return f"{letters}{row}"


def _slug(text: str) -> str:
    value = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", text).strip("_")
    return value or "sheet"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


class QalistWorkbookReader:
    """Extract QA-like sheets, text cells, and anchored images from an xlsx file."""

    def __init__(
        self,
        workbook_path: Path,
        image_dir: Path,
        include_all_qa_sheets: bool = False,
    ) -> None:
        self.workbook_path = Path(workbook_path)
        self.image_dir = Path(image_dir)
        self.include_all_qa_sheets = include_all_qa_sheets

    def extract(self) -> list[RawCase]:
        if not self.workbook_path.is_file():
            raise FileNotFoundError(self.workbook_path)
        try:
            with zipfile.ZipFile(self.workbook_path) as zf:
                shared_strings = self._shared_strings(zf)
                cell_images = self._wps_cell_images(zf)
                cases: list[RawCase] = []
                candidates = []
                for sheet_name, sheet_part in self._sheets(zf):
                    rows, formulas = self._sheet_rows(zf, sheet_part, shared_strings)
                    headers = self._headers(rows)
                    if QUESTION_HEADER not in headers or ANSWER_HEADER not in headers:
                        continue
                    candidates.append((sheet_name, sheet_part, rows, formulas, headers))
                has_numbered_qa_tabs = any(
                    ACTIVE_QA_SHEET_RE.match(sheet_name) for sheet_name, *_ in candidates
                )
                for sheet_name, sheet_part, rows, formulas, headers in candidates:
                    if (
                        has_numbered_qa_tabs
                        and not self.include_all_qa_sheets
                        and not ACTIVE_QA_SHEET_RE.match(sheet_name)
                    ):
                        continue
                    anchored = self._anchored_images(zf, sheet_part)
                    cases.extend(
                        self._sheet_cases(
                            zf,
                            sheet_name,
                            rows,
                            formulas,
                            headers,
                            cell_images,
                            anchored,
                        )
                    )
                return cases
        except zipfile.BadZipFile as exc:
            raise WorkbookFormatError(f"Not a valid xlsx archive: {self.workbook_path}") from exc

    def _shared_strings(self, zf: zipfile.ZipFile) -> list[str]:
        part = "xl/sharedStrings.xml"
        if part not in zf.namelist():
            return []
        root = ET.fromstring(zf.read(part))
        return [
            "".join(node.text or "" for node in item.iter(f"{{{MAIN_NS}}}t"))
            for item in root.findall(f"{{{MAIN_NS}}}si")
        ]

    def _sheets(self, zf: zipfile.ZipFile) -> list[tuple[str, str]]:
        workbook_part = "xl/workbook.xml"
        root = ET.fromstring(zf.read(workbook_part))
        rels = _relationships(zf, workbook_part)
        result = []
        for sheet in root.findall("m:sheets/m:sheet", NS):
            if sheet.attrib.get("state") == "veryHidden":
                continue
            rel_id = sheet.attrib.get(f"{{{REL_NS}}}id", "")
            if rel_id in rels:
                result.append((sheet.attrib["name"], rels[rel_id][0]))
        return result

    def _sheet_rows(
        self,
        zf: zipfile.ZipFile,
        sheet_part: str,
        shared_strings: list[str],
    ) -> tuple[dict[int, dict[int, str]], dict[tuple[int, int], str]]:
        root = ET.fromstring(zf.read(sheet_part))
        rows: dict[int, dict[int, str]] = defaultdict(dict)
        formulas: dict[tuple[int, int], str] = {}
        for cell in root.findall(".//m:sheetData/m:row/m:c", NS):
            ref = cell.attrib.get("r", "")
            match = CELL_RE.fullmatch(ref)
            if not match:
                continue
            row_number = int(match.group(2))
            column = _column_index(ref)
            formula_node = cell.find("m:f", NS)
            if formula_node is not None and formula_node.text:
                formulas[(row_number, column)] = formula_node.text
            cell_type = cell.attrib.get("t")
            value_node = cell.find("m:v", NS)
            if cell_type == "inlineStr":
                value = "".join(
                    node.text or "" for node in cell.findall(".//m:t", NS)
                )
            elif value_node is None or value_node.text is None:
                value = ""
            elif cell_type == "s":
                try:
                    value = shared_strings[int(value_node.text)]
                except (ValueError, IndexError):
                    value = value_node.text
            else:
                value = value_node.text
            rows[row_number][column] = value.strip()
        return dict(rows), formulas

    @staticmethod
    def _headers(rows: dict[int, dict[int, str]]) -> dict[str, int]:
        for _, values in sorted(rows.items()):
            inverse = {value.strip(): col for col, value in values.items() if value.strip()}
            if QUESTION_HEADER in inverse and ANSWER_HEADER in inverse:
                return inverse
        return {}

    def _wps_cell_images(self, zf: zipfile.ZipFile) -> dict[str, str]:
        part = "xl/cellimages.xml"
        if part not in zf.namelist():
            return {}
        rels = _relationships(zf, part)
        root = ET.fromstring(zf.read(part))
        result: dict[str, str] = {}
        for image in root.findall("etc:cellImage", NS):
            props = image.find(".//xdr:cNvPr", NS)
            blip = image.find(".//a:blip", NS)
            if props is None or blip is None:
                continue
            rel_id = blip.attrib.get(f"{{{REL_NS}}}embed", "")
            if rel_id in rels:
                result[props.attrib.get("name", "")] = rels[rel_id][0]
        return result

    def _anchored_images(
        self, zf: zipfile.ZipFile, sheet_part: str
    ) -> dict[tuple[int, int], list[tuple[str, str]]]:
        result: dict[tuple[int, int], list[tuple[str, str]]] = defaultdict(list)
        for _, (drawing_part, rel_type) in _relationships(zf, sheet_part).items():
            if not rel_type.endswith("/drawing") or drawing_part not in zf.namelist():
                continue
            drawing_rels = _relationships(zf, drawing_part)
            root = ET.fromstring(zf.read(drawing_part))
            anchors = list(root.findall("xdr:twoCellAnchor", NS)) + list(
                root.findall("xdr:oneCellAnchor", NS)
            )
            for anchor in anchors:
                row_node = anchor.find("xdr:from/xdr:row", NS)
                col_node = anchor.find("xdr:from/xdr:col", NS)
                blip = anchor.find(".//a:blip", NS)
                if row_node is None or col_node is None or blip is None:
                    continue
                rel_id = blip.attrib.get(f"{{{REL_NS}}}embed", "")
                if rel_id not in drawing_rels:
                    continue
                media_part = drawing_rels[rel_id][0]
                props = anchor.find(".//xdr:cNvPr", NS)
                name = props.attrib.get("name", "image") if props is not None else "image"
                result[(int(row_node.text or "0") + 1, int(col_node.text or "0"))].append(
                    (name, media_part)
                )
        return dict(result)

    def _export_asset(
        self,
        zf: zipfile.ZipFile,
        sheet: str,
        media_part: str,
        preferred_name: str,
        header: str,
        cell: str,
        sequence: int,
    ) -> ImageAsset:
        data = zf.read(media_part)
        digest = hashlib.sha256(data).hexdigest()
        suffix = Path(media_part).suffix.lower() or ".bin"
        safe_name = _slug(preferred_name)
        if not safe_name.lower().endswith(suffix):
            safe_name = f"{safe_name}{suffix}"
        target = self.image_dir / _slug(sheet) / safe_name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            target = target.with_name(f"{target.stem}_{digest[:10]}{target.suffix}")
        _atomic_write_bytes(target, data)
        mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        return ImageAsset(
            image_id=f"img_{sequence:03d}",
            path=target,
            mime_type=mime,
            sha256=digest,
            source_header=header,
            source_cell=cell,
        )

    def _sheet_cases(
        self,
        zf: zipfile.ZipFile,
        sheet: str,
        rows: dict[int, dict[int, str]],
        formulas: dict[tuple[int, int], str],
        headers: dict[str, int],
        cell_images: dict[str, str],
        anchored: dict[tuple[int, int], list[tuple[str, str]]],
    ) -> list[RawCase]:
        header_row = min(
            row for row, values in rows.items() if values.get(headers[QUESTION_HEADER]) == QUESTION_HEADER
        )
        col_to_header = {col: header for header, col in headers.items()}
        primary_content_columns = {
            headers[QUESTION_HEADER],
            headers[ANSWER_HEADER],
        }
        extra_answer_col = headers.get(EXTRA_ANSWER_HEADER)

        row_images: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
        for (row_number, col), formula in formulas.items():
            match = DISPIMG_RE.search(formula)
            if match and match.group(1) in cell_images:
                row_images[row_number].append((col, match.group(1), cell_images[match.group(1)]))
        for (row_number, col), items in anchored.items():
            for name, media_part in items:
                row_images[row_number].append((col, name, media_part))

        cases: list[RawCase] = []
        for row_number in sorted(set(rows) | set(row_images)):
            if row_number <= header_row:
                continue
            values = rows.get(row_number, {})
            images_here = row_images.get(row_number, [])
            primary_text = any(
                values.get(col, "").strip()
                and not DISPIMG_RE.search(formulas.get((row_number, col), ""))
                for col in primary_content_columns
            )
            extra_answer_text = bool(
                extra_answer_col is not None
                and values.get(extra_answer_col, "").strip()
                and not DISPIMG_RE.search(
                    formulas.get((row_number, extra_answer_col), "")
                )
            )
            continuation = (
                not primary_text
                and bool(images_here or extra_answer_text)
                and bool(cases)
                and cases[-1].row_end == row_number - 1
            )
            if continuation:
                case = cases[-1]
                case.row_end = row_number
            elif not primary_text and not extra_answer_text and not images_here:
                continue
            else:
                uid_sheet = _slug(sheet)
                case = RawCase(
                    case_uid=f"{uid_sheet}_r{row_number}_{row_number}",
                    sheet=sheet,
                    row_start=row_number,
                    row_end=row_number,
                    fields={},
                    category=values.get(headers.get(CATEGORY_HEADER, -1), "").strip(),
                    external_case_id=values.get(headers.get(CASE_ID_HEADER, -1), "").strip(),
                )
                cases.append(case)

            for col, value in sorted(values.items()):
                header = col_to_header.get(col, _cell_ref(header_row, col))
                formula = formulas.get((row_number, col), "")
                if DISPIMG_RE.search(formula):
                    continue
                if value:
                    case.fields.setdefault(header, []).append(value)

            for col, preferred_name, media_part in images_here:
                header = col_to_header.get(col, _cell_ref(header_row, col))
                asset = self._export_asset(
                    zf=zf,
                    sheet=sheet,
                    media_part=media_part,
                    preferred_name=preferred_name,
                    header=header,
                    cell=_cell_ref(row_number, col),
                    sequence=len(case.images) + 1,
                )
                case.images.append(asset)
                case.fields.setdefault(header, []).append(
                    f'<示意图 image_id="{asset.image_id}" source_cell="{asset.source_cell}"/>'
                )

            if continuation:
                case.case_uid = f"{_slug(sheet)}_r{case.row_start}_{case.row_end}"
        return cases
