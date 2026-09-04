"""Conservative block-level cleanup for MinerU-generated Markdown."""

import re
from dataclasses import dataclass


FENCE_PATTERN = re.compile(r"^\s{0,3}(?P<fence>`{3,}|~{3,})")
LEGAL_INFORMATION_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s*)?legal information[.:]?\s*$",
    re.IGNORECASE,
)
GENERIC_LEGAL_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s*)?"
    r"(?:terms of use|legal notice|disclaimer|copyright notice)"
    r"[.:]?\s*$",
    re.IGNORECASE,
)
LEGAL_BODY_START = re.compile(
    r"^your access to and use of this material\b",
    re.IGNORECASE,
)
EXPLICIT_PAGE_NUMBER = re.compile(
    r"^(?:page\s+)?(?:\d+|[ivxlcdm]+)\s*(?:of|/)\s*"
    r"(?:\d+|[ivxlcdm]+)$"
    r"|^page\s+(?:\d+|[ivxlcdm]+)$"
    r"|^[-–—]\s*\d+\s*[-–—]$",
    re.IGNORECASE,
)
BARE_PAGE_NUMBER = re.compile(r"[1-9]\d{0,3}")
MIN_BARE_PAGE_SEQUENCE_LENGTH = 5
MIN_BARE_PAGE_LINE_GAP = 8
DECORATIVE_LINE = re.compile(r"^(?:[-=_*~•·▪■◆]\s*){3,}$")
EMPTY_HTML_COMMENT = re.compile(r"^<!--\s*-->$", re.DOTALL)
DOCUMENT_CONTROL_LINE = re.compile(
    r"\b(?:[A-Z]{0,4}\d{0,2}-)?[A-Z0-9]+-\d+(?:-\d+)?\s+Rev\.\s*"
    r"[A-Z0-9.]+\b",
    re.IGNORECASE,
)

BOILERPLATE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"^confidential(?:\s+and\s+proprietary|\s+distribution|\s*[-–—])",
        r"^restricted distribution\s*:",
        r"^no public disclosure permitted\s*:",
        r"^not to be used, copied, reproduced, or modified\b",
        r"^all qualcomm products mentioned herein are products of\b",
        r"^this technical data may be subject to .*\bexport\b.*\blaws?\b",
        r"^may contain u\.s\. and international export controlled information\b",
        r"^(?:©|copyright\b).*(?:\bqualcomm\b|\ball rights reserved\b)",
        r"^all rights reserved\.?$",
        r"^(?=.{1,300}$)(?=.*\brev\.\s*[A-Z0-9.]+\b)"
        r"(?=.*\bconfidential\b).*$",
        r"^qualcomm technologies, inc\.\s+5775 morehouse drive\b",
        r"^qualcomm technologies, inc\.?$",
        r"^qualcomm (?:is|and .* are) (?:a )?trademark(?:s)?\b",
        r"^snapdragon and qualcomm branded products referenced in this material\b",
        r"^this material is being (?:made available|provided)\b",
        r"^qualcomm technologies, its affiliates and/or licensors retain all rights\b",
        r"^certain product kits, tools and other items referenced in this material\b",
        r"^nothing in this material is an offer to sell\b",
        r"^this material is subject to change without further notification\b",
    )
)


@dataclass(frozen=True)
class CleanResult:
    """Cleaned Markdown plus removal counters for reporting."""

    text: str
    removed_blocks: int
    removed_lines: int
    removed_legal_suffix: bool


@dataclass(frozen=True)
class _Block:
    start: int
    end: int


def _protected_lines(lines: list[str]) -> list[bool]:
    """Mark fenced code and optional YAML front matter as untouchable."""
    protected = [False] * len(lines)
    if lines and lines[0].strip() == "---":
        for index in range(min(len(lines), 200)):
            protected[index] = True
            if index > 0 and lines[index].strip() in {"---", "..."}:
                break
        else:
            protected = [False] * len(lines)

    fence_character = ""
    fence_length = 0
    in_fence = False
    for index, line in enumerate(lines):
        match = FENCE_PATTERN.match(line)
        if not in_fence:
            if match:
                marker = match.group("fence")
                fence_character = marker[0]
                fence_length = len(marker)
                in_fence = True
                protected[index] = True
            continue
        protected[index] = True
        stripped = line.lstrip()
        if stripped.startswith(fence_character * fence_length):
            suffix = stripped[fence_length:].strip()
            if not suffix or set(suffix) == {fence_character}:
                in_fence = False
                fence_character = ""
                fence_length = 0
    return protected


def _blocks(lines: list[str]) -> list[_Block]:
    blocks = []
    start = None
    for index, line in enumerate(lines):
        if line.strip():
            if start is None:
                start = index
        elif start is not None:
            blocks.append(_Block(start, index))
            start = None
    if start is not None:
        blocks.append(_Block(start, len(lines)))
    return blocks


def _block_text(lines: list[str], block: _Block) -> str:
    return " ".join(line.strip() for line in lines[block.start : block.end])


def _legal_suffix_start(lines: list[str], protected: list[bool]) -> int | None:
    generic_threshold = len(lines) // 2
    body_threshold = len(lines) // 5
    for index, line in enumerate(lines):
        if protected[index]:
            continue
        stripped = line.strip()
        if LEGAL_INFORMATION_HEADING.fullmatch(stripped):
            return index
        if index >= generic_threshold and GENERIC_LEGAL_HEADING.fullmatch(stripped):
            return index
        if index >= body_threshold and LEGAL_BODY_START.match(stripped):
            return index
    return None


def _is_boilerplate(text: str) -> bool:
    return any(pattern.search(text) for pattern in BOILERPLATE_PATTERNS)


def _repeated_document_control_lines(
    lines: list[str],
    blocks: list[_Block],
    protected: list[bool],
) -> set[int]:
    signatures: dict[str, list[int]] = {}
    for block in blocks:
        if block.end - block.start != 1 or protected[block.start]:
            continue
        line = lines[block.start].strip()
        if not DOCUMENT_CONTROL_LINE.search(line):
            continue
        signature = re.sub(r"\s+", " ", line).casefold()
        signatures.setdefault(signature, []).append(block.start)

    repeated = set()
    for occurrences in signatures.values():
        if len(occurrences) >= 2:
            repeated.update(occurrences[1:])
    return repeated


def _bare_page_number_lines(
    lines: list[str],
    blocks: list[_Block],
    protected: list[bool],
) -> set[int]:
    """Find strongly evidenced ascending bare page-number sequences."""
    candidates = []
    for block in blocks:
        if block.end - block.start != 1 or protected[block.start]:
            continue
        text = lines[block.start].strip()
        if BARE_PAGE_NUMBER.fullmatch(text):
            candidates.append((block.start, int(text)))

    page_number_lines = set()
    run: list[tuple[int, int]] = []
    for candidate in candidates:
        if run:
            previous_line, previous_number = run[-1]
            current_line, current_number = candidate
            continues = (
                current_number == previous_number + 1
                and current_line - previous_line >= MIN_BARE_PAGE_LINE_GAP
            )
            if not continues:
                if len(run) >= MIN_BARE_PAGE_SEQUENCE_LENGTH:
                    page_number_lines.update(line for line, _ in run)
                run = []
        run.append(candidate)
    if len(run) >= MIN_BARE_PAGE_SEQUENCE_LENGTH:
        page_number_lines.update(line for line, _ in run)
    return page_number_lines


def _normalize_output(
    lines: list[str],
    protected: list[bool],
    removed: set[int],
) -> str:
    output = []
    for index, line in enumerate(lines):
        if index in removed:
            continue
        if protected[index]:
            output.append(line)
            continue
        cleaned = line.rstrip(" \t")
        if line.endswith("  ") and cleaned:
            cleaned += "  "
        if not cleaned:
            if output and output[-1] != "":
                output.append("")
            continue
        output.append(cleaned)
    while output and not output[-1]:
        output.pop()
    return "\n".join(output) + ("\n" if output else "")


def clean_markdown(markdown: str) -> CleanResult:
    """Remove conservative document noise without interpreting body semantics."""
    normalized = markdown.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.removeprefix("\ufeff")
    lines = normalized.split("\n")
    protected = _protected_lines(lines)
    lines = [
        line
        if protected[index]
        else line.replace("\ufeff", "")
        .replace("\u200b", "")
        .replace("\u2060", "")
        .replace("\u00a0", " ")
        for index, line in enumerate(lines)
    ]
    suffix_start = _legal_suffix_start(lines, protected)
    removed_legal_suffix = suffix_start is not None
    suffix_lines = len(lines) - suffix_start if suffix_start is not None else 0
    if suffix_start is not None:
        lines = lines[:suffix_start]
        protected = protected[:suffix_start]

    blocks = _blocks(lines)
    removed_lines = set()
    removed_blocks = 0
    repeated_document_control_lines = _repeated_document_control_lines(
        lines,
        blocks,
        protected,
    )
    bare_page_number_lines = _bare_page_number_lines(
        lines,
        blocks,
        protected,
    )
    for block in blocks:
        if any(protected[block.start : block.end]):
            continue
        text = _block_text(lines, block)
        single_line = block.end - block.start == 1
        should_remove = (
            _is_boilerplate(text)
            or (single_line and EXPLICIT_PAGE_NUMBER.fullmatch(text) is not None)
            or (single_line and DECORATIVE_LINE.fullmatch(text) is not None)
            or EMPTY_HTML_COMMENT.fullmatch(text) is not None
            or block.start in repeated_document_control_lines
            or block.start in bare_page_number_lines
        )
        if should_remove:
            removed_blocks += 1
            removed_lines.update(range(block.start, block.end))

    return CleanResult(
        text=_normalize_output(lines, protected, removed_lines),
        removed_blocks=removed_blocks + int(removed_legal_suffix),
        removed_lines=len(removed_lines) + suffix_lines,
        removed_legal_suffix=removed_legal_suffix,
    )
