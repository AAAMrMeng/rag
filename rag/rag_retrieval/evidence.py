"""Pure helpers for deduplicating and joining retrieved text evidence."""

from dataclasses import dataclass
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class EvidenceChunk:
    """One retrieved chunk and its optional source-document character range."""

    source_file: str
    text: str
    chunk_index: Optional[int]
    chunk_start: Optional[int]
    chunk_end: Optional[int]


def _metadata_integer(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def prepare_evidence_chunk(
    source_file: Any,
    text: str,
    chunk_index: Any,
    chunk_start: Any,
    chunk_end: Any,
) -> EvidenceChunk:
    """Normalize one chunk while keeping its offsets aligned after trimming."""
    left_trim = len(text) - len(text.lstrip())
    right_trim = len(text) - len(text.rstrip())
    normalized_text = text.strip()
    normalized_start = _metadata_integer(chunk_start)
    normalized_end = _metadata_integer(chunk_end)
    if (
        normalized_start is None
        or normalized_end is None
        or normalized_start < 0
        or normalized_end < normalized_start
        or normalized_end - normalized_start != len(text)
    ):
        normalized_start = None
        normalized_end = None
    else:
        normalized_start += left_trim
        normalized_end -= right_trim

    return EvidenceChunk(
        source_file=str(source_file or "unknown"),
        text=normalized_text,
        chunk_index=_metadata_integer(chunk_index),
        chunk_start=normalized_start,
        chunk_end=normalized_end,
    )


def deduplicate_evidence(chunks: Iterable[EvidenceChunk]) -> list[EvidenceChunk]:
    """Globally remove empty, exactly repeated, and fully contained text."""
    unique_chunks = []
    seen_texts = set()
    for chunk in chunks:
        if not chunk.text or chunk.text in seen_texts:
            continue
        seen_texts.add(chunk.text)
        unique_chunks.append(chunk)

    return [
        chunk
        for chunk in unique_chunks
        if not any(
            len(other.text) > len(chunk.text) and chunk.text in other.text
            for other in unique_chunks
        )
    ]


def _merge_text_overlap(
    existing: str,
    incoming: str,
    overlap_size: int,
) -> Optional[str]:
    """Remove an exact overlap whose size was derived from chunk offsets."""
    if overlap_size < 0 or overlap_size > min(len(existing), len(incoming)):
        return None
    if overlap_size == 0:
        return existing + incoming
    if existing[-overlap_size:] != incoming[:overlap_size]:
        return None
    return existing + incoming[overlap_size:]


def merge_source_evidence(chunks: Iterable[EvidenceChunk]) -> list[str]:
    """Join positionally contiguous chunks from one source without guessing."""
    chunk_list = list(chunks)
    positioned = [
        chunk
        for chunk in chunk_list
        if chunk.chunk_start is not None and chunk.chunk_end is not None
    ]
    unpositioned = [
        chunk.text
        for chunk in chunk_list
        if chunk.chunk_start is None or chunk.chunk_end is None
    ]
    positioned.sort(
        key=lambda chunk: (
            chunk.chunk_start,
            chunk.chunk_end,
            chunk.chunk_index if chunk.chunk_index is not None else -1,
        )
    )

    merged_blocks: list[tuple[int, str]] = []
    for chunk in positioned:
        assert chunk.chunk_start is not None
        assert chunk.chunk_end is not None
        if merged_blocks and chunk.chunk_start <= merged_blocks[-1][0]:
            previous_end, previous_text = merged_blocks[-1]
            merged_text = _merge_text_overlap(
                previous_text,
                chunk.text,
                previous_end - chunk.chunk_start,
            )
            if merged_text is not None:
                merged_blocks[-1] = (
                    max(previous_end, chunk.chunk_end),
                    merged_text,
                )
                continue
        merged_blocks.append((chunk.chunk_end, chunk.text))

    return [text for _, text in merged_blocks] + unpositioned
