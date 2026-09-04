"""Tests for exact retrieval-evidence deduplication and joining."""

import importlib.util
import sys
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "rag_retrieval/evidence.py"
SPEC = importlib.util.spec_from_file_location("tested_evidence", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Cannot load {MODULE_PATH}")
evidence = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = evidence
SPEC.loader.exec_module(evidence)

EvidenceChunk = evidence.EvidenceChunk
deduplicate_evidence = evidence.deduplicate_evidence
merge_source_evidence = evidence.merge_source_evidence
prepare_evidence_chunk = evidence.prepare_evidence_chunk


def _chunk(text: str, start: int, index: int = 0) -> EvidenceChunk:
    return EvidenceChunk("source.md", text, index, start, start + len(text))


class EvidenceTests(unittest.TestCase):
    def test_global_deduplication_removes_empty_exact_and_contained_text(self) -> None:
        chunks = [
            EvidenceChunk("a.md", "", 0, 0, 0),
            _chunk("beta", 6, 1),
            _chunk("alpha beta gamma", 0, 0),
            EvidenceChunk("b.md", "alpha beta gamma", 0, 0, 16),
            _chunk("delta", 20, 2),
        ]

        result = deduplicate_evidence(chunks)

        self.assertEqual(
            [chunk.text for chunk in result],
            ["alpha beta gamma", "delta"],
        )

    def test_position_metadata_remains_aligned_after_trimming(self) -> None:
        chunk = prepare_evidence_chunk("a.md", "  abc \n", 2, 10, 17)

        self.assertEqual(chunk.text, "abc")
        self.assertEqual((chunk.chunk_start, chunk.chunk_end), (12, 15))

    def test_merge_removes_exact_positioned_overlap(self) -> None:
        chunks = [
            _chunk("alpha beta", 0, 0),
            _chunk("beta gamma", 6, 1),
        ]

        self.assertEqual(merge_source_evidence(chunks), ["alpha beta gamma"])

    def test_merge_joins_positionally_contiguous_chunks(self) -> None:
        chunks = [
            _chunk("alpha ", 0, 0),
            _chunk("beta", 6, 1),
        ]

        self.assertEqual(merge_source_evidence(chunks), ["alpha beta"])

    def test_merge_does_not_guess_when_overlap_text_disagrees(self) -> None:
        chunks = [
            _chunk("alpha beta", 0, 0),
            _chunk("xxxx gamma", 6, 1),
        ]

        self.assertEqual(
            merge_source_evidence(chunks),
            ["alpha beta", "xxxx gamma"],
        )

    def test_merge_keeps_positioned_gap_as_separate_blocks(self) -> None:
        chunks = [
            _chunk("alpha", 0, 0),
            _chunk("gamma", 8, 1),
        ]

        self.assertEqual(merge_source_evidence(chunks), ["alpha", "gamma"])


if __name__ == "__main__":
    unittest.main()
