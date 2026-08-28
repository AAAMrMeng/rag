from __future__ import annotations

import json
import unittest
from pathlib import Path

from export_qalist_json.llm_client import extract_json_object, normalize_chat_endpoint


class ClientAndSchemaTests(unittest.TestCase):
    def test_endpoint_normalization(self) -> None:
        self.assertEqual(
            normalize_chat_endpoint("http://localhost:8000"),
            "http://localhost:8000/v1/chat/completions",
        )
        self.assertEqual(
            normalize_chat_endpoint("https://example.test/api/v1"),
            "https://example.test/api/v1/chat/completions",
        )

    def test_json_can_be_extracted_from_fence(self) -> None:
        self.assertEqual(
            extract_json_object('```json\n{"qa_pairs": []}\n```'),
            {"qa_pairs": []},
        )

    def test_schema_is_valid_json_schema(self) -> None:
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is optional")
        schema_path = Path(__file__).parents[1] / "schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)


if __name__ == "__main__":
    unittest.main()
