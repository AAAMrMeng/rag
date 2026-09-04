import importlib.util
import tempfile
import unittest
from pathlib import Path


RAG_DIR = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generation = load_module("tested_generation", RAG_DIR / "rag_common/generation.py")
state = load_module("tested_state", RAG_DIR / "rag_common/state.py")


class GenerationValidationTests(unittest.TestCase):
    def test_rejects_invalid_top_p(self) -> None:
        with self.assertRaisesRegex(ValueError, "top_p"):
            generation.build_generation_config(
                top_k=20,
                top_p=1.5,
                temperature=0.7,
            )


class StateTests(unittest.TestCase):
    def test_image_cache_key_changes_with_content_and_generation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "image.bin"
            image.write_bytes(b"one")
            first = state.image_description_cache_key(
                str(image), "model", "v1", {"temperature": 0.1}
            )
            image.write_bytes(b"two")
            second = state.image_description_cache_key(
                str(image), "model", "v1", {"temperature": 0.1}
            )
            third = state.image_description_cache_key(
                str(image), "model", "v1", {"temperature": 0.2}
            )
            self.assertNotEqual(first, second)
            self.assertNotEqual(second, third)

    def test_prunes_legacy_and_failed_cache_entries(self) -> None:
        cache = {
            "/legacy/image.png": "old description",
            "failed": {"status": "failed"},
            "valid": {"status": "success", "description": "ok"},
        }
        self.assertTrue(state.prune_image_description_cache(cache))
        self.assertEqual(cache, {"valid": {"status": "success", "description": "ok"}})


if __name__ == "__main__":
    unittest.main()
