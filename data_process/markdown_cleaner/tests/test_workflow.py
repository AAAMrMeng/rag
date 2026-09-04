"""Integration tests for cleaned-tree export."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_process.markdown_cleaner.cleaner import clean_markdown
from data_process.markdown_cleaner.workflow import export_cleaned_tree


class WorkflowTests(unittest.TestCase):
    def test_exports_cleaned_markdown_and_only_referenced_assets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            document_dir = source / "document/hybrid_auto"
            images = document_dir / "images"
            images.mkdir(parents=True)
            markdown = document_dir / "document.md"
            original = (
                "Qualcomm Technologies, Inc.\n\n"
                "# Body\n\n![](images/used.jpg)\n"
            )
            markdown.write_text(original, encoding="utf-8")
            (images / "used.jpg").write_bytes(b"used")
            (images / "unused.jpg").write_bytes(b"unused")
            (document_dir / "document_origin.pdf").write_bytes(b"pdf")
            output = root / "md_cleaned"

            summary = export_cleaned_tree(source, output)

            cleaned = output / "document/hybrid_auto/document.md"
            self.assertEqual(
                cleaned.read_text(encoding="utf-8"),
                "# Body\n\n![](images/used.jpg)\n",
            )
            self.assertEqual(
                (output / "document/hybrid_auto/images/used.jpg").read_bytes(),
                b"used",
            )
            self.assertFalse(
                (output / "document/hybrid_auto/images/unused.jpg").exists()
            )
            self.assertFalse(
                (output / "document/hybrid_auto/document_origin.pdf").exists()
            )
            self.assertEqual(markdown.read_text(encoding="utf-8"), original)
            self.assertEqual(summary.markdown_files, 1)
            self.assertEqual(summary.copied_assets, 1)
            self.assertEqual(summary.missing_assets, 0)
            self.assertIsNone(summary.missing_asset_report)
            self.assertFalse((output / "missing_render_assets.json").exists())

    def test_missing_render_dependency_is_preserved_and_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            source.mkdir()
            (source / "document.md").write_text(
                "![](images/missing.jpg)\n",
                encoding="utf-8",
            )
            output = root / "md_cleaned"

            summary = export_cleaned_tree(source, output)

            self.assertEqual(
                (output / "document.md").read_text(encoding="utf-8"),
                "![](images/missing.jpg)\n",
            )
            self.assertEqual(summary.copied_assets, 0)
            self.assertEqual(summary.missing_assets, 1)
            report_path = output / "missing_render_assets.json"
            self.assertEqual(summary.missing_asset_report, report_path)
            self.assertEqual(
                json.loads(report_path.read_text(encoding="utf-8")),
                {
                    "missing_assets": [
                        {
                            "markdown": "document.md",
                            "reference": "images/missing.jpg",
                            "resolved_path": str(source / "images/missing.jpg"),
                        }
                    ]
                },
            )

    def test_report_name_asset_does_not_fail_without_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            source.mkdir()
            (source / "document.md").write_text(
                "![](missing_render_assets.json)\n",
                encoding="utf-8",
            )
            (source / "missing_render_assets.json").write_bytes(b"asset")
            output = root / "md_cleaned"

            summary = export_cleaned_tree(source, output)

            self.assertEqual(summary.missing_assets, 0)
            self.assertIsNone(summary.missing_asset_report)
            self.assertEqual(
                (output / "missing_render_assets.json").read_bytes(),
                b"asset",
            )

    def test_report_uses_an_available_name_when_default_is_occupied(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            source.mkdir()
            (source / "document.md").write_text(
                "![](missing_render_assets.json)\n"
                "![](images/missing.jpg)\n",
                encoding="utf-8",
            )
            (source / "missing_render_assets.json").write_bytes(b"asset")
            output = root / "md_cleaned"

            summary = export_cleaned_tree(source, output)

            report_path = output / "missing_render_assets_1.json"
            self.assertEqual(summary.missing_assets, 1)
            self.assertEqual(summary.missing_asset_report, report_path)
            self.assertEqual(
                (output / "missing_render_assets.json").read_bytes(),
                b"asset",
            )
            self.assertEqual(
                json.loads(report_path.read_text(encoding="utf-8"))[
                    "missing_assets"
                ][0]["reference"],
                "images/missing.jpg",
            )

    def test_resume_reprocesses_a_missing_dependency_that_appears(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            source.mkdir()
            (source / "document.md").write_text(
                "![](images/appeared.jpg)\n",
                encoding="utf-8",
            )
            output = root / "md_cleaned"

            with patch(
                "data_process.markdown_cleaner.workflow._prune_staging",
                side_effect=RuntimeError("interrupted"),
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    export_cleaned_tree(source, output)

            images = source / "images"
            images.mkdir()
            (images / "appeared.jpg").write_bytes(b"appeared")

            with patch(
                "data_process.markdown_cleaner.workflow.clean_markdown",
                wraps=clean_markdown,
            ) as resumed_clean:
                summary = export_cleaned_tree(source, output, resume=True)

            self.assertEqual(resumed_clean.call_count, 1)
            self.assertEqual(summary.missing_assets, 0)
            self.assertIsNone(summary.missing_asset_report)
            self.assertEqual(
                (output / "images/appeared.jpg").read_bytes(),
                b"appeared",
            )
            self.assertFalse((output / "missing_render_assets.json").exists())

    def test_preserves_the_referenced_path_for_an_internal_asset_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            images = source / "document/images"
            images.mkdir(parents=True)
            (images / "actual.jpg").write_bytes(b"image")
            (images / "alias.jpg").symlink_to("actual.jpg")
            (source / "document/document.md").write_text(
                "![](images/alias.jpg)\n",
                encoding="utf-8",
            )
            output = root / "md_cleaned"

            export_cleaned_tree(source, output)

            exported = output / "document/images/alias.jpg"
            self.assertTrue(exported.is_file())
            self.assertFalse(exported.is_symlink())
            self.assertEqual(exported.read_bytes(), b"image")

    def test_existing_output_requires_explicit_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            source.mkdir()
            (source / "document.md").write_text("Body.\n", encoding="utf-8")
            output = root / "md_cleaned"
            output.mkdir()

            with self.assertRaises(FileExistsError):
                export_cleaned_tree(source, output)

    def test_overwrite_replaces_existing_output_after_success(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            source.mkdir()
            (source / "document.md").write_text("New body.\n", encoding="utf-8")
            output = root / "md_cleaned"
            output.mkdir()
            (output / "stale.txt").write_text("stale", encoding="utf-8")

            export_cleaned_tree(source, output, overwrite=True)

            self.assertEqual(
                (output / "document.md").read_text(encoding="utf-8"),
                "New body.\n",
            )
            self.assertFalse((output / "stale.txt").exists())

    def test_resumes_completed_markdown_after_interruption(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            source.mkdir()
            (source / "a.md").write_text("First.\n", encoding="utf-8")
            (source / "b.md").write_text("Second.\n", encoding="utf-8")
            output = root / "md_cleaned"
            call_count = 0

            def interrupt_second_file(markdown: str):
                nonlocal call_count
                call_count += 1
                if call_count == 2:
                    raise RuntimeError("interrupted")
                return clean_markdown(markdown)

            with patch(
                "data_process.markdown_cleaner.workflow.clean_markdown",
                side_effect=interrupt_second_file,
            ):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    export_cleaned_tree(source, output)

            self.assertFalse(output.exists())
            self.assertTrue((root / ".md_cleaned.in-progress/a.md").is_file())
            self.assertTrue((root / ".md_cleaned.checkpoint.json").is_file())

            with patch(
                "data_process.markdown_cleaner.workflow.clean_markdown",
                wraps=clean_markdown,
            ) as resumed_clean:
                summary = export_cleaned_tree(source, output, resume=True)

            self.assertEqual(resumed_clean.call_count, 1)
            self.assertEqual(summary.markdown_files, 2)
            self.assertEqual((output / "a.md").read_text(), "First.\n")
            self.assertEqual((output / "b.md").read_text(), "Second.\n")
            self.assertFalse((root / ".md_cleaned.checkpoint.json").exists())

    def test_resume_skips_assets_already_copied_before_interruption(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            images = source / "images"
            images.mkdir(parents=True)
            (images / "a.jpg").write_bytes(b"first")
            (images / "b.jpg").write_bytes(b"second")
            (source / "document.md").write_text(
                "![](images/a.jpg)\n![](images/b.jpg)\n",
                encoding="utf-8",
            )
            output = root / "md_cleaned"
            copy_count = 0
            real_copy = shutil.copy2

            def interrupt_second_copy(source_path, destination_path):
                nonlocal copy_count
                copy_count += 1
                if copy_count == 2:
                    raise RuntimeError("copy interrupted")
                return real_copy(source_path, destination_path)

            with patch(
                "data_process.markdown_cleaner.workflow.shutil.copy2",
                side_effect=interrupt_second_copy,
            ):
                with self.assertRaisesRegex(RuntimeError, "copy interrupted"):
                    export_cleaned_tree(source, output)

            with patch(
                "data_process.markdown_cleaner.workflow.shutil.copy2",
                wraps=real_copy,
            ) as resumed_copy:
                export_cleaned_tree(source, output, resume=True)

            self.assertEqual(resumed_copy.call_count, 1)
            self.assertEqual((output / "images/a.jpg").read_bytes(), b"first")
            self.assertEqual((output / "images/b.jpg").read_bytes(), b"second")

    def test_remaps_absolute_internal_and_external_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            document_dir = source / "document/hybrid_auto"
            images = document_dir / "images"
            images.mkdir(parents=True)
            internal_image = images / "internal image.jpg"
            internal_image.write_bytes(b"internal")
            external_image = root / "external image.jpg"
            external_image.write_bytes(b"external")
            external_attachment = root / "external manual.pdf"
            external_attachment.write_bytes(b"attachment")
            markdown = document_dir / "document.md"
            original = (
                f"![](<{internal_image}>)\n"
                f"![](<{external_image}>)\n"
                f"[manual](<{external_attachment}>)\n"
            )
            markdown.write_text(original, encoding="utf-8")
            output = root / "md_cleaned"

            summary = export_cleaned_tree(source, output)

            cleaned = (
                output / "document/hybrid_auto/document.md"
            ).read_text(encoding="utf-8")
            self.assertIn("![](<images/internal%20image.jpg>)", cleaned)
            self.assertIn("../../_external_assets/", cleaned)
            self.assertIn(f"[manual](<{external_attachment}>)", cleaned)
            self.assertEqual(
                (
                    output
                    / "document/hybrid_auto/images/internal image.jpg"
                ).read_bytes(),
                b"internal",
            )
            external_files = list(
                (output / "_external_assets").rglob("external image.jpg")
            )
            self.assertEqual(len(external_files), 1)
            self.assertEqual(external_files[0].read_bytes(), b"external")
            self.assertFalse(
                any(
                    (output / "_external_assets").rglob("external manual.pdf")
                )
            )
            self.assertEqual(markdown.read_text(encoding="utf-8"), original)
            self.assertEqual(summary.copied_assets, 2)

    def test_resume_preserves_absolute_asset_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            source.mkdir()
            external_image = root / "external.jpg"
            external_image.write_bytes(b"external")
            (source / "document.md").write_text(
                f"![](<{external_image}>)\n",
                encoding="utf-8",
            )
            output = root / "md_cleaned"

            with patch(
                "data_process.markdown_cleaner.workflow.shutil.copy2",
                side_effect=RuntimeError("copy interrupted"),
            ):
                with self.assertRaisesRegex(RuntimeError, "copy interrupted"):
                    export_cleaned_tree(source, output)

            with patch(
                "data_process.markdown_cleaner.workflow.clean_markdown",
                wraps=clean_markdown,
            ) as resumed_clean:
                export_cleaned_tree(source, output, resume=True)

            self.assertEqual(resumed_clean.call_count, 0)
            exported_images = list(
                (output / "_external_assets").rglob("external.jpg")
            )
            self.assertEqual(len(exported_images), 1)
            self.assertEqual(exported_images[0].read_bytes(), b"external")

    def test_remaps_existing_relative_dependency_outside_input(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "md"
            source.mkdir()
            shared_image = root / "shared.jpg"
            shared_image.write_bytes(b"shared")
            (source / "document.md").write_text(
                "![](../shared.jpg)\n",
                encoding="utf-8",
            )
            output = root / "md_cleaned"

            export_cleaned_tree(source, output)

            cleaned = (output / "document.md").read_text(encoding="utf-8")
            self.assertNotIn("../shared.jpg", cleaned)
            self.assertIn("_external_assets/", cleaned)
            exported_images = list(
                (output / "_external_assets").rglob("shared.jpg")
            )
            self.assertEqual(len(exported_images), 1)
            self.assertEqual(exported_images[0].read_bytes(), b"shared")


if __name__ == "__main__":
    unittest.main()
