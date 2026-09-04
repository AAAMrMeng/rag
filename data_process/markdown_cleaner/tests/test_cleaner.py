"""Unit tests for conservative Markdown cleanup."""

import unittest
from pathlib import Path

from data_process.markdown_cleaner.assets import (
    rewrite_local_render_references,
)
from data_process.markdown_cleaner.cleaner import clean_markdown


class CleanerTests(unittest.TestCase):
    def test_removes_boilerplate_and_legal_suffix_but_preserves_code(self) -> None:
        source = """Qualcomm Technologies, Inc.

# Useful title

Confidential – Qualcomm Technologies, Inc. – May Contain Trade Secrets

Technical body.

```text
Page 1
# LEGAL INFORMATION
```

# LEGAL INFORMATION

Your access to and use of this material is subject to terms.
"""

        result = clean_markdown(source)

        self.assertEqual(
            result.text,
            "# Useful title\n\nTechnical body.\n\n"
            "```text\nPage 1\n# LEGAL INFORMATION\n```\n",
        )
        self.assertTrue(result.removed_legal_suffix)
        self.assertNotIn("Confidential", result.text)

    def test_preserves_bare_numbers_and_removes_explicit_page_numbers(self) -> None:
        source = """First page text.

1

Second page text.

2

Third page text.

3

Page 4

5/10
"""

        result = clean_markdown(source)

        self.assertEqual(
            result.text,
            "First page text.\n\n1\n\nSecond page text.\n\n2\n\n"
            "Third page text.\n\n3\n",
        )

    def test_removes_only_strong_bare_page_number_sequences(self) -> None:
        page_sections = []
        for page_number in range(7, 12):
            body = "\n".join(
                f"Page {page_number} body line {line_number}."
                for line_number in range(1, 8)
            )
            page_sections.append(f"{body}\n\n{page_number}")
        source = "\n\n".join(page_sections) + "\n"

        result = clean_markdown(source)

        for page_number in range(7, 12):
            self.assertNotIn(f"\n{page_number}\n", result.text)
            self.assertIn(f"Page {page_number} body line 1.", result.text)

    def test_preserves_tightly_grouped_ascending_bare_numbers(self) -> None:
        source = "\n\n".join(
            f"Section {number}.\n\n{number}" for number in range(1, 7)
        )

        result = clean_markdown(source)

        for number in range(1, 7):
            self.assertIn(f"\n{number}\n", f"\n{result.text}")

    def test_preserves_invisible_characters_in_protected_regions(self) -> None:
        source = (
            "\ufeff---\n"
            'key: "a\u00a0b\u200bc\u2060d\ufeff"\n'
            "---\n\n"
            "outside\u00a0text\u200b\u2060\ufeff\n\n"
            "```text\n"
            "code\u00a0text\u200b\u2060\ufeff\n"
            "```\n"
        )

        result = clean_markdown(source)

        self.assertEqual(
            result.text,
            "---\n"
            'key: "a\u00a0b\u200bc\u2060d\ufeff"\n'
            "---\n\n"
            "outside text\n\n"
            "```text\n"
            "code\u00a0text\u200b\u2060\ufeff\n"
            "```\n",
        )

    def test_only_removes_repeated_document_control_lines_after_first(self) -> None:
        source = """80-12345-1 Rev. AA

Body one.

80-12345-1 Rev. AA

Body two.

80-12345-1 Rev. AA
"""

        result = clean_markdown(source)

        self.assertEqual(result.text.count("80-12345-1 Rev. AA"), 1)
        self.assertIn("Body one.", result.text)
        self.assertIn("Body two.", result.text)

    def test_removes_combined_document_control_and_confidential_footer(self) -> None:
        source = (
            "Body.\n\n"
            "80-12345-1 Rev. AA Confidential – Qualcomm Technologies, Inc.\n"
        )

        result = clean_markdown(source)

        self.assertEqual(result.text, "Body.\n")

    def test_removes_standalone_legal_footer_lines(self) -> None:
        source = (
            "Technical body.\n\n"
            "MAY CONTAIN U.S. AND INTERNATIONAL EXPORT CONTROLLED "
            "INFORMATION\n\n"
            "All Rights Reserved.\n"
        )

        result = clean_markdown(source)

        self.assertEqual(result.text, "Technical body.\n")

    def test_keeps_technical_html_comments(self) -> None:
        source = "<!-- Number of devices currently supported: 8. -->\n"

        self.assertEqual(clean_markdown(source).text, source)

    def test_collects_render_dependencies_without_treating_links_as_files(self) -> None:
        source = """![](images/a.jpg)
[documentation](missing.pdf)
<img src="images/b.png">
<img srcset="images/c.png 1x, images/d.png 2x">
<video src="media/movie.mp4" poster="images/poster.jpg"></video>
<link rel="canonical" href="ignored.html">
<link rel="stylesheet" href="styles/main.css">
![logo][]
[logo]: images/logo.png
`![example](not-an-asset.png)`
```md
![](not-an-asset-either.png)
```
"""
        references = []

        rewrite_local_render_references(
            source,
            lambda path: references.append(path),
        )

        self.assertEqual(
            set(references),
            {
                "images/a.jpg",
                "images/b.png",
                "images/c.png",
                "images/d.png",
                "images/poster.jpg",
                "images/logo.png",
                "media/movie.mp4",
                "styles/main.css",
            },
        )

    def test_rewrites_only_render_dependencies_outside_code(self) -> None:
        source = """![](</absolute path/image.png>)
[manual](/absolute/manual.pdf?download=1#page-2)
![used][used]
[used]: </absolute/reference.png>
[reference]: </absolute/reference.pdf>
<a href="/absolute/attachment.zip">attachment</a>
<img src="/absolute/image.jpg">
<object data="/absolute/embedded.pdf"></object>
<img srcset="data:image/png;base64,AAAA 1x, /absolute/srcset.png 2x">
<link rel="canonical" href="/absolute/canonical.html">
<link rel="stylesheet" href="/absolute/styles.css">
`![](/absolute/inline-code.png)`
```md
![](/absolute/fenced-code.png)
```
"""

        rewritten = rewrite_local_render_references(
            source,
            lambda path: f"mapped/{Path(path).name}",
        )

        self.assertIn("![](<mapped/image.png>)", rewritten)
        self.assertIn(
            "[manual](/absolute/manual.pdf?download=1#page-2)",
            rewritten,
        )
        self.assertIn("[used]: <mapped/reference.png>", rewritten)
        self.assertIn("[reference]: </absolute/reference.pdf>", rewritten)
        self.assertIn('href="/absolute/attachment.zip"', rewritten)
        self.assertIn('src="mapped/image.jpg"', rewritten)
        self.assertIn('data="mapped/embedded.pdf"', rewritten)
        self.assertIn(
            'srcset="data:image/png;base64,AAAA 1x, mapped/srcset.png 2x"',
            rewritten,
        )
        self.assertIn('rel="canonical" href="/absolute/canonical.html"', rewritten)
        self.assertIn('rel="stylesheet" href="mapped/styles.css"', rewritten)
        self.assertIn("`![](/absolute/inline-code.png)`", rewritten)
        self.assertIn("![](/absolute/fenced-code.png)", rewritten)

    def test_parses_balanced_and_escaped_parentheses_in_image_paths(self) -> None:
        references = []
        source = "![](images/a(1).png)\n![](images/b\\(2\\).png)\n"

        rewrite_local_render_references(
            source,
            lambda path: references.append(path),
        )

        self.assertEqual(references, ["images/a(1).png", "images/b(2).png"])

    def test_matches_complete_html_attribute_names(self) -> None:
        references = []
        source = """<img data-src="lazy.png" ns:src="namespaced.png" src="real.png">
<link data-rel="stylesheet" data-href="fake.css">
<link rel="stylesheet" href="real.css">
"""

        rewrite_local_render_references(
            source,
            lambda path: references.append(path),
        )

        self.assertEqual(references, ["real.png", "real.css"])

    def test_parses_greater_than_characters_inside_html_attributes(self) -> None:
        references = []
        source = """<img alt="comparison > baseline" src="images/real.png">
<video title='first > second' poster="images/poster.jpg"></video>
"""

        rewrite_local_render_references(
            source,
            lambda path: references.append(path),
        )

        self.assertEqual(references, ["images/real.png", "images/poster.jpg"])


if __name__ == "__main__":
    unittest.main()
