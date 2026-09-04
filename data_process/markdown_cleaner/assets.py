"""Discovery and rewriting of local Markdown rendering dependencies."""

import re
from dataclasses import dataclass
from html import unescape
from typing import Callable, Iterable
from urllib.parse import quote, unquote, urlsplit, urlunsplit


REFERENCE_DEFINITION = re.compile(
    r"^\s*\[(?P<label>[^\]]+)\]:\s*"
    r"(?:<(?P<angle>[^>]+)>|(?P<plain>\S+))",
    re.MULTILINE,
)
IMAGE_REFERENCE = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\[(?P<label>[^\]]*)\]"
)
IMAGE_SHORTCUT_REFERENCE = re.compile(
    r"!\[(?P<label>[^\]]+)\](?!\s*(?:\(|\[))"
)
HTML_RENDER_TAG_NAMES = (
    "img|source|video|audio|object|embed|iframe|script|link"
)
HTML_RENDER_TAG_START = re.compile(
    rf"<(?P<tag>{HTML_RENDER_TAG_NAMES})(?=[\s/>])",
    re.IGNORECASE,
)
HTML_ATTRIBUTE = re.compile(
    r"(?<!\S)(?P<name>[A-Za-z_:][A-Za-z0-9_.:-]*)\s*=\s*"
    r'(?:"(?P<double>[^"]*)"|\'(?P<single>[^\']*)\'|'
    r"(?P<plain>[^\s>]+))",
    re.IGNORECASE,
)
FENCE_PATTERN = re.compile(r"^\s{0,3}(?P<fence>`{3,}|~{3,})")
INLINE_CODE = re.compile(r"(`+).*?\1")
MARKDOWN_ESCAPE = re.compile(r"\\([!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~])")

HTML_RENDER_ATTRIBUTES = {
    "img": frozenset({"src", "srcset"}),
    "source": frozenset({"src", "srcset"}),
    "video": frozenset({"src", "poster"}),
    "audio": frozenset({"src"}),
    "object": frozenset({"data"}),
    "embed": frozenset({"src"}),
    "iframe": frozenset({"src"}),
    "script": frozenset({"src"}),
    "link": frozenset({"href"}),
}


@dataclass(frozen=True)
class _Reference:
    start: int
    end: int
    value: str


@dataclass(frozen=True)
class _HtmlTag:
    start: int
    name: str
    text: str


def _masked_text(value: str) -> str:
    return "".join("\n" if character == "\n" else " " for character in value)


def _without_code(markdown: str) -> str:
    """Mask code while preserving offsets into the original Markdown."""
    output = []
    fence_character = ""
    fence_length = 0
    in_fence = False
    for line in markdown.splitlines(keepends=True):
        match = FENCE_PATTERN.match(line)
        if not in_fence:
            if match:
                marker = match.group("fence")
                fence_character = marker[0]
                fence_length = len(marker)
                in_fence = True
                output.append(_masked_text(line))
            else:
                output.append(line)
            continue
        output.append(_masked_text(line))
        stripped = line.lstrip()
        if stripped.startswith(fence_character * fence_length):
            suffix = stripped[fence_length:].strip()
            if not suffix or set(suffix) == {fence_character}:
                in_fence = False
                fence_character = ""
                fence_length = 0
    searchable = "".join(output)
    return INLINE_CODE.sub(lambda match: _masked_text(match.group(0)), searchable)


def _local_path(reference: str) -> str | None:
    value = unescape(reference).strip().strip('"\'')
    value = MARKDOWN_ESCAPE.sub(r"\1", value)
    if not value or value.startswith("#"):
        return None
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc:
        return None
    path = unquote(parsed.path)
    return path or None


def _match_value(match: re.Match[str]) -> tuple[int, int, str]:
    for group_name in ("angle", "double", "single", "plain"):
        value = match.groupdict().get(group_name)
        if value is not None:
            start, end = match.span(group_name)
            return start, end, value
    raise ValueError("Reference match does not contain a supported target")


def _is_escaped(text: str, index: int) -> bool:
    backslashes = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


def _closing_square_bracket(text: str, opening: int) -> int | None:
    depth = 1
    for index in range(opening + 1, len(text)):
        if _is_escaped(text, index):
            continue
        if text[index] == "[":
            depth += 1
        elif text[index] == "]":
            depth -= 1
            if depth == 0:
                return index
    return None


def _closing_destination_parenthesis(text: str, start: int) -> int | None:
    quote_character = ""
    for index in range(start, len(text)):
        if _is_escaped(text, index):
            continue
        character = text[index]
        if quote_character:
            if character == quote_character:
                quote_character = ""
            continue
        if character in {'"', "'"}:
            quote_character = character
        elif character == ")":
            return index
        elif character == "\n" and "\n" in text[start:index]:
            return None
    return None


def _markdown_image_references(searchable: str) -> Iterable[_Reference]:
    cursor = 0
    while True:
        marker = searchable.find("![", cursor)
        if marker < 0:
            return
        cursor = marker + 2
        if _is_escaped(searchable, marker):
            continue
        alt_end = _closing_square_bracket(searchable, marker + 1)
        if alt_end is None or alt_end + 1 >= len(searchable):
            continue
        if searchable[alt_end + 1] != "(":
            continue

        destination_start = alt_end + 2
        while (
            destination_start < len(searchable)
            and searchable[destination_start] in " \t\n"
        ):
            destination_start += 1
        if destination_start >= len(searchable):
            continue

        if searchable[destination_start] == "<":
            target_start = destination_start + 1
            target_end = target_start
            while target_end < len(searchable):
                if (
                    searchable[target_end] == ">"
                    and not _is_escaped(searchable, target_end)
                ):
                    break
                target_end += 1
            if target_end >= len(searchable):
                continue
            closing = _closing_destination_parenthesis(
                searchable,
                target_end + 1,
            )
            if closing is None:
                continue
            yield _Reference(
                target_start,
                target_end,
                searchable[target_start:target_end],
            )
            cursor = closing + 1
            continue

        target_start = destination_start
        target_end = target_start
        nested_parentheses = 0
        closing = None
        while target_end < len(searchable):
            character = searchable[target_end]
            if _is_escaped(searchable, target_end):
                target_end += 1
                continue
            if character == "(":
                nested_parentheses += 1
            elif character == ")":
                if nested_parentheses == 0:
                    closing = target_end
                    break
                nested_parentheses -= 1
            elif character in " \t\n" and nested_parentheses == 0:
                closing = _closing_destination_parenthesis(
                    searchable,
                    target_end,
                )
                break
            target_end += 1
        if closing is None:
            continue
        yield _Reference(
            target_start,
            target_end,
            searchable[target_start:target_end],
        )
        cursor = closing + 1


def _srcset_references(value: str, offset: int) -> Iterable[_Reference]:
    cursor = 0
    while cursor < len(value):
        while cursor < len(value) and value[cursor] in " \t\n,":
            cursor += 1
        if cursor >= len(value):
            return
        target_start = cursor
        while cursor < len(value) and not value[cursor].isspace():
            cursor += 1
        target_end = cursor
        while target_end > target_start and value[target_end - 1] == ",":
            target_end -= 1
        if target_end > target_start:
            yield _Reference(
                offset + target_start,
                offset + target_end,
                value[target_start:target_end],
            )
        if target_end < cursor:
            continue
        while cursor < len(value) and value[cursor] != ",":
            cursor += 1


def _html_render_tags(searchable: str) -> Iterable[_HtmlTag]:
    cursor = 0
    while True:
        match = HTML_RENDER_TAG_START.search(searchable, cursor)
        if match is None:
            return

        quote_character = ""
        tag_end = match.end()
        while tag_end < len(searchable):
            character = searchable[tag_end]
            if quote_character:
                if character == quote_character:
                    quote_character = ""
            elif character in {'"', "'"}:
                quote_character = character
            elif character == ">":
                tag_end += 1
                yield _HtmlTag(
                    start=match.start(),
                    name=match.group("tag").casefold(),
                    text=searchable[match.start() : tag_end],
                )
                cursor = tag_end
                break
            tag_end += 1
        else:
            return


def _html_references(searchable: str) -> Iterable[_Reference]:
    for html_tag in _html_render_tags(searchable):
        attribute_matches = list(HTML_ATTRIBUTE.finditer(html_tag.text))
        attributes = {
            match.group("name").casefold(): _match_value(match)[2]
            for match in attribute_matches
        }
        if html_tag.name == "link" and "stylesheet" not in attributes.get(
            "rel", ""
        ).casefold().split():
            continue
        allowed_attributes = HTML_RENDER_ATTRIBUTES[html_tag.name]
        for attribute_match in attribute_matches:
            name = attribute_match.group("name").casefold()
            if name not in allowed_attributes:
                continue
            start, _, value = _match_value(attribute_match)
            if name != "srcset":
                yield _Reference(
                    html_tag.start + start,
                    html_tag.start + start + len(value),
                    value,
                )
                continue
            yield from _srcset_references(
                value,
                html_tag.start + start,
            )


def _render_references(markdown: str) -> list[_Reference]:
    searchable = _without_code(markdown)
    references = []
    references.extend(_markdown_image_references(searchable))

    image_labels = {
        (match.group("label") or match.group("alt")).strip().casefold()
        for match in IMAGE_REFERENCE.finditer(searchable)
    }
    image_labels.update(
        match.group("label").strip().casefold()
        for match in IMAGE_SHORTCUT_REFERENCE.finditer(searchable)
    )
    for match in REFERENCE_DEFINITION.finditer(searchable):
        if match.group("label").strip().casefold() not in image_labels:
            continue
        start, end, value = _match_value(match)
        references.append(_Reference(start, end, value))

    references.extend(_html_references(searchable))
    return references


def _remapped_reference(reference: str, replacement_path: str) -> str:
    parsed = urlsplit(unescape(reference).strip().strip('"\''))
    encoded_path = quote(replacement_path, safe="/-._~")
    return urlunsplit(("", "", encoded_path, parsed.query, parsed.fragment))


def rewrite_local_render_references(
    markdown: str,
    mapper: Callable[[str], str | None],
) -> str:
    """Collect local rendering dependencies and rewrite those requiring it."""
    replacements = []
    for reference in _render_references(markdown):
        local_path = _local_path(reference.value)
        if local_path is None:
            continue
        replacement = mapper(local_path)
        if replacement is not None:
            replacements.append(
                (
                    reference.start,
                    reference.end,
                    _remapped_reference(reference.value, replacement),
                )
            )

    output = markdown
    last_start = len(markdown)
    for start, end, replacement in sorted(replacements, reverse=True):
        if end > last_start:
            continue
        output = output[:start] + replacement + output[end:]
        last_start = start
    return output
