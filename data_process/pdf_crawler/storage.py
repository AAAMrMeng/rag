"""Persistent cache and local PDF identity helpers."""

import json
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote, urlsplit

from .models import Cache, CacheStatusField, ViewerDocument


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def pdf_filename(url: str) -> str:
    return Path(unquote(urlsplit(url).path)).name


def pdf_document_id(url: str) -> str | None:
    parts = [unquote(part) for part in urlsplit(url).path.split("/") if part]
    if len(parts) >= 3 and parts[-3].lower() == "doc":
        return parts[-2]
    return None


def pdf_document_key(url: str) -> str | None:
    """Extract document ID plus REV version, or the document ID if unversioned."""
    document_id = pdf_document_id(url)
    if document_id is None:
        return None

    stem = Path(pdf_filename(url)).stem
    revision_prefix = f"{document_id}_REV_"
    if not stem.lower().startswith(revision_prefix.lower()):
        return document_id
    revision = stem[len(revision_prefix) :].split("_", 1)[0]
    return f"{revision_prefix}{revision}" if revision else document_id


def is_pdf_url(url: str) -> bool:
    return urlsplit(url).path.lower().endswith(".pdf")


def is_valid_pdf(path: Path) -> bool:
    try:
        with path.open("rb") as file:
            return file.read(5) == b"%PDF-"
    except OSError:
        return False


def local_pdf_matches(
    download_dir: Path,
    expected_name: str,
    document_key: str | None = None,
    candidates: Iterable[Path] | None = None,
) -> list[Path]:
    """Match valid PDFs by filename or document ID plus REV version."""
    expected = Path(expected_name)
    expected_name_lower = expected.name.lower()
    expected_stem_lower = expected.stem.lower()
    document_key_lower = document_key.lower() if document_key else None
    matches: list[Path] = []
    for path in candidates if candidates is not None else download_dir.iterdir():
        if path.suffix.lower() != expected.suffix.lower():
            continue
        path_name_lower = path.name.lower()
        path_stem_lower = path.stem.lower()
        if path_name_lower == expected_name_lower:
            numbered_copy = True
        elif path_stem_lower.startswith(expected_stem_lower):
            extra = path.stem[len(expected.stem) :]
            numbered_copy = (
                extra.startswith(" (")
                and extra.endswith(")")
                and extra[2:-1].isdigit()
            )
        else:
            numbered_copy = False
        same_document = bool(
            document_key_lower
            and (
                path_stem_lower == document_key_lower
                or path_stem_lower.startswith(f"{document_key_lower}_")
            )
        )
        if (numbered_copy or same_document) and path.is_file() and is_valid_pdf(path):
            matches.append(path)
    return sorted(matches, key=lambda path: path.name.lower())


def new_local_pdf_matches(
    download_dir: Path,
    expected_name: str,
    document_key: str | None,
    before: set[Path],
) -> list[Path]:
    return [
        path
        for path in local_pdf_matches(
            download_dir,
            expected_name,
            document_key,
        )
        if path not in before
    ]


def load_cache(cache_file: Path, download_dir: Path) -> Cache:
    cache: Any = {}
    if cache_file.is_file():
        try:
            cache = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"缓存文件不可用，原文件未修改：{exc}") from exc

    if isinstance(cache, list):
        urls = cache
        viewer_documents: list[ViewerDocument] = []
        raw_viewer_skipped: Any = []
    elif isinstance(cache, dict):
        urls = cache.get("urls", [])
        raw_viewer_documents = cache.get("viewer_documents", [])
        raw_viewer_skipped = cache.get("viewer_skipped", [])
        if not isinstance(raw_viewer_documents, list):
            raise RuntimeError("缓存字段 viewer_documents 必须是数组")
        if not isinstance(raw_viewer_skipped, list):
            raise RuntimeError("缓存字段 viewer_skipped 必须是数组")
        by_url: dict[str, ViewerDocument] = {}
        for index, item in enumerate(raw_viewer_documents):
            if not (
                isinstance(item, dict)
                and isinstance(item.get("url"), str)
                and item["url"]
                and isinstance(item.get("key"), str)
                and item["key"]
            ):
                raise RuntimeError(
                    f"缓存字段 viewer_documents[{index}] 格式无效"
                )
            by_url[item["url"]] = {"url": item["url"], "key": item["key"]}
        viewer_documents = list(by_url.values())
    else:
        raise RuntimeError("缓存文件顶层必须是对象或兼容的 URL 数组")

    if not isinstance(urls, list):
        raise RuntimeError("缓存字段 urls 必须是数组")
    if any(not isinstance(url, str) or not is_pdf_url(url) for url in urls):
        raise RuntimeError("缓存字段 urls 包含无效的 PDF URL")
    if any(not isinstance(url, str) for url in raw_viewer_skipped):
        raise RuntimeError("缓存字段 viewer_skipped 包含非字符串项目")
    urls = list(dict.fromkeys(urls))
    local_files = tuple(download_dir.iterdir())
    downloaded = {
        url
        for url in urls
        if local_pdf_matches(
            download_dir,
            pdf_filename(url),
            pdf_document_key(url),
            candidates=local_files,
        )
    }
    viewer_downloaded = {
        item["url"]
        for item in viewer_documents
        if local_pdf_matches(
            download_dir,
            f"{item['key']}.pdf",
            item["key"],
            candidates=local_files,
        )
    }
    viewer_urls = {item["url"] for item in viewer_documents}
    viewer_skipped = {
        url
        for url in raw_viewer_skipped
        if isinstance(url, str) and url in viewer_urls
    }
    return {
        "urls": urls,
        "downloaded": downloaded,
        "viewer_documents": viewer_documents,
        "viewer_downloaded": viewer_downloaded,
        "viewer_skipped": viewer_skipped,
    }


def save_cache(cache: Cache, cache_file: Path) -> None:
    data = {
        "urls": list(dict.fromkeys(cache["urls"])),
        "downloaded": sorted(cache["downloaded"]),
        "viewer_documents": cache["viewer_documents"],
        "viewer_downloaded": sorted(cache["viewer_downloaded"]),
        "viewer_skipped": sorted(cache["viewer_skipped"]),
    }
    write_json_atomic(cache_file, data)


def record_cache_status(
    cache: Cache,
    cache_file: Path,
    field: CacheStatusField,
    url: str,
) -> None:
    if url in cache[field]:
        return
    cache[field].add(url)
    save_cache(cache, cache_file)
