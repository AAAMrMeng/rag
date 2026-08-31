"""Downloads for direct PDF URLs."""

import argparse
import time
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlsplit

from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from urllib3.exceptions import ReadTimeoutError

from .browser import close_child_window
from .models import DEFAULT_DOWNLOAD_TIMEOUT, Cache
from .storage import (
    local_pdf_matches,
    new_local_pdf_matches,
    pdf_document_key,
    pdf_filename,
    record_cache_status,
)

def wait_for_download(
    download_dir: Path,
    expected_name: str,
    document_key: str | None,
    before: set[Path],
    timeout: int,
    error_probe: Callable[[], str | None] | None = None,
) -> Path | None:
    started = time.monotonic()
    deadline = started + timeout
    next_progress_report = 30.0
    last_sizes: dict[Path, int] = {}
    stable_counts: dict[Path, int] = {}
    while time.monotonic() < deadline:
        candidates = new_local_pdf_matches(
            download_dir, expected_name, document_key, before
        )
        for path in candidates:
            try:
                size = path.stat().st_size
            except OSError:
                continue
            stable_counts[path] = (
                stable_counts.get(path, 0) + 1 if last_sizes.get(path) == size else 0
            )
            last_sizes[path] = size
            if size > 0 and stable_counts[path] >= 2:
                return path
        if error_probe:
            error = error_probe()
            if error:
                raise RuntimeError(error)
        elapsed = time.monotonic() - started
        if elapsed >= next_progress_report:
            partials = [
                path
                for path in download_dir.iterdir()
                if path not in before and path.name.lower().endswith(".crdownload")
            ]
            detail = "，尚未发现临时下载文件"
            for partial in partials:
                try:
                    size_mb = partial.stat().st_size / (1024 * 1024)
                except OSError:
                    continue
                detail = f"，临时文件 {partial.name} 已写入 {size_mb:.1f} MB"
                break
            print(f"  正在等待下载：{int(elapsed)}/{timeout} 秒{detail}")
            next_progress_report += 30.0
        time.sleep(0.5)
    return None


def is_auth_callback_url(url: str) -> bool:
    """识别 docs.qualcomm.com 用来交换授权码的中间回调页。"""
    parts = urlsplit(url)
    return (
        parts.path.rstrip("/").lower().endswith("/contextual/auth")
        and "code" in parse_qs(parts.query)
    )


def is_login_url(url: str) -> bool:
    """识别真正需要用户完成登录的页面，排除 OAuth 回调。"""
    if is_auth_callback_url(url):
        return False
    parts = urlsplit(url)
    host = parts.netloc.lower()
    path_segments = {segment for segment in parts.path.lower().split("/") if segment}
    return (
        host == "account.qualcomm.com"
        or host.endswith(".account.qualcomm.com")
        or host == "myid.qualcomm.com"
        or host.endswith(".myid.qualcomm.com")
        or bool(path_segments & {"oauth2", "login", "signin", "sso", "auth"})
    )


def download_page_error(driver: webdriver.Chrome) -> str | None:
    """识别没有产生下载、而是导航到错误页面的情况。"""
    current_url = driver.current_url
    path = urlsplit(current_url).path.rstrip("/").lower()
    if path.endswith("/403"):
        return f"PDF 文件不存在或服务端未提供下载（HTTP 403）：{current_url}"
    if path.endswith("/404"):
        return f"文档不存在或已撤回（404）：{current_url}"

    if is_login_url(current_url):
        return f"下载请求被重定向到登录页面，Cookie 可能已失效：{current_url}"
    return None


def download_pdf(
    driver: webdriver.Chrome,
    url: str,
    download_dir: Path,
    cache: Cache,
    cache_file: Path,
    download_timeout: int = DEFAULT_DOWNLOAD_TIMEOUT,
) -> bool:
    expected = download_dir / pdf_filename(url)
    document_key = pdf_document_key(url)
    existing_matches = local_pdf_matches(download_dir, expected.name, document_key)
    if existing_matches:
        record_cache_status(cache, cache_file, "downloaded", url)
        print(f"  已存在：{existing_matches[0].name}")
        return False

    original_window = driver.current_window_handle
    before = set(download_dir.iterdir())
    download_window: str | None = None
    try:
        driver.switch_to.new_window("tab")
        download_window = driver.current_window_handle
        driver.get(url)
        downloaded_file = wait_for_download(
            download_dir,
            expected.name,
            document_key,
            before,
            download_timeout,
            error_probe=lambda: download_page_error(driver),
        )
        if downloaded_file is None:
            print(
                f"  下载超时：{url}"
                f"\n  浏览器停留地址：{driver.current_url}"
            )
            return False
        record_cache_status(cache, cache_file, "downloaded", url)
        print(f"  下载完成：{downloaded_file.name}")
        return True
    except RuntimeError as exc:
        print(f"  下载失败：{exc}")
        return False
    except (WebDriverException, ReadTimeoutError) as exc:
        message = getattr(exc, "msg", str(exc))
        print(f"  下载失败：{url}（{message}）")
        return False
    finally:
        close_child_window(driver, download_window, original_window)


def download_urls(
    driver: webdriver.Chrome,
    urls: list[str],
    args: argparse.Namespace,
    cache: Cache,
) -> int:
    downloaded = 0
    for index, url in enumerate(urls, 1):
        print(f"[{index}/{len(urls)}] {url}")
        if download_pdf(
            driver,
            url,
            args.download_dir,
            cache,
            args.cache_file,
            args.download_timeout,
        ):
            downloaded += 1
        if index < len(urls):
            time.sleep(args.download_delay)
    return downloaded

