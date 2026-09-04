"""Downloads initiated through the Qualcomm document viewer."""

import argparse
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

from selenium import webdriver
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.common.by import By
from urllib3.exceptions import ReadTimeoutError

from .browser import (
    RECOVERABLE_ELEMENT_EXCEPTIONS,
    clear_browser_log,
    close_child_window,
    element_label,
)
from .direct_download import (
    download_page_error,
    is_login_url,
    wait_for_download,
)
from .models import (
    VIEWER_CONTROL_STABILITY,
    VIEWER_DOWNLOAD_SELECTORS,
    VIEWER_EXPORT_OPTION_SELECTOR,
    VIEWER_MENU_TIMEOUT,
    Cache,
    ViewerDocument,
)
from .session import save_cookies
from .storage import (
    local_pdf_matches,
    new_local_pdf_matches,
    record_cache_status,
)

def wait_for_viewer_state(
    driver: webdriver.Chrome,
    download_dir: Path,
    document_key: str,
    before: set[Path],
    wait_time: int,
    control_stability: float = VIEWER_CONTROL_STABILITY,
    disappearance_grace: float = 1.0,
    poll_interval: float = 0.5,
) -> str:
    deadline = time.monotonic() + wait_time
    visible_since: float | None = None
    missing_since: float | None = None
    control_seen = False
    while time.monotonic() < deadline:
        if new_local_pdf_matches(
            download_dir, f"{document_key}.pdf", document_key, before
        ):
            return "downloaded"
        current_url = driver.current_url
        if is_login_url(current_url):
            return "login"
        control_state = driver.execute_script(
            f"""
            const selectors = {json.dumps(VIEWER_DOWNLOAD_SELECTORS)};
            const visible = selectors.some(selector =>
                [...document.querySelectorAll(selector)].some(
                    element => element.getClientRects().length
                )
            );
            return {{
                visible,
                seen: Boolean(window.__qcomViewerDownloadControlSeen)
            }};
            """
        )
        if isinstance(control_state, dict):
            ready = bool(control_state.get("visible"))
            control_seen = control_seen or bool(control_state.get("seen"))
        else:
            # 兼容不支持预注入脚本的旧版浏览器。
            ready = bool(control_state)
        if ready:
            now = time.monotonic()
            control_seen = True
            missing_since = None
            if visible_since is None:
                visible_since = now
            if now - visible_since >= control_stability:
                return "ready"
        else:
            visible_since = None
            if control_seen:
                now = time.monotonic()
                if missing_since is None:
                    missing_since = now
                elif now - missing_since >= disappearance_grace:
                    return "unavailable"
        if urlsplit(current_url).path.rstrip("/").lower().endswith("/404"):
            return "error"
        time.sleep(poll_interval)
    # 下载按钮从未出现，和短暂出现后消失，都表示当前查看器
    # 没有提供可用的 PDF 下载入口。
    return "unavailable"


def wait_for_viewer_content_export_mode(
    driver: webdriver.Chrome,
    timeout: float = 30.0,
    disappearance_grace: float = 1.0,
    poll_interval: float = 0.25,
) -> str:
    """等待正文完成渲染；返回 ready、notebook 或 unavailable。"""
    deadline = time.monotonic() + max(0.0, timeout)
    missing_since: float | None = None
    while True:
        state = driver.execute_script(
            f"""
            const downloadSelectors = {json.dumps(VIEWER_DOWNLOAD_SELECTORS)};
            const notebook = document.querySelector(
                '#notebook, [title="Jupyter Notebook"], [title*="Jupyter Notebook" i]'
            );
            const topic = document.querySelector('#TopicContainer');
            return {{
                notebook: Boolean(notebook),
                downloadVisible: downloadSelectors.some(selector =>
                    [...document.querySelectorAll(selector)].some(
                        element => element.getClientRects().length
                    )
                ),
                contentReady: Boolean(
                    topic &&
                    !topic.classList.contains('processing') &&
                    topic.textContent.trim()
                )
            }};
            """
        )
        if isinstance(state, dict) and state.get("notebook"):
            return "notebook"
        if isinstance(state, dict) and state.get("downloadVisible"):
            missing_since = None
            if state.get("contentReady"):
                return "ready"
        else:
            now = time.monotonic()
            if missing_since is None:
                missing_since = now
            elif now - missing_since >= disappearance_grace:
                return "unavailable"
        if time.monotonic() >= deadline:
            return "unavailable"
        time.sleep(poll_interval)


def start_viewer_download(
    driver: webdriver.Chrome,
    document_key: str | None = None,
    control_timeout: float = 5.0,
    content_timeout: float = 30.0,
) -> str:
    """
    启动查看器导出。返回 download 或 download_all 表示等待浏览器下载，
    notebook 表示页面只提供 Notebook，unavailable 表示
    动态页面中未找到可用的下载控件。
    """
    if document_key:
        content_mode = wait_for_viewer_content_export_mode(
            driver, timeout=content_timeout
        )
        if content_mode != "ready":
            return content_mode
    control_deadline = time.monotonic() + max(0.0, control_timeout)
    while True:
        clicked = False
        for selector in VIEWER_DOWNLOAD_SELECTORS:
            try:
                control = next(
                    (
                        element
                        for element in driver.find_elements(By.CSS_SELECTOR, selector)
                        if element.is_displayed()
                    ),
                    None,
                )
                if control is None:
                    continue
                control_label = element_label(control)
                # 某些文档的主控件本身就是“SAVE AS NOTEBOOK”。必须在
                # 点击前识别，否则点击产生的 PDF 导出 403 会被误报为文件不存在。
                if "notebook" in control_label and "pdf" not in control_label:
                    return "notebook"
                driver.execute_script(
                    "arguments[0].scrollIntoView({block: 'center'});", control
                )
                clear_browser_log(driver)
                control.click()
                clicked = True
                break
            except RECOVERABLE_ELEMENT_EXCEPTIONS:
                continue
        if clicked:
            break
        if time.monotonic() >= control_deadline:
            return "unavailable"
        time.sleep(0.25)

    deadline = time.monotonic() + VIEWER_MENU_TIMEOUT
    while time.monotonic() < deadline:
        try:
            candidates = [
                element
                for element in driver.find_elements(
                    By.CSS_SELECTOR, VIEWER_EXPORT_OPTION_SELECTOR
                )
                if element.is_displayed()
            ]
            # Notebook 菜单必须优先于所有 PDF 菜单动作，避免任何情况下
            # 因页面混入其他 Download 元素而误点 Download All。
            if any(
                "notebook" in element_label(element)
                for element in candidates
            ):
                return "notebook"
            download_all_option = next(
                (
                    element
                    for element in candidates
                    if element.text.strip().lower() == "download all"
                ),
                None,
            )
            if download_all_option is not None:
                clear_browser_log(driver)
                download_all_option.click()
                return "download_all"
            pdf_option = next(
                (element for element in candidates if element.text.strip().lower() == "pdf"),
                None,
            )
            if pdf_option is not None:
                clear_browser_log(driver)
                pdf_option.click()
                return "download"
            notebook_document = any(
                "jupyter notebook" in (element.get_attribute("title") or "").lower()
                for element in driver.find_elements(By.CSS_SELECTOR, "[title]")
            )
            if notebook_document:
                return "notebook"
        except RECOVERABLE_ELEMENT_EXCEPTIONS:
            pass
        time.sleep(0.25)

    # 旧版控件会在第一次点击时直接开始下载。
    return "download"


def viewer_download_error(driver: webdriver.Chrome, document_key: str) -> str | None:
    """从浏览器日志中识别查看器整本导出请求被拒绝。"""
    document_id = document_key.split("_REV_", 1)[0].lower()
    try:
        entries = driver.get_log("browser")
    except (AttributeError, WebDriverException):
        return None
    for entry in entries:
        message = str(entry.get("message", "")).lower()
        if (
            "403" in message
            and "publictopics" in message
            and f"/{document_id}/" in message
        ):
            return (
                f"查看器 PDF 文件 {document_id} 不存在或服务端未提供下载"
                "（HTTP 403）"
            )
    return None


def download_viewer_document(
    driver: webdriver.Chrome,
    document: ViewerDocument,
    args: argparse.Namespace,
    cache: Cache,
) -> bool:
    url = document["url"]
    document_key = document["key"]
    existing = local_pdf_matches(args.download_dir, f"{document_key}.pdf", document_key)
    if existing:
        record_cache_status(cache, args.cache_file, "viewer_downloaded", url)
        print(f"  已存在：{existing[0].name}")
        return False

    original_window = driver.current_window_handle
    before = set(args.download_dir.iterdir())
    viewer_window: str | None = None
    try:
        driver.switch_to.new_window("tab")
        viewer_window = driver.current_window_handle
        driver.get(url)
        state = wait_for_viewer_state(
            driver, args.download_dir, document_key, before, args.wait_time
        )
        if state == "login":
            if args.headless:
                print(f"  查看器需要登录，无法在无头模式处理：{url}")
                return False
            print("  文档查看器需要独立登录，请在浏览器中完成登录。")
            input("  登录完成后按 Enter 继续...")
            driver.get(url)
            state = wait_for_viewer_state(
                driver, args.download_dir, document_key, before, args.wait_time
            )
            if state == "login":
                print(f"  查看器登录后仍被重定向到登录页面：{url}")
                return False
            save_cookies(driver, args.cookie_file)

        completed_downloads = new_local_pdf_matches(
            args.download_dir,
            f"{document_key}.pdf",
            document_key,
            before,
        )
        downloaded_file = completed_downloads[0] if completed_downloads else None
        if downloaded_file is None:
            if state == "error":
                error = download_page_error(driver) or "文档查看器返回错误页面"
                print(f"  查看器打开失败：{error}")
                return False
            if state == "unavailable":
                print("  查看器未提供可用的 PDF 下载按钮，已保留为待重试")
                return False
            if state != "ready":
                raise RuntimeError(f"未知的查看器状态：{state}")

            print("  查看器已就绪，正在识别导出类型...")
            export_mode = start_viewer_download(
                driver, document_key, content_timeout=args.wait_time
            )
            if export_mode == "notebook":
                record_cache_status(cache, args.cache_file, "viewer_skipped", url)
                print("  已跳过：查看器仅提供 Notebook，没有真正的 PDF")
                return False
            if export_mode == "unavailable":
                print("  查看器正文未就绪或下载控件不可用，已保留为待重试并继续下一条")
                return False
            if export_mode == "download_all":
                print("  已选择 Download All，正在等待整本文档写入...")
            elif export_mode == "download":
                print("  已触发直接 PDF 下载，正在等待文件写入...")
            else:
                raise RuntimeError(f"未知的查看器导出类型：{export_mode}")
            downloaded_file = wait_for_download(
                args.download_dir,
                f"{document_key}.pdf",
                document_key,
                before,
                args.download_timeout,
                error_probe=lambda: viewer_download_error(driver, document_key),
            )
        if downloaded_file is None:
            print(f"  查看器 PDF 下载超时：{url}")
            return False
        record_cache_status(cache, args.cache_file, "viewer_downloaded", url)
        print(f"  查看器 PDF 下载完成：{downloaded_file.name}")
        return True
    except RuntimeError as exc:
        print(f"  查看器处理失败：{url}（{exc}），将继续下一条")
        return False
    except ReadTimeoutError as exc:
        print(f"  查看器连接 ChromeDriver 超时：{url}（{exc}），将继续下一条")
        return False
    except WebDriverException as exc:
        print(f"  查看器操作失败：{url}（{exc.msg}），将继续下一条")
        return False
    finally:
        close_child_window(driver, viewer_window, original_window)


def download_viewer_documents(
    driver: webdriver.Chrome,
    documents: list[ViewerDocument],
    args: argparse.Namespace,
    cache: Cache,
) -> int:
    downloaded = 0
    for index, document in enumerate(documents, 1):
        print(f"[查看器 {index}/{len(documents)}] {document['key']} {document['url']}")
        if download_viewer_document(driver, document, args, cache):
            downloaded += 1
        if index < len(documents):
            time.sleep(args.download_delay)
    return downloaded


def pending_viewer_documents(
    cache: Cache, documents: list[ViewerDocument]
) -> list[ViewerDocument]:
    return [
        item
        for item in documents
        if item["url"] not in cache["viewer_downloaded"]
        and item["url"] not in cache["viewer_skipped"]
    ]


def pending_pdf_urls(cache: Cache, urls: list[str]) -> list[str]:
    return [url for url in urls if url not in cache["downloaded"]]

