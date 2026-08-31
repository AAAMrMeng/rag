#!/usr/bin/env python3
"""Selenium workflow for crawling and downloading Qualcomm PDFs."""

from __future__ import annotations

import argparse
from pathlib import Path

from urllib3.exceptions import ReadTimeoutError
from selenium import webdriver
from selenium.common.exceptions import WebDriverException

from .browser import setup_driver
from .config import parse_args
from .downloads import (
    download_urls,
    download_viewer_documents,
    pending_pdf_urls,
    pending_viewer_documents,
)
from .models import Cache
from .navigation import (
    go_to_next_page,
    page_url,
    scroll_until_stable,
    wait_for_search_page,
)
from .session import (
    clear_outer_session,
    import_cookie_header,
    load_cookies,
    save_cookies,
)
from .storage import (
    load_cache,
    save_cache,
)


def login_if_needed(
    driver: webdriver.Chrome,
    target_url: str,
    cookie_file: Path,
    headless: bool,
    wait_time: int,
) -> None:
    had_cookie_file = cookie_file.is_file()
    cookies_loaded = load_cookies(driver, cookie_file)
    driver.get(target_url)

    if cookies_loaded:
        print("正在等待 CreatePoint 搜索结果...")
        try:
            wait_for_search_page(driver, wait_time)
            return
        except RuntimeError as exc:
            print(exc)

    if headless:
        raise RuntimeError("当前会话未得到搜索结果；请去掉 --headless 后完成手动登录")

    if had_cookie_file or cookies_loaded:
        clear_outer_session(driver, cookie_file)
        driver.get(target_url)

    while True:
        print("请在浏览器中重新登录，登录后保持 CreatePoint 页面打开。")
        input("确认登录完成后按 Enter 验证新会话...")
        if "#search/" not in driver.current_url:
            driver.get(target_url)
        try:
            wait_for_search_page(driver, wait_time)
        except RuntimeError as exc:
            print(f"登录验证失败：{exc}")
            clear_outer_session(driver, cookie_file)
            print("将返回登录流程，请重新登录。")
            driver.get(target_url)
            continue
        save_cookies(driver, cookie_file)
        return


def crawl_and_download(
    driver: webdriver.Chrome,
    args: argparse.Namespace,
    cache: Cache,
    first_page_ready: bool = False,
) -> int:
    known = set(cache["urls"])
    known_viewers = {item["url"]: item for item in cache["viewer_documents"]}
    downloaded_count = 0
    if args.start_page > 1:
        start_url = page_url(args.target_url, args.start_page)
        print(f"从第 {args.start_page} 页继续检索。")
        driver.get(start_url)

    for page_number in range(args.start_page, args.max_pages + 1):
        print(f"\n========== 第 {page_number} 页 ==========")
        if not (first_page_ready and page_number == args.start_page):
            wait_for_search_page(driver, args.wait_time)
        page_links, viewer_documents = scroll_until_stable(
            driver,
            args.scroll_delay,
            args.wait_time,
        )
        new_links = [url for url in page_links if url not in known]
        new_viewers = [
            item
            for item in viewer_documents
            if known_viewers.get(item["url"], {}).get("key") != item["key"]
        ]

        if new_links:
            known.update(new_links)
            cache["urls"].extend(new_links)
        if new_viewers:
            for item in new_viewers:
                cache["viewer_downloaded"].discard(item["url"])
                cache["viewer_skipped"].discard(item["url"])
                known_viewers[item["url"]] = item
            cache["viewer_documents"] = list(known_viewers.values())
        if new_links or new_viewers:
            save_cache(cache, args.cache_file)

        pending_links = pending_pdf_urls(cache, page_links)
        pending_viewers = pending_viewer_documents(cache, viewer_documents)
        print(
            f"本页发现 {len(page_links)} 条 PDF 链接，"
            f"其中 {len(new_links)} 条为新增、{len(pending_links)} 条待下载；"
            f"另有 {len(viewer_documents)} 条查看器入口，"
            f"其中 {len(new_viewers)} 条为新增、{len(pending_viewers)} 条待下载。"
        )
        if pending_links:
            downloaded_count += download_urls(driver, pending_links, args, cache)
        if pending_viewers:
            downloaded_count += download_viewer_documents(
                driver, pending_viewers, args, cache
            )

        if page_number == args.max_pages or not go_to_next_page(
            driver, page_links, args.wait_time
        ):
            break
    print(
        f"检索完成，缓存包含 {len(cache['urls'])} 条直接 PDF 链接和 "
        f"{len(cache['viewer_documents'])} 条查看器入口。"
    )
    return downloaded_count


def choose_mode(requested_mode: str, cache: Cache) -> str | None:
    if requested_mode != "ask":
        return requested_mode
    if not cache["urls"] and not cache["viewer_documents"]:
        return "crawl"
    print(
        f"发现缓存中的 {len(cache['urls'])} 条直接 PDF 链接和 "
        f"{len(cache['viewer_documents'])} 条查看器入口。"
    )
    choice = input("1 - 下载缓存中缺少的文件\n2 - 继续检索并下载\n0 - 退出\n请选择：").strip()
    if choice not in {"0", "1", "2"}:
        print("无效选择，已退出。")
        return None
    return {"1": "download", "2": "crawl", "0": None}[choice]


def main() -> int:
    args = parse_args()
    driver: webdriver.Chrome | None = None
    try:
        args.download_dir.mkdir(parents=True, exist_ok=True)
        if args.viewer_cookie_header_file:
            imported_count = import_cookie_header(
                args.cookie_file, args.viewer_cookie_header_file
            )
            print(
                f"已从 {args.viewer_cookie_header_file.resolve()} 导入 "
                f"{imported_count} 个查看器 Cookies"
            )
        cache = load_cache(args.cache_file, args.download_dir)
        mode = choose_mode(args.mode, cache)
        if mode is None:
            return 0

        driver = setup_driver(args, download_dir_ready=True)
        login_if_needed(
            driver, args.target_url, args.cookie_file, args.headless, args.wait_time
        )
        if mode == "crawl":
            count = crawl_and_download(
                driver,
                args,
                cache,
                first_page_ready=args.start_page == 1,
            )
        else:
            pending = pending_pdf_urls(cache, cache["urls"])
            pending_viewers = pending_viewer_documents(
                cache, cache["viewer_documents"]
            )
            print(
                f"缓存中有 {len(pending)} 个直接 PDF 和 "
                f"{len(pending_viewers)} 个查看器 PDF 待下载。"
            )
            count = download_urls(driver, pending, args, cache)
            count += download_viewer_documents(driver, pending_viewers, args, cache)
        save_cookies(driver, args.cookie_file)
        print(f"任务完成，本次成功下载 {count} 个文件。目录：{args.download_dir.resolve()}")
        return 0
    except (
        OSError,
        RuntimeError,
        ValueError,
        WebDriverException,
        ReadTimeoutError,
    ) as exc:
        print(f"运行失败：{exc}")
        return 1
    finally:
        if driver is not None:
            try:
                driver.quit()
            except (WebDriverException, ReadTimeoutError):
                pass


if __name__ == "__main__":
    raise SystemExit(main())
