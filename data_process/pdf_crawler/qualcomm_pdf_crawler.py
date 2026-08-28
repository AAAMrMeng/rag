#!/usr/bin/env python3
"""从 Qualcomm CreatePoint 检索并断点下载 PDF。"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

from urllib3.exceptions import ReadTimeoutError
from selenium import webdriver
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    ElementNotInteractableException,
    StaleElementReferenceException,
    TimeoutException,
    WebDriverException,
)
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait


TARGET_URL = (
    "https://createpoint.qti.qualcomm.com/chipcenter/#search/global/searchArgs/"
    "rows||10||sortField||score||sortOrder||desc||productkitLevelId||25422||"
    "fq_productkitNames||QAM8650P%20ADAS%20with%20Gunyah%20Hypervisor%20"
    "supporting%20Linux%20VM%20(Platform)"
)
BASE_URL = "https://createpoint.qti.qualcomm.com"
VIEWER_COOKIE_DOMAIN = "docs.qualcomm.com"
DEFAULT_DOWNLOAD_TIMEOUT = 600
VIEWER_CONTROL_STABILITY = 10.0
VIEWER_MENU_TIMEOUT = 5.0
VIEWER_DOWNLOAD_SELECTORS = (
    "span.downloadTopic",
    "#DownloadImage button",
    "button.download-btn",
    "#DownloadImage",
)
VIEWER_EXPORT_OPTION_SELECTOR = (
    '.k-animation-container-shown [role="menuitem"], '
    ".k-animation-container-shown button, "
    ".k-animation-container-shown a, "
    ".k-animation-container-shown .contextstyle, "
    '[role="menuitem"], .contextstyle'
)
COOKIE_FIELDS = {"name", "value", "path", "domain", "secure", "httpOnly", "sameSite"}
RECOVERABLE_ELEMENT_EXCEPTIONS = (
    StaleElementReferenceException,
    ElementClickInterceptedException,
    ElementNotInteractableException,
)


class ViewerDocument(TypedDict):
    url: str
    key: str


class Cache(TypedDict):
    urls: list[str]
    downloaded: set[str]
    viewer_documents: list[ViewerDocument]
    viewer_downloaded: set[str]
    viewer_skipped: set[str]


CacheStatusField = Literal["downloaded", "viewer_downloaded", "viewer_skipped"]


def element_label(element: Any) -> str:
    return " ".join(
        value
        for value in (
            element.text,
            element.get_attribute("title"),
            element.get_attribute("aria-label"),
        )
        if value
    ).strip().lower()


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def clear_browser_log(driver: webdriver.Chrome) -> None:
    try:
        driver.get_log("browser")
    except (AttributeError, WebDriverException):
        pass


def close_child_window(
    driver: webdriver.Chrome, child_window: str | None, original_window: str
) -> None:
    try:
        if child_window and child_window in driver.window_handles:
            driver.switch_to.window(child_window)
            driver.close()
    except (WebDriverException, ReadTimeoutError):
        pass
    try:
        if original_window in driver.window_handles:
            driver.switch_to.window(original_window)
    except (WebDriverException, ReadTimeoutError):
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-url", default=TARGET_URL, help="CreatePoint 搜索页 URL")
    parser.add_argument("--download-dir", type=Path, default=Path("qualcomm_pdfs"))
    parser.add_argument("--cache-file", type=Path, default=Path("pdf_links_cache.json"))
    parser.add_argument("--cookie-file", type=Path, default=Path("cookies.json"))
    parser.add_argument(
        "--viewer-cookie-header-file",
        type=Path,
        help="从文件导入 docs.qualcomm.com 的 Cookie 请求头并合并到 Cookie 文件",
    )
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--max-pages", type=int, default=55)
    parser.add_argument("--wait-time", type=int, default=30)
    parser.add_argument(
        "--download-timeout",
        type=int,
        default=DEFAULT_DOWNLOAD_TIMEOUT,
        help="等待 PDF 下载完成的最长秒数（默认 600）",
    )
    parser.add_argument("--scroll-delay", type=float, default=1.0)
    parser.add_argument("--download-delay", type=float, default=1.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--chrome-binary", type=Path)
    parser.add_argument("--chromedriver", type=Path)
    parser.add_argument(
        "--mode",
        choices=("ask", "crawl", "download"),
        default="ask",
        help="ask: 交互选择；crawl: 检索并下载；download: 仅下载缓存",
    )
    args = parser.parse_args()
    if (
        args.start_page < 1
        or args.max_pages < 1
        or args.wait_time < 1
        or args.download_timeout < 1
    ):
        parser.error(
            "--start-page、--max-pages、--wait-time 和 --download-timeout 必须大于 0"
        )
    if args.start_page > args.max_pages:
        parser.error("--start-page 不能大于 --max-pages")
    if args.wait_time < VIEWER_CONTROL_STABILITY:
        parser.error(
            f"--wait-time 不能小于查看器按钮稳定时间 {VIEWER_CONTROL_STABILITY:g} 秒"
        )
    delays = (args.scroll_delay, args.download_delay)
    if not all(math.isfinite(delay) and delay >= 0 for delay in delays):
        parser.error("--scroll-delay 和 --download-delay 必须是有限的非负数")
    return args


def setup_driver(args: argparse.Namespace) -> webdriver.Chrome:
    options = webdriver.ChromeOptions()
    # 查看器经常有长期不结束的子资源；DOM 就绪后即可开始检测按钮。
    options.page_load_strategy = "eager"
    if args.headless:
        options.add_argument("--headless=new")
    options.add_argument("--window-size=1920,1080")
    options.set_capability("goog:loggingPrefs", {"browser": "ALL"})
    chrome_binary = args.chrome_binary
    if chrome_binary is None:
        downloaded_chrome = (
            Path.home() / "Downloads" / "chrome-win64" / "chrome-win64" / "chrome.exe"
        )
        if downloaded_chrome.is_file():
            chrome_binary = downloaded_chrome
    if chrome_binary:
        options.binary_location = str(chrome_binary.resolve())

    args.download_dir.mkdir(parents=True, exist_ok=True)
    options.add_experimental_option(
        "prefs",
        {
            "download.default_directory": str(args.download_dir.resolve()),
            "download.prompt_for_download": False,
            "download.directory_upgrade": True,
            "plugins.always_open_pdf_externally": True,
        },
    )
    chromedriver = args.chromedriver
    if chromedriver is None:
        downloaded_driver = (
            Path.home()
            / "Downloads"
            / "chromedriver-win64"
            / "chromedriver-win64"
            / "chromedriver.exe"
        )
        if downloaded_driver.is_file():
            chromedriver = downloaded_driver
    if chrome_binary:
        print(f"使用 Chrome：{chrome_binary.resolve()}")
    if chromedriver:
        print(f"使用 ChromeDriver：{chromedriver.resolve()}")
        service = Service(str(chromedriver.resolve()))
    else:
        print("未找到本地 ChromeDriver，正在启动 Selenium Manager...")
        service = Service()
    print("正在启动浏览器...")
    driver = webdriver.Chrome(service=service, options=options)
    # 让 ChromeDriver 先于 urllib3 默认的 120 秒连接超时结束页面加载命令。
    driver.set_page_load_timeout(args.wait_time)
    observer_source = r"""
    (() => {
        const selectors = %s;
        window.__qcomViewerDownloadControlSeen = false;
        const check = () => {
            const visible = selectors.some(selector =>
                [...document.querySelectorAll(selector)].some(
                    element => element.getClientRects().length
                )
            );
            if (visible) window.__qcomViewerDownloadControlSeen = true;
        };
        const observer = new MutationObserver(check);
        const begin = () => {
            if (!document.documentElement) return;
            observer.observe(document.documentElement, {
                childList: true,
                subtree: true,
                attributes: true,
                attributeFilter: ['class', 'style', 'hidden']
            });
            check();
        };
        if (document.documentElement) {
            begin();
        } else {
            const rootObserver = new MutationObserver(() => {
                if (document.documentElement) {
                    rootObserver.disconnect();
                    begin();
                }
            });
            rootObserver.observe(document, {childList: true, subtree: true});
        }
    })();
    """ % json.dumps(VIEWER_DOWNLOAD_SELECTORS)
    try:
        driver.execute_cdp_cmd(
            "Page.addScriptToEvaluateOnNewDocument", {"source": observer_source}
        )
    except WebDriverException:
        pass
    return driver


def apply_cookies(driver: webdriver.Chrome, raw_cookies: list[dict[str, Any]]) -> int:
    loaded = 0
    now = time.time()
    for raw_cookie in raw_cookies:
        if not isinstance(raw_cookie, dict) or not {"name", "value"} <= raw_cookie.keys():
            continue
        if cookie_is_expired(raw_cookie, now):
            continue
        cookie = {key: value for key, value in raw_cookie.items() if key in COOKIE_FIELDS}
        expires = raw_cookie.get("expires", raw_cookie.get("expiry"))
        if isinstance(expires, (int, float)) and expires > 0:
            cookie["expires"] = float(expires)
        if "domain" not in cookie:
            cookie["url"] = BASE_URL
        try:
            result = driver.execute_cdp_cmd("Network.setCookie", cookie)
            if result.get("success", True):
                loaded += 1
        except WebDriverException:
            continue
    return loaded


def load_cookies(driver: webdriver.Chrome, cookie_file: Path) -> bool:
    if not cookie_file.is_file():
        return False
    try:
        raw_cookies = json.loads(cookie_file.read_text(encoding="utf-8"))
        if not isinstance(raw_cookies, list):
            raise ValueError("Cookie 文件顶层必须是数组")
    except (OSError, ValueError) as exc:
        print(f"Cookie 文件不可用，将改为手动登录：{exc}")
        return False

    loaded = apply_cookies(driver, raw_cookies)
    print(f"已加载 {loaded}/{len(raw_cookies)} 个 Cookies")
    return loaded > 0


def read_saved_cookies(cookie_file: Path) -> list[dict[str, Any]]:
    """读取可用于合并的已保存 Cookie；损坏的文件按空列表处理。"""
    if not cookie_file.is_file():
        return []
    try:
        cookies = json.loads(cookie_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(cookies, list):
        return []
    return [cookie for cookie in cookies if isinstance(cookie, dict)]


def cookie_identity(cookie: dict[str, Any]) -> tuple[str, str, str]:
    """Cookie 的覆盖关系由域名、路径和名称共同决定。"""
    return (
        str(cookie.get("domain", "")).lstrip(".").lower(),
        str(cookie.get("path", "/")),
        str(cookie.get("name", "")),
    )


def cookie_is_expired(cookie: dict[str, Any], now: float) -> bool:
    expires = cookie.get("expires", cookie.get("expiry"))
    return isinstance(expires, (int, float)) and 0 < expires <= now


def merge_cookies(
    existing: list[dict[str, Any]], updates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    merged = {cookie_identity(cookie): cookie for cookie in existing}
    merged.update({cookie_identity(cookie): cookie for cookie in updates})
    return list(merged.values())


def parse_cookie_header(text: str) -> list[dict[str, Any]]:
    """将 DevTools 复制的 Cookie 请求头转成 Selenium/CDP Cookie。"""
    header = text.strip()
    if not header:
        raise ValueError("Cookie 请求头为空")
    lower_header = header.lower()
    if lower_header.startswith("cookie:"):
        header = header[len("cookie:") :].lstrip()
    elif lower_header.startswith("cookie "):
        header = header[len("cookie ") :].lstrip()
    header = header.strip().strip("'\"")

    cookies: list[dict[str, Any]] = []
    for raw_item in header.split(";"):
        item = raw_item.strip()
        if not item:
            continue
        name, separator, value = item.partition("=")
        if not separator or not name:
            raise ValueError(f"Cookie 项格式无效：{name or '<empty>'}")
        cookies.append(
            {
                "name": name.strip(),
                "value": value.strip(),
                "domain": VIEWER_COOKIE_DOMAIN,
                "path": "/",
                "secure": True,
            }
        )
    if not cookies:
        raise ValueError("Cookie 请求头中没有有效项目")
    return cookies


def import_cookie_header(cookie_file: Path, header_file: Path) -> int:
    try:
        text = header_file.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise RuntimeError(f"无法读取查看器 Cookie 请求头文件：{header_file}") from exc
    try:
        imported = parse_cookie_header(text)
    except ValueError as exc:
        raise RuntimeError(f"无法解析查看器 Cookie 请求头：{exc}") from exc

    cookies = merge_cookies(read_saved_cookies(cookie_file), imported)
    write_json_atomic(cookie_file, cookies)
    return len(imported)


def browser_cookies(driver: webdriver.Chrome) -> tuple[list[dict[str, Any]], bool]:
    """返回 Cookie 及其是否覆盖整个浏览器上下文。"""
    for command in ("Storage.getCookies", "Network.getAllCookies"):
        try:
            result = driver.execute_cdp_cmd(command, {})
            cookies = result.get("cookies", [])
            if isinstance(cookies, list):
                return cookies, True
        except WebDriverException:
            continue
    # Selenium 的 get_cookies() 只返回当前页面可见的 Cookie。
    return driver.get_cookies(), False


def save_cookies(driver: webdriver.Chrome, cookie_file: Path) -> None:
    cookies, complete_snapshot = browser_cookies(driver)
    if not complete_snapshot:
        # 当 CDP 不支持全量读取时，保留其他域名的登录 Cookie，避免
        # 从 docs.qualcomm.com 切回 CreatePoint 后把查看器会话覆盖掉。
        cookies = merge_cookies(read_saved_cookies(cookie_file), cookies)

    now = time.time()
    cookies = [cookie for cookie in cookies if not cookie_is_expired(cookie, now)]
    write_json_atomic(cookie_file, cookies)
    scope = "全部域名" if complete_snapshot else "已与原有跨域 Cookie 合并"
    print(f"Cookies 已保存到 {cookie_file.resolve()}（{scope}，共 {len(cookies)} 个）")


def clear_outer_session(driver: webdriver.Chrome, cookie_file: Path) -> None:
    """清除外层失效会话，同时保留独立的查看器 Cookie。"""
    now = time.time()
    viewer_cookies = [
        cookie
        for cookie in read_saved_cookies(cookie_file)
        if str(cookie.get("domain", "")).lstrip(".").lower()
        == VIEWER_COOKIE_DOMAIN
        and not cookie_is_expired(cookie, now)
    ]
    try:
        driver.execute_script("window.localStorage.clear(); window.sessionStorage.clear();")
    except WebDriverException:
        pass

    try:
        driver.execute_cdp_cmd("Network.clearBrowserCookies", {})
    except WebDriverException:
        driver.delete_all_cookies()

    if viewer_cookies:
        apply_cookies(driver, viewer_cookies)
        write_json_atomic(cookie_file, viewer_cookies)
    elif cookie_file.is_file():
        try:
            cookie_file.unlink()
        except OSError as exc:
            raise RuntimeError(f"无法删除失效的 Cookie 文件：{cookie_file}") from exc
    print(
        "已清除失效的外层会话"
        f"，并保留 {len(viewer_cookies)} 个查看器 Cookies。"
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


def pdf_filename(url: str) -> str:
    return Path(unquote(urlsplit(url).path)).name


def pdf_document_id(url: str) -> str | None:
    parts = [unquote(part) for part in urlsplit(url).path.split("/") if part]
    if len(parts) >= 3 and parts[-3].lower() == "doc":
        return parts[-2]
    return None


def pdf_document_key(url: str) -> str | None:
    """提取“文档编号 + REV 版本”；无 REV 时回退到文档编号。"""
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
) -> list[Path]:
    """按文件名或“文档编号 + REV 版本”匹配有效 PDF。"""
    expected = Path(expected_name)
    expected_name_lower = expected.name.lower()
    expected_stem_lower = expected.stem.lower()
    document_key_lower = document_key.lower() if document_key else None
    matches: list[Path] = []
    for path in download_dir.iterdir():
        if path.suffix.lower() != expected.suffix.lower():
            continue
        path_name_lower = path.name.lower()
        path_stem_lower = path.stem.lower()
        if path_name_lower == expected_name_lower:
            numbered_copy = True
        elif path_stem_lower.startswith(expected_stem_lower):
            extra = path.stem[len(expected.stem) :]
            numbered_copy = (
                extra.startswith(" (") and extra.endswith(")") and extra[2:-1].isdigit()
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
        for path in local_pdf_matches(download_dir, expected_name, document_key)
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
    downloaded = {
        url
        for url in urls
        if local_pdf_matches(download_dir, pdf_filename(url), pdf_document_key(url))
    }
    viewer_downloaded = {
        item["url"]
        for item in viewer_documents
        if local_pdf_matches(download_dir, f"{item['key']}.pdf", item["key"])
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
    cache: Cache, cache_file: Path, field: CacheStatusField, url: str
) -> None:
    cache[field].add(url)
    save_cache(cache, cache_file)


def extract_pdf_links(driver: webdriver.Chrome) -> list[str]:
    # 一次 JavaScript 调用内读取 DOM，避免动态页面重绘导致 WebElement 失效。
    for attempt in range(3):
        try:
            values = driver.execute_script(
                """
                const attributes = [
                    'href', 'data-url', 'data-file-url', 'data-pdf-url',
                    'data-download-url'
                ];
                const elements = document.querySelectorAll(
                    'a[href], [data-url], [data-file-url], [data-pdf-url], '
                    + '[data-download-url]'
                );
                const values = [];
                for (const element of elements) {
                    for (const attribute of attributes) {
                        const value = element.getAttribute(attribute);
                        if (value) values.push(value);
                    }
                }
                return values;
                """
            )
            break
        except StaleElementReferenceException:
            if attempt == 2:
                raise
            time.sleep(0.1)
    if not isinstance(values, list):
        return []
    base_url = driver.current_url
    links: set[str] = set()
    for value in values:
        if isinstance(value, str):
            url = urljoin(base_url, value)
            if is_pdf_url(url):
                links.add(url)
    return sorted(links)


def extract_viewer_documents(driver: webdriver.Chrome) -> list[ViewerDocument]:
    """提取 /topic 查看器入口及其“文档编号 + REV”匹配键。"""
    values = driver.execute_script(
        r"""
        const results = [];
        for (const element of document.querySelectorAll(
            'a[data-qa-type="resultTitle"][href]'
        )) {
            const url = element.href;
            if (!url.includes('/doc/') || !url.includes('/topic')) continue;

            let node = element;
            let match = null;
            for (let depth = 0; depth < 8 && node; depth++, node = node.parentElement) {
                match = (node.textContent || '').match(
                    /DCN:\s*(\S+)\s+Rev:\s*(\S+)/i
                );
                if (match) break;
            }
            const pathMatch = new URL(url).pathname.match(/\/doc\/([^/]+)\/topic/i);
            if (!pathMatch) continue;
            const documentId = match ? match[1] : pathMatch[1];
            const revision = match ? match[2].replace(/[^A-Za-z0-9.-]/g, '') : '';
            results.push({
                url,
                key: revision ? `${documentId}_REV_${revision}` : documentId
            });
        }
        return results;
        """
    )
    if not isinstance(values, list):
        return []
    by_url: dict[str, ViewerDocument] = {}
    for item in values:
        if (
            isinstance(item, dict)
            and isinstance(item.get("url"), str)
            and isinstance(item.get("key"), str)
        ):
            by_url[item["url"]] = {"url": item["url"], "key": item["key"]}
    return sorted(by_url.values(), key=lambda item: item["url"])


def wait_for_search_page(driver: webdriver.Chrome, wait_time: int) -> list[str]:
    """等待异步搜索完成；有效搜索页可以没有 PDF 链接。"""

    def find_results(current_driver: webdriver.Chrome):
        links = extract_pdf_links(current_driver)
        if links:
            return (True, links)
        state = current_driver.execute_script(
            """
            const visible = element => element.getClientRects().length > 0;
            const loading = [...document.querySelectorAll('*')].some(element =>
                /loading|spinner/i.test(String(element.className)) && visible(element)
            );
            return {
                loading,
                resultCount: document.querySelectorAll(
                    'a[data-qa-type="resultTitle"][href]'
                ).length
            };
            """
        )
        if state["resultCount"] > 0 and not state["loading"]:
            return (True, [])
        current_driver.execute_script("window.scrollTo(0, document.body.scrollHeight)")
        return False

    try:
        _, links = WebDriverWait(driver, wait_time, poll_frequency=0.5).until(find_results)
        return links
    except TimeoutException as exc:
        title = driver.title.strip() or "（无标题）"
        raise RuntimeError(
            "等待搜索结果超时，未检测到有效的搜索结果卡片。"
            f"\n页面标题：{title}\n当前地址：{driver.current_url}"
        ) from exc


def scroll_until_stable(driver: webdriver.Chrome, delay: float) -> None:
    previous = (-1, -1)
    for _ in range(4):
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight)")
        time.sleep(delay)
        current = (
            driver.execute_script("return document.body.scrollHeight"),
            len(extract_pdf_links(driver)),
        )
        if current == previous:
            break
        previous = current


def next_page_url(url: str) -> tuple[str, int] | None:
    """根据 CreatePoint hash 路由生成下一页 URL 和页面显示编号。"""
    start_marker = "start||"
    if start_marker in url:
        prefix, remainder = url.split(start_marker, 1)
        value, separator, suffix = remainder.partition("||")
        if not separator:
            return None
        try:
            next_index = int(value) + 1
        except ValueError:
            return None
        return f"{prefix}{start_marker}{next_index}||{suffix}", next_index + 1

    search_marker = "searchArgs/"
    if search_marker not in url:
        return None
    return url.replace(search_marker, f"{search_marker}{start_marker}1||", 1), 2


def page_url(url: str, page_number: int) -> str:
    """生成指定显示页码的 CreatePoint URL。"""
    start_marker = "start||"
    if start_marker in url:
        prefix, remainder = url.split(start_marker, 1)
        _, separator, suffix = remainder.partition("||")
        if not separator:
            raise ValueError(f"无法解析分页 URL：{url}")
        if page_number == 1:
            return f"{prefix}{suffix}"
        return f"{prefix}{start_marker}{page_number - 1}||{suffix}"

    if page_number == 1:
        return url
    search_marker = "searchArgs/"
    if search_marker not in url:
        raise ValueError(f"无法解析分页 URL：{url}")
    return url.replace(
        search_marker,
        f"{search_marker}{start_marker}{page_number - 1}||",
        1,
    )


def active_page_number(driver: webdriver.Chrome) -> int | None:
    value = driver.execute_script(
        """
        const element = document.querySelector(
            '.pagination .active, .pager .active, [aria-current="page"]'
        );
        if (!element) return null;
        const match = (element.textContent || '').match(/[0-9]+/);
        return match ? Number(match[0]) : null;
        """
    )
    return value if isinstance(value, int) else None


def go_to_next_page(driver: webdriver.Chrome, old_links: list[str], wait_time: int) -> bool:
    next_page = next_page_url(driver.current_url)
    if next_page is None:
        return False
    url, expected_page_number = next_page
    old_text = driver.execute_script("return document.body.innerText")
    driver.get(url)

    old_signature = tuple(old_links)
    try:
        def page_changed(current_driver: webdriver.Chrome) -> bool:
            if current_driver.current_url != url:
                return False
            active_page = active_page_number(current_driver)
            if active_page is not None:
                return active_page == expected_page_number
            current_links = tuple(extract_pdf_links(current_driver))
            current_text = current_driver.execute_script("return document.body.innerText")
            return current_links != old_signature or current_text != old_text

        WebDriverWait(driver, wait_time).until(page_changed)
    except TimeoutException as exc:
        raise RuntimeError(
            f"已切换到第 {expected_page_number} 页，但页面内容没有完成更新。"
            f"\n当前地址：{driver.current_url}"
        ) from exc
    return True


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


def crawl_and_download(
    driver: webdriver.Chrome, args: argparse.Namespace, cache: Cache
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
        wait_for_search_page(driver, args.wait_time)
        scroll_until_stable(driver, args.scroll_delay)
        page_links = extract_pdf_links(driver)
        viewer_documents = extract_viewer_documents(driver)
        new_links = [url for url in page_links if url not in known]
        new_viewers = [
            item
            for item in viewer_documents
            if known_viewers.get(item["url"]) != item
        ]

        if new_links:
            known.update(new_links)
            cache["urls"].extend(new_links)
        if new_viewers:
            for item in new_viewers:
                if known_viewers.get(item["url"], {}).get("key") != item["key"]:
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

        driver = setup_driver(args)
        login_if_needed(
            driver, args.target_url, args.cookie_file, args.headless, args.wait_time
        )
        if mode == "crawl":
            count = crawl_and_download(driver, args, cache)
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
