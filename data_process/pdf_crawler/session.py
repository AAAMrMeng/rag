"""Cross-domain browser Cookie persistence and session maintenance."""

import json
import time
from pathlib import Path
from typing import Any

from selenium import webdriver
from selenium.common.exceptions import WebDriverException

from .models import BASE_URL, COOKIE_FIELDS, VIEWER_COOKIE_DOMAIN
from .storage import write_json_atomic


def cookie_identity(cookie: dict[str, Any]) -> tuple[str, str, str]:
    """Cookie replacement identity: domain, path, and name."""
    return (
        str(cookie.get("domain", "")).lstrip(".").lower(),
        str(cookie.get("path", "/")),
        str(cookie.get("name", "")),
    )


def cookie_is_expired(cookie: dict[str, Any], now: float) -> bool:
    expires = cookie.get("expires", cookie.get("expiry"))
    return isinstance(expires, (int, float)) and 0 < expires <= now


def merge_cookies(
    existing: list[dict[str, Any]],
    updates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = {cookie_identity(cookie): cookie for cookie in existing}
    merged.update({cookie_identity(cookie): cookie for cookie in updates})
    return list(merged.values())


def read_saved_cookies(cookie_file: Path) -> list[dict[str, Any]]:
    """Read mergeable saved Cookies; treat damaged files as empty."""
    if not cookie_file.is_file():
        return []
    try:
        cookies = json.loads(cookie_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(cookies, list):
        return []
    return [cookie for cookie in cookies if isinstance(cookie, dict)]


def apply_cookies(
    driver: webdriver.Chrome,
    raw_cookies: list[dict[str, Any]],
) -> int:
    loaded = 0
    now = time.time()
    for raw_cookie in raw_cookies:
        if not isinstance(raw_cookie, dict) or not {
            "name",
            "value",
        } <= raw_cookie.keys():
            continue
        if cookie_is_expired(raw_cookie, now):
            continue
        cookie = {
            key: value
            for key, value in raw_cookie.items()
            if key in COOKIE_FIELDS
        }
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


def parse_cookie_header(text: str) -> list[dict[str, Any]]:
    """Convert a DevTools Cookie request header to Selenium/CDP Cookies."""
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
        name = name.strip()
        if not separator or not name:
            raise ValueError(f"Cookie 项格式无效：{name or '<empty>'}")
        cookies.append(
            {
                "name": name,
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
        raise RuntimeError(
            f"无法读取查看器 Cookie 请求头文件：{header_file}"
        ) from exc
    try:
        imported = parse_cookie_header(text)
    except ValueError as exc:
        raise RuntimeError(f"无法解析查看器 Cookie 请求头：{exc}") from exc

    cookies = merge_cookies(read_saved_cookies(cookie_file), imported)
    write_json_atomic(cookie_file, cookies)
    return len(imported)


def browser_cookies(
    driver: webdriver.Chrome,
) -> tuple[list[dict[str, Any]], bool]:
    """Return Cookies and whether they cover the full browser context."""
    for command in ("Storage.getCookies", "Network.getAllCookies"):
        try:
            result = driver.execute_cdp_cmd(command, {})
            cookies = result.get("cookies", [])
            if isinstance(cookies, list):
                return cookies, True
        except WebDriverException:
            continue
    return driver.get_cookies(), False


def save_cookies(driver: webdriver.Chrome, cookie_file: Path) -> None:
    cookies, complete_snapshot = browser_cookies(driver)
    if not complete_snapshot:
        cookies = merge_cookies(read_saved_cookies(cookie_file), cookies)

    now = time.time()
    cookies = [cookie for cookie in cookies if not cookie_is_expired(cookie, now)]
    write_json_atomic(cookie_file, cookies)
    scope = "全部域名" if complete_snapshot else "已与原有跨域 Cookie 合并"
    print(
        f"Cookies 已保存到 {cookie_file.resolve()}"
        f"（{scope}，共 {len(cookies)} 个）"
    )


def clear_outer_session(driver: webdriver.Chrome, cookie_file: Path) -> None:
    """Clear the expired outer session while retaining viewer Cookies."""
    now = time.time()
    viewer_cookies = [
        cookie
        for cookie in read_saved_cookies(cookie_file)
        if str(cookie.get("domain", "")).lstrip(".").lower()
        == VIEWER_COOKIE_DOMAIN
        and not cookie_is_expired(cookie, now)
    ]
    try:
        driver.execute_script(
            "window.localStorage.clear(); window.sessionStorage.clear();"
        )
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
            raise RuntimeError(
                f"无法删除失效的 Cookie 文件：{cookie_file}"
            ) from exc
    print(
        "已清除失效的外层会话"
        f"，并保留 {len(viewer_cookies)} 个查看器 Cookies。"
    )
