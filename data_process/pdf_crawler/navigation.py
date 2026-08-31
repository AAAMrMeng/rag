"""Search-result discovery, scrolling, and pagination."""

import time
from urllib.parse import urljoin

from selenium import webdriver
from selenium.common.exceptions import StaleElementReferenceException, TimeoutException
from selenium.webdriver.support.ui import WebDriverWait

from .models import ViewerDocument
from .storage import is_pdf_url


def extract_pdf_links(driver: webdriver.Chrome) -> list[str]:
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
    links = set()
    for value in values:
        if not isinstance(value, str):
            continue
        url = urljoin(base_url, value)
        if is_pdf_url(url):
            links.add(url)
    return sorted(links)


def extract_viewer_documents(driver: webdriver.Chrome) -> list[ViewerDocument]:
    """Extract viewer entries and their document ID plus REV matching key."""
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
            and item["url"]
            and isinstance(item.get("key"), str)
            and item["key"]
        ):
            by_url[item["url"]] = {"url": item["url"], "key": item["key"]}
    return sorted(by_url.values(), key=lambda item: item["url"])


def _search_page_state(driver: webdriver.Chrome) -> dict[str, int | bool]:
    state = driver.execute_script(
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
    if not isinstance(state, dict):
        return {"loading": True, "resultCount": 0}
    loading = state.get("loading")
    result_count = state.get("resultCount")
    return {
        "loading": loading if isinstance(loading, bool) else True,
        "resultCount": result_count if type(result_count) is int else 0,
    }


def wait_for_search_page(driver: webdriver.Chrome, wait_time: int) -> None:
    """Wait until search results exist and the loading indicator is gone."""

    def find_results(current_driver: webdriver.Chrome):
        state = _search_page_state(current_driver)
        if state["resultCount"] > 0 and not state["loading"]:
            return True
        current_driver.execute_script(
            "window.scrollTo(0, document.body.scrollHeight)"
        )
        return False

    try:
        WebDriverWait(
            driver,
            wait_time,
            poll_frequency=0.5,
        ).until(find_results)
    except TimeoutException as exc:
        title = driver.title.strip() or "（无标题）"
        raise RuntimeError(
            "等待搜索结果超时，未检测到完成加载的搜索结果卡片。"
            f"\n页面标题：{title}\n当前地址：{driver.current_url}"
        ) from exc


def scroll_until_stable(
    driver: webdriver.Chrome,
    delay: float,
    wait_time: int = 30,
) -> tuple[list[str], list[ViewerDocument]]:
    """Scroll until page shape and all supported result sets are stable."""
    previous = None
    links: list[str] = []
    viewer_documents: list[ViewerDocument] = []
    for _ in range(4):
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight)")
        time.sleep(delay)
        wait_for_search_page(driver, wait_time)
        links = extract_pdf_links(driver)
        viewer_documents = extract_viewer_documents(driver)
        state = _search_page_state(driver)
        current = (
            driver.execute_script("return document.body.scrollHeight"),
            int(state["resultCount"]),
            tuple(links),
            tuple((item["url"], item["key"]) for item in viewer_documents),
        )
        if current == previous:
            break
        previous = current
    return links, viewer_documents


def next_page_url(url: str) -> tuple[str, int] | None:
    """Build the next CreatePoint hash-route URL and displayed page number."""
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
    """Build a CreatePoint URL for the requested displayed page number."""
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


def go_to_next_page(
    driver: webdriver.Chrome,
    old_links: list[str],
    wait_time: int,
) -> bool:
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
            current_text = current_driver.execute_script(
                "return document.body.innerText"
            )
            return current_links != old_signature or current_text != old_text

        WebDriverWait(driver, wait_time).until(page_changed)
    except TimeoutException as exc:
        raise RuntimeError(
            f"已切换到第 {expected_page_number} 页，但页面内容没有完成更新。"
            f"\n当前地址：{driver.current_url}"
        ) from exc
    return True
