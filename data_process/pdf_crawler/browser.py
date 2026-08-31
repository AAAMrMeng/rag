"""Browser setup and low-level window helpers."""

import argparse
import json
from pathlib import Path
from typing import Any

from selenium import webdriver
from selenium.common.exceptions import (
    ElementClickInterceptedException,
    ElementNotInteractableException,
    StaleElementReferenceException,
    WebDriverException,
)
from selenium.webdriver.chrome.service import Service
from urllib3.exceptions import ReadTimeoutError

from .models import VIEWER_DOWNLOAD_SELECTORS

RECOVERABLE_ELEMENT_EXCEPTIONS = (
    StaleElementReferenceException,
    ElementClickInterceptedException,
    ElementNotInteractableException,
)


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


def clear_browser_log(driver: webdriver.Chrome) -> None:
    try:
        driver.get_log("browser")
    except (AttributeError, WebDriverException):
        pass


def close_child_window(
    driver: webdriver.Chrome,
    child_window: str | None,
    original_window: str,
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


def setup_driver(
    args: argparse.Namespace,
    download_dir_ready: bool = False,
) -> webdriver.Chrome:
    options = webdriver.ChromeOptions()
    options.page_load_strategy = "eager"
    if args.headless:
        options.add_argument("--headless=new")
    options.add_argument("--window-size=1920,1080")
    options.set_capability("goog:loggingPrefs", {"browser": "ALL"})
    chrome_binary = args.chrome_binary
    if chrome_binary is None:
        downloaded_chrome = (
            Path.home()
            / "Downloads"
            / "chrome-win64"
            / "chrome-win64"
            / "chrome.exe"
        )
        if downloaded_chrome.is_file():
            chrome_binary = downloaded_chrome
    if chrome_binary:
        options.binary_location = str(chrome_binary.resolve())

    if not download_dir_ready:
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
            "Page.addScriptToEvaluateOnNewDocument",
            {"source": observer_source},
        )
    except WebDriverException:
        pass
    return driver
