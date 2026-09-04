"""Shared constants and typed state for the PDF crawler."""

from typing import Literal, TypedDict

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
COOKIE_FIELDS = {
    "name",
    "value",
    "path",
    "domain",
    "secure",
    "httpOnly",
    "sameSite",
}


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
