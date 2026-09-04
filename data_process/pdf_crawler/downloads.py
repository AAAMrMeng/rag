"""Compatibility exports for both PDF download strategies."""

from .direct_download import (
    download_page_error,
    download_pdf,
    download_urls,
    is_auth_callback_url,
    is_login_url,
    wait_for_download,
)
from .viewer_download import (
    download_viewer_document,
    download_viewer_documents,
    pending_pdf_urls,
    pending_viewer_documents,
    start_viewer_download,
    viewer_download_error,
    wait_for_viewer_content_export_mode,
    wait_for_viewer_state,
)

__all__ = [
    "download_page_error",
    "download_pdf",
    "download_urls",
    "download_viewer_document",
    "download_viewer_documents",
    "is_auth_callback_url",
    "is_login_url",
    "pending_pdf_urls",
    "pending_viewer_documents",
    "start_viewer_download",
    "viewer_download_error",
    "wait_for_download",
    "wait_for_viewer_content_export_mode",
    "wait_for_viewer_state",
]
