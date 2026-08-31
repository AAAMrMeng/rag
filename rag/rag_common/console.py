"""Terminal output helpers shared by RAG modules."""

import shutil

from tqdm import tqdm


def log_message(level: str, message: str) -> None:
    """Print compact, consistent shell output."""
    tqdm.write(f"[{level}] {message}")


def log_section(title: str) -> None:
    """Print a readable section header."""
    tqdm.write(f"\n=== {title} ===")


def preview_text(text: str, limit: int = 120) -> str:
    """Render a single-line preview for terminal summaries."""
    if limit <= 0:
        return ""
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    if limit <= 3:
        return "." * limit
    return normalized[: limit - 3] + "..."


def fit_progress_desc(
    desc: str,
    reserved_width: int = 40,
    min_width: int = 24,
) -> str:
    """Trim tqdm descriptions so they leave room for the progress bar."""
    term_width = shutil.get_terminal_size(fallback=(100, 20)).columns
    max_desc_width = max(min_width, term_width - reserved_width)
    normalized = " ".join(desc.split())
    if len(normalized) <= max_desc_width:
        return normalized
    if max_desc_width <= 3:
        return normalized[:max_desc_width]
    return normalized[: max_desc_width - 3] + "..."
