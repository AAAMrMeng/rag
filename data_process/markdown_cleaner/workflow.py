"""Atomic tree export for cleaned Markdown and referenced dependencies."""

import hashlib
import json
import os
import posixpath
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .assets import rewrite_local_render_references
from .cleaner import clean_markdown


MARKDOWN_SUFFIXES = {".md", ".markdown"}
CHECKPOINT_VERSION = 7
CHECKPOINT_FILE_SUFFIX = ".checkpoint.json"
WORK_DIRECTORY_SUFFIX = ".in-progress"
EXTERNAL_ASSET_DIRECTORY = "_external_assets"
MISSING_ASSET_REPORT = Path("missing_render_assets.json")


@dataclass(frozen=True, order=True)
class _MissingAsset:
    markdown: str
    reference: str
    resolved_path: str


@dataclass(frozen=True)
class ExportSummary:
    input_dir: Path
    output_dir: Path
    markdown_files: int
    copied_assets: int
    removed_blocks: int
    removed_lines: int
    source_characters: int
    output_characters: int
    missing_assets: int
    missing_asset_report: Path | None


def _validate_roots(input_dir: Path, output_dir: Path, overwrite: bool) -> None:
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if input_dir == output_dir or input_dir in output_dir.parents:
        raise ValueError(
            "Output directory must not be the input directory or inside it."
        )
    if output_dir in input_dir.parents:
        raise ValueError("Input directory must not be inside the output directory.")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {output_dir}")
    if output_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Output directory already exists: {output_dir}; "
            "use --overwrite to replace it."
        )


def _register_asset(
    assets: dict[Path, Path],
    destination: Path,
    source: Path,
) -> None:
    existing_source = assets.get(destination)
    if existing_source is not None and existing_source != source:
        raise RuntimeError(
            "Multiple source files map to the same output dependency: "
            f"{destination}"
        )
    assets[destination] = source


def _write_checkpoint(path: Path, state: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _load_checkpoint(
    path: Path,
    source_root: Path,
    destination_root: Path,
) -> dict:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read checkpoint {path}: {exc}") from exc
    if (
        not isinstance(state, dict)
        or state.get("version") != CHECKPOINT_VERSION
        or state.get("input_dir") != str(source_root)
        or state.get("output_dir") != str(destination_root)
        or not isinstance(state.get("files"), dict)
    ):
        raise RuntimeError(
            f"Checkpoint does not match this export: {path}; use --restart."
        )
    return state


def _prepare_checkpoint(
    source_root: Path,
    destination_root: Path,
    *,
    resume: bool,
    restart: bool,
) -> tuple[Path, Path, dict]:
    work_root = destination_root.parent / (
        f".{destination_root.name}{WORK_DIRECTORY_SUFFIX}"
    )
    checkpoint_path = destination_root.parent / (
        f".{destination_root.name}{CHECKPOINT_FILE_SUFFIX}"
    )
    if work_root.is_symlink() or checkpoint_path.is_symlink():
        raise RuntimeError(
            "Checkpoint paths must not be symbolic links; use a regular "
            "directory and file."
        )
    if restart:
        if work_root.is_dir():
            shutil.rmtree(work_root)
        elif work_root.exists():
            work_root.unlink()
        checkpoint_path.unlink(missing_ok=True)
        checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp").unlink(
            missing_ok=True
        )

    work_exists = work_root.exists()
    checkpoint_exists = checkpoint_path.is_file()
    if work_exists and not work_root.is_dir():
        raise RuntimeError(
            f"Checkpoint work path is not a directory: {work_root}; "
            "use --restart."
        )
    if work_exists != checkpoint_exists:
        raise RuntimeError(
            "Incomplete checkpoint state found; use --restart to rebuild it."
        )
    if work_exists and not resume:
        raise FileExistsError(
            f"Interrupted export found at {work_root}; use --resume or --restart."
        )
    if work_exists:
        state = _load_checkpoint(
            checkpoint_path,
            source_root,
            destination_root,
        )
        return work_root, checkpoint_path, state

    work_root.mkdir(parents=False)
    state = {
        "version": CHECKPOINT_VERSION,
        "input_dir": str(source_root),
        "output_dir": str(destination_root),
        "files": {},
    }
    _write_checkpoint(checkpoint_path, state)
    return work_root, checkpoint_path, state


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _collect_render_assets(
    markdown: str,
    markdown_path: Path,
    relative_markdown_path: Path,
    input_dir: Path,
) -> tuple[str, dict[Path, Path], tuple[_MissingAsset, ...]]:
    mapped_assets: dict[Path, Path] = {}
    missing_assets: set[_MissingAsset] = set()

    def mapper(reference: str) -> str | None:
        try:
            reference_path = Path(reference)
            if reference_path.is_absolute():
                logical_source = Path(os.path.abspath(reference_path))
            else:
                logical_source = Path(
                    os.path.abspath(markdown_path.parent / reference_path)
                )
            if not logical_source.is_file():
                missing_assets.add(
                    _MissingAsset(
                        markdown=relative_markdown_path.as_posix(),
                        reference=reference,
                        resolved_path=str(logical_source),
                    )
                )
                return None
            physical_source = logical_source.resolve()
            if not physical_source.is_file():
                missing_assets.add(
                    _MissingAsset(
                        markdown=relative_markdown_path.as_posix(),
                        reference=reference,
                        resolved_path=str(logical_source),
                    )
                )
                return None
        except (OSError, RuntimeError, ValueError):
            return None
        logical_inside_input = (
            logical_source == input_dir or input_dir in logical_source.parents
        )
        if logical_inside_input:
            destination = logical_source.relative_to(input_dir)
        elif physical_source == input_dir or input_dir in physical_source.parents:
            destination = physical_source.relative_to(input_dir)
        else:
            path_hash = _text_digest(str(logical_source))
            destination = (
                Path(EXTERNAL_ASSET_DIRECTORY)
                / path_hash
                / (logical_source.name or "asset")
            )
        mapped_assets[destination] = physical_source
        if not reference_path.is_absolute() and logical_inside_input:
            return None
        relative_parent = relative_markdown_path.parent.as_posix() or "."
        return posixpath.relpath(destination.as_posix(), relative_parent)

    rewritten = rewrite_local_render_references(markdown, mapper)
    return rewritten, mapped_assets, tuple(sorted(missing_assets))


def _completed_result(
    entry: object,
    source_digest: str,
    destination_file: Path,
    relative_markdown_path: Path,
) -> tuple[
    int,
    int,
    int,
    int,
    dict[Path, Path],
    tuple[_MissingAsset, ...],
] | None:
    if not isinstance(entry, dict) or entry.get("sha256") != source_digest:
        return None
    if destination_file.is_symlink() or not destination_file.is_file():
        return None
    numeric_fields = (
        "removed_blocks",
        "removed_lines",
        "source_characters",
        "output_characters",
    )
    if any(not isinstance(entry.get(field), int) for field in numeric_fields):
        return None
    raw_assets = entry.get("render_assets")
    if not isinstance(raw_assets, dict):
        return None
    render_assets: dict[Path, Path] = {}
    for destination_value, source_value in raw_assets.items():
        if not isinstance(destination_value, str) or not isinstance(
            source_value, str
        ):
            return None
        destination = Path(destination_value)
        source = Path(source_value)
        if (
            destination.is_absolute()
            or ".." in destination.parts
            or not source.is_absolute()
        ):
            return None
        if not source.is_file():
            return None
        render_assets[destination] = source
    raw_missing_assets = entry.get("missing_assets")
    if not isinstance(raw_missing_assets, list):
        return None
    missing_assets = []
    for raw_missing in raw_missing_assets:
        if not isinstance(raw_missing, dict):
            return None
        markdown = raw_missing.get("markdown")
        reference = raw_missing.get("reference")
        resolved_path = raw_missing.get("resolved_path")
        if (
            markdown != relative_markdown_path.as_posix()
            or not isinstance(reference, str)
            or not isinstance(resolved_path, str)
        ):
            return None
        resolved = Path(resolved_path)
        if not resolved.is_absolute() or resolved.is_file():
            return None
        missing_assets.append(
            _MissingAsset(
                markdown=markdown,
                reference=reference,
                resolved_path=resolved_path,
            )
        )
    cleaned_text = destination_file.read_text(encoding="utf-8")
    if len(cleaned_text) != entry["output_characters"]:
        return None
    if entry.get("output_sha256") != _text_digest(cleaned_text):
        return None
    return (
        entry["removed_blocks"],
        entry["removed_lines"],
        entry["source_characters"],
        entry["output_characters"],
        render_assets,
        tuple(sorted(set(missing_assets))),
    )


def _write_missing_asset_report(
    path: Path,
    missing_assets: set[_MissingAsset],
) -> None:
    payload = {
        "missing_assets": [
            {
                "markdown": missing.markdown,
                "reference": missing.reference,
                "resolved_path": missing.resolved_path,
            }
            for missing in sorted(missing_assets)
        ]
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _available_missing_asset_report(occupied: set[Path]) -> Path:
    candidate = MISSING_ASSET_REPORT
    suffix = 1
    while candidate in occupied:
        candidate = MISSING_ASSET_REPORT.with_name(
            f"{MISSING_ASSET_REPORT.stem}_{suffix}"
            f"{MISSING_ASSET_REPORT.suffix}"
        )
        suffix += 1
    return candidate


def _prune_staging(work_root: Path, retained_files: set[Path]) -> None:
    for path in sorted(work_root.rglob("*"), reverse=True):
        if path.is_file() or path.is_symlink():
            if path.relative_to(work_root) not in retained_files:
                path.unlink()
        elif path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass


def _remove_staging_symlinks(work_root: Path) -> None:
    for path in work_root.rglob("*"):
        if path.is_symlink():
            path.unlink()


def _asset_is_current(source: Path, destination: Path) -> bool:
    if destination.is_symlink() or not destination.is_file():
        return False
    source_stat = source.stat()
    destination_stat = destination.stat()
    return (
        source_stat.st_size == destination_stat.st_size
        and source_stat.st_mtime_ns == destination_stat.st_mtime_ns
    )


def export_cleaned_tree(
    input_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    overwrite: bool = False,
    resume: bool = False,
    restart: bool = False,
) -> ExportSummary:
    """Clean every Markdown file and atomically export its dependency tree."""
    source_root = Path(input_dir).expanduser().resolve()
    requested_destination = Path(output_dir).expanduser()
    if requested_destination.is_symlink():
        raise ValueError(
            f"Refusing to replace symbolic-link output: {requested_destination}"
        )
    destination_root = requested_destination.resolve()
    _validate_roots(source_root, destination_root, overwrite)
    if resume and restart:
        raise ValueError("resume and restart cannot both be enabled")
    markdown_files = sorted(
        path
        for path in source_root.rglob("*")
        if path.is_file() and path.suffix.lower() in MARKDOWN_SUFFIXES
    )
    if not markdown_files:
        raise ValueError(f"No Markdown files found below: {source_root}")

    destination_root.parent.mkdir(parents=True, exist_ok=True)
    work_root, checkpoint_path, checkpoint = _prepare_checkpoint(
        source_root,
        destination_root,
        resume=resume,
        restart=restart,
    )
    _remove_staging_symlinks(work_root)
    removed_blocks = 0
    removed_lines = 0
    source_characters = 0
    output_characters = 0
    asset_sources: dict[Path, Path] = {}
    missing_assets: set[_MissingAsset] = set()
    missing_asset_report: Path | None = None
    markdown_destinations: set[Path] = set()
    try:
        for markdown_file in markdown_files:
            source_text = markdown_file.read_text(encoding="utf-8")
            relative_path = markdown_file.relative_to(source_root)
            markdown_destinations.add(relative_path)
            destination_file = work_root / relative_path
            digest = _text_digest(source_text)
            completed = _completed_result(
                checkpoint["files"].get(relative_path.as_posix()),
                digest,
                destination_file,
                relative_path,
            )
            if completed is None:
                result = clean_markdown(source_text)
                cleaned_text, render_assets, file_missing_assets = (
                    _collect_render_assets(
                        result.text,
                        markdown_file,
                        relative_path,
                        source_root,
                    )
                )
                destination_file.parent.mkdir(parents=True, exist_ok=True)
                destination_file.write_text(cleaned_text, encoding="utf-8")
                completed = (
                    result.removed_blocks,
                    result.removed_lines,
                    len(source_text),
                    len(cleaned_text),
                    render_assets,
                    file_missing_assets,
                )
                checkpoint["files"][relative_path.as_posix()] = {
                    "sha256": digest,
                    "output_sha256": _text_digest(cleaned_text),
                    "removed_blocks": result.removed_blocks,
                    "removed_lines": result.removed_lines,
                    "source_characters": len(source_text),
                    "output_characters": len(cleaned_text),
                    "render_assets": {
                        destination.as_posix(): str(source)
                        for destination, source in render_assets.items()
                    },
                    "missing_assets": [
                        {
                            "markdown": missing.markdown,
                            "reference": missing.reference,
                            "resolved_path": missing.resolved_path,
                        }
                        for missing in file_missing_assets
                    ],
                }
                _write_checkpoint(checkpoint_path, checkpoint)

            (
                file_blocks,
                file_lines,
                source_size,
                output_size,
                render_assets,
                file_missing_assets,
            ) = completed
            removed_blocks += file_blocks
            removed_lines += file_lines
            source_characters += source_size
            output_characters += output_size
            missing_assets.update(file_missing_assets)
            for destination, source in render_assets.items():
                _register_asset(asset_sources, destination, source)

        asset_sources = {
            destination: source
            for destination, source in asset_sources.items()
            if destination not in markdown_destinations
        }

        current_markdown_keys = {
            path.as_posix() for path in markdown_destinations
        }
        checkpoint["files"] = {
            key: entry
            for key, entry in checkpoint["files"].items()
            if key in current_markdown_keys
        }
        _write_checkpoint(checkpoint_path, checkpoint)

        retained_files = markdown_destinations | set(asset_sources)
        if missing_assets:
            missing_asset_report = _available_missing_asset_report(
                retained_files
            )
            retained_files.add(missing_asset_report)
        _prune_staging(work_root, retained_files)
        if missing_asset_report is not None:
            _write_missing_asset_report(
                work_root / missing_asset_report,
                missing_assets,
            )
        for relative_destination, source in sorted(asset_sources.items()):
            destination_file = work_root / relative_destination
            if _asset_is_current(source, destination_file):
                continue
            if destination_file.is_symlink():
                destination_file.unlink()
            destination_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination_file)

        backup_root = None
        if destination_root.exists():
            backup_root = Path(
                tempfile.mkdtemp(
                    prefix=f".{destination_root.name}.backup-",
                    dir=destination_root.parent,
                )
            )
            backup_root.rmdir()
            destination_root.replace(backup_root)
        try:
            work_root.replace(destination_root)
        except Exception:
            if backup_root is not None and backup_root.exists():
                backup_root.replace(destination_root)
            raise
        checkpoint_path.unlink(missing_ok=True)
        if backup_root is not None:
            shutil.rmtree(backup_root, ignore_errors=True)
    except Exception:
        checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp").unlink(
            missing_ok=True
        )
        raise

    return ExportSummary(
        input_dir=source_root,
        output_dir=destination_root,
        markdown_files=len(markdown_files),
        copied_assets=len(asset_sources),
        removed_blocks=removed_blocks,
        removed_lines=removed_lines,
        source_characters=source_characters,
        output_characters=output_characters,
        missing_assets=len(missing_assets),
        missing_asset_report=(
            destination_root / missing_asset_report
            if missing_asset_report is not None
            else None
        ),
    )
