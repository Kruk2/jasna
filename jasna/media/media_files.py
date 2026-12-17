# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import re
import sys
from pathlib import Path

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)
VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm"}
)
MEDIA_EXTENSIONS: frozenset[str] = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def file_dialog_patterns(extensions: frozenset[str]) -> str:
    return " ".join(f"*{extension}" for extension in sorted(extensions))


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def is_media(path: str | Path) -> bool:
    return Path(path).suffix.lower() in MEDIA_EXTENSIONS


def classify_folder(folder: str | Path) -> tuple[list[Path], list[Path]]:
    """Return ``(images, videos)`` — sorted top-level media files in ``folder``."""
    folder = Path(folder)
    entries = sorted(p for p in folder.iterdir() if p.is_file())
    images = [p for p in entries if is_image(p)]
    videos = [p for p in entries if is_video(p)]
    return images, videos


def folder_media_in_processing_order(folder: str | Path) -> list[Path]:
    """Return recursive media files grouped by model type: images first, then videos."""
    folder = Path(folder)

    def sort_key(path: Path) -> tuple[int, str]:
        relative = path.relative_to(folder)
        return len(relative.parts), relative.as_posix().casefold()

    entries = sorted((p for p in folder.rglob("*") if p.is_file()), key=sort_key)
    images = [p for p in entries if is_image(p)]
    videos = [p for p in entries if is_video(p)]
    return images + videos


def folder_output_path(output_dir: str | Path, input_path: str | Path, output_pattern: str | None = None) -> Path:
    """Per-file output path for folder batches.

    Without a pattern, writes ``<output_dir>/<stem>_out<ext>``. With a pattern,
    replaces ``{original}`` with the input stem. Image outputs keep their source
    extension; video outputs use the pattern extension when one is provided.
    """
    input_path = Path(input_path)
    if not output_pattern:
        return Path(output_dir) / f"{input_path.stem}_out{input_path.suffix}"

    pattern_suffix = Path(output_pattern.replace("{original}", "x")).suffix
    output_name = output_pattern.replace("{original}", input_path.stem)
    if is_image(input_path) or not pattern_suffix:
        if pattern_suffix:
            output_name = output_name[: -len(pattern_suffix)]
        output_name += input_path.suffix
    return Path(output_dir) / output_name


def path_collision_key(path: Path) -> str:
    """A key equal for two paths that name the same file."""
    key = str(path.resolve(strict=False))
    return key.casefold() if sys.platform == "win32" else key


def is_unique_path_of(candidate: Path, path: Path) -> bool:
    """Whether ``candidate`` is ``path`` or a name ``unique_path(path)`` can return."""
    return candidate.parent == path.parent and candidate.suffix == path.suffix and (
        re.fullmatch(rf"{re.escape(path.stem)}(?: \(\d+\))?", candidate.stem) is not None
    )


def unique_path(path: Path) -> Path:
    """Return ``path``, or ``<stem> (N)<suffix>`` for the first N that does not exist."""
    if not path.exists():
        return path
    for counter in range(1, 10000):
        candidate = path.with_name(f"{path.stem} ({counter}){path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find unique filename after 9999 attempts: {path}")
