# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Resumable, sha256-verified downloads with source fallback: the LTX model files, updates and the
DLSS 5 runtime."""
from __future__ import annotations

import hashlib
import http.client
import logging
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import certifi

from jasna.os_utils import commit_file

logger = logging.getLogger(__name__)

HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
NETWORK_ERRORS = (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError)

DownloadProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True)
class DownloadableFile:
    name: str
    size_bytes: int
    sha256: str


def download_size_text(files: list[DownloadableFile]) -> str:
    return f"{sum(f.size_bytes for f in files) / 1e9:.1f} GB"


def mirror_preferred() -> bool:
    """Whether downloads try ``HF_MIRROR_ENDPOINT`` first: for users of the Chinese UI, who reach it best."""
    from jasna.user_settings import user_language

    return user_language() == "zh"


def _open_download(url: str, offset: int, context: ssl.SSLContext):
    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    response = urllib.request.urlopen(request, timeout=30, context=context)
    if response.status != 206:
        return response, 0
    if offset and not (response.headers.get("Content-Range") or "").startswith(f"bytes {offset}-"):
        response.close()  # a range other than the one asked for can't extend the partial file
        return _open_download(url, 0, context)
    return response, offset


def download_files(
    directory: Path,
    files: list[DownloadableFile],
    progress_callback: DownloadProgressCallback | None,
    *,
    sources: Sequence[str],
    manual_step: str | None = None,
) -> None:
    """Download ``files`` into ``directory``, verifying each sha256 before it replaces
    anything. Each file is fetched from ``{source}/{name}``, trying the next source when one is
    unreachable. An interrupted download resumes from its ``.part`` file.
    ``progress_callback(done_bytes, total_bytes)`` covers all files together. ``manual_step``
    is what a failed download tells the user to do with a file fetched by hand, when that is
    more than putting it in ``directory``."""
    context = ssl.create_default_context(cafile=certifi.where())
    directory.mkdir(parents=True, exist_ok=True)
    total = sum(f.size_bytes for f in files)
    done = 0
    for file in files:
        target = directory / file.name
        partial = target.with_name(target.name + ".part")
        manual_hint = (
            f"Download it yourself from {sources[0]}/{file.name} and {manual_step or f'put it in {directory}'}"
        )
        for attempt in range(2):
            for source, fallback in zip(sources, (*sources[1:], None)):
                url = f"{source}/{file.name}"
                offset = partial.stat().st_size if partial.is_file() else 0
                if offset >= file.size_bytes or attempt:
                    offset = 0
                logger.info("Downloading %s", url)
                try:
                    response, offset = _open_download(url, offset, context)
                    with response:
                        digest = hashlib.sha256()
                        if offset:
                            with partial.open("rb") as resumed:
                                digest = hashlib.file_digest(resumed, "sha256")
                        received = offset
                        with partial.open("ab" if offset else "wb") as out:
                            while chunk := response.read(1 << 22):
                                out.write(chunk)
                                digest.update(chunk)
                                received += len(chunk)
                                if received > file.size_bytes:
                                    break  # more than the file holds: the checksum below fails
                                if progress_callback is not None:
                                    progress_callback(done + received, total)
                    break
                except NETWORK_ERRORS as error:
                    if fallback is None:
                        raise RuntimeError(f"Could not download {file.name} ({error}). {manual_hint}.") from error
                    logger.warning("Downloading %s failed (%s); trying %s", url, error, fallback)
            if digest.hexdigest() == file.sha256:
                break
            partial.unlink()
            if not offset:
                raise RuntimeError(f"{file.name} is corrupted (checksum mismatch). The download was deleted. {manual_hint}.")
            # A stale .part (power loss, or the file republished under the same name) poisons a resume.
            logger.warning("Resumed download of %s failed its checksum; downloading it again from the start", file.name)
        done += received
        commit_file(partial, target)
