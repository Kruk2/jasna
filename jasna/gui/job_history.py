# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Finished queue jobs in history.json beside queue.json, newest first."""

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from jasna import os_utils
from jasna.gui.job_log import job_log_path
from jasna.gui.models import JobItem, JobStatus
from jasna.gui.saved_queue import optional, optional_path, job_to_dict

logger = logging.getLogger(__name__)

HISTORY_FORMAT = 1
HISTORY_LIMIT = 500
ERROR_LINE_LIMIT = 200


@dataclass(frozen=True)
class HistoryEntry:
    input: Path
    output: Path | None
    status: JobStatus
    started_at: float
    ended_at: float
    active_seconds: float
    preset: str | None  # None: "Current settings"
    error: str
    log: Path | None
    job: dict  # saved_queue.job_to_dict, so the job can be queued again


def get_history_path() -> Path:
    return os_utils.get_user_config_dir("jasna") / "history.json"


def entry_from_job(job: JobItem, status: JobStatus, message: str, ended_at: float, active_seconds: float) -> HistoryEntry:
    """The history entry of a job that just ended with ``status``; ``message`` is its progress update's message."""
    output = job.output_path or job.unfinished_output
    log = None if output is None else job_log_path(output)
    lines = message.strip().splitlines()
    return HistoryEntry(
        input=job.path,
        output=output,
        status=status,
        started_at=job.started_at,
        ended_at=ended_at,
        active_seconds=active_seconds,
        preset=job.preset,
        error=lines[0][:ERROR_LINE_LIMIT] if lines else "",
        log=log if log is not None and log.is_file() else None,
        job=job_to_dict(job),
    )


def entry_to_dict(entry: HistoryEntry) -> dict:
    return {
        "input": str(entry.input),
        "output": None if entry.output is None else str(entry.output),
        "status": entry.status.value,
        "started_at": entry.started_at,
        "ended_at": entry.ended_at,
        "active_seconds": entry.active_seconds,
        "preset": entry.preset,
        "error": entry.error,
        "log": None if entry.log is None else str(entry.log),
        "job": entry.job,
    }


def entry_from_dict(data: dict) -> HistoryEntry:
    """Raises KeyError, TypeError or ValueError on bad data."""
    if not isinstance(data["job"], dict) or not isinstance(data["error"], str):
        raise TypeError("unexpected history entry")
    return HistoryEntry(
        input=Path(data["input"]),
        output=optional_path(data["output"]),
        status=JobStatus(data["status"]),
        started_at=float(data["started_at"]),
        ended_at=float(data["ended_at"]),
        active_seconds=float(data["active_seconds"]),
        preset=optional(data["preset"], str),
        error=data["error"],
        log=optional_path(data["log"]),
        job=data["job"],
    )


def format_period(started_at: float, ended_at: float) -> str:
    """"2026-12-02 01:14 → 03:52" in local time, the same in every language; the end names its date only
    when it differs."""
    start, end = datetime.fromtimestamp(started_at), datetime.fromtimestamp(ended_at)
    end_format = "%H:%M" if end.date() == start.date() else "%Y-%m-%d %H:%M"
    return f"{start:%Y-%m-%d %H:%M} → {end:{end_format}}"


_UNREADABLE = (OSError, ValueError, KeyError, TypeError)


def _read_history(path: Path) -> list[HistoryEntry]:
    """Newest first, without the entries that cannot be read (logged); raises one of ``_UNREADABLE``
    when the file cannot be read as a whole."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data["format"] != HISTORY_FORMAT:
        raise ValueError(f"unknown history format {data['format']!r}")
    entries = []
    for raw in data["entries"]:
        try:
            entries.append(entry_from_dict(raw))
        except _UNREADABLE as e:
            logger.warning("Dropped an unreadable job history entry in %s: %s", path, e)
    return entries


def load_history() -> list[HistoryEntry]:
    """Newest first; empty when nothing was saved or the file cannot be read."""
    path = get_history_path()
    if not path.exists():
        return []
    try:
        return _read_history(path)
    except _UNREADABLE as e:
        logger.warning("Could not read the job history from %s, starting with an empty history: %s", path, e)
        return []


def _save_history(entries: list[HistoryEntry]) -> None:
    path = get_history_path()
    data = {"format": HISTORY_FORMAT, "entries": [entry_to_dict(entry) for entry in entries]}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with os_utils.atomic_write(path, "wb") as f:
            f.write(json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
    except OSError as e:
        logger.warning("Could not save the job history to %s: %s", path, e)


def add_to_history(entry: HistoryEntry) -> None:
    """Puts ``entry`` first; a history file that cannot be read is moved aside to history.json.bad first."""
    path = get_history_path()
    entries = []
    if path.exists():
        try:
            entries = _read_history(path)
        except _UNREADABLE as e:
            kept = path.with_name(path.name + ".bad")
            try:
                os.replace(path, kept)
            except OSError as move_error:
                logger.warning("Could not save the job history: %s cannot be read (%s) or moved: %s", path, e, move_error)
                return
            logger.warning("Could not read the job history from %s (%s); it was moved to %s", path, e, kept)
    _save_history([entry, *entries][:HISTORY_LIMIT])


def clear_history() -> None:
    _save_history([])
