# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""File dialogs: KDE Plasma's own through ``kdialog``, Tk's everywhere else."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import filedialog
from typing import Sequence

from jasna.os_utils import host_program_environment

logger = logging.getLogger(__name__)

FileTypes = Sequence[tuple[str, str]]

_POLL_MS = 50
_KDIALOG_CANCELLED = 1
_last_folder = ""


def kdialog_filter(filetypes: FileTypes) -> str:
    """Tk file types as kdialog's filter, ``Videos (*.mp4 *.mkv)|All files (*)``. Tk's ``*.*`` is
    every file; Qt would hide the names without a dot."""
    return "|".join(
        f"{label} ({' '.join('*' if pattern == '*.*' else pattern for pattern in patterns.split())})"
        for label, patterns in filetypes
    )


def _kdialog() -> str | None:
    if sys.platform != "linux" or "KDE" not in os.environ.get("XDG_CURRENT_DESKTOP", "").split(":"):
        return None
    return shutil.which("kdialog")


def _open_windows(root: tk.Misc) -> list[tk.Misc]:
    windows, pending = [], [root]
    while pending:
        widget = pending.pop()
        if isinstance(widget, (tk.Tk, tk.Toplevel)) and widget.winfo_viewable():
            windows.append(widget)
        pending.extend(widget.winfo_children())
    return windows


def _picked_in_kde(parent: tk.Misc, title: str, arguments: list[str]) -> list[str] | None:
    """The paths picked in KDE's dialog, none when the user cancelled; None when the dialog is
    not there or did not run, so the caller opens Tk's. Jasna's windows keep drawing and take no
    clicks while it is open."""
    kdialog = _kdialog()
    if kdialog is None:
        return None
    command = [kdialog, *(("--title", title) if title else ()), *arguments]
    with tempfile.TemporaryFile("w+", encoding="utf-8") as output:
        try:
            dialog = subprocess.Popen(
                command, stdout=output, stderr=subprocess.DEVNULL, env=host_program_environment()
            )
        except OSError:
            logger.warning("Could not start kdialog; using the built-in file dialog", exc_info=True)
            return None
        closed = tk.BooleanVar(parent, False)

        def poll() -> None:
            if dialog.poll() is None:
                parent.after(_POLL_MS, poll)
            else:
                closed.set(True)

        windows = _open_windows(parent.nametowidget("."))
        # Tk's own command: tkinter has no tk_busy methods before Python 3.13.
        for window in windows:
            window.tk.call("tk", "busy", "hold", window)
        try:
            # The first check runs inside the wait: a flag set before it would never end it.
            parent.after(_POLL_MS, poll)
            parent.wait_variable(closed)
        finally:
            if dialog.poll() is None:  # Jasna was closed while the dialog was open
                dialog.terminate()
        for window in windows:
            window.tk.call("tk", "busy", "forget", window)
        if dialog.returncode == _KDIALOG_CANCELLED:
            return []
        if dialog.returncode != 0:
            logger.warning("kdialog failed (exit code %s); using the built-in file dialog", dialog.returncode)
            return None
        output.seek(0)
        return output.read().splitlines()


def _start_folder(initialdir: str) -> str:
    return initialdir if os.path.isdir(initialdir) else _last_folder or str(Path.home())


def _remember_folder(folder: str) -> None:
    global _last_folder
    _last_folder = folder


def ask_open_file(*, parent: tk.Misc, title: str, filetypes: FileTypes, initialdir: str = "") -> str:
    """The file the user picked, "" when cancelled."""
    picked = _picked_in_kde(parent, title, ["--getopenfilename", _start_folder(initialdir), kdialog_filter(filetypes)])
    if picked is None:
        start = {"initialdir": initialdir} if initialdir else {}
        return filedialog.askopenfilename(parent=parent, title=title, filetypes=filetypes, **start)
    if not picked:
        return ""
    _remember_folder(os.path.dirname(picked[0]))
    return picked[0]


def ask_open_files(*, parent: tk.Misc, title: str, filetypes: FileTypes) -> tuple[str, ...]:
    """The files the user picked, none when cancelled."""
    picked = _picked_in_kde(
        parent,
        title,
        ["--getopenfilename", _start_folder(""), kdialog_filter(filetypes), "--multiple", "--separate-output"],
    )
    if picked is None:
        return tuple(filedialog.askopenfilenames(parent=parent, title=title, filetypes=filetypes))
    if picked:
        _remember_folder(os.path.dirname(picked[0]))
    return tuple(picked)


def ask_folder(*, parent: tk.Misc, title: str) -> str:
    """The folder the user picked, "" when cancelled."""
    picked = _picked_in_kde(parent, title, ["--getexistingdirectory", _start_folder("")])
    if picked is None:
        return filedialog.askdirectory(parent=parent, title=title)
    if not picked:
        return ""
    folder = picked[0].rstrip("/") or "/"
    _remember_folder(folder)
    return folder


def ask_save_file(*, parent: tk.Misc, filetypes: FileTypes, defaultextension: str) -> str:
    """The file to write, with ``defaultextension`` when the user typed none; "" when cancelled."""
    picked = _picked_in_kde(parent, "", ["--getsavefilename", _start_folder("") + "/", kdialog_filter(filetypes)])
    if picked is None:
        return filedialog.asksaveasfilename(parent=parent, filetypes=filetypes, defaultextension=defaultextension)
    if not picked:
        return ""
    _remember_folder(os.path.dirname(picked[0]))
    return picked[0] if Path(picked[0]).suffix else picked[0] + defaultextension
