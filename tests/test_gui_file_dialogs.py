# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""File dialogs on a KDE session: a stand-in ``kdialog`` on PATH answers like the real one."""

import os
import sys
import tkinter

import pytest

from jasna.gui import file_dialogs

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="kdialog is the Linux KDE dialog")

VIDEOS = [("Videos", "*.mp4 *.mkv"), ("All files", "*.*")]


@pytest.fixture
def kdialog(tmp_path, monkeypatch):
    """Puts a ``kdialog`` on PATH that prints ``answer`` and exits with ``exit_code``; returns
    the arguments of its last run."""
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setattr(file_dialogs, "_last_folder", "")
    folder = tmp_path / "bin"
    folder.mkdir()
    arguments = tmp_path / "arguments"

    def install(answer: str, exit_code: int = 0):
        script = folder / "kdialog"
        script.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{arguments}"\nprintf "{answer}"\nexit {exit_code}\n')
        script.chmod(0o755)
        monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
        return lambda: arguments.read_text().splitlines()

    return install


@pytest.mark.parametrize(
    ("filetypes", "expected"),
    [
        ([("Videos", "*.mp4 *.mkv")], "Videos (*.mp4 *.mkv)"),
        (VIDEOS, "Videos (*.mp4 *.mkv)|All files (*)"),
    ],
)
def test_tk_file_types_become_a_kdialog_filter(filetypes, expected):
    assert file_dialogs.kdialog_filter(filetypes) == expected


def test_kde_dialog_gives_every_picked_file(tk_root, kdialog):
    kdialog("/videos/a.mp4\\n/videos/b with space.mkv\\n")

    assert file_dialogs.ask_open_files(parent=tk_root, title="Pick", filetypes=VIDEOS) == (
        "/videos/a.mp4",
        "/videos/b with space.mkv",
    )


def test_kde_dialog_gives_one_file_and_a_folder_without_its_last_slash(tk_root, kdialog):
    kdialog("/videos/a.mp4\\n")
    file = file_dialogs.ask_open_file(parent=tk_root, title="Pick", filetypes=VIDEOS)
    kdialog("/videos/out/\\n")
    folder = file_dialogs.ask_folder(parent=tk_root, title="Pick")

    assert (file, folder) == ("/videos/a.mp4", "/videos/out")


def _ignores_input(window) -> bool:
    return window.tk.getboolean(window.tk.call("tk", "busy", "status", window))


@pytest.mark.parametrize("tkinter_has_busy_methods", [True, False], ids=["python-3.13", "python-3.12"])
def test_open_window_ignores_input_only_while_the_kde_dialog_is_open(
    tk_root, show_window, kdialog, monkeypatch, tkinter_has_busy_methods
):
    """Python 3.12, which the Linux AMD release runs on, has no ``tk_busy`` methods on its widgets."""
    if not tkinter_has_busy_methods:
        for name in ("tk_busy_hold", "busy_hold", "tk_busy_forget", "busy_forget"):
            monkeypatch.delattr(tkinter.Misc, name, raising=False)
    show_window(tk_root)
    kdialog("/videos/a.mp4\\n")
    while_open = []
    tk_root.after(0, lambda: while_open.append(_ignores_input(tk_root)))

    picked = file_dialogs.ask_open_file(parent=tk_root, title="Pick", filetypes=VIDEOS)

    assert (picked, while_open, _ignores_input(tk_root)) == ("/videos/a.mp4", [True], False)


def test_cancelled_kde_dialog_gives_nothing(tk_root, kdialog):
    kdialog("", exit_code=1)

    assert file_dialogs.ask_open_file(parent=tk_root, title="Pick", filetypes=VIDEOS) == ""
    assert file_dialogs.ask_open_files(parent=tk_root, title="Pick", filetypes=VIDEOS) == ()
    assert file_dialogs.ask_folder(parent=tk_root, title="Pick") == ""
    assert file_dialogs.ask_save_file(parent=tk_root, filetypes=VIDEOS, defaultextension=".txt") == ""


@pytest.mark.parametrize(("typed", "saved"), [("/logs/jasna", "/logs/jasna.txt"), ("/logs/jasna.log", "/logs/jasna.log")])
def test_saved_file_gets_the_default_extension_only_without_one(tk_root, kdialog, typed, saved):
    kdialog(f"{typed}\\n")

    assert file_dialogs.ask_save_file(parent=tk_root, filetypes=[("Text", "*.txt")], defaultextension=".txt") == saved


def test_next_kde_dialog_starts_in_the_folder_of_the_last_pick(tk_root, kdialog, tmp_path):
    arguments = kdialog(f"{tmp_path}/a.mp4\\n")
    file_dialogs.ask_open_file(parent=tk_root, title="Pick", filetypes=VIDEOS)
    file_dialogs.ask_folder(parent=tk_root, title="Pick")

    assert arguments()[-1] == str(tmp_path)


def test_failing_kde_dialog_falls_back_to_the_tk_dialog(tk_root, kdialog, monkeypatch):
    kdialog("", exit_code=2)
    monkeypatch.setattr("tkinter.filedialog.askopenfilename", lambda **_options: "/from/tk.mp4")

    assert file_dialogs.ask_open_file(parent=tk_root, title="Pick", filetypes=VIDEOS) == "/from/tk.mp4"


def test_other_desktops_get_the_tk_dialog(tk_root, kdialog, monkeypatch):
    kdialog("/from/kde.mp4\\n")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "GNOME")
    monkeypatch.setattr("tkinter.filedialog.askopenfilename", lambda **_options: "/from/tk.mp4")

    assert file_dialogs.ask_open_file(parent=tk_root, title="Pick", filetypes=VIDEOS) == "/from/tk.mp4"
