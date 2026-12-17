# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import time
import webbrowser
from tkinter import messagebox

import pytest

from jasna import license_status, update_check, updater
from jasna.gui.components import CloseWhileProcessingDialog, OptionsDialog
from jasna.locales import TRANSLATIONS, t
from jasna.gui.update_dialog import UpdateDialog, update_offer
from jasna.gui.tray import TraySupport
from jasna.updater import UpdateError
from jasna.user_settings import read_settings, update_settings

TRAY = TraySupport(available=True, has_menu=True)


def chip_shown(app) -> bool:
    return app._header_bar._update_chip.winfo_manager() == "pack"


def refuse_to_answer():
    pytest.fail("the update check asked the release service")


def open_update_dialog(app, settle) -> UpdateDialog:
    app._header_bar._update_chip.invoke()
    settle(app)
    return next(child for child in app.winfo_children() if isinstance(child, UpdateDialog))


def test_a_newer_release_shows_a_header_chip_whose_dialog_opens_its_release_page(
    make_jasna_app, settle_activation, monkeypatch
):
    monkeypatch.setattr(update_check, "fetch_latest_release", lambda: "99.0.0")
    opened = []
    monkeypatch.setattr(webbrowser, "open", opened.append)

    app = make_jasna_app()
    settle_activation(app)

    assert chip_shown(app)
    assert "99.0.0" in app._header_bar._update_chip.cget("text")
    open_update_dialog(app, settle_activation).release_notes_button.invoke()
    assert opened == [update_check.release_page_url("99.0.0")]


@pytest.mark.parametrize(
    ("payload", "error", "processing", "expected"),
    [
        (None, None, False, ("update_needs_full_download", "hidden")),
        ({"to": "99.0.0"}, UpdateError("offline"), False, ("update_needs_full_download", "hidden")),
        ({"to": "99.0.0"}, None, True, ("update_busy", "disabled")),
        ({"to": "99.0.0"}, None, False, ("update_ready", "normal")),
    ],
)
def test_update_offer(payload, error, processing, expected):
    assert update_offer(payload, error, processing) == expected


def test_an_install_that_cannot_update_itself_offers_only_the_release_page(
    make_jasna_app, settle_activation, monkeypatch
):
    monkeypatch.setattr(update_check, "fetch_latest_release", lambda: "99.0.0")
    monkeypatch.setattr(updater, "find_update", lambda version: None)
    app = make_jasna_app()
    settle_activation(app)

    dialog = open_update_dialog(app, settle_activation)

    assert dialog.message.cget("text") == t("update_needs_full_download")
    assert not dialog.update_button.winfo_manager()


def test_update_now_waits_while_a_job_is_processing(make_jasna_app, settle_activation, monkeypatch):
    monkeypatch.setattr(update_check, "fetch_latest_release", lambda: "99.0.0")
    monkeypatch.setattr(updater, "find_update", lambda version: {"to": version})
    app = make_jasna_app()
    settle_activation(app)
    monkeypatch.setattr(app._processor, "is_running", lambda: True)

    dialog = open_update_dialog(app, settle_activation)

    assert dialog.message.cget("text") == t("update_busy")
    assert dialog.update_button.cget("state") == "disabled"


def test_a_failed_download_says_so_and_keeps_jasna_open(make_jasna_app, settle_activation, monkeypatch, caplog):
    monkeypatch.setattr(update_check, "fetch_latest_release", lambda: "99.0.0")
    monkeypatch.setattr(updater, "find_update", lambda version: {"to": version})

    def fail(payload, progress):
        raise UpdateError("no space left")

    monkeypatch.setattr(updater, "stage_update", fail)
    app = make_jasna_app()
    settle_activation(app)
    dialog = open_update_dialog(app, settle_activation)

    dialog.update_button.invoke()
    settle_activation(app)

    assert dialog.message.cget("text") == t("update_failed")
    assert "no space left" in caplog.text
    assert not dialog.update_button.winfo_manager()
    assert app.children


def stage_updates(monkeypatch, folder) -> list:
    """Update now stages the release in ``folder``; returns the started update helpers."""
    monkeypatch.setattr(update_check, "fetch_latest_release", lambda: "99.0.0")
    monkeypatch.setattr(updater, "find_update", lambda version: {"to": version})

    def stage(payload, progress):
        progress(50, 100)
        return folder

    started = []
    monkeypatch.setattr(updater, "stage_update", stage)
    monkeypatch.setattr(updater, "start_update_helper", lambda folder, relaunch: started.append((folder, relaunch)))
    return started


def test_update_now_starts_the_staged_update_and_closes_jasna(
    make_jasna_app, settle_activation, monkeypatch, tmp_path
):
    started = stage_updates(monkeypatch, tmp_path / "99.0.0")
    app = make_jasna_app()
    settle_activation(app)
    dialog = open_update_dialog(app, settle_activation)

    dialog.update_button.invoke()
    settle_activation(app)

    assert started == [(tmp_path / "99.0.0", True)]
    assert not app.children


def test_an_update_helper_that_cannot_start_still_closes_jasna(
    make_jasna_app, settle_activation, monkeypatch, tmp_path, caplog
):
    stage_updates(monkeypatch, tmp_path / "99.0.0")

    def refuse(folder, relaunch):
        raise OSError("permission denied")

    monkeypatch.setattr(updater, "start_update_helper", refuse)
    app = make_jasna_app()
    settle_activation(app)
    dialog = open_update_dialog(app, settle_activation)

    dialog.update_button.invoke()
    settle_activation(app)

    assert not app.children
    assert "Could not start the update" in caplog.text


def test_the_next_start_says_the_update_was_not_installed_and_offers_its_release_page(
    make_jasna_app, settle_activation, monkeypatch, tmp_path
):
    folder = updater.updates_dir() / "99.0.0"
    folder.mkdir(parents=True)
    monkeypatch.setattr(updater, "install_dir", lambda: tmp_path / "install")
    monkeypatch.setattr(updater, "start_outliving_jasna", lambda command: None)  # it never runs
    updater.start_update_helper(folder, relaunch=True)
    asked, opened = [], []
    monkeypatch.setattr(messagebox, "askyesno", lambda title, message, **_kwargs: asked.append(message) or True)
    monkeypatch.setattr(webbrowser, "open", opened.append)

    app = make_jasna_app()
    settle_activation(app)

    assert asked == [f"{t('update_not_installed', version='99.0.0')}\n\n{t('update_open_release_page')}"]
    assert opened == [update_check.release_page_url("99.0.0")]


def test_a_close_kept_open_installs_the_update_on_the_next_close(
    make_jasna_app, settle_activation, monkeypatch, tmp_path
):
    started = stage_updates(monkeypatch, tmp_path / "99.0.0")
    app = make_jasna_app()
    settle_activation(app)
    dialog = open_update_dialog(app, settle_activation)
    app._dlss5_runtime.percent = 40
    monkeypatch.setattr(messagebox, "askyesno", lambda *_args, **_kwargs: False)

    dialog.update_button.invoke()
    settle_activation(app)

    assert (started, dialog.message.cget("text")) == ([], t("update_on_close"))
    monkeypatch.setattr(messagebox, "askyesno", lambda *_args, **_kwargs: True)
    app._on_close()
    assert started == [(tmp_path / "99.0.0", True)]
    assert not app.children


def test_a_job_started_during_the_download_is_asked_about_before_closing(
    make_jasna_app, settle_activation, monkeypatch, tmp_path
):
    started = stage_updates(monkeypatch, tmp_path / "99.0.0")
    app = make_jasna_app()
    settle_activation(app)
    dialog = open_update_dialog(app, settle_activation)
    monkeypatch.setattr(app._processor, "is_running", lambda: True)

    dialog.update_button.invoke()
    settle_activation(app)

    assert (started, dialog.message.cget("text")) == ([], t("update_on_close"))
    [asked] = [child for child in app.winfo_children() if isinstance(child, CloseWhileProcessingDialog)]
    asked.quit_button.invoke()
    assert started == [(tmp_path / "99.0.0", True)]
    assert not app.children


def test_update_now_is_offered_once_processing_ends(make_jasna_app, settle_activation, monkeypatch):
    monkeypatch.setattr(update_check, "fetch_latest_release", lambda: "99.0.0")
    monkeypatch.setattr(updater, "find_update", lambda version: {"to": version})
    app = make_jasna_app()
    settle_activation(app)
    processing = [True]
    monkeypatch.setattr(app._processor, "is_running", lambda: processing[0])
    dialog = open_update_dialog(app, settle_activation)

    dialog._offer_once_idle()
    assert dialog.update_button.cget("state") == "disabled"
    processing[0] = False
    dialog._offer_once_idle()

    assert (dialog.message.cget("text"), dialog.update_button.cget("state")) == (t("update_ready"), "normal")


def test_no_chip_without_a_newer_release(make_jasna_app, settle_activation):
    app = make_jasna_app()
    settle_activation(app)

    assert not chip_shown(app)


def test_the_chip_shows_the_remembered_release_without_asking_again(make_jasna_app, settle_activation, monkeypatch):
    update_settings(update_checked_at=time.time(), latest_release="99.0.0")
    monkeypatch.setattr(update_check, "fetch_latest_release", refuse_to_answer)

    app = make_jasna_app()
    settle_activation(app)

    assert chip_shown(app)


def test_turning_the_check_off_hides_the_chip_and_on_shows_it_again(make_jasna_app, settle_activation, monkeypatch):
    monkeypatch.setattr(update_check, "fetch_latest_release", lambda: "99.0.0")
    app = make_jasna_app()
    settle_activation(app)
    dialog = OptionsDialog(app, TRAY, app._on_update_check_changed, (), None)

    dialog.switches["check_for_updates"]._toggle()
    settle_activation(app)
    assert read_settings()["check_for_updates"] is False
    assert not chip_shown(app)

    dialog.switches["check_for_updates"]._toggle()
    settle_activation(app)
    assert read_settings()["check_for_updates"] is True
    assert chip_shown(app)
    dialog.destroy()


def test_the_options_dialog_has_the_update_check_on_by_default(tk_root, user_config_dir):
    changes = []
    dialog = OptionsDialog(tk_root, TRAY, changes.append, (), None)

    assert dialog.switches["check_for_updates"].get() == 1
    dialog.switches["check_for_updates"]._toggle()
    dialog.destroy()

    assert changes == [False]
    reopened = OptionsDialog(tk_root, TRAY, changes.append, (), None)
    assert reopened.switches["check_for_updates"].get() == 0
    reopened.destroy()


@pytest.mark.parametrize("license_info", [(False, None), (True, "online")])
@pytest.mark.parametrize("lang", sorted(TRANSLATIONS))
def test_the_whole_header_fits_the_default_window_with_a_new_release_shown(
    lang, license_info, gui_language, make_jasna_app, settle_activation, show_window, monkeypatch
):
    gui_language(lang)
    monkeypatch.setattr(update_check, "fetch_latest_release", lambda: "99.0.0")
    monkeypatch.setattr(license_status, "read_license_info", lambda: license_info)

    app = make_jasna_app()
    settle_activation(app)
    app._header_bar._status_pill.set_status("PROCESSING", "#ffffff")
    show_window(app)

    window_right = app.winfo_rootx() + app.winfo_width()
    status_right = app._header_bar._status_pill.winfo_rootx() + app._header_bar._status_pill.winfo_width()
    assert chip_shown(app)
    assert app._header_bar._update_chip.winfo_rootx() + app._header_bar._update_chip.winfo_width() <= window_right
    assert status_right < app._header_bar._lang_dropdown.master.winfo_rootx()
