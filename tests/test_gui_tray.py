# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import os

import pytest

from jasna.gui import tray
from jasna.gpu_choice import limit_cuda_to_chosen_gpu
from jasna.gui.components import OptionsDialog, gpu_labels
from jasna.locales import t
from jasna import nvidia_gpus
from jasna.nvidia_gpus import NvidiaGpu
from jasna.user_settings import read_settings, update_settings
from jasna.gui.tray import TraySupport
from factories import label_texts, pick


class FakeTrayIcon:
    """Records what the tray shows; tests click it on their own thread instead of the tray's."""

    def __init__(self, image, title, on_open, on_quit):
        self.title = title
        self.on_open = on_open
        self.on_quit = on_quit
        self.running = False

    def run_detached(self):
        self.running = True

    def stop(self):
        self.running = False


@pytest.fixture
def fake_tray(monkeypatch):
    icons = []
    monkeypatch.setattr(tray, "_create_icon", lambda *args: icons.append(FakeTrayIcon(*args)) or icons[-1])
    monkeypatch.setattr(tray, "tray_support", lambda: TraySupport(available=True, has_menu=True))
    return icons


def test_options_dialog_saves_switches_and_shows_them_again(tk_root, user_config_dir):
    dialog = OptionsDialog(tk_root, TraySupport(available=True, has_menu=True), lambda enabled: None, (), None)
    dialog.switches["minimize_to_tray"]._toggle()
    dialog.destroy()

    assert read_settings() == {"minimize_to_tray": True}
    reopened = OptionsDialog(tk_root, TraySupport(available=True, has_menu=True), lambda enabled: None, (), None)
    assert reopened.switches["minimize_to_tray"].get() == 1
    assert reopened.switches["close_to_tray"].get() == 0
    reopened.destroy()


@pytest.mark.parametrize(
    ("support", "minimize_state", "close_state"),
    [
        (TraySupport(available=True, has_menu=True), "normal", "normal"),
        (TraySupport(available=True, has_menu=False), "normal", "disabled"),
        (TraySupport(available=False, has_menu=False), "disabled", "disabled"),
    ],
)
def test_options_dialog_disables_what_the_desktop_cannot_do(tk_root, user_config_dir, support, minimize_state, close_state):
    dialog = OptionsDialog(tk_root, support, lambda enabled: None, (), None)

    assert dialog.switches["minimize_to_tray"].cget("state") == minimize_state
    assert dialog.switches["close_to_tray"].cget("state") == close_state
    dialog.destroy()


TWO_GPUS = (
    NvidiaGpu("GPU-5090", "NVIDIA GeForce RTX 5090", 0, 0, 32),
    NvidiaGpu("GPU-4090", "NVIDIA GeForce RTX 4090", 0, 0, 24),
)


def test_options_dialog_saves_the_picked_gpu_and_shows_it_again(tk_root, user_config_dir):
    dialog = OptionsDialog(tk_root, TraySupport(available=True, has_menu=True), lambda enabled: None, TWO_GPUS, None)
    assert dialog.gpu_menu.get() == t("option_gpu_automatic")
    pick(dialog.gpu_menu, "GPU-4090")
    dialog.destroy()

    assert read_settings() == {"gpu": "GPU-4090"}
    reopened = OptionsDialog(tk_root, TraySupport(available=True, has_menu=True), lambda enabled: None, TWO_GPUS, None)
    assert reopened.gpu_menu.get_value() == "GPU-4090"
    reopened.destroy()


@pytest.mark.parametrize("this_window", ["GPU-5090", None], ids=["cuda-started", "before-cuda"])
def test_picking_another_gpu_keeps_naming_the_card_this_window_uses(tk_root, user_config_dir, this_window):
    """Every window reads the one saved pick at its start, so a pick made in any window shows in all of them;
    the card a window already works on stays, and its dialog names it once CUDA runs."""
    dialog = OptionsDialog(
        tk_root, TraySupport(available=True, has_menu=True), lambda enabled: None, TWO_GPUS, this_window
    )
    pick(dialog.gpu_menu, "GPU-4090")

    shown = t("option_gpu_this_window", gpu=gpu_labels(TWO_GPUS)["GPU-5090"])
    assert (shown in label_texts(dialog)) is (this_window is not None)
    dialog.destroy()


def test_the_gpu_menu_shows_vram_and_tells_identical_cards_apart_by_their_uuid():
    gpus = (
        NvidiaGpu("GPU-1111-aaaaaa", "NVIDIA GeForce RTX 4090", 0, 0, 24),
        NvidiaGpu("GPU-2222-bbbbbb", "NVIDIA GeForce RTX 4090", 0, 0, 24),
        NvidiaGpu("GPU-3333-cccccc", "NVIDIA GeForce RTX 4090", 0, 0, 48),
        NvidiaGpu("GPU-4444-dddddd", "Tesla K80", 0, 0, 0),
    )

    assert gpu_labels(gpus) == {
        "GPU-1111-aaaaaa": "NVIDIA GeForce RTX 4090, 24 GB (aaaaaa)",
        "GPU-2222-bbbbbb": "NVIDIA GeForce RTX 4090, 24 GB (bbbbbb)",
        "GPU-3333-cccccc": "NVIDIA GeForce RTX 4090, 48 GB",
        "GPU-4444-dddddd": "Tesla K80",
    }


@pytest.mark.parametrize(("gpus", "offered"), [(TWO_GPUS[:1], False), (TWO_GPUS, True)])
def test_options_dialog_offers_a_gpu_choice_only_with_two_gpus(tk_root, user_config_dir, gpus, offered):
    dialog = OptionsDialog(tk_root, TraySupport(available=True, has_menu=True), lambda enabled: None, gpus, None)

    assert (t("option_gpu") in label_texts(dialog)) is offered
    dialog.destroy()


@pytest.mark.parametrize(
    ("saved", "user_visible", "refused", "visible"),
    [
        (None, None, False, None),
        ("GPU-4090", None, False, "GPU-4090"),
        ("GPU-gone", None, True, None),
        ("GPU-4090", "GPU-4090,GPU-5090", False, "GPU-4090"),
        ("GPU-4090", "GPU-5090", True, "GPU-5090"),
    ],
    ids=["automatic", "picked", "gone", "inside-user-choice", "outside-user-choice"],
)
def test_limit_cuda_to_chosen_gpu(monkeypatch, user_config_dir, saved, user_visible, refused, visible):
    if saved is not None:
        update_settings(gpu=saved)
    if user_visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", user_visible)
    monkeypatch.setattr(nvidia_gpus, "read_nvidia_gpus", lambda timeout: TWO_GPUS)

    assert (limit_cuda_to_chosen_gpu() is not None) is refused
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible


def close_window(app) -> None:
    app.tk.call(app.protocol("WM_DELETE_WINDOW"))


def test_close_hides_to_tray_and_the_icon_brings_the_window_back(jasna_app, fake_tray, show_window):
    update_settings(close_to_tray=True)
    show_window(jasna_app)

    close_window(jasna_app)

    assert jasna_app.state() == "withdrawn"
    [icon] = fake_tray
    assert icon.running

    icon.on_open()
    jasna_app._main_thread._run_pending()

    assert jasna_app.state() == "normal"
    assert not icon.running


def test_quit_from_the_tray_closes_the_app(jasna_app, fake_tray, show_window):
    update_settings(close_to_tray=True)
    show_window(jasna_app)
    close_window(jasna_app)

    [icon] = fake_tray
    icon.on_quit()
    jasna_app._main_thread._run_pending()

    assert not icon.running
    assert not jasna_app.children


@pytest.mark.parametrize(
    ("settings", "support"),
    [
        ({"minimize_to_tray": True}, TraySupport(available=True, has_menu=True)),
        ({"close_to_tray": True}, TraySupport(available=True, has_menu=False)),
        ({"close_to_tray": True}, TraySupport(available=False, has_menu=False)),
    ],
)
def test_close_quits_unless_close_to_tray_can_work(jasna_app, fake_tray, monkeypatch, show_window, settings, support):
    monkeypatch.setattr(tray, "tray_support", lambda: support)
    update_settings(**settings)
    show_window(jasna_app)

    close_window(jasna_app)

    assert fake_tray == []
    assert not jasna_app.children


def test_a_tray_that_fails_to_show_keeps_the_window_and_close_still_quits(jasna_app, monkeypatch, show_window):
    class BrokenTrayIcon(FakeTrayIcon):
        def run_detached(self):
            raise ValueError("bad bus address")

    monkeypatch.setattr(tray, "_create_icon", BrokenTrayIcon)
    monkeypatch.setattr(tray, "tray_support", lambda: TraySupport(available=True, has_menu=True))
    update_settings(close_to_tray=True)
    show_window(jasna_app)

    assert not jasna_app._hide_to_tray()
    assert jasna_app.state() == "normal"
    assert not jasna_app._tray.shown

    close_window(jasna_app)

    assert not jasna_app.children


def test_a_failing_stop_still_hides_the_icon(fake_tray):
    icon = tray.TrayIcon(on_open=lambda: None, on_quit=lambda: None)
    icon.show()
    fake_tray[0].stop = lambda: (_ for _ in ()).throw(BrokenPipeError())

    icon.hide()

    assert not icon.shown
