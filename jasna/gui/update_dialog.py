# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The dialog behind the header's update chip: update in place, or open the release page."""

import logging
import webbrowser
from collections.abc import Callable
from pathlib import Path

import customtkinter as ctk

from jasna import update_check
from jasna.gui import scaling, update_worker
from jasna.gui.components import _Dialog, grab_modal
from jasna.locales import t
from jasna.gui.queues import MainThreadCalls
from jasna.gui.theme import Colors, Fonts

logger = logging.getLogger(__name__)

_BUSY_RECHECK_MS = 1000


def update_offer(payload: dict | None, error: Exception | None, processing: bool) -> tuple[str, str]:
    """After ``find_update``: the locale key of the line to show and the Update now button's state
    (``normal``, ``disabled`` or ``hidden``)."""
    if error is not None or payload is None:
        return "update_needs_full_download", "hidden"
    if processing:
        return "update_busy", "disabled"
    return "update_ready", "normal"


class UpdateDialog(_Dialog):
    def __init__(
        self,
        master,
        version: str,
        main_thread: MainThreadCalls,
        is_processing: Callable[[], bool],
        on_installed: Callable[[Path], bool],
    ):
        super().__init__(master, t("update_title"))
        self._version = version
        self._main_thread = main_thread
        self._is_processing = is_processing
        self._on_installed = on_installed
        self._payload = None
        self._error = None

        grab_modal(self)

        self._content = ctk.CTkFrame(self, fg_color="transparent")
        self._content.pack(fill="both", expand=True, padx=20, pady=20)
        content = self._content
        ctk.CTkLabel(
            content,
            text=t("update_heading", version=version),
            font=(Fonts.FAMILY, Fonts.SIZE_TITLE, "bold"),
            text_color=Colors.TEXT_PRIMARY,
        ).pack(anchor="w")
        self.message = ctk.CTkLabel(
            content,
            text=t("update_checking"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            text_color=Colors.TEXT_PRIMARY,
            wraplength=380,
            justify="left",
        )
        self.message.pack(anchor="w", pady=(8, 0))
        self._progress = ctk.CTkProgressBar(content, progress_color=Colors.PRIMARY, fg_color=Colors.BG_CARD)
        self._progress.set(0)

        self._buttons = ctk.CTkFrame(content, fg_color="transparent")
        self._buttons.pack(fill="x", side="bottom", pady=(16, 0))
        self.update_button = ctk.CTkButton(
            self._buttons,
            text=t("btn_update_now"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.PRIMARY,
            hover_color=Colors.PRIMARY_HOVER,
            text_color=Colors.TEXT_PRIMARY,
            state="disabled",
            command=self._install,
        )
        self.update_button.pack(side="right", padx=(8, 0))
        self.release_notes_button = ctk.CTkButton(
            self._buttons,
            text=t("btn_release_notes"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color="transparent",
            hover_color=Colors.BG_CARD,
            text_color=Colors.TEXT_PRIMARY,
            command=lambda: webbrowser.open(update_check.release_page_url(version)),
        )
        self.release_notes_button.pack(side="right")
        self._fit()

        update_worker.start_find_update(
            version, lambda payload, error: main_thread.post(lambda: self._update_found(payload, error))
        )

    def _fit(self) -> None:
        """Size the window to its content, which grows with a long message."""
        self.update_idletasks()
        width, padding = scaling.to_physical(self, 420, 40)
        scaling.place_centered_on_parent(self, self.master, width, self._content.winfo_reqheight() + padding)

    def _update_found(self, payload, error) -> None:
        if not self.winfo_exists():
            return
        if error is not None:
            logger.warning("Could not check the update to Jasna %s: %s", self._version, error)
        self._error = error
        self._payload = payload
        self._show_offer()

    def _show_offer(self) -> None:
        message, button = update_offer(self._payload, self._error, self._is_processing())
        self.message.configure(text=t(message))
        if button == "hidden":
            self.update_button.pack_forget()
        else:
            self.update_button.configure(state=button)
        if button == "disabled":
            self.after(_BUSY_RECHECK_MS, self._offer_once_idle)
        self._fit()

    def _offer_once_idle(self) -> None:
        if not self.winfo_exists():
            return
        if self._is_processing():
            self.after(_BUSY_RECHECK_MS, self._offer_once_idle)
        else:
            self._show_offer()

    def _install(self) -> None:
        self.protocol("WM_DELETE_WINDOW", lambda: None)  # the download can't be stopped halfway
        self.update_button.configure(state="disabled")
        self.release_notes_button.configure(state="disabled")
        self.message.configure(text=t("update_downloading", percent=0))
        self._progress.pack(fill="x", pady=(10, 0))
        self._fit()
        update_worker.start_install_update(
            self._payload,
            lambda percent: self._main_thread.post(lambda: self._show_percent(percent)),
            lambda folder, error: self._main_thread.post(lambda: self._installed(folder, error)),
        )

    def _show_percent(self, percent: int) -> None:
        self._progress.set(percent / 100)
        self.message.configure(text=t("update_downloading", percent=percent))

    def _installed(self, folder: Path | None, error: str | None) -> None:
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        if error is None:
            if not self._on_installed(folder):
                self._progress.pack_forget()
                self.update_button.pack_forget()
                self.release_notes_button.configure(state="normal")
                self.message.configure(text=t("update_on_close"))
                self._fit()
            return
        logger.warning("The update to Jasna %s failed: %s", self._version, error)
        self._progress.pack_forget()
        self.update_button.pack_forget()
        self.release_notes_button.configure(state="normal")
        self.message.configure(text=t("update_failed"))
        self._fit()
