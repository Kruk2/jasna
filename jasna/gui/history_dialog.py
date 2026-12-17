# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Finished queue jobs, newest first, with their folder, log and a way to queue them again."""

from collections.abc import Callable

import customtkinter as ctk

from jasna.gui import scaling
from jasna.gui.components import ConfirmDialog, ScrollableFrame, _Dialog, format_duration, grab_modal
from jasna.gui.file_actions import open_containing_folder, open_file
from jasna.gui.job_history import HistoryEntry, format_period
from jasna.locales import t
from jasna.gui.models import JobStatus
from jasna.gui.theme import Colors, Fonts, Sizing

_STATUS_MARKS = {
    JobStatus.COMPLETED: ("✓", Colors.STATUS_COMPLETED),
    JobStatus.ERROR: ("✕", Colors.STATUS_ERROR),
    JobStatus.SKIPPED: ("⊘", Colors.STATUS_CONFLICT),
}
_SIZE = (680, 560)
_ROWS_PER_STEP = 50  # a row costs ~20 ms to build, so 500 at once would freeze the window


class HistoryDialog(_Dialog):
    def __init__(
        self,
        master,
        entries: list[HistoryEntry],
        on_queue_again: Callable[[HistoryEntry], bool],  # False: the video is already queued
        on_clear: Callable[[], None],
    ):
        super().__init__(master, t("history_title"))
        self._on_queue_again = on_queue_again
        self._on_clear = on_clear

        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.pack(fill="x", side="bottom", padx=16, pady=(8, 16))
        ctk.CTkButton(
            footer,
            text=t("btn_close"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.PRIMARY,
            hover_color=Colors.PRIMARY_HOVER,
            text_color=Colors.TEXT_PRIMARY,
            width=80,
            command=self.destroy,
        ).pack(side="right")
        self._clear_button = ctk.CTkButton(
            footer,
            text=t("btn_clear_history"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.BG_CARD,
            hover_color=Colors.BORDER_LIGHT,
            text_color=Colors.TEXT_PRIMARY,
            command=self._confirm_clear,
            state="normal" if entries else "disabled",
        )
        self._clear_button.pack(side="left")

        ctk.CTkLabel(
            self,
            text=t("history_title"),
            font=(Fonts.FAMILY, Fonts.SIZE_TITLE, "bold"),
            text_color=Colors.TEXT_PRIMARY,
        ).pack(anchor="w", padx=20, pady=(16, 0))
        self._list = ScrollableFrame(self, fg_color="transparent")
        self._list.pack(fill="both", expand=True, padx=16, pady=(8, 0))
        self._entries = entries
        self._shown = 0
        self._more_button = ctk.CTkButton(
            self._list,
            text=t("history_show_more"),
            font=(Fonts.FAMILY, Fonts.SIZE_SMALL),
            fg_color=Colors.BG_CARD,
            hover_color=Colors.BORDER_LIGHT,
            text_color=Colors.TEXT_PRIMARY,
            command=self._show_more,
        )
        self._show_more()
        if not entries:
            self._show_empty()

        self.update_idletasks()
        scaling.place_centered_on_parent(self, master, *scaling.to_physical(self, *_SIZE))
        grab_modal(self)

    def _show_more(self) -> None:
        self._more_button.pack_forget()
        shown = self._shown + _ROWS_PER_STEP
        for entry in self._entries[self._shown:shown]:
            self._add_row(entry)
        self._shown = shown
        if shown < len(self._entries):
            self._more_button.pack(pady=(0, 6))

    def _show_empty(self) -> None:
        ctk.CTkLabel(
            self._list,
            text=t("history_empty"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            text_color=Colors.STATUS_PENDING,
        ).pack(pady=60)

    def _add_row(self, entry: HistoryEntry) -> None:
        row = ctk.CTkFrame(self._list, fg_color=Colors.BG_CARD, corner_radius=Sizing.BORDER_RADIUS)
        row.pack(fill="x", pady=(0, 6))
        mark, color = _STATUS_MARKS[entry.status]
        title = entry.input.name if entry.output is None else f"{entry.input.name} → {entry.output.name}"
        title_row = ctk.CTkFrame(row, fg_color="transparent")
        title_row.pack(fill="x", padx=10, pady=(8, 0))
        ctk.CTkLabel(title_row, text=mark, font=(Fonts.FAMILY, Fonts.SIZE_NORMAL, "bold"), text_color=color).pack(
            side="left", padx=(0, 6)
        )
        ctk.CTkLabel(
            title_row,
            text=title,
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL, "bold"),
            text_color=Colors.TEXT_PRIMARY,
            anchor="w",
        ).pack(side="left", fill="x", expand=True)

        details = t(
            "history_details",
            period=format_period(entry.started_at, entry.ended_at),
            active=format_duration(entry.active_seconds),
            preset=entry.preset or t("queue_preset_current"),
        )
        self._add_text(row, details, Colors.STATUS_PENDING)
        if entry.error:
            self._add_text(row, entry.error, Colors.STATUS_ERROR)

        buttons = ctk.CTkFrame(row, fg_color="transparent")
        buttons.pack(fill="x", padx=10, pady=(4, 8))
        folder_target = entry.output or entry.input
        self._add_button(
            buttons,
            t("history_open_folder"),
            lambda: open_containing_folder(folder_target, parent=self, select_file=entry.output is not None),
        )
        if entry.log is not None and entry.log.is_file():
            self._add_button(buttons, t("history_open_log"), lambda: open_file(entry.log, parent=self))
        queue_button = self._add_button(buttons, t("history_queue_again"), None)
        queue_button.configure(
            command=lambda: self._queue_again(entry, queue_button),
            state="normal" if entry.input.is_file() else "disabled",
        )

    def _add_text(self, row, text: str, color: str) -> None:
        ctk.CTkLabel(
            row,
            text=text,
            font=(Fonts.FAMILY, Fonts.SIZE_SMALL),
            text_color=color,
            anchor="w",
            justify="left",
            wraplength=_SIZE[0] - 80,
        ).pack(fill="x", padx=10)

    def _add_button(self, parent, text: str, command) -> ctk.CTkButton:
        button = ctk.CTkButton(
            parent,
            text=text,
            font=(Fonts.FAMILY, Fonts.SIZE_SMALL),
            fg_color=Colors.BG_MAIN,
            hover_color=Colors.BORDER_LIGHT,
            text_color=Colors.TEXT_PRIMARY,
            height=26,
            width=0,
            command=command,
        )
        button.pack(side="left", padx=(0, 6))
        return button

    def _queue_again(self, entry: HistoryEntry, button: ctk.CTkButton) -> None:
        if self._on_queue_again(entry):
            button.configure(text=t("history_queued"), state="disabled")

    def _confirm_clear(self) -> None:
        confirm = ConfirmDialog(self, t("btn_clear_history"), t("history_clear_confirm"), self._clear)
        # ConfirmDialog drops the grab when it closes; take it back so the main window stays blocked.
        confirm.bind("<Destroy>", lambda event: grab_modal(self) if event.widget is confirm else None, add="+")

    def _clear(self) -> None:
        self._on_clear()
        for child in self._list.winfo_children():
            child.destroy()
        self._show_empty()
        self._clear_button.configure(state="disabled")
