# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Right-click clipboard menu on entries (license dialog paste support)."""

from __future__ import annotations


import customtkinter as ctk

from jasna.gui.components import attach_entry_context_menu
from jasna.locales import t


def test_menu_has_clipboard_actions(tk_root):
    entry = ctk.CTkEntry(tk_root)
    menu = attach_entry_context_menu(entry)

    labels = [menu.entrycget(i, "label") for i in (0, 1, 2, 4)]
    assert labels == [t("ctx_cut"), t("ctx_copy"), t("ctx_paste"), t("ctx_select_all")]
    assert menu.type(3) == "separator"


def test_right_click_opens_the_menu(tk_root, monkeypatch):
    entry = ctk.CTkEntry(tk_root)
    entry.pack()
    menu = attach_entry_context_menu(entry)
    opened = []
    monkeypatch.setattr(menu, "tk_popup", lambda x, y: opened.append((x, y)))
    tk_root.update()

    entry._entry.event_generate("<Button-3>", x=1, y=1)

    assert len(opened) == 1


def test_paste_inserts_clipboard_text(tk_root):
    entry = ctk.CTkEntry(tk_root)
    entry.pack()
    menu = attach_entry_context_menu(entry)

    entry.clipboard_clear()
    entry.clipboard_append("user@example.com")
    tk_root.update()
    entry._entry.focus_force()
    tk_root.update()
    menu.invoke(2)
    tk_root.update()

    assert entry.get() == "user@example.com"


def test_select_all_selects_entry_text(tk_root):
    entry = ctk.CTkEntry(tk_root)
    menu = attach_entry_context_menu(entry)

    entry.insert(0, "some-key")
    menu.invoke(4)

    assert entry._entry.selection_get() == "some-key"
