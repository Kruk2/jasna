# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Reusable UI components for Jasna GUI."""

from collections import Counter
import math
import time
import tkinter
import customtkinter as ctk
import webbrowser
from jasna.gui import scaling
from jasna.gui.branding import create_xianyu_qr_image
from jasna.gui.icons import CompactSwitch
from jasna.user_settings import read_settings, setting, update_settings
from jasna.gpu_choice import AUTOMATIC_GPU, GPU_SETTING
from jasna.gui.theme import Colors, Fonts, Sizing
from jasna.locales import get_locale, t
from jasna import update_check

KOFI_URL = "https://ko-fi.com/kruk2"
UNIFANS_URL = "https://app.unifans.io/c/kruk2"


_MODAL_BINDTAG = "JasnaModal"


def grab_modal(dialog) -> None:
    """Make a toplevel modal and focused; X11 refuses a grab until the window is viewable.

    A modal hidden by Win+D would otherwise keep its grab invisibly, so it reappears on focus.
    """
    if not dialog.winfo_viewable():
        dialog.wait_visibility()
    _grab_viewable_modal(dialog)


def grab_modal_once_shown(dialog) -> None:
    """``grab_modal`` without waiting: a dialog that cannot be shown yet (locked screen) takes
    the grab when it is mapped, so the caller's own timers keep running meanwhile."""
    if dialog.winfo_viewable():
        _grab_viewable_modal(dialog)
        return

    def grab_when_mapped(event) -> None:
        if event.widget is dialog:
            dialog.unbind("<Map>", binding)
            _grab_viewable_modal(dialog)

    binding = dialog.bind("<Map>", grab_when_mapped, add="+")


def _grab_viewable_modal(dialog) -> None:
    dialog.grab_set()
    dialog.lift()
    dialog.focus_force()
    bindtags = dialog.bindtags()
    if _MODAL_BINDTAG not in bindtags:
        dialog.bindtags((_MODAL_BINDTAG, *bindtags))
    if not dialog.bind_class(_MODAL_BINDTAG, "<FocusIn>"):
        dialog.bind_class(_MODAL_BINDTAG, "<FocusIn>", _restore_hidden_modal)


def _restore_hidden_modal(event) -> None:
    if not event.widget.winfo_ismapped():
        event.widget.deiconify()


class _Dialog(ctk.CTkToplevel):
    """A fixed-size dialog window over ``master`` in the app's colours."""

    def __init__(self, master, title: str):
        super().__init__(master)
        self.title(title)
        self.configure(fg_color=Colors.BG_MAIN)
        self.resizable(False, False)
        self.transient(master)


def _cancel_button(master, command, **size) -> ctk.CTkButton:
    return ctk.CTkButton(
        master,
        text=t("btn_cancel"),
        font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
        fg_color="transparent",
        hover_color=Colors.BG_CARD,
        text_color=Colors.TEXT_PRIMARY,
        command=command,
        **size,
    )


def format_duration(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}h {mins}m"
    if mins:
        return f"{mins}m {secs}s"
    return f"{secs}s"


class Tooltip:
    """Simple tooltip implementation for CustomTkinter widgets."""

    _SHOW_DELAY_MS = 150

    def __init__(self, widget, text: str):
        self._widget = widget
        self._text = text
        self._tooltip_window = None
        self._after_id = None
        widget.bind("<Enter>", self._schedule_show)
        widget.bind("<Leave>", self.hide)

    def set_text(self, text: str):
        self._text = text

    def _schedule_show(self, event=None):
        self._cancel_schedule()
        self._after_id = self._widget.after(self._SHOW_DELAY_MS, self._show)

    def _cancel_schedule(self):
        if self._after_id is not None:
            self._widget.after_cancel(self._after_id)
            self._after_id = None

    def _show(self):
        self._after_id = None
        if self._tooltip_window:
            return
        x = self._widget.winfo_rootx() + 20
        y = self._widget.winfo_rooty() + self._widget.winfo_height() + 5

        self._tooltip_window = tw = ctk.CTkToplevel(self._widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tw.configure(fg_color=Colors.BG_CARD)
        tw.wm_attributes("-topmost", True)

        label = ctk.CTkLabel(
            tw,
            text=self._text,
            font=(Fonts.FAMILY, Fonts.SIZE_TINY),
            text_color=Colors.TEXT_PRIMARY,
            fg_color=Colors.BG_CARD,
            corner_radius=4,
            wraplength=300,
            justify="left",
        )
        label.pack(padx=8, pady=6)
        tw.bind("<Leave>", self.hide)

    def hide(self, event=None):
        self._cancel_schedule()
        if self._tooltip_window:
            self._tooltip_window.destroy()
            self._tooltip_window = None


class _SupportButton(ctk.CTkButton):
    """Brand-styled support button that scales 1.05x on hover."""

    def __init__(self, master, text: str, command, fg_color: str, text_color: str, width: int, height: int):
        super().__init__(
            master,
            text=text,
            font=(Fonts.FAMILY, Fonts.SIZE_SMALL, "bold"),
            fg_color=fg_color,
            hover_color=fg_color,
            text_color=text_color,
            corner_radius=6,
            height=height,
            width=width,
            command=command,
        )

        self._original_width = width
        self._original_height = height

        self.bind("<Enter>", self._grow_on_hover)
        self.bind("<Leave>", self._restore_size)

    def _grow_on_hover(self, event=None):
        self.configure(
            width=int(self._original_width * 1.05),
            height=int(self._original_height * 1.05),
        )

    def _restore_size(self, event=None):
        self.configure(width=self._original_width, height=self._original_height)


def attach_entry_context_menu(entry: ctk.CTkEntry) -> tkinter.Menu:
    """Right-click menu with clipboard actions, for users who don't know Ctrl+V."""
    widget = entry._entry
    menu = tkinter.Menu(
        widget, tearoff=0,
        background=Colors.BG_PANEL, foreground=Colors.TEXT_PRIMARY,
        activebackground=Colors.PRIMARY, activeforeground=Colors.TEXT_PRIMARY,
    )
    menu.add_command(label=t("ctx_cut"), command=lambda: widget.event_generate("<<Cut>>"))
    menu.add_command(label=t("ctx_copy"), command=lambda: widget.event_generate("<<Copy>>"))
    menu.add_command(label=t("ctx_paste"), command=lambda: widget.event_generate("<<Paste>>"))
    menu.add_separator()
    menu.add_command(label=t("ctx_select_all"), command=lambda: widget.select_range(0, "end"))

    def _popup(event):
        widget.focus_set()
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()
        return "break"

    widget.bind("<Button-3>", _popup)
    return menu


class KofiButton(_SupportButton):
    def __init__(self, master, width: int, height: int):
        super().__init__(
            master, text=t("kofi_support"), command=lambda: webbrowser.open(KOFI_URL),
            fg_color=Colors.KOFI_RED, text_color=Colors.KOFI_TEXT, width=width, height=height,
        )


class UnifansButton(_SupportButton):
    def __init__(self, master, width: int, height: int):
        super().__init__(
            master, text=t("unifans_support"), command=lambda: webbrowser.open(UNIFANS_URL),
            fg_color=Colors.UNIFANS_PURPLE, text_color=Colors.UNIFANS_TEXT, width=width, height=height,
        )


class XianyuButton(_SupportButton):
    """Xianyu has no web link to the listing, so the button shows its QR code."""

    def __init__(self, master, width: int, height: int):
        super().__init__(
            master, text=t("xianyu_support"), command=lambda: XianyuQrDialog(self.winfo_toplevel()),
            fg_color=Colors.XIANYU_YELLOW, text_color=Colors.XIANYU_TEXT, width=width, height=height,
        )


class _SellerDialog(_Dialog):
    """A dialog that points at an official seller. It may open over another modal window, such as the license
    window, and hands the grab back to it when it closes."""

    def __init__(self, master, title: str):
        super().__init__(master, title)
        self._master = master
        self._content = ctk.CTkFrame(self, fg_color="transparent")
        self._content.pack(fill="both", expand=True, padx=20, pady=20)

    def _add_text(self, text: str, wraplength: int, below: int) -> None:
        ctk.CTkLabel(
            self._content,
            text=text,
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            text_color=Colors.TEXT_PRIMARY,
            wraplength=wraplength,
            justify="left",
        ).pack(pady=(0, below))

    def _show(self) -> None:
        """Adds the close button and shows the finished dialog."""
        ctk.CTkButton(
            self._content,
            text=t("btn_close"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.BG_CARD,
            hover_color=Colors.BORDER_LIGHT,
            text_color=Colors.TEXT_PRIMARY,
            command=self.destroy,
        ).pack()
        self.update_idletasks()
        scaling.place_centered_on_parent(self, self._master, self.winfo_reqwidth(), self.winfo_reqheight())
        self._previous_grab = self.grab_current()
        grab_modal(self)

    def destroy(self):
        previous = self._previous_grab
        super().destroy()
        if previous is not None and previous.winfo_exists():
            previous.grab_set()


class XianyuQrDialog(_SellerDialog):
    """The official Xianyu listing's QR code; ``unofficial_notice`` puts the note for buyers of an unofficial copy above it."""

    def __init__(self, master, unofficial_notice: bool = False):
        super().__init__(master, t("unofficial_notice_title" if unofficial_notice else "xianyu_dialog_title"))
        if unofficial_notice:
            self._add_text(t("unofficial_notice_text"), wraplength=360, below=12)
        self.qr_label = ctk.CTkLabel(self._content, text="", image=create_xianyu_qr_image())
        self.qr_label.pack(pady=(0, 12))
        self._add_text(t("xianyu_scan_hint"), wraplength=280, below=16)
        self._show()


class UnofficialNoticeDialog(_SellerDialog):
    """The note for buyers of an unofficial copy with the Ko-fi button, where the official seller has a web page."""

    def __init__(self, master):
        super().__init__(master, t("unofficial_notice_title"))
        self._add_text(t("unofficial_notice_text"), wraplength=360, below=16)
        KofiButton(self._content, width=140, height=32).pack(pady=(0, 16))
        self._show()


def shows_xianyu_seller(language: str) -> bool:
    return language == "zh"


def show_unofficial_notice(master) -> None:
    """The note for buyers of an unofficial copy, with the official seller of the chosen language."""
    if shows_xianyu_seller(get_locale().current_language):
        XianyuQrDialog(master, unofficial_notice=True)
    else:
        UnofficialNoticeDialog(master)


class StatusPill(ctk.CTkFrame):
    """Status indicator pill shown in header."""
    
    def __init__(self, master, **kwargs):
        super().__init__(
            master,
            fg_color=Colors.BG_CARD,
            corner_radius=16,
            width=1,
            height=28,
            **kwargs
        )
        self.grid_propagate(True)
        self._status_key = "idle"
        
        self._indicator = ctk.CTkLabel(
            self,
            text="",
            width=8,
            height=8,
            fg_color=Colors.STATUS_PENDING,
            corner_radius=4,
        )
        self._indicator.grid(row=0, column=0, padx=(10, 5), pady=8)
        
        self._label = ctk.CTkLabel(
            self,
            text=t(f"status_{self._status_key}"),
            font=(Fonts.FAMILY, Fonts.SIZE_SMALL, "bold"),
            text_color=Colors.TEXT_PRIMARY,
            height=20,
        )
        self._label.grid(row=0, column=1, padx=(0, 10), pady=4)
        
    def set_status(self, status: str, color: str):
        self._status_key = status.lower()
        self.refresh_text()
        self._indicator.configure(fg_color=color)

    def refresh_text(self) -> None:
        self._label.configure(text=t(f"status_{self._status_key}").upper())


class ScrollableFrame(ctk.CTkScrollableFrame):
    """CTkScrollableFrame whose global wheel handler ignores widgets Tkinter does not know."""

    def _check_if_valid_scroll(self, widget) -> bool:
        # Tk-made widgets (file dialogs, menu clones) arrive as path strings, which have no .master (#843).
        return not isinstance(widget, str) and super()._check_if_valid_scroll(widget)


class AutoHidingScrollableFrame(ScrollableFrame):
    """Scrollable frame whose scrollbar is gridded only while the content overflows."""

    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._scrollbar_visible = True
        # The scrollbar's default 200px height request joins the panel's size
        # negotiation, so under height shortage gridding it in/out re-splits the
        # space and flips the overflow state back — an endless <Configure> storm
        # that froze the GUI at 200% display scaling (#253). A token request
        # keeps show/hide geometry-neutral vertically; sticky="ns" sizes it.
        self._scrollbar.configure(height=8)
        self._parent_canvas.configure(yscrollcommand=self._update_scrollbar)
        self.winfo_toplevel().bind("<Map>", self._rehide_scrollbar, add="+")
        self.after_idle(lambda: self._update_scrollbar(*self._parent_canvas.yview()))

    def _rehide_scrollbar(self, _event=None) -> None:
        # A scrollbar gridded while its window was off screen (the main window
        # starts hidden) can stay drawn after grid_remove, so remove it again
        # whenever the window is shown.
        if not self._scrollbar_visible:
            self._scrollbar.grid()
            self._scrollbar.grid_remove()

    def scroll_to_top(self) -> None:
        self._parent_canvas.yview_moveto(0)

    def _update_scrollbar(self, first: str | float, last: str | float) -> None:
        self._scrollbar.set(first, last)
        should_show = float(first) > 0.0 or float(last) < 1.0
        if should_show == self._scrollbar_visible:
            return
        if should_show:
            self._scrollbar.grid()
        else:
            self._scrollbar.grid_remove()
        self._scrollbar_visible = should_show


class Toast(ctk.CTkFrame):
    """Toast notification that auto-dismisses."""

    @classmethod
    def show(cls, master, message: str, type_: str, *, rely: float) -> None:
        """Show centred horizontally at ``rely`` of ``master``'s height."""
        cls(master, message, type_).place(relx=0.5, rely=rely, anchor="center")
    
    def __init__(self, master, message: str, type_: str = "info", duration_ms: int = 3000, **kwargs):
        super().__init__(
            master,
            fg_color=Colors.BG_CARD,
            corner_radius=8,
            border_width=1,
            border_color=Colors.BORDER,
            height=44,
            width=640,
            **kwargs
        )
        self.pack_propagate(False)
        
        colors = {
            "success": Colors.STATUS_COMPLETED,
            "error": Colors.STATUS_ERROR,
            "warning": Colors.STATUS_WARNING,
            "info": Colors.PRIMARY,
        }
        accent = colors.get(type_, Colors.PRIMARY)
        
        indicator = ctk.CTkFrame(self, fg_color=accent, width=4, height=28, corner_radius=2)
        indicator.pack(side="left", padx=(8, 0))
        
        label = ctk.CTkLabel(
            self,
            text=message,
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            text_color=Colors.TEXT_PRIMARY,
            wraplength=560,
        )
        label.pack(side="left", fill="x", expand=True, padx=12)
        
        self.after(duration_ms, self._dismiss)
        
    def _dismiss(self):
        self.destroy()


class PresetDialog(_Dialog):
    """Modal dialog for creating a new preset."""

    def __init__(self, master, on_create: callable, existing_names: list[str]):
        super().__init__(master, t("dialog_create_preset"))
        grab_modal(self)

        self._on_create = on_create
        self._existing_names = [n.lower() for n in existing_names]
        
        self.update_idletasks()
        scaling.place_centered_on_parent(self, master, *scaling.to_physical(self, 320, 180))
        
        # Content
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=20, pady=20)
        
        ctk.CTkLabel(
            content,
            text=t("preset_name"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            text_color=Colors.TEXT_PRIMARY,
        ).pack(anchor="w")
        
        self._entry = ctk.CTkEntry(
            content,
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.BG_CARD,
            border_color=Colors.BORDER,
            text_color=Colors.TEXT_PRIMARY,
            placeholder_text=t("preset_placeholder"),
        )
        self._entry.pack(fill="x", pady=(8, 0))
        self._entry.bind("<Return>", lambda e: self._on_ok())
        
        self._error_label = ctk.CTkLabel(
            content,
            text="",
            font=(Fonts.FAMILY, Fonts.SIZE_TINY),
            text_color=Colors.STATUS_ERROR,
        )
        self._error_label.pack(anchor="w", pady=(4, 0))
        
        # Buttons
        btn_frame = ctk.CTkFrame(content, fg_color="transparent")
        btn_frame.pack(fill="x", pady=(20, 0))
        
        _cancel_button(btn_frame, self.destroy, width=90, height=36).pack(side="right", padx=(8, 0))
        
        ctk.CTkButton(
            btn_frame,
            text=t("btn_create_preset"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.PRIMARY,
            hover_color=Colors.PRIMARY_HOVER,
            text_color=Colors.TEXT_PRIMARY,
            width=90,
            height=36,
            command=self._on_ok,
        ).pack(side="right")
        
        self._entry.focus_set()
        
    def _on_ok(self):
        name = self._entry.get().strip()
        if not name:
            self._error_label.configure(text=t("error_name_empty"))
            return
        if name.lower() in self._existing_names:
            self._error_label.configure(text=t("error_name_exists"))
            return
        
        self._on_create(name)
        self.destroy()


class ConfirmDialog(_Dialog):
    """Confirmation dialog."""

    def __init__(self, master, title: str, message: str, on_confirm: callable):
        super().__init__(master, title)
        grab_modal(self)
        
        self._on_confirm = on_confirm
        
        self.update_idletasks()
        scaling.place_centered_on_parent(self, master, *scaling.to_physical(self, 320, 140))
        
        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=20, pady=20)
        
        ctk.CTkLabel(
            content,
            text=message,
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            text_color=Colors.TEXT_PRIMARY,
            wraplength=280,
        ).pack(pady=(0, 16))
        
        btn_frame = ctk.CTkFrame(content, fg_color="transparent")
        btn_frame.pack(fill="x")
        
        _cancel_button(btn_frame, self.destroy, width=80).pack(side="right", padx=(8, 0))
        
        ctk.CTkButton(
            btn_frame,
            text=t("btn_delete_confirm"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.STATUS_ERROR,
            hover_color="#dc2626",
            text_color=Colors.TEXT_PRIMARY,
            width=80,
            command=self._do_confirm,
        ).pack(side="right")
        
    def _do_confirm(self):
        self._on_confirm()
        self.destroy()


class CloseWhileProcessingDialog(_Dialog):
    def __init__(self, master, on_minimize: callable, on_quit: callable):
        super().__init__(master, t("close_running_title"))
        grab_modal(self)

        self._on_minimize = on_minimize
        self._on_quit = on_quit

        self.update_idletasks()
        scaling.place_centered_on_parent(self, master, *scaling.to_physical(self, 380, 140))

        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(
            content,
            text=t("close_running_message"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            text_color=Colors.TEXT_PRIMARY,
            wraplength=340,
        ).pack(pady=(0, 16))

        btn_frame = ctk.CTkFrame(content, fg_color="transparent")
        btn_frame.pack(fill="x")

        _cancel_button(btn_frame, self.destroy, width=80).pack(side="right", padx=(8, 0))

        self.quit_button = ctk.CTkButton(
            btn_frame,
            text=t("btn_stop_and_quit"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.STATUS_ERROR,
            hover_color="#dc2626",
            text_color=Colors.TEXT_PRIMARY,
            command=self._quit,
        )
        self.quit_button.pack(side="right", padx=(8, 0))

        self.minimize_button = ctk.CTkButton(
            btn_frame,
            text=t("btn_minimize"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.PRIMARY,
            hover_color=Colors.PRIMARY_HOVER,
            text_color=Colors.TEXT_PRIMARY,
            command=self._minimize,
        )
        self.minimize_button.pack(side="right")

    def _minimize(self):
        self.destroy()
        self._on_minimize()

    def _quit(self):
        self.destroy()
        self._on_quit()


def countdown_tick(time_left: float) -> tuple[int, int]:
    """Whole seconds a countdown shows with ``time_left`` to go, and milliseconds until that
    number drops; 0 seconds means it has expired."""
    shown = max(0, math.ceil(time_left))
    return shown, math.ceil((time_left - (shown - 1)) * 1000)


class ShutdownCountdownDialog(_Dialog):
    """Counts down before shutting the PC down; Cancel or closing the window aborts it."""

    def __init__(self, master, seconds: int, on_expired, on_cancelled):
        super().__init__(master, t("shutdown_countdown_title"))
        self._deadline = time.monotonic() + seconds
        self._on_expired = on_expired
        self._on_cancelled = on_cancelled
        self.protocol("WM_DELETE_WINDOW", self.cancel)

        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=20, pady=20)
        self._message = ctk.CTkLabel(
            content,
            text=t("shutdown_countdown_message", seconds=seconds),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            text_color=Colors.TEXT_PRIMARY,
            wraplength=280,
        )
        self._message.pack(pady=(0, 16))
        self.cancel_button = ctk.CTkButton(
            content,
            text=t("btn_cancel"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.BG_CARD,
            hover_color=Colors.BORDER_LIGHT,
            text_color=Colors.TEXT_PRIMARY,
            command=self.cancel,
        )
        self.cancel_button.pack()

        self.update_idletasks()
        minimum_width, _ = scaling.to_physical(self, 320, 0)
        scaling.place_centered_on_parent(
            self, master, max(minimum_width, self.winfo_reqwidth()), self.winfo_reqheight()
        )
        self._tick()
        grab_modal_once_shown(self)

    def _tick(self):
        seconds_left, next_tick_ms = countdown_tick(self._deadline - time.monotonic())
        if seconds_left == 0:
            self.destroy()
            self._on_expired()
            return
        self._message.configure(text=t("shutdown_countdown_message", seconds=seconds_left))
        self._tick_id = self.after(next_tick_ms, self._tick)

    def cancel(self):
        self.after_cancel(self._tick_id)
        self.destroy()
        self._on_cancelled()


TRAY_SETTING_KEYS = ("minimize_to_tray", "close_to_tray")


def gpu_labels(nvidia_gpus) -> dict[str, str]:
    """Menu label per GPU UUID: its name and VRAM, with the end of its UUID when another GPU has the
    same name and VRAM. No index: nvidia-smi and CUDA number the GPUs differently."""
    def described(gpu) -> str:
        return f"{gpu.name}, {gpu.vram_gb} GB" if gpu.vram_gb else gpu.name

    counts = Counter(described(gpu) for gpu in nvidia_gpus)
    return {
        gpu.uuid: described(gpu) if counts[described(gpu)] == 1 else f"{described(gpu)} ({gpu.uuid[-6:]})"
        for gpu in nvidia_gpus
    }


class OptionsDialog(_Dialog):
    """Minimize/close-to-tray and update-check switches, and with 2+ ``nvidia_gpus`` the graphics card
    Jasna starts on (a UUID, or ``AUTOMATIC_GPU``), saved in settings.json as soon as they change. Every
    window reads that pick only at its start, so the dialog also names ``this_window_gpu``, the UUID of the
    card this window works on (None before CUDA starts).
    ``on_update_check_changed(enabled)`` runs after the update-check switch is saved."""

    def __init__(self, master, support, on_update_check_changed, nvidia_gpus, this_window_gpu: str | None):
        super().__init__(master, t("dialog_options_title"))
        grab_modal(self)
        self._on_update_check_changed = on_update_check_changed

        content = ctk.CTkFrame(self, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=20, pady=20)

        saved = read_settings()
        self.switches = {}
        for key in TRAY_SETTING_KEYS:
            usable = support.available and (key == "minimize_to_tray" or support.has_menu)
            if not support.available:
                hint = t("option_tray_unavailable")
            elif not usable:
                hint = t("option_close_to_tray_unavailable")
            else:
                hint = t(f"option_{key}_hint")
            self._add_switch(content, key, setting(saved, key, False), usable, hint, lambda key=key: self._save(key))
        self._add_switch(
            content, update_check.ENABLED_SETTING, setting(saved, update_check.ENABLED_SETTING, True), True,
            t("option_check_for_updates_hint"), self._save_update_check,
        )
        if len(nvidia_gpus) >= 2:
            self._add_gpu_menu(content, nvidia_gpus, setting(saved, GPU_SETTING, AUTOMATIC_GPU), this_window_gpu)

        ctk.CTkButton(
            content,
            text=t("btn_close"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
            fg_color=Colors.PRIMARY,
            hover_color=Colors.PRIMARY_HOVER,
            text_color=Colors.TEXT_PRIMARY,
            width=80,
            command=self.destroy,
        ).pack(side="right", pady=(8, 0))

        self.update_idletasks()
        width, _ = scaling.to_physical(self, 440, 0)
        scaling.place_centered_on_parent(self, master, width, self.winfo_reqheight())

    def _add_switch(self, content, key: str, on: bool, usable: bool, hint: str, command) -> None:
        row = ctk.CTkFrame(content, fg_color=Colors.BG_CARD, corner_radius=Sizing.BORDER_RADIUS)
        row.pack(fill="x", pady=(0, 8))
        switch = CompactSwitch(row, command, Colors.BG_CARD)
        switch.pack(side="right", padx=12)
        switch.set(on)
        if not usable:
            switch.configure(state="disabled")
        self.switches[key] = switch
        ctk.CTkLabel(
            row,
            text=t(f"option_{key}"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL, "bold"),
            text_color=Colors.TEXT_PRIMARY,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(10, 0))
        ctk.CTkLabel(
            row,
            text=hint,
            font=(Fonts.FAMILY, Fonts.SIZE_SMALL),
            text_color=Colors.TEXT_PRIMARY if usable else Colors.STATUS_PENDING,
            anchor="w",
            justify="left",
            wraplength=300,
        ).pack(fill="x", padx=12, pady=(2, 10))

    def _add_gpu_menu(self, content, nvidia_gpus, chosen: str, this_window_gpu: str | None) -> None:
        from jasna.gui.settings_sections.widgets import option_menu

        row = ctk.CTkFrame(content, fg_color=Colors.BG_CARD, corner_radius=Sizing.BORDER_RADIUS)
        row.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(
            row,
            text=t("option_gpu"),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL, "bold"),
            text_color=Colors.TEXT_PRIMARY,
            anchor="w",
        ).pack(fill="x", padx=12, pady=(10, 0))
        labels = gpu_labels(nvidia_gpus)
        options = {AUTOMATIC_GPU: t("option_gpu_automatic"), **labels}
        self.gpu_menu = option_menu(
            row, options, lambda uuid: update_settings(**{GPU_SETTING: uuid}), width=300, background=Colors.BG_MAIN
        )
        self.gpu_menu.set_value(chosen)
        self.gpu_menu.pack(anchor="w", padx=12, pady=(6, 0))
        if this_window_gpu in labels:
            ctk.CTkLabel(
                row,
                text=t("option_gpu_this_window", gpu=labels[this_window_gpu]),
                font=(Fonts.FAMILY, Fonts.SIZE_SMALL),
                text_color=Colors.TEXT_PRIMARY,
                anchor="w",
                justify="left",
                wraplength=300,
            ).pack(fill="x", padx=12, pady=(6, 0))
        ctk.CTkLabel(
            row,
            text=t("option_gpu_hint"),
            font=(Fonts.FAMILY, Fonts.SIZE_SMALL),
            text_color=Colors.TEXT_PRIMARY,
            anchor="w",
            justify="left",
            wraplength=300,
        ).pack(fill="x", padx=12, pady=(2, 10))

    def _save(self, key: str) -> None:
        update_settings(**{key: bool(self.switches[key].get())})

    def _save_update_check(self) -> None:
        self._save(update_check.ENABLED_SETTING)
        self._on_update_check_changed(bool(self.switches[update_check.ENABLED_SETTING].get()))
