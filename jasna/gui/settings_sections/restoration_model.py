# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Restoration model choice (BasicVSR++, LTX or none), restoring only the scenes with mosaics,
and the LTX options."""

import random
from typing import Callable, get_args

import customtkinter as ctk

from jasna.accelerator import AcceleratorVendor
from jasna.gui.components import Tooltip
from jasna.gui.icons import CompactSwitch, NativeIconButton
from jasna.locales import t
from jasna.gui.ltx_models import (
    LtxModels,
    card_unavailable_reason,
    ltx_entry,
    ltx_entry_choice,
    ltx_is_v1,
    ltx_model_columns,
    ltx_model_option,
    ltx_model_tooltip,
    reason_text,
    run_unavailable_reason,
    settings_install_state,
    trial_only,
)
from jasna.gui.settings_sections.widgets import (
    LEVELS,
    Row,
    add_setting_label,
    bind_edits,
    create_slider_value_label,
    get_tooltip,
    layout_rows,
    option_menu,
    parse_int,
    set_entry_text,
    set_widgets_enabled,
)
from jasna.gui.theme import Colors, Fonts, Sizing
from jasna.session_config import (
    LTX_AUTO_DEFAULT_PERCENT,
    LTX_DEFAULT_MODEL,
    LTX_DEFAULT_OVERLAP,
    LTX_DEFAULT_SEED,
    LTX_OVERLAP_CHOICES,
    LtxModelName,
    LtxVaeName,
    RestorationModelName,
)

_MODELS = get_args(RestorationModelName)
# The LTX model menu in order, each entry with the first view that offers it: the current models in
# every view, the older v1 models in the expert view, except the fastest one already in the advanced view.
_LTX_ENTRY_VIEWS = {
    "distilled2": "simple",
    "distilled4": "simple",
    "distilled1": "advanced",
    "distilled2_v1": "expert",
    "distilled4_v1": "expert",
    "distilled": "expert",
    "undistilled": "expert",
}


def offered_ltx_entries(view: str, chosen: str) -> list[str]:
    """The LTX model menu entries ``view`` offers; the ``chosen`` one stays offered in every view."""
    return [
        entry for entry, first_view in _LTX_ENTRY_VIEWS.items()
        if LEVELS.index(first_view) <= LEVELS.index(view) or entry == chosen
    ]


def parse_seed(text: str) -> int:
    return parse_int(text, LTX_DEFAULT_SEED)


class _ModelCard(ctk.CTkFrame):
    def __init__(self, master, variable: ctk.StringVar, value: str, on_select: Callable[[str], None]):
        super().__init__(master, fg_color=Colors.BG_CARD, corner_radius=8, border_width=2, border_color=Colors.BG_CARD)
        self._enabled = True
        self.radio = ctk.CTkRadioButton(
            self,
            text=t(f"model_{value}"),
            variable=variable,
            value=value,
            command=lambda: on_select(value),
            font=(Fonts.FAMILY, Fonts.SIZE_NORMAL, "bold"),
            fg_color=Colors.PRIMARY,
            hover_color=Colors.PRIMARY_HOVER,
            text_color=Colors.TEXT_PRIMARY,
        )
        self.radio.pack(anchor="w", padx=12, pady=(10, 2))
        self.description = ctk.CTkLabel(
            self,
            text=t(f"model_{value}_description"),
            text_color=Colors.STATUS_PENDING,
            font=(Fonts.FAMILY, Fonts.SIZE_SMALL),
            anchor="w",
            justify="left",
            wraplength=190,
        )
        self.description.pack(fill="x", padx=(40, 12), pady=(0, 10))
        for widget in (self, self.description):
            widget.bind("<Button-1>", self._clicked)
        for widget in (self.radio, self.description):
            Tooltip(widget, get_tooltip(f"model_{value}"))

    def _clicked(self, _event) -> None:
        if self._enabled:
            self.radio.invoke()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self.radio.configure(state="normal" if enabled else "disabled")

    def set_selected(self, selected: bool) -> None:
        self.configure(border_color=Colors.PRIMARY if selected else Colors.BG_CARD)


class RestorationModelSection:
    def __init__(self, parent, on_modified, on_model_changed, *, ltx_models: LtxModels):
        self._widgets = {}
        self._on_modified = on_modified
        self._on_model_changed = on_model_changed
        self._ltx_models = ltx_models
        self._vendor: AcceleratorVendor | None = None
        self._enabled = True
        self._blackwell = False
        self._level = "expert"

        self.frame = inner = ctk.CTkFrame(parent, fg_color="transparent")

        self._model = ctk.StringVar(value="basicvsrpp")
        self._cards_frame = ctk.CTkFrame(inner, fg_color="transparent")
        self._cards_frame.pack(fill="x")
        self._cards_frame.grid_columnconfigure((0, 1), weight=1, uniform="model")
        self._cards = {}
        for column, value in enumerate(_MODELS[:2]):
            card = _ModelCard(self._cards_frame, self._model, value, self._on_card_selected)
            card.grid(row=0, column=column, sticky="nsew", padx=(0, 4) if column == 0 else (4, 0))
            self._cards[value] = card
        self._cards["none"] = _ModelCard(self._cards_frame, self._model, "none", self._on_card_selected)
        self._cards["none"].grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(8, 0))

        self._download_row = ctk.CTkFrame(inner, fg_color="transparent")
        self._download_label = ctk.CTkLabel(
            self._download_row, text="", text_color=Colors.TEXT_PRIMARY, font=(Fonts.FAMILY, Fonts.SIZE_SMALL), anchor="w"
        )
        self._download_label.pack(fill="x")
        self._download_bar = ctk.CTkProgressBar(self._download_row, progress_color=Colors.PRIMARY, fg_color=Colors.BG_CARD)
        self._download_bar.pack(fill="x", pady=(2, 0))

        self._scenes_row = ctk.CTkFrame(inner, fg_color=Colors.BG_CARD, corner_radius=6)
        add_setting_label(self._scenes_row, "auto_segments", in_card=True)
        self._widgets["auto_segments"] = CompactSwitch(self._scenes_row, self._on_modified, Colors.BG_CARD)
        self._widgets["auto_segments"].pack(side="right", padx=12, pady=8)
        Tooltip(self._widgets["auto_segments"], get_tooltip("auto_segments"))

        self._ltx_options = ctk.CTkFrame(inner, fg_color=Colors.BG_CARD, corner_radius=6)
        model_row = ctk.CTkFrame(self._ltx_options, fg_color="transparent")
        add_setting_label(model_row, "ltx_model", in_card=True)
        self._ltx_model = self._widgets["ltx_model"] = option_menu(
            model_row,
            {entry: ltx_model_option(*ltx_entry_choice(entry)) for entry in _LTX_ENTRY_VIEWS},
            lambda _entry: self._on_ltx_entry_changed(),
            width=260,
            background=Colors.BG_PANEL,
            dropdown_font=(Fonts.FAMILY, Fonts.SIZE_NORMAL),
        )
        self._ltx_model.pack(side="right", padx=12, pady=8)
        self._ltx_model_tooltip = Tooltip(self._ltx_model, "")
        self._ltx_model.set_value(ltx_entry(LTX_DEFAULT_MODEL, False))

        seed_row = ctk.CTkFrame(self._ltx_options, fg_color="transparent")
        add_setting_label(seed_row, "ltx_seed", in_card=True)
        self._new_seed_btn = NativeIconButton(
            seed_row,
            "reset",
            16,
            Colors.TEXT_PRIMARY,
            Colors.BG_CARD,
            Colors.BORDER_LIGHT,
            Colors.BORDER_LIGHT,
            self._on_new_seed,
            28,
            28,
        )
        self._new_seed_btn.pack(side="right", padx=(4, 12), pady=8)
        Tooltip(self._new_seed_btn, get_tooltip("ltx_new_seed"))
        self._widgets["ltx_seed"] = ctk.CTkEntry(
            seed_row, width=120, fg_color=Colors.BG_PANEL, text_color=Colors.TEXT_PRIMARY, border_color=Colors.BORDER_LIGHT,
        )
        self._widgets["ltx_seed"].pack(side="right", pady=8)
        bind_edits(self._widgets["ltx_seed"], self._on_modified)
        Tooltip(self._widgets["ltx_seed"], get_tooltip("ltx_seed"))

        self._fast_row = ctk.CTkFrame(self._ltx_options, fg_color="transparent")
        add_setting_label(self._fast_row, "ltx_fast", in_card=True)
        self._widgets["ltx_fast"] = CompactSwitch(self._fast_row, self._on_ltx_choice_changed, Colors.BG_CARD)
        self._widgets["ltx_fast"].pack(side="right", padx=12, pady=8)
        Tooltip(self._widgets["ltx_fast"], get_tooltip("ltx_fast"))

        large_row = ctk.CTkFrame(self._ltx_options, fg_color="transparent")
        add_setting_label(large_row, "ltx_large_canvas", in_card=True)
        self._widgets["ltx_large_canvas"] = CompactSwitch(large_row, self._on_modified, Colors.BG_CARD)
        self._widgets["ltx_large_canvas"].pack(side="right", padx=12, pady=8)
        Tooltip(self._widgets["ltx_large_canvas"], get_tooltip("ltx_large_canvas"))

        auto_row = ctk.CTkFrame(self._ltx_options, fg_color="transparent")
        add_setting_label(auto_row, "ltx_auto_split", in_card=True)
        self._widgets["ltx_auto_split_val"] = create_slider_value_label(auto_row, Colors.BG_CARD)
        self._widgets["ltx_auto_split_val"].pack(side="right", padx=(0, 12))
        self._widgets["ltx_auto_split_percent"] = ctk.CTkSlider(
            auto_row,
            from_=2,
            to=50,
            number_of_steps=48,
            fg_color=Colors.BG_PANEL,
            progress_color=Colors.MODEL_LTX,
            button_color=Colors.MODEL_LTX,
            width=120,
            command=self._on_auto_split_percent,
        )
        self._widgets["ltx_auto_split_percent"].pack(side="right", padx=(0, 8))
        self._widgets["ltx_auto_split"] = CompactSwitch(auto_row, self._on_auto_split_toggled, Colors.BG_CARD)
        self._widgets["ltx_auto_split"].pack(side="right", padx=(0, 10), pady=8)
        for key in ("ltx_auto_split", "ltx_auto_split_percent"):
            Tooltip(self._widgets[key], get_tooltip("ltx_auto_split"))
        self._set_auto_split(True, LTX_AUTO_DEFAULT_PERCENT)

        overlap_row = ctk.CTkFrame(self._ltx_options, fg_color="transparent")
        add_setting_label(overlap_row, "ltx_overlap", in_card=True)
        self._widgets["ltx_overlap_val"] = create_slider_value_label(overlap_row, Colors.BG_CARD)
        self._widgets["ltx_overlap_val"].pack(side="right", padx=(0, 12))
        self._widgets["ltx_overlap"] = ctk.CTkSlider(
            overlap_row,
            from_=LTX_OVERLAP_CHOICES[0],
            to=LTX_OVERLAP_CHOICES[-1],
            number_of_steps=len(LTX_OVERLAP_CHOICES) - 1,
            fg_color=Colors.BG_PANEL,
            progress_color=Colors.MODEL_LTX,
            button_color=Colors.MODEL_LTX,
            width=120,
            command=self._on_overlap_slider,
        )
        self._widgets["ltx_overlap"].pack(side="right", padx=(0, 8), pady=8)
        Tooltip(self._widgets["ltx_overlap"], get_tooltip("ltx_overlap"))
        self._set_overlap(LTX_DEFAULT_OVERLAP)

        vae_rows = [self._vae_row(f"ltx_vae_{part}") for part in ("encoder", "decoder")]

        trial_row = ctk.CTkFrame(self._ltx_options, fg_color="transparent")
        add_setting_label(trial_row, "ltx_trial", in_card=True)
        self._widgets["ltx_trial"] = CompactSwitch(trial_row, self._on_ltx_choice_changed, Colors.BG_CARD)
        self._widgets["ltx_trial"].pack(side="right", padx=12, pady=8)
        Tooltip(self._widgets["ltx_trial"], get_tooltip("ltx_trial"))
        self._trial_status = ctk.CTkLabel(
            self._ltx_options, text="", text_color=Colors.STATUS_WARNING, font=(Fonts.FAMILY, Fonts.SIZE_SMALL), anchor="w"
        )

        self._notice = ctk.CTkLabel(
            self._ltx_options, text="", text_color=Colors.STATUS_WARNING, font=(Fonts.FAMILY, Fonts.SIZE_SMALL), anchor="w"
        )

        note = dict(fill="x", padx=12, pady=(0, 8))
        self._option_rows = [
            Row(model_row, dict(fill="x"), "simple"),
            Row(self._fast_row, dict(fill="x"), "simple"),
            Row(seed_row, dict(fill="x"), "expert"),
            Row(large_row, dict(fill="x"), "advanced"),
            Row(auto_row, dict(fill="x"), "advanced"),
            Row(overlap_row, dict(fill="x"), "expert"),
            *(Row(row, dict(fill="x"), "expert") for row in vae_rows),
            Row(trial_row, dict(fill="x"), "simple"),
            Row(self._trial_status, note, "simple"),
            Row(self._notice, note, "simple"),
        ]

        self._refresh_widgets()

    def _vae_row(self, key: str):
        row = ctk.CTkFrame(self._ltx_options, fg_color="transparent")
        add_setting_label(row, key, in_card=True)
        self._widgets[key] = option_menu(
            row,
            {choice: t(f"ltx_vae_{choice}") for choice in get_args(LtxVaeName)},
            lambda _choice: self._on_files_changed(),
            width=160,
            background=Colors.BG_PANEL,
        )
        self._widgets[key].pack(side="right", padx=12, pady=8)
        self._widgets[key].set_value("auto")
        return row

    def _ltx_choice(self) -> tuple[LtxModelName, bool]:
        """(LTX model, previous release) of the model menu entry."""
        return ltx_entry_choice(self._ltx_model.get_value())

    def _use_chosen_files(self) -> None:
        self._ltx_models.set_file_choice(
            self._widgets["ltx_vae_encoder"].get_value(),
            self._widgets["ltx_vae_decoder"].get_value(),
            self._ltx_choice()[1],
        )

    def _on_ltx_entry_changed(self) -> None:
        self._use_chosen_files()
        self._on_ltx_choice_changed()

    def _on_files_changed(self) -> None:
        self._use_chosen_files()
        self.refresh()
        self._on_modified()

    def _fast(self) -> bool:
        return self._widgets["ltx_fast"].get() == 1

    def _set_fast(self, fast: bool) -> None:
        self._widgets["ltx_fast"].set(fast)

    def _set_auto_split(self, enabled: bool, percent: int) -> None:
        self._widgets["ltx_auto_split"].set(enabled)
        self._widgets["ltx_auto_split_percent"].set(percent)
        self._widgets["ltx_auto_split_val"].configure(text=f"{percent}%")
        self._lock_auto_split_percent()

    def _lock_auto_split_percent(self) -> None:
        unlocked = self._enabled and self._auto_split()
        self._widgets["ltx_auto_split_percent"].configure(state="normal" if unlocked else "disabled")

    def _auto_split(self) -> bool:
        return self._widgets["ltx_auto_split"].get() == 1

    def _on_auto_split_toggled(self) -> None:
        self._lock_auto_split_percent()
        self._on_model_changed(self._model.get(), self._auto_split())
        self._on_modified()

    def _on_auto_split_percent(self, value: float) -> None:
        self._widgets["ltx_auto_split_val"].configure(text=f"{round(value)}%")
        self._on_modified()

    def _trial(self) -> bool:
        return self._widgets["ltx_trial"].get() == 1

    def set_trial(self, trial: bool) -> None:
        self._widgets["ltx_trial"].set(trial)
        self._refresh_widgets()

    def _on_card_selected(self, value: str) -> None:
        self._show_model(value)
        self._on_modified()

    def _on_ltx_choice_changed(self) -> None:
        self._refresh_widgets()
        self._on_modified()

    def _show_model(self, value: str) -> None:
        self._model.set(value)
        for name, card in self._cards.items():
            card.set_selected(name == value)
        self._scenes_row.pack_forget()
        self._ltx_options.pack_forget()
        if value != "none":
            self._scenes_row.pack(fill="x", pady=(Sizing.PADDING_SMALL, 0))
        if value == "ltx":
            self._ltx_options.pack(fill="x", pady=(Sizing.PADDING_SMALL, 0))
        self._on_model_changed(value, self._auto_split())
        self._refresh_widgets()

    def _on_new_seed(self) -> None:
        self._set_seed(random.randrange(1, 2**31))
        self._on_modified()

    def _set_seed(self, seed: int) -> None:
        set_entry_text(self._widgets["ltx_seed"], str(seed))

    def ltx_runs_on_this_pc(self) -> bool:
        """Whether this PC can run LTX at all (a trial at least), whatever is installed."""
        return card_unavailable_reason(self._vendor, gpu_runs_ltx=self._ltx_models.gpu_runs_ltx) is None

    def unavailable_reason(self) -> str | None:
        """Why the chosen LTX model cannot restore right now (None when it can)."""
        return run_unavailable_reason(
            self._ltx_models.state, self._ltx_choice()[0], self._fast(), self._vendor,
            trial=self._trial(), gpu_runs_ltx=self._ltx_models.gpu_runs_ltx,
        )

    def unavailable_reason_for(self, settings) -> str | None:
        """Why the LTX model of ``settings`` cannot restore right now (None when it can)."""
        return run_unavailable_reason(
            settings_install_state(self._ltx_models.directory, settings), settings.ltx_model, settings.ltx_fast,
            self._vendor,
            trial=settings.ltx_trial, gpu_runs_ltx=self._ltx_models.gpu_runs_ltx,
        )

    def _refresh_ltx_menu(self) -> None:
        chosen = self._ltx_model.get_value()
        entries = offered_ltx_entries(self._level, chosen)
        self._ltx_model.offer(entries)
        self._ltx_model_tooltip.set_text(ltx_model_tooltip(*self._ltx_choice()))
        # CustomTkinter rebuilds the Tk menu on offer. Only change how its commands are displayed.
        popup = self._ltx_model._dropdown_menu
        v2_count = 0
        for index, entry in enumerate(entries):
            choice = ltx_entry_choice(entry)
            name, speed = ltx_model_columns(*choice)
            popup.entryconfigure(
                index, label=f"  {name}   ", accelerator=f"{speed}  ",
                background=Colors.BORDER_LIGHT if entry == chosen else Colors.BG_PANEL,
            )
            if not ltx_is_v1(*choice):
                v2_count += 1
        if v2_count < len(entries):
            popup.insert_separator(v2_count)

    def _refresh_widgets(self) -> None:
        state = self._ltx_models.state
        editable = self._enabled and not self._ltx_models.downloading
        reason = card_unavailable_reason(self._vendor, gpu_runs_ltx=self._ltx_models.gpu_runs_ltx)
        self._cards["basicvsrpp"].set_enabled(editable)
        self._cards["none"].set_enabled(editable)
        ltx_card = self._cards["ltx"]
        ltx_card.set_enabled(editable and reason is None)
        ltx_card.description.configure(
            text=reason_text(reason) if reason else t("model_ltx_description"),
            text_color=Colors.STATUS_WARNING if reason else Colors.STATUS_PENDING,
        )
        for key in ("ltx_model", "ltx_vae_encoder", "ltx_vae_decoder"):
            self._widgets[key].configure(state="normal" if editable else "disabled")
        self._new_seed_btn.configure(state="normal" if self._enabled else "disabled")
        locked = trial_only(state)
        if locked:
            self._widgets["ltx_trial"].select()
        self._widgets["ltx_trial"].configure(state="normal" if editable and not locked else "disabled")
        self._refresh_ltx_menu()
        hidden = []
        if not self._blackwell:
            hidden.append(self._fast_row)
        if self._trial():
            self._trial_status.configure(text=t("model_ltx_trial_only" if locked else "ltx_trial_notice"))
        else:
            hidden.append(self._trial_status)
        reason = self.unavailable_reason()
        if reason:
            self._notice.configure(text=reason_text(reason))
        else:
            hidden.append(self._notice)
        layout_rows(self._option_rows, self._level, standard=True, ltx=True, hidden=tuple(hidden))

    def _usable_model(self) -> str:
        """The chosen model, or BasicVSR++ when LTX cannot run; switches to the installed
        precision when only that one is there."""
        state = self._ltx_models.state
        if self._model.get() != "ltx":
            return self._model.get()
        if not self.ltx_runs_on_this_pc():
            return "basicvsrpp"
        model, fast = self._ltx_choice()[0], self._fast()
        if not self._trial() and not state.usable(model, fast) and state.installed(model, not fast):
            self._set_fast(not fast)
        return "ltx"

    def _refresh_download(self) -> None:
        percent = self._ltx_models.percent
        if percent is None:
            self._download_row.pack_forget()
        else:
            self._download_label.configure(text=t("ltx_downloading", percent=percent))
            self._download_bar.set(percent / 100)
            self._download_row.pack(fill="x", pady=(Sizing.PADDING_SMALL, 0), after=self._cards_frame)

    def refresh(self) -> None:
        """Show the current install state and download, falling back to a usable choice."""
        model = self._usable_model()
        if model != self._model.get():
            self._show_model(model)
        else:
            self._refresh_widgets()
        self._refresh_download()

    def set_gpu_support(self, *, vendor: AcceleratorVendor, blackwell: bool) -> None:
        self._vendor = vendor
        self._blackwell = blackwell
        if not blackwell:
            self._set_fast(False)
        self.refresh()

    def layout(self, level: str, *, standard: bool, ltx: bool) -> bool:
        self._level = level
        self._refresh_widgets()
        return True

    def _set_overlap(self, overlap: int) -> None:
        self._widgets["ltx_overlap"].set(overlap)
        self._widgets["ltx_overlap_val"].configure(text=str(overlap))

    def _on_overlap_slider(self, value: float) -> None:
        self._widgets["ltx_overlap_val"].configure(text=str(round(value)))
        self._on_modified()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        set_widgets_enabled(
            (
                self._widgets[key]
                for key in ("auto_segments", "ltx_seed", "ltx_fast", "ltx_large_canvas", "ltx_auto_split", "ltx_overlap")
            ),
            enabled,
        )
        self._lock_auto_split_percent()
        self._refresh_widgets()

    def apply(self, preset) -> None:
        self._widgets["auto_segments"].set(preset.auto_segments)
        self._set_seed(preset.ltx_seed)
        self._set_fast(preset.ltx_fast)
        self._widgets["ltx_large_canvas"].set(preset.ltx_large_canvas)
        self._widgets["ltx_trial"].set(preset.ltx_trial)
        self._set_auto_split(preset.ltx_auto_split, preset.ltx_auto_split_percent)
        self._set_overlap(preset.ltx_overlap)
        self._ltx_model.set_value(ltx_entry(preset.ltx_model, preset.ltx_previous_models))
        self._widgets["ltx_vae_encoder"].set_value(preset.ltx_vae_encoder)
        self._widgets["ltx_vae_decoder"].set_value(preset.ltx_vae_decoder)
        self._use_chosen_files()
        self._model.set(preset.restoration_model if preset.restoration_model in _MODELS else "basicvsrpp")
        self._show_model(self._usable_model())
        self._refresh_download()

    def collect(self) -> dict:
        ltx_model, ltx_previous = self._ltx_choice()
        return {
            "restoration_model": self._model.get(),
            "auto_segments": self._widgets["auto_segments"].get() == 1,
            "ltx_model": ltx_model,
            "ltx_seed": parse_seed(self._widgets["ltx_seed"].get()),
            "ltx_fast": self._widgets["ltx_fast"].get() == 1,
            "ltx_previous_models": ltx_previous,
            "ltx_large_canvas": self._widgets["ltx_large_canvas"].get() == 1,
            "ltx_trial": self._widgets["ltx_trial"].get() == 1,
            "ltx_auto_split": self._widgets["ltx_auto_split"].get() == 1,
            "ltx_auto_split_percent": round(self._widgets["ltx_auto_split_percent"].get()),
            "ltx_overlap": round(self._widgets["ltx_overlap"].get()),
            "ltx_vae_encoder": self._widgets["ltx_vae_encoder"].get_value(),
            "ltx_vae_decoder": self._widgets["ltx_vae_decoder"].get_value(),
        }
