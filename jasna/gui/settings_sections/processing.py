# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Processing settings section: clip length, overlap, denoise, deinterlacing, video decoder and GPU precision."""

from typing import get_args

import customtkinter as ctk

from jasna.accelerator import AcceleratorVendor
from jasna.gui.gpu_support import offered_decode_backends
from jasna.gui.icons import CompactSwitch
from jasna.locales import t
from jasna.gui.settings_sections.widgets import (
    SLIDER_WIDTH,
    Row,
    add_setting_label,
    create_slider_value_label,
    layout_rows,
    option_menu,
    set_widgets_enabled,
)
from jasna.gui.theme import Colors, Sizing
from jasna.session_config import DeinterlaceName, DenoiseStrengthName

# The sub-engines no longer depend on the clip length, so a long clip costs
# activation memory only — high values stay usable on a large GPU.
MIN_CLIP_SIZE = 10
MAX_CLIP_SIZE = 720
CLIP_SIZE_STEP = 10
TEMPORAL_OVERLAP_SLIDER_MAX = 30


class ProcessingSection:
    def __init__(self, parent, on_modified, on_max_clip_size_change):
        self._widgets = {}
        self._on_modified = on_modified
        self._on_max_clip_size_change = on_max_clip_size_change

        self.frame = inner = ctk.CTkFrame(parent, fg_color="transparent")

        overlap_row = ctk.CTkFrame(inner, fg_color="transparent")
        add_setting_label(overlap_row, "temporal_overlap")
        self._widgets["temporal_overlap_val"] = create_slider_value_label(overlap_row, Colors.BG_PANEL)
        self._widgets["temporal_overlap_val"].pack(side="right")
        self._widgets["temporal_overlap"] = ctk.CTkSlider(
            overlap_row, from_=0, to=TEMPORAL_OVERLAP_SLIDER_MAX, number_of_steps=TEMPORAL_OVERLAP_SLIDER_MAX,
            fg_color=Colors.BG_CARD, progress_color=Colors.PRIMARY, button_color=Colors.PRIMARY,
            width=SLIDER_WIDTH, command=self._on_temporal_overlap_slider,
        )
        self._widgets["temporal_overlap"].pack(side="right", padx=(0, 8))

        denoise_row = ctk.CTkFrame(inner, fg_color="transparent")
        add_setting_label(denoise_row, "denoise_strength")
        self._widgets["denoise_strength"] = option_menu(
            denoise_row,
            {strength: t(f"denoise_{strength}") for strength in get_args(DenoiseStrengthName)},
            lambda _value: self._on_modified(),
            width=120,
        )
        self._widgets["denoise_strength"].pack(side="right")

        clip_row = ctk.CTkFrame(inner, fg_color="transparent")
        add_setting_label(clip_row, "max_clip_size")
        self._widgets["max_clip_size_val"] = create_slider_value_label(clip_row, Colors.BG_PANEL)
        self._widgets["max_clip_size_val"].pack(side="right")
        self._widgets["max_clip_size"] = ctk.CTkSlider(
            clip_row,
            from_=MIN_CLIP_SIZE,
            to=MAX_CLIP_SIZE,
            number_of_steps=(MAX_CLIP_SIZE - MIN_CLIP_SIZE) // CLIP_SIZE_STEP,
            command=self._on_max_clip_size_slider,
            fg_color=Colors.BG_CARD, progress_color=Colors.PRIMARY,
            button_color=Colors.PRIMARY, width=SLIDER_WIDTH,
        )
        self._widgets["max_clip_size"].pack(side="right", padx=(0, 8))

        deinterlace_row = ctk.CTkFrame(inner, fg_color="transparent")
        add_setting_label(deinterlace_row, "deinterlace")
        self._widgets["deinterlace"] = option_menu(
            deinterlace_row,
            {mode: t(f"deinterlace_{mode}") for mode in get_args(DeinterlaceName)},
            lambda _value: self._on_modified(),
            width=120,
        )
        self._widgets["deinterlace"].pack(side="right")

        decode_row = ctk.CTkFrame(inner, fg_color="transparent")
        add_setting_label(decode_row, "decode_backend")
        self._decode_backends = offered_decode_backends(None)
        self._widgets["decode_backend"] = option_menu(
            decode_row,
            {backend: t(f"decode_backend_{backend.replace('-', '_')}") for backend in self._decode_backends},
            lambda _value: self._on_modified(),
            width=140,
        )
        self._widgets["decode_backend"].pack(side="right")

        self._toggles_row = ctk.CTkFrame(inner, fg_color="transparent")
        fp16_frame = self._switch_card(self._toggles_row, "fp16_mode")
        compile_frame = self._switch_card(self._toggles_row, "compile_basicvsrpp")

        row_gap = dict(fill="x", pady=(0, Sizing.PADDING_SMALL))
        self._rows = [
            Row(overlap_row, row_gap, "advanced", "standard"),
            Row(denoise_row, row_gap, "advanced", "standard"),
            Row(clip_row, row_gap, "advanced", "standard"),
            Row(deinterlace_row, row_gap, "advanced"),
            Row(decode_row, row_gap, "expert"),
            Row(self._toggles_row, row_gap, "expert"),
        ]
        self._toggles = [
            Row(fp16_frame, dict(side="left", fill="x", expand=True, padx=(0, 4)), "expert"),
            Row(compile_frame, dict(side="right", fill="x", expand=True, padx=(4, 0)), "expert", "standard"),
        ]

    def _switch_card(self, master, key: str):
        card = ctk.CTkFrame(master, fg_color=Colors.BG_CARD, corner_radius=6)
        add_setting_label(card, key, in_card=True)
        self._widgets[key] = CompactSwitch(card, self._on_modified, Colors.BG_CARD)
        self._widgets[key].pack(side="right", padx=12, pady=8)
        return card

    def _set_decode_backend(self, backend: str) -> None:
        self._widgets["decode_backend"].set_value(backend if backend in self._decode_backends else "auto")

    def set_gpu_support(self, vendor: AcceleratorVendor) -> None:
        self._decode_backends = offered_decode_backends(vendor)
        self._widgets["decode_backend"].offer(self._decode_backends)
        self._set_decode_backend(self._widgets["decode_backend"].get_value())

    def max_clip_size(self) -> int:
        return int(self._widgets["max_clip_size"].get())

    def layout(self, level: str, *, standard: bool, ltx: bool) -> bool:
        any_toggle = layout_rows(self._toggles, level, standard=standard, ltx=ltx)
        hidden = () if any_toggle else (self._toggles_row,)
        return layout_rows(self._rows, level, standard=standard, ltx=ltx, hidden=hidden)

    def set_enabled(self, enabled: bool) -> None:
        set_widgets_enabled(
            (self._widgets[key] for key in (
                "temporal_overlap", "denoise_strength", "max_clip_size", "deinterlace", "decode_backend", "fp16_mode", "compile_basicvsrpp"
            )),
            enabled,
        )

    def limit_to_clip_size(self, max_clip_size: int) -> None:
        """Clips overlap on both ends, so the overlap stays below half a clip."""
        limit = max(0, min(TEMPORAL_OVERLAP_SLIDER_MAX, (max_clip_size - 1) // 2))
        slider = self._widgets["temporal_overlap"]
        slider.configure(to=limit, number_of_steps=max(1, limit))
        overlap = min(int(slider.get()), limit)
        slider.set(overlap)
        self._widgets["temporal_overlap_val"].configure(text=str(overlap))

    def _on_temporal_overlap_slider(self, value: float):
        self._widgets["temporal_overlap_val"].configure(text=str(int(value)))
        self._on_modified()

    def _on_max_clip_size_slider(self, value: float):
        max_clip_size = int(value)
        self._widgets["max_clip_size_val"].configure(text=str(max_clip_size))
        self._on_modified()
        self._on_max_clip_size_change(max_clip_size)

    def apply(self, preset):
        self._widgets["temporal_overlap"].set(preset.temporal_overlap)
        self._widgets["temporal_overlap_val"].configure(text=str(preset.temporal_overlap))
        self._widgets["denoise_strength"].set_value(preset.denoise_strength)
        self._widgets["max_clip_size"].set(preset.max_clip_size)
        self._widgets["max_clip_size_val"].configure(text=str(preset.max_clip_size))
        self._widgets["deinterlace"].set_value(preset.deinterlace)
        self._set_decode_backend(preset.decode_backend)
        self._widgets["fp16_mode"].set(preset.fp16_mode)
        self._widgets["compile_basicvsrpp"].set(preset.compile_basicvsrpp)

    def collect(self) -> dict:
        return {
            "temporal_overlap": int(self._widgets["temporal_overlap"].get()),
            "denoise_strength": self._widgets["denoise_strength"].get_value(),
            "max_clip_size": self.max_clip_size(),
            "deinterlace": self._widgets["deinterlace"].get_value(),
            "decode_backend": self._widgets["decode_backend"].get_value(),
            "fp16_mode": self._widgets["fp16_mode"].get() == 1,
            "compile_basicvsrpp": self._widgets["compile_basicvsrpp"].get() == 1,
        }
