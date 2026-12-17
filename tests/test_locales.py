# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import re
from typing import get_args

import pytest

from jasna import session_config as sc
from jasna import system_requirements
from jasna.accelerator import AcceleratorVendor
from jasna.cli_help import CLI_HELP
from jasna.locales import TRANSLATIONS
from jasna.image_restore import SD15_MAX_STRENGTH
from jasna.ltx.super_res import SUPER_RES_SCALE
from jasna.ltx.tracks import MAX_GAP as LTX_MAX_GAP
from jasna.media.encoder_settings import encoder_cq_spec
from jasna.memory_costs import LTX_LARGE_CANVAS_MIN_FREE
from jasna.post_export_action import SHUTDOWN_COUNTDOWN_SECONDS
from jasna.upscale.dlss5 import DLSS5_RELEASE_SIZE

_LTX_MODELS = get_args(sc.LtxModelName)

_TRANSLATED = sorted(set(TRANSLATIONS) - {"en"})
_PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")


@pytest.mark.parametrize("lang", _TRANSLATED)
def test_locale_key_set_matches_english(lang: str) -> None:
    en_keys = set(TRANSLATIONS["en"])
    lang_keys = set(TRANSLATIONS[lang])

    assert not en_keys - lang_keys, f"{lang} is missing keys: {sorted(en_keys - lang_keys)}"
    assert not lang_keys - en_keys, f"{lang} has keys absent from en: {sorted(lang_keys - en_keys)}"


@pytest.mark.parametrize("lang", sorted(TRANSLATIONS))
def test_locale_values_are_not_empty(lang: str) -> None:
    empty = [key for key, value in TRANSLATIONS[lang].items() if not value.strip()]
    assert not empty, f"{lang} has empty values for keys: {sorted(empty)}"


def _placeholders(text: str) -> list[str]:
    return sorted(set(_PLACEHOLDER_RE.findall(text)))


@pytest.mark.parametrize("lang", _TRANSLATED)
def test_format_placeholders_match(lang: str) -> None:
    mismatches = [
        f"  {key}: en={_placeholders(en_value)}, {lang}={_placeholders(TRANSLATIONS[lang][key])}"
        for key, en_value in TRANSLATIONS["en"].items()
        if _placeholders(en_value) != _placeholders(TRANSLATIONS[lang].get(key, en_value))
    ]

    assert not mismatches, f"Format placeholder mismatch between en and {lang}:\n" + "\n".join(mismatches)


@pytest.mark.parametrize("lang", sorted(TRANSLATIONS))
@pytest.mark.parametrize("key", ["btn_add_files", "btn_clear"])
def test_queue_button_text_does_not_depend_on_emoji_fonts(lang: str, key: str) -> None:
    assert not TRANSLATIONS[lang][key].startswith(("📁", "🗑"))


@pytest.mark.parametrize("lang", sorted(TRANSLATIONS))
def test_cq_tooltip_quotes_the_native_cq_ranges(lang: str) -> None:
    tip = TRANSLATIONS[lang]["tip_encoder_cq"]
    for vendor in (AcceleratorVendor.NVIDIA, AcceleratorVendor.AMD):
        for codec in ("h264", "hevc", "av1"):
            spec = encoder_cq_spec(codec, vendor)
            assert str(spec.default) in tip
            assert str(spec.minimum) in tip
            assert str(spec.maximum) in tip


@pytest.mark.parametrize("lang", sorted(TRANSLATIONS))
def test_large_canvas_tooltip_quotes_the_vram_limit_of_the_768_px_canvas(lang: str, gui_language) -> None:
    from jasna.gui.settings_sections.widgets import get_tooltip

    gui_language(lang)

    assert set(re.findall(r"\d+(?= GB)", get_tooltip("ltx_large_canvas"))) == {
        str(LTX_LARGE_CANVAS_MIN_FREE.bytes >> 30), "12"
    }


_TOOLTIP_CODE_VALUES = {
    "image_restore_steps": {"default": sc.SD15_DEFAULT_STEPS},
    "image_restore_strength": {"default": f"{sc.SD15_DEFAULT_STRENGTH:.2f}", "max": f"{SD15_MAX_STRENGTH:.2f}"},
    "max_clip_size": {"default": sc.DEFAULT_MAX_CLIP_SIZE},
    "temporal_overlap": {"default": sc.DEFAULT_TEMPORAL_OVERLAP},
    "max_detection_gap": {"default": sc.DEFAULT_MAX_DETECTION_GAP, "ltx_gap": LTX_MAX_GAP},
    "min_detection_duration": {"default": sc.DEFAULT_MIN_DETECTION_DURATION},
    "ltx_overlap": {"default": sc.LTX_DEFAULT_OVERLAP},
    "tvai_model": {"default": sc.TVAI_DEFAULT_MODEL},
    "tvai_scale": {"default": sc.TVAI_DEFAULT_SCALE},
    "tvai_workers": {"default": sc.TVAI_DEFAULT_WORKERS},
    "rtx_scale": {"default": sc.RTX_DEFAULT_SCALE, "ltx_scale": SUPER_RES_SCALE},
    "upscale_model": {"dlss5_size": f"{round(DLSS5_RELEASE_SIZE / 1e6)} MB"},
    "upscale_height": {
        "min": sc.UPSCALE_MIN_HEIGHT, "max": sc.UPSCALE_MAX_HEIGHT, "default": f"{sc.DEFAULT_UPSCALE_HEIGHT}p"
    },
    "upscale_strength": {"default": f"{sc.DEFAULT_UPSCALE_STRENGTH:.2f}"},
    "upscale_dlss5_preset": {"default": sc.UPSCALE_DLSS5_DEFAULT_PRESET.upper()},
    "upscale_dlss5_intensity": {"default": f"{sc.UPSCALE_DLSS5_DEFAULT_INTENSITY:.2f}"},
    "detection_model": {"default": sc.DEFAULT_DETECTION_MODEL_NAME},
    "post_export_action": {"seconds": SHUTDOWN_COUNTDOWN_SECONDS},
}
"""What each tooltip must show from the code, by the placeholder its text has for it."""


@pytest.mark.parametrize("lang", sorted(TRANSLATIONS))
@pytest.mark.parametrize(("key", "values"), _TOOLTIP_CODE_VALUES.items(), ids=_TOOLTIP_CODE_VALUES)
def test_tooltip_quotes_the_values_of_the_code(lang: str, key: str, values: dict, gui_language) -> None:
    from jasna.gui.settings_sections.widgets import get_tooltip

    gui_language(lang)
    text = TRANSLATIONS[lang][f"tip_{key}"]

    assert set(_PLACEHOLDER_RE.findall(text)) == set(values)
    assert get_tooltip(key) == text.format(**values)


@pytest.mark.parametrize("lang", sorted(TRANSLATIONS))
def test_old_kernel_message_quotes_the_ltx_kernel_minimum(lang: str, gui_language) -> None:
    from jasna.gui.ltx_models import reason_text

    gui_language(lang)

    assert ".".join(map(str, system_requirements.LTX_MIN_LINUX_KERNEL)) in reason_text("model_ltx_needs_newer_linux")


def test_wrong_ffprobe_message_names_the_required_version(monkeypatch) -> None:
    from jasna.gui.system_checks import check_ffprobe

    required = system_requirements.FFPROBE_MAJOR_VERSION
    monkeypatch.setattr(
        system_requirements, "ffprobe_status", lambda: system_requirements.FfprobeStatus("ffprobe", True, required - 1)
    )

    passed, message = check_ffprobe()

    assert not passed
    assert f"version {required}." in message


@pytest.mark.parametrize("lang", sorted(TRANSLATIONS))
@pytest.mark.parametrize("model", _LTX_MODELS)
@pytest.mark.parametrize("previous", [False, True])
def test_ltx_model_texts_quote_the_speed_table(lang: str, model: str, previous: bool, gui_language) -> None:
    from jasna.gui.ltx_models import ltx_model_name, ltx_model_option, ltx_model_tooltip

    gui_language(lang)
    option, tooltip = ltx_model_option(model, previous), ltx_model_tooltip(model, previous)

    assert not _PLACEHOLDER_RE.search(option + tooltip + ltx_model_name(model, previous))
    if model != sc.LTX_DEFAULT_MODEL:
        assert sc.ltx_speed_ratio(model) in option
        assert sc.ltx_speed_ratio(model) in tooltip


@pytest.mark.parametrize("model", [model for model in _LTX_MODELS if model != sc.LTX_DEFAULT_MODEL])
def test_ltx_cli_help_quotes_the_speed_table(model: str) -> None:
    assert f"about {sc.ltx_speed_ratio(model)}x" in CLI_HELP["restoration_model_name"]


def test_large_canvas_cli_help_quotes_the_vram_limit_of_the_768_px_canvas() -> None:
    assert f"needs {LTX_LARGE_CANVAS_MIN_FREE.bytes >> 30} GB of free VRAM" in CLI_HELP["ltx_large_canvas"]


def test_first_run_language_follows_system_locale(monkeypatch, tmp_path) -> None:
    import locale

    import jasna.locales as locales
    from jasna import user_settings

    monkeypatch.setattr(user_settings, "get_settings_path", lambda: tmp_path / "missing.json")
    monkeypatch.setattr(locale, "getdefaultlocale", lambda: ("ja_JP", "UTF-8"))

    assert locales.LocaleManager().current_language == "ja"


@pytest.mark.parametrize(
    ("saved", "system", "expected"),
    [(None, ("zh_CN", "UTF-8"), "zh"), (None, ("de_DE", "UTF-8"), "en"), (None, (None, None), "en"),
     ({"language": "ko"}, ("zh_CN", "UTF-8"), "ko"), ({}, ("zh_CN", "UTF-8"), "en")],
    ids=["system-zh", "system-unsupported", "system-unknown", "saved", "saved-without-language"],
)
def test_user_language_prefers_the_saved_choice_over_the_system_locale(monkeypatch, tmp_path, saved, system, expected) -> None:
    import json
    import locale

    from jasna import user_settings

    path = tmp_path / "settings.json"
    if saved is not None:
        path.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(user_settings, "get_settings_path", lambda: path)
    monkeypatch.setattr(locale, "getdefaultlocale", lambda: system)

    assert user_settings.user_language() == expected
