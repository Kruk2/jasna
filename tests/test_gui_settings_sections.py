# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import re
import sys
from dataclasses import fields, replace
from unittest.mock import patch

import pytest

from jasna.accelerator import AcceleratorVendor
from jasna.gui.models import AppSettings, PresetManager
from jasna.gui.settings_sections.detection import DetectionSection
from jasna.gui.settings_sections.encoding import EncodingSection
from jasna.gui.settings_sections.frame_upscale import FrameUpscaleSection
from jasna.gui.settings_sections.image_restoration import ImageRestorationSection
from jasna.gui.settings_sections.post_export import PostExportSection
from jasna.gui.settings_sections.processing import ProcessingSection
from jasna.gui.settings_sections.restoration_model import RestorationModelSection
from jasna.gui.settings_sections.secondary import SecondarySection
from jasna.gui.settings_sections.widgets import ValueOptionMenu
from jasna.gui import ltx_models as ltx_models_module
from jasna.gui.ltx_models import ltx_model_option
from jasna.ltx.model_files import LTX_MODELS, bundle_names
from jasna.session_config import LTX_DEFAULT_MODEL
from factories import gui_session_config, ltx_models, pick

pytestmark = pytest.mark.usefixtures("nvidia_vendor")


def test_value_option_menu_maps_values_to_labels_and_falls_back_to_the_first(tk_root) -> None:
    picked: list[str] = []
    menu = ValueOptionMenu(tk_root, options={"none": "なし", "low": "低"}, command=picked.append)

    menu.set_value("low")
    assert (menu.get(), menu.get_value()) == ("低", "low")
    menu.set_value("bogus")
    assert menu.get_value() == "none"
    pick(menu, "low")
    assert picked == ["low"]


@pytest.fixture
def panel_factory(monkeypatch, tmp_path, tk_root, user_config_dir):
    from jasna.gui.settings_panel import SettingsPanel
    from jasna.mosaic import detection_registry

    monkeypatch.setattr(
        detection_registry, "detection_model_choices", lambda *a, **k: ["rfdetr-v6", "rfdetr-v6-large"]
    )
    return lambda installed=True: SettingsPanel(
        tk_root, PresetManager(), ltx_models=ltx_models(tk_root, tmp_path / "ltx", installed=installed)
    )


def _apply(panel, settings: AppSettings) -> None:
    panel._apply(settings)


_NON_DEFAULT_SETTINGS = AppSettings(
    max_clip_size=120,
    temporal_overlap=6,
    vr_mode="off",
    fp16_mode=False,
    denoise_strength="high",
    secondary_restoration="tvai",
    tvai_ffmpeg_path="/opt/tvai/ffmpeg",
    tvai_model="iris-3",
    tvai_scale=2,
    tvai_workers=3,
    tvai_denoise=True,
    rtx_scale=2,
    rtx_quality="ultra",
    rtx_denoise="none",
    rtx_deblur="low",
    upscale_model="rtx-super-res",
    upscale_height=1200,
    upscale_strength=0.6,
    upscale_rtx_quality="ultra",
    upscale_rtx_denoise="low",
    upscale_rtx_deblur="medium",
    upscale_dlss5_preset="k",
    upscale_dlss5_style="cinematic",
    upscale_dlss5_intensity=1.5,
    detection_model="rfdetr-v6-large",
    detection_score_threshold=0.5,
    max_detection_gap=3,
    min_detection_duration=4,
    scene_detection=False,
    compile_basicvsrpp=False,
    image_restore_steps=30,
    image_restore_strength=0.55,
    image_restore_freeu=False,
    image_restore_seed=7,
    image_restore_variants=2,
    codec="av1",
    encoder_cq=40,
    encoder_custom_args="preset=p5",
    split_encode=True,
    sharpen_strength=0.35,
    lut_path="/luts/a.cube",
    retarget_high_fps="on",
    frame_generation="2x",
    fmp4=True,
    post_export_action="command",
    post_export_command="echo done",
    post_export_video_command="remux {output}",
    output_pattern="{original}_night.mkv",
    file_conflict="skip",
    saved_progress_conflict="start_over",
    working_directory="/scratch",
    decode_backend="pyav-sw",
    deinterlace="off",
)


@pytest.mark.parametrize(
    "settings",
    [
        _NON_DEFAULT_SETTINGS,
        replace(
            AppSettings(),
            restoration_model="ltx",
            auto_segments=True,
            ltx_seed=99,
            ltx_large_canvas=True,
            ltx_overlap=33,
            ltx_previous_models=True,
            ltx_vae_encoder="full",
            ltx_vae_decoder="half",
            decode_backend="vali",
            encoder_cq=28,
            upscale_model="span",
            upscale_height=1080,
            deinterlace="double",
        ),
        replace(AppSettings(), restoration_model="none", frame_generation="2x", encoder_cq=28),
    ],
    ids=["standard", "ltx", "none"],
)
def test_settings_round_trip_through_panel(panel_factory, monkeypatch, settings) -> None:
    # The LTX VAE choices are not installed, so they must be downloadable to stay selectable.
    monkeypatch.setattr(ltx_models_module, "protection_available", lambda: True)
    panel = panel_factory()

    _apply(panel, settings)

    assert panel.get_settings() == settings


def test_frame_generation_is_off_and_locked_on_a_gpu_without_it(panel_factory) -> None:
    panel = panel_factory()
    _apply(panel, replace(AppSettings(), frame_generation="2x"))

    panel.set_gpu_support(vendor=AcceleratorVendor.NVIDIA, blackwell=False, frame_generation=False)

    assert panel.get_settings().frame_generation == "none"
    assert _widget(panel, "frame_generation").cget("state") == "disabled"
    _apply(panel, replace(AppSettings(), frame_generation="2x"))
    assert panel.get_settings().frame_generation == "none"
    panel.set_gpu_support(vendor=AcceleratorVendor.NVIDIA, blackwell=False, frame_generation=True)
    assert _widget(panel, "frame_generation").cget("state") == "normal"


@pytest.mark.parametrize(
    ("vendor", "platform", "offered"),
    [
        (AcceleratorVendor.NVIDIA, "win32", ["none", "span", "realplksr", "rtx-super-res", "dlss5"]),
        (AcceleratorVendor.NVIDIA, "linux", ["none", "span", "realplksr", "rtx-super-res"]),
        (AcceleratorVendor.AMD, "win32", ["none", "span", "realplksr"]),
        (AcceleratorVendor.CPU, "win32", ["none"]),
    ],
)
def test_upscale_models_follow_the_gpu(panel_factory, monkeypatch, vendor, platform, offered) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr("platform.release", lambda: "6.8.0-generic")
    panel = panel_factory()
    _apply(panel, replace(AppSettings(), upscale_model="rtx-super-res"))

    panel.set_gpu_support(vendor=vendor, blackwell=False, frame_generation=False)

    menu = _widget(panel, "upscale_model")
    assert list(menu.cget("values")) == [menu._value_to_label[value] for value in offered]
    assert panel.get_settings().upscale_model == ("rtx-super-res" if "rtx-super-res" in offered else "none")


@pytest.mark.parametrize(
    ("model", "rtx_options_shown", "dlss5_options_shown"),
    [("span", False, False), ("realplksr", False, False), ("rtx-super-res", True, False), ("dlss5", False, True)],
)
def test_upscale_options_show_for_the_chosen_model(
    panel_factory, show_window, monkeypatch, model, rtx_options_shown, dlss5_options_shown
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    panel = panel_factory()
    panel.set_view("advanced")
    panel.show_tab("upscale")
    panel.pack(fill="both", expand=True)
    window = panel.winfo_toplevel()

    def visible(key: str) -> bool:
        show_window(window)
        return bool(_widget(panel, key).winfo_ismapped())

    _apply(panel, replace(AppSettings(), upscale_model=model))

    assert visible("upscale_height") and visible("upscale_strength")
    assert visible("upscale_rtx_quality") is rtx_options_shown
    assert visible("upscale_dlss5_preset") is visible("upscale_dlss5_intensity") is dlss5_options_shown
    _apply(panel, AppSettings())
    assert not visible("upscale_height")


def test_a_custom_upscale_height_is_typed_into_an_entry_shown_only_for_custom(panel_factory, show_window) -> None:
    panel = panel_factory()
    panel.winfo_toplevel().geometry("700x900")
    panel.show_tab("upscale")
    panel.pack(fill="both", expand=True)
    _apply(panel, replace(AppSettings(), upscale_model="span", upscale_height=1440))
    menu, entry = _widget(panel, "upscale_height"), _widget(panel, "upscale_height_custom")

    def entry_shown() -> bool:
        show_window(panel.winfo_toplevel())
        return bool(entry.winfo_ismapped())

    assert not entry_shown()
    pick(menu, "custom")
    assert entry_shown() and entry.get() == "1440"
    entry.delete(0, "end")
    entry.insert(0, "1600")
    assert panel.get_settings().upscale_height == 1600
    pick(menu, "1080")
    assert not entry_shown() and panel.get_settings().upscale_height == 1080


def test_sections_collect_every_setting_except_runtime_ones(panel_factory) -> None:
    panel = panel_factory()

    collected = {key for section in panel._sections for key in section.collect()}

    runtime_only = {"tvai_args", "vr_projection"}
    assert collected == {f.name for f in fields(AppSettings)} - runtime_only


def _section(panel, section_type):
    return next(section for section in panel._sections if isinstance(section, section_type))


@pytest.fixture
def _detection_section_panel(panel_factory):
    panel = panel_factory()
    return panel, _section(panel, DetectionSection)


@pytest.fixture
def _processing_section_panel(panel_factory):
    panel = panel_factory()
    return panel, _section(panel, ProcessingSection)


def test_switching_detection_model_applies_recommended_threshold(_detection_section_panel) -> None:
    panel, detection = _detection_section_panel

    detection._on_detection_model_changed("rfdetr-v6-large")
    assert _widget(panel, "detection_score_threshold").get() == pytest.approx(0.40)

    detection._on_detection_model_changed("rfdetr-v6")
    assert _widget(panel, "detection_score_threshold").get() == pytest.approx(0.35)


@pytest.mark.parametrize(
    ("model", "threshold", "shown_model", "shown_threshold"),
    [("rfdetr-v5", 0.6, "rfdetr-v6", 0.35), ("rfdetr-v6-large", 0.55, "rfdetr-v6-large", 0.55)],
    ids=["missing-reverts-to-default", "installed-kept"],
)
def test_apply_keeps_an_installed_model_and_reverts_a_missing_one(
    _detection_section_panel, model, threshold, shown_model, shown_threshold
) -> None:
    panel, detection = _detection_section_panel

    detection.apply(AppSettings(detection_model=model, detection_score_threshold=threshold))

    assert _widget(panel, "detection_model").get() == shown_model
    assert _widget(panel, "detection_score_threshold").get() == pytest.approx(shown_threshold)


def test_codec_change_switches_cq_range_and_remembers_each_codec_value(panel_factory) -> None:
    panel = panel_factory()
    encoding = next(section for section in panel._sections if isinstance(section, EncodingSection))
    slider = _widget(panel, "encoder_cq")
    encoding.apply(AppSettings(codec="hevc", encoder_cq=30))

    encoding._on_codec_changed("h264")
    assert (slider.cget("to"), slider.get(), _widget(panel, "encoder_cq_val").cget("text")) == (51, 25, "25")
    slider.set(26)
    encoding._on_cq_changed(26.0)

    encoding._on_codec_changed("av1")
    assert (slider.cget("to"), slider.get()) == (63, 35)

    encoding._on_codec_changed("hevc")
    assert slider.get() == 30
    encoding._on_codec_changed("h264")
    assert slider.get() == 26


@pytest.mark.parametrize("codec", ["ffv1", "prores"])
def test_codec_for_editing_locks_the_quality_and_saves_no_cq(panel_factory, codec) -> None:
    panel = panel_factory()
    encoding = next(section for section in panel._sections if isinstance(section, EncodingSection))
    slider = _widget(panel, "encoder_cq")
    encoding.apply(AppSettings(codec="hevc", encoder_cq=30))

    _widget(panel, "codec").set_value(codec)
    encoding._on_codec_changed(codec)
    assert (slider.cget("state"), _widget(panel, "encoder_cq_val").cget("text")) == ("disabled", "—")
    assert encoding.collect()["encoder_cq"] is None

    _widget(panel, "codec").set_value("hevc")
    encoding._on_codec_changed("hevc")
    assert (slider.cget("state"), slider.get(), encoding.collect()["encoder_cq"]) == ("normal", 30, 30)


def test_cpu_encoder_shows_its_crf_scale_and_keeps_the_choice(panel_factory) -> None:
    panel = panel_factory()
    encoding = next(section for section in panel._sections if isinstance(section, EncodingSection))
    slider = _widget(panel, "encoder_cq")
    encoding.apply(AppSettings(codec="av1", encoder_cq=40))

    _widget(panel, "video_encoder").set_value("cpu")
    encoding._on_video_encoder_changed("cpu")

    assert (slider.cget("from_"), slider.cget("to"), slider.get()) == (1, 63, 30)
    assert (encoding.collect()["video_encoder"], encoding.collect()["encoder_cq"]) == ("cpu", 30)


@pytest.mark.parametrize(
    ("cq", "expected"), [(28, {"cq": 28}), (None, {"cq": 25})], ids=["literal-cq", "native-default"]
)
def test_job_encoder_settings_use_literal_or_native_default_cq(nvidia_vendor, cq, expected) -> None:
    from jasna.media.video_encoder import resolve_job_encoder

    with patch("jasna.media.video_encoder.gpu_encoder_failure", return_value=None):
        assert resolve_job_encoder("", cq=cq, codec="h264", choice="gpu", device="cuda:0") == ("nvidia", expected)


def test_job_encoder_rejects_cq_in_custom_args(nvidia_vendor) -> None:
    from jasna.media.video_encoder import resolve_job_encoder

    with (
        patch("jasna.media.video_encoder.gpu_encoder_failure", return_value=None),
        pytest.raises(ValueError, match="CQ.*custom encoder settings"),
    ):
        resolve_job_encoder("cq=22", cq=28, codec="hevc", choice="gpu", device="cuda:0")


def test_settings_panel_get_settings_is_locale_independent(panel_factory, gui_language) -> None:
    gui_language("ja")

    panel = panel_factory()

    assert panel.get_settings() == replace(AppSettings(), encoder_cq=28)
    assert panel._preset_bar._saved == panel.get_settings()


def test_max_clip_size_slider_spans_ten_to_seven_hundred_twenty_in_steps_of_ten(_processing_section_panel) -> None:
    panel, _processing = _processing_section_panel
    slider = _widget(panel, "max_clip_size")

    slider.set(10)
    assert slider.get() == 10
    slider.set(723)
    assert slider.get() == 720
    slider.set(34)
    assert slider.get() == 30


def test_temporal_filter_sliders_stay_below_max_clip_size(_processing_section_panel) -> None:
    panel, processing = _processing_section_panel
    sliders = [_widget(panel, key) for key in ("max_detection_gap", "min_detection_duration")]
    for slider in sliders:
        slider.set(10)

    processing._on_max_clip_size_slider(10)
    assert [(slider.cget("to"), slider.get()) for slider in sliders] == [(9, 9), (9, 9)]
    assert _widget(panel, "max_detection_gap_val").cget("text") == "9"

    processing._on_max_clip_size_slider(90)
    assert [(slider.cget("to"), slider.get()) for slider in sliders] == [(10, 9), (10, 9)]


@pytest.mark.parametrize("set_clip_size", [
    lambda panel, processing: (_widget(panel, "max_clip_size").set(10), processing._on_max_clip_size_slider(10)),
    lambda panel, _processing: _apply(panel, replace(AppSettings(), max_clip_size=10)),
])
def test_a_clip_size_of_ten_shortens_the_overlap_so_jobs_still_run(_processing_section_panel, set_clip_size) -> None:
    panel, processing = _processing_section_panel

    set_clip_size(panel, processing)

    config = gui_session_config(panel.get_settings())
    assert (config.max_clip_size, config.temporal_overlap) == (10, 4)
    assert _widget(panel, "temporal_overlap_val").cget("text") == "4"


def test_a_preset_loaded_after_a_short_clip_preset_keeps_its_own_values(_processing_section_panel) -> None:
    panel, _processing = _processing_section_panel
    _apply(panel, replace(AppSettings(), max_clip_size=10))

    _apply(panel, replace(
        AppSettings(), max_clip_size=90, temporal_overlap=20, max_detection_gap=10, min_detection_duration=10
    ))

    settings = panel.get_settings()
    assert (settings.temporal_overlap, settings.max_detection_gap, settings.min_detection_duration) == (20, 10, 10)
    assert _widget(panel, "temporal_overlap_val").cget("text") == "20"


def test_only_queue_wide_post_export_action_stays_editable_while_processing(panel_factory) -> None:
    panel = panel_factory()

    panel.set_enabled(False)

    assert _widget(panel, "post_export_action").cget("state") == "normal"
    assert _widget(panel, "post_export_command").cget("state") == "normal"
    assert _widget(panel, "post_export_video_command").cget("state") == "disabled"
    assert _widget(panel, "max_clip_size").cget("state") == "disabled"


def test_parse_seed_falls_back_to_default() -> None:
    from jasna.gui.settings_sections.restoration_model import parse_seed
    from jasna.session_config import LTX_DEFAULT_SEED

    assert parse_seed(" 42 ") == 42
    assert parse_seed("abc") == LTX_DEFAULT_SEED


def _shown(widget) -> bool:
    return bool(widget.winfo_manager())


def _select_ltx(panel) -> None:
    panel._model_section._cards["ltx"].radio.invoke()


def test_ltx_keeps_the_scene_cut_switch(panel_factory) -> None:
    panel = panel_factory(True)
    panel.set_view("expert")

    _select_ltx(panel)
    _widget(panel, "ltx_auto_split")._toggle()  # on by default, and it shows BasicVSR++ settings

    assert _shown(_widget(panel, "scene_detection").master.master)


def test_ltx_hides_standard_only_settings_and_restores_them(panel_factory) -> None:
    panel = panel_factory(True)
    panel.set_view("expert")
    processing = _section(panel, ProcessingSection).frame
    clip_row = _widget(panel, "max_clip_size").master
    overlap_row = _widget(panel, "temporal_overlap").master
    ltx_overlap_row = _widget(panel, "ltx_overlap").master
    assert _shown(processing) and _shown(clip_row) and _shown(overlap_row)

    _select_ltx(panel)
    _widget(panel, "ltx_auto_split")._toggle()  # on by default, and it shows BasicVSR++ settings

    assert panel.get_settings().restoration_model == "ltx"
    assert _shown(processing) and _shown(_widget(panel, "fp16_mode").master)
    assert not _shown(clip_row) and not _shown(overlap_row)
    assert not _shown(_widget(panel, "compile_basicvsrpp").master)
    assert _shown(ltx_overlap_row)
    assert _shown(panel._model_section._ltx_options)

    panel.set_view("advanced")
    deinterlace_row = _widget(panel, "deinterlace").master
    assert _shown(processing) and _shown(deinterlace_row)
    assert not _shown(overlap_row) and not _shown(ltx_overlap_row)

    _widget(panel, "ltx_auto_split")._toggle()
    assert _shown(overlap_row)
    _widget(panel, "ltx_auto_split")._toggle()
    assert not _shown(overlap_row)

    panel._model_section._cards["basicvsrpp"].radio.invoke()

    assert _shown(processing) and _shown(overlap_row)
    assert not _shown(panel._model_section._ltx_options)

def test_ltx_offers_only_rtx_super_res_also_with_routing(panel_factory) -> None:
    panel = panel_factory(True)
    radios = panel._secondary_section._engine_radios
    _select_ltx(panel)
    panel.set_view("advanced")
    panel.show_tab("upscale")

    assert panel._secondary_section.frame.winfo_manager()
    assert radios["tvai"].cget("state") == _widget(panel, "rtx_scale").cget("state") == "disabled"
    assert radios["rtx-super-res"].cget("state") == "normal"
    assert panel._secondary_section._ltx_only_note.winfo_manager()

    _widget(panel, "ltx_auto_split")._toggle()
    assert radios["tvai"].cget("state") == _widget(panel, "rtx_scale").cget("state") == "disabled"
    assert panel._secondary_section._ltx_only_note.winfo_manager()


@pytest.mark.parametrize("routing", [False, True])
def test_ltx_clears_an_unavailable_secondary_restorer(panel_factory, monkeypatch, tmp_path, routing) -> None:
    from jasna import engine_paths

    model = tmp_path / "unet-4x.onnx"
    model.touch()
    monkeypatch.setattr(engine_paths, "UNET4X_ONNX_PATH", model)
    panel = panel_factory(True)
    if routing:
        _widget(panel, "ltx_auto_split")._toggle()
    panel._secondary_section._engine_radios["unet-4x"].invoke()

    _select_ltx(panel)

    assert panel.get_settings().secondary_restoration == "none"


def test_applying_ltx_with_an_unavailable_secondary_restorer_clears_it(panel_factory, monkeypatch, tmp_path) -> None:
    from jasna import engine_paths

    model = tmp_path / "unet-4x.onnx"
    model.touch()
    monkeypatch.setattr(engine_paths, "UNET4X_ONNX_PATH", model)
    panel = panel_factory(True)

    _apply(panel, AppSettings(restoration_model="ltx", secondary_restoration="unet-4x"))

    assert panel.get_settings().secondary_restoration == "none"


def test_amd_secondary_choices_and_busy_state(panel_factory, monkeypatch, tmp_path) -> None:
    from jasna import engine_paths

    model = tmp_path / "unet-4x.onnx"
    model.touch()
    monkeypatch.setattr(engine_paths, "UNET4X_ONNX_PATH", model)
    panel = panel_factory(True)
    panel.set_gpu_support(vendor=AcceleratorVendor.AMD, blackwell=False, frame_generation=False)
    radios = panel._secondary_section._engine_radios
    radios["unet-4x"].invoke()
    assert panel.get_settings().secondary_restoration == "unet-4x"
    assert radios["tvai"].cget("state") == radios["rtx-super-res"].cget("state") == "disabled"

    panel._secondary_section.set_enabled(False)
    panel.set_gpu_support(vendor=AcceleratorVendor.NVIDIA, blackwell=False, frame_generation=True)
    assert radios["unet-4x"].cget("state") == "disabled"
    panel._secondary_section.set_enabled(True)
    assert radios["tvai"].cget("state") == "normal"


def test_amd_offers_only_the_decoders_it_can_use_and_drops_vali(panel_factory) -> None:
    from jasna.locales import t

    panel = panel_factory()
    _apply(panel, replace(AppSettings(), decode_backend="vali"))

    panel.set_gpu_support(vendor=AcceleratorVendor.AMD, blackwell=False, frame_generation=False)

    assert panel.get_settings().decode_backend == "auto"
    _apply(panel, replace(AppSettings(), decode_backend="vali"))
    assert panel.get_settings().decode_backend == "auto"
    assert _widget(panel, "decode_backend").cget("values") == [t("decode_backend_auto"), t("decode_backend_pyav_sw")]


def test_ltx_without_model_files_runs_as_a_trial(panel_factory, monkeypatch) -> None:
    monkeypatch.setattr(ltx_models_module, "protection_available", lambda: False)
    panel = panel_factory(False)

    assert panel._model_section._cards["ltx"].radio.cget("state") == "normal"
    panel._model_section.apply(AppSettings(restoration_model="ltx"))
    settings = panel.get_settings()
    assert (settings.restoration_model, settings.ltx_trial) == ("ltx", True)


def test_gpu_support_disables_ltx_and_shows_fast_mode_on_blackwell(panel_factory) -> None:
    panel = panel_factory(True)
    panel.set_view("advanced")
    section = panel._model_section
    section.apply(AppSettings(restoration_model="ltx", ltx_fast=True))

    section.set_gpu_support(vendor=AcceleratorVendor.NVIDIA, blackwell=True)
    assert section._fast_row.winfo_manager()
    assert panel.get_settings().ltx_fast is True

    section.set_gpu_support(vendor=AcceleratorVendor.NVIDIA, blackwell=False)
    assert not section._fast_row.winfo_manager()
    assert panel.get_settings().ltx_fast is False

    section.set_gpu_support(vendor=AcceleratorVendor.CPU, blackwell=False)
    assert panel.get_settings().restoration_model == "basicvsrpp"
    assert section._cards["ltx"].radio.cget("state") == "disabled"


@pytest.mark.parametrize("downloadable", [True, False])
def test_amd_without_source_models_offers_downloads_or_a_locked_trial(panel_factory, monkeypatch, downloadable) -> None:
    from jasna.locales import t

    monkeypatch.setattr(ltx_models_module, "protection_available", lambda: downloadable)
    panel = panel_factory(False)
    section = panel._model_section
    section.set_gpu_support(vendor=AcceleratorVendor.AMD, blackwell=False)

    _select_ltx(panel)

    settings = panel.get_settings()
    assert (settings.restoration_model, settings.ltx_trial) == ("ltx", not downloadable)
    assert section._widgets["ltx_trial"].cget("state") == ("normal" if downloadable else "disabled")
    if downloadable:
        assert not section._trial_status.winfo_manager()
    else:
        assert section._trial_status.cget("text") == t("model_ltx_trial_only")
    assert section.unavailable_reason() == ("model_ltx_not_downloaded" if downloadable else None)


def test_amd_runs_installed_source_models_without_the_trial(panel_factory) -> None:
    panel = panel_factory(True)
    section = panel._model_section
    section.set_gpu_support(vendor=AcceleratorVendor.AMD, blackwell=False)

    _select_ltx(panel)

    assert panel.get_settings().ltx_trial is False
    assert section.unavailable_reason() is None


def test_processing_locks_secondary_controls_and_keeps_missing_unet4x_disabled(
    panel_factory, monkeypatch, tmp_path, caplog
) -> None:
    from jasna import engine_paths

    monkeypatch.setattr(engine_paths, "UNET4X_ONNX_PATH", tmp_path / "missing.onnx")
    monkeypatch.setattr(engine_paths, "UNET4X_ONNX_ENC_PATH", tmp_path / "missing.onnx.enc")
    panel = panel_factory(True)
    secondary = next(section for section in panel._sections if isinstance(section, SecondarySection))
    controls = [*secondary._engine_radios.values(), secondary._tvai_denoise_switch]

    with caplog.at_level("DEBUG", logger="jasna.gui.settings_panel"):
        panel.set_enabled(False)
        locked = [control.cget("state") for control in controls]
        panel.set_enabled(True)

    assert locked == ["disabled"] * len(controls)
    assert {value: radio.cget("state") for value, radio in secondary._engine_radios.items()} == {
        "none": "normal",
        "unet-4x": "disabled",
        "tvai": "normal",
        "rtx-super-res": "normal",
    }
    assert secondary._tvai_denoise_switch.cget("state") == "normal"
    assert "does not support" not in caplog.text


def test_disabling_settings_keeps_unavailable_ltx_disabled(panel_factory) -> None:
    panel = panel_factory(True)
    panel._model_section.set_gpu_support(vendor=AcceleratorVendor.CPU, blackwell=False)

    panel.set_enabled(False)
    panel.set_enabled(True)

    assert panel._model_section._cards["ltx"].radio.cget("state") == "disabled"
    assert panel._model_section._cards["basicvsrpp"].radio.cget("state") == "normal"


def test_simple_view_hides_tuning_rows_and_keeps_their_values(panel_factory) -> None:
    panel = panel_factory()
    panel.set_view("advanced")
    _apply(panel, _NON_DEFAULT_SETTINGS)

    panel.set_view("simple")

    assert panel.get_settings() == _NON_DEFAULT_SETTINGS
    assert _shown(_widget(panel, "codec").master) and _shown(_widget(panel, "file_conflict").master)
    assert _shown(_widget(panel, "post_export_command").master)
    assert not _shown(_widget(panel, "sharpen_strength").master)
    assert not _shown(_widget(panel, "saved_progress_conflict").master)
    assert not _shown(_widget(panel, "post_export_video_command"))
    assert not _shown(_section(panel, DetectionSection).frame)

    panel.set_view("advanced")
    panel.show_tab("output")

    assert _shown(_widget(panel, "sharpen_strength").master)
    assert not _shown(_widget(panel, "post_export_video_command"))
    assert not _shown(_widget(panel, "working_directory").master)

    panel.set_view("expert")

    assert _shown(_widget(panel, "post_export_video_command"))
    assert _shown(_widget(panel, "working_directory").master)
    assert _shown(_widget(panel, "encoder_custom_args"))


def test_simple_view_keeps_the_ltx_model_choice_and_hides_its_tuning(panel_factory) -> None:
    panel = panel_factory(True)
    _select_ltx(panel)

    panel.set_view("simple")
    assert _shown(_widget(panel, "ltx_model").master)
    assert not _shown(_widget(panel, "ltx_seed").master)
    assert not _shown(_widget(panel, "ltx_auto_split").master)

    panel.set_view("advanced")
    assert not _shown(_widget(panel, "ltx_seed").master)
    assert _shown(_widget(panel, "ltx_auto_split").master)

    panel.set_view("expert")
    assert _shown(_widget(panel, "ltx_seed").master)


@pytest.mark.parametrize(
    ("entry", "model", "previous"),
    [("distilled2_v1", "distilled2", True), ("distilled4", "distilled4", False), ("undistilled", "undistilled", False)],
)
def test_the_ltx_model_menu_picks_a_model_and_its_release(panel_factory, entry, model, previous) -> None:
    panel = panel_factory(False)
    _apply(panel, replace(AppSettings(), restoration_model="ltx", ltx_model="distilled4", ltx_previous_models=True))

    pick(_widget(panel, "ltx_model"), entry)

    settings = panel.get_settings()
    assert (settings.ltx_model, settings.ltx_previous_models) == (model, previous)
    missing = panel._model_section._ltx_models.state.missing[(model, False)]
    assert missing[0].name.removesuffix(".enc") == bundle_names(model, fast=False, previous=previous)[0]


@pytest.mark.parametrize(
    ("tab", "expected"),
    [
        ("model", [RestorationModelSection, ProcessingSection]),
        ("detection", [DetectionSection]),
        ("upscale", [FrameUpscaleSection, SecondarySection]),
        ("output", [EncodingSection, PostExportSection]),
        ("images", [ImageRestorationSection]),
    ],
)
def test_advanced_view_shows_only_the_chosen_tab(panel_factory, tab, expected) -> None:
    panel = panel_factory()
    panel.set_view("advanced")

    panel.show_tab(tab)

    assert [type(section) for section in panel._sections if _shown(section.frame)] == expected


def test_simple_view_shows_restored_areas_with_the_tvai_path(panel_factory) -> None:
    panel = panel_factory()
    panel.set_view("simple")
    panel.show_tab("upscale")

    panel._secondary_section._engine_radios["tvai"].invoke()

    assert [type(section) for section in panel._sections if _shown(section.frame)] == [FrameUpscaleSection, SecondarySection]
    assert _shown(_widget(panel, "tvai_ffmpeg_path").master)
    assert not _shown(_widget(panel, "tvai_model").master)


def _offered_tabs(panel) -> list[str]:
    from jasna.locales import t

    labels = list(panel._tab_bar.cget("values"))
    return [tab for tab in ("model", "detection", "upscale", "output", "images") if t(f"tab_{tab}") in labels]


@pytest.mark.parametrize(
    ("view", "tabs"),
    [
        ("simple", ["model", "upscale", "output", "images"]),
        ("advanced", ["model", "detection", "upscale", "output", "images"]),
    ],
)
def test_each_view_offers_only_the_tabs_it_has_settings_in(panel_factory, show_window, view, tabs) -> None:
    panel = panel_factory()
    panel.set_view("advanced")
    panel.show_tab("detection")

    panel.set_view(view)

    assert _offered_tabs(panel) == tabs
    assert _shown(_section(panel, DetectionSection).frame) is (view != "simple")
    panel.pack(fill="both", expand=True)
    window = panel.winfo_toplevel()
    window.geometry("1000x700")
    show_window(window)
    buttons = panel._tab_bar._buttons_dict.values()
    assert sum(button.winfo_width() for button in buttons) >= panel.winfo_width() * 0.9


def test_without_a_restoration_model_only_whole_video_settings_show(panel_factory) -> None:
    panel = panel_factory()
    panel.set_view("expert")

    panel._model_section._cards["none"].radio.invoke()

    assert _offered_tabs(panel) == ["model", "upscale", "output", "images"]
    panel.show_tab("upscale")
    assert [type(section) for section in panel._sections if _shown(section.frame)] == [FrameUpscaleSection]
    assert not _shown(_widget(panel, "max_clip_size").master)
    assert _shown(_widget(panel, "deinterlace").master)


@pytest.mark.parametrize(("model", "shown"), [("basicvsrpp", True), ("ltx", True), ("none", False)])
def test_the_switch_for_scenes_with_mosaics_shows_in_the_simple_view_only_with_a_restoration_model(
    panel_factory, model, shown
) -> None:
    panel = panel_factory()
    panel.set_view("simple")

    panel._model_section._cards[model].radio.invoke()

    assert _shown(_widget(panel, "auto_segments").master) is shown


def test_the_settings_view_is_remembered(panel_factory) -> None:
    assert "detection" not in _offered_tabs(panel_factory())

    panel_factory().set_view("advanced")

    assert "detection" in _offered_tabs(panel_factory())


_STANDARD, _GOOD = ("distilled2", False), ("distilled4", False)
_STANDARD_V1, _GOOD_V1 = ("distilled2", True), ("distilled4", True)
_BASIC_V1, _HIGH_V1, _TOP_V1 = ("distilled1", False), ("distilled", False), ("undistilled", False)


@pytest.mark.parametrize(
    ("view", "chosen", "offered"),
    [
        ("simple", _STANDARD, [_STANDARD, _GOOD]),
        ("simple", _TOP_V1, [_STANDARD, _GOOD, _TOP_V1]),
        ("simple", _STANDARD_V1, [_STANDARD, _GOOD, _STANDARD_V1]),
        ("advanced", _STANDARD, [_STANDARD, _GOOD, _BASIC_V1]),
        ("advanced", _GOOD_V1, [_STANDARD, _GOOD, _BASIC_V1, _GOOD_V1]),
        ("expert", _STANDARD, [_STANDARD, _GOOD, _BASIC_V1, _STANDARD_V1, _GOOD_V1, _HIGH_V1, _TOP_V1]),
    ],
)
def test_each_view_offers_its_ltx_models_and_keeps_the_chosen_one(panel_factory, view, chosen, offered) -> None:
    panel = panel_factory(True)
    panel.set_view(view)

    _apply(panel, AppSettings(restoration_model="ltx", ltx_model=chosen[0], ltx_previous_models=chosen[1]))

    assert _widget(panel, "ltx_model").cget("values") == [ltx_model_option(*entry) for entry in offered]
    settings = panel.get_settings()
    assert (settings.ltx_model, settings.ltx_previous_models) == chosen


def test_ltx_menu_separates_releases_and_keeps_the_speed_with_the_right_choice(panel_factory) -> None:
    panel = panel_factory()
    panel.set_view("expert")
    menu = _widget(panel, "ltx_model")
    popup = menu._dropdown_menu

    assert popup.type(2) == "separator"
    speed = popup.entrycget(1, "accelerator").strip()
    assert speed and speed == popup.entrycget(5, "accelerator").strip()
    selected = popup.entrycget(0, "background")
    popup.invoke(5)
    assert menu.get() == ltx_model_option(*_GOOD_V1)
    assert popup.entrycget(5, "background") == selected != popup.entrycget(0, "background")

    panel.set_view("simple")
    assert popup.type(2) == "separator"
    assert popup.entrycget(3, "label").strip() in menu.get()
    assert speed in menu.get()
    popup.invoke(1)
    assert menu.get() == ltx_model_option(*_GOOD)
    assert popup.index("end") == 1


def test_the_expert_view_offers_every_ltx_model_release_once() -> None:
    from jasna.gui.ltx_models import ltx_entry, ltx_entry_choice
    from jasna.gui.settings_sections.restoration_model import offered_ltx_entries

    def transformer(model: str, previous: bool) -> str:
        return bundle_names(model, fast=False, previous=previous)[0]

    every_release = {transformer(model, previous) for model in LTX_MODELS for previous in (False, True)}
    offered = offered_ltx_entries("expert", ltx_entry(LTX_DEFAULT_MODEL, False))

    assert len(offered) == len(every_release)
    assert {transformer(*ltx_entry_choice(entry)) for entry in offered} == every_release
    for model in LTX_MODELS:
        for previous in (False, True):
            assert transformer(*ltx_entry_choice(ltx_entry(model, previous))) == transformer(model, previous)


@pytest.mark.parametrize(
    ("view", "offered"),
    [("advanced", ["none", "shutdown"]), ("expert", ["none", "shutdown", "command"])],
)
def test_running_a_command_after_the_queue_is_an_expert_choice(panel_factory, view, offered) -> None:
    from jasna.locales import t

    panel = panel_factory()
    panel.set_view(view)

    assert _widget(panel, "post_export_action").cget("values") == [t(f"post_export_{value}") for value in offered]


@pytest.mark.parametrize(
    ("view", "shown"),
    [("simple", False), ("advanced", False), ("expert", True)],
)
def test_detection_timing_and_tvai_workers_are_expert_rows(panel_factory, view, shown) -> None:
    panel = panel_factory()
    panel.set_view(view)
    if view != "simple":
        panel.show_tab("detection")

    assert _shown(_widget(panel, "max_detection_gap").master) is shown
    assert _shown(_widget(panel, "tvai_workers").master) is shown


def _widget(panel, key: str):
    return next(section._widgets[key] for section in panel._sections if key in section._widgets)


def _preset_label(panel) -> str:
    return panel._preset_bar._dropdown.get()


def test_the_gpus_detection_batch_size_does_not_mark_the_preset_modified(panel_factory, monkeypatch) -> None:
    import torch

    monkeypatch.setattr(torch.version, "hip", "7.0")
    panel = panel_factory()

    panel.set_gpu_support(vendor=AcceleratorVendor.AMD, blackwell=False, frame_generation=False)

    assert _preset_label(panel) == "🔒 Default"


@pytest.mark.parametrize("key", ["frame_generation", "ltx_auto_split_percent", "image_restore_download_btn"])
def test_finishing_a_run_keeps_locked_settings_locked(panel_factory, monkeypatch, key) -> None:
    monkeypatch.setattr("jasna.restorer.sd15_download.bundle_present", lambda _directory: True)
    panel = panel_factory()
    panel.set_gpu_support(vendor=AcceleratorVendor.NVIDIA, blackwell=False, frame_generation=False)
    _widget(panel, "ltx_auto_split")._toggle()  # off locks its percent

    panel.set_enabled(False)
    panel.set_enabled(True)

    assert _widget(panel, key).cget("state") == "disabled"


def _change_like_a_user(widget) -> None:
    import customtkinter as ctk

    if isinstance(widget, ctk.CTkSlider):
        value = widget.cget("from_") if widget.get() == widget.cget("to") else widget.cget("to")
        widget.set(value)
        widget.cget("command")(value)
    elif isinstance(widget, ctk.CTkOptionMenu):
        widget._dropdown_callback(next(label for label in widget.cget("values") if label != widget.get()))
    elif isinstance(widget, ctk.CTkEntry):
        widget.insert("end", "1")
        # Tk delivers generated key events only to a visible, focused window, so run the
        # key-release binding itself with blank event fields.
        widget.tk.eval(re.sub(r"%\S", "0", widget._entry.bind("<KeyRelease>")))
    elif isinstance(widget, ctk.CTkRadioButton):
        widget.invoke()
    else:
        widget.toggle()


_USER_CHANGES = {
    "secondary restorer": lambda panel: panel._secondary_section._engine_radios["tvai"],
    "tvai denoise": lambda panel: panel._secondary_section._tvai_denoise_switch,
    **{
        key: (lambda key: lambda panel: _widget(panel, key))(key)
        for key in (
            "tvai_ffmpeg_path", "tvai_model", "tvai_scale", "tvai_workers",
            "rtx_scale", "rtx_quality", "rtx_denoise", "rtx_deblur",
            "detection_score_threshold", "sharpen_strength", "lut_path", "encoder_custom_args",
            "working_directory", "output_pattern", "image_restore_strength", "image_restore_seed",
        )
    },
}


@pytest.mark.parametrize("change", _USER_CHANGES)
def test_every_setting_the_user_changes_marks_the_preset_modified(panel_factory, change) -> None:
    from jasna.locales import t

    panel = panel_factory()

    _change_like_a_user(_USER_CHANGES[change](panel))

    assert _preset_label(panel) == t("preset_modified", name="🔒 Default")


@pytest.mark.parametrize(
    ("vendor", "expected"),
    [(AcceleratorVendor.NVIDIA, True), (AcceleratorVendor.AMD, True), (AcceleratorVendor.CPU, False)],
)
def test_settings_panel_says_whether_ltx_runs_on_this_pc(panel_factory, monkeypatch, vendor, expected) -> None:
    from jasna import system_requirements

    monkeypatch.setattr(system_requirements, "old_linux_kernel_for_ltx", lambda: None)
    panel = panel_factory(False)

    panel.set_gpu_support(vendor=vendor, blackwell=False, frame_generation=False)

    assert panel.ltx_runs_on_this_pc() is expected
