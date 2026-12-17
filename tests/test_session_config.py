# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from dataclasses import replace

import pytest

from factories import GUI_WEIGHTS_DIR, gui_session_config, video_metadata
from jasna.engine_paths import default_restoration_model_path
from jasna.media.probe import field_rate_metadata
from jasna.gui.models import AppSettings
from jasna.gui.video_session import build_image_session
from jasna.ltx.model_files import bundle_names
from jasna.cli_parser import build_parser
from jasna.main import _session_config_from_args
from jasna.mosaic.detection_registry import recommended_score_threshold

pytestmark = pytest.mark.usefixtures("nvidia_vendor")


def _cli_config(extra_args: list[str] | None = None):
    args = build_parser().parse_args(
        ["--input", "a.mp4", "--output", "b.mp4", *(extra_args or [])]
    )
    threshold = args.detection_score_threshold
    return _session_config_from_args(
        args,
        codec="hevc",
        encoder_vendor="nvidia",
        encoder_settings={},
        detection_model_name="rfdetr-v6",
        detection_model_path=GUI_WEIGHTS_DIR / "rfdetr-v6.onnx",
        detection_score_threshold=recommended_score_threshold("rfdetr-v6") if threshold is None else threshold,
        restoration_model_path=GUI_WEIGHTS_DIR / default_restoration_model_path("basicvsrpp").name,
        lut_path=None,
    )


def test_cli_takes_the_video_decoder_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("JASNA_DECODE_BACKEND", "pyav-sw")

    assert _cli_config().decode_backend == "pyav-sw"


def test_cli_rejects_an_unknown_environment_choice(monkeypatch) -> None:
    monkeypatch.setenv("JASNA_DECODE_BACKEND", "quarter")

    with pytest.raises(ValueError, match="JASNA_DECODE_BACKEND='quarter' is not one of auto, "):
        _cli_config()


def test_cli_ltx_overlap_defaults_to_17_frames_and_sets_the_window_step() -> None:
    assert _cli_config(["--restoration-model-name", "ltx"]).ltx_window_hop == 104
    more = _cli_config(["--restoration-model-name", "ltx", "--ltx-overlap", "33"])
    assert more.ltx_window_hop == 88


@pytest.mark.parametrize(
    ("name", "transformer"),
    [
        ("ltx-basic", "ltx-restore-alpha1-distill1-int8.safetensors"),
        ("ltx", "ltx-restore-alpha2-distill2-int8.safetensors"),
        ("ltx-v1", "ltx-restore-alpha1-distill2-int8.safetensors"),
        ("ltx-4step", "ltx-restore-alpha2-distill4-int8.safetensors"),
        ("ltx-4step-v1", "ltx-restore-alpha1-distill4-int8.safetensors"),
        ("ltx-8step", "ltx-restore-alpha1-distill8-int8.safetensors"),
        ("ltx-undistilled", "ltx-restore-alpha1-int8.safetensors"),
    ],
)
def test_each_cli_ltx_model_name_runs_its_model_file(name, transformer) -> None:
    config = _cli_config(["--restoration-model-name", name])

    assert config.restoration_model_name == "ltx"
    assert bundle_names(config.ltx_model, fast=False, previous=config.ltx_previous_models)[0] == transformer


def test_gui_defaults_match_cli_defaults() -> None:
    cli = _cli_config()
    gui = gui_session_config(AppSettings())

    # The GUI shows its own progress, never the terminal bar.
    assert replace(cli, disable_progress=True) == gui
    assert build_parser().parse_args(["--input", "a.mp4"]).video_encoder == AppSettings().video_encoder


def test_gui_and_cli_map_double_rate_deinterlacing_alike() -> None:
    cli = _cli_config(["--deinterlace", "double"])
    gui = gui_session_config(AppSettings(deinterlace="double"))

    assert cli.deinterlace == "double"
    assert replace(cli, disable_progress=True) == gui


def test_gui_image_defaults_match_cli_defaults() -> None:
    args = build_parser().parse_args(["--input", "a.png", "--output", "b.png"])
    gui = AppSettings()

    assert (args.sd15_steps, args.sd15_strength, args.sd15_freeu, args.sd15_seed, args.sd15_variants) == (
        gui.image_restore_steps,
        gui.image_restore_strength,
        gui.image_restore_freeu,
        gui.image_restore_seed,
        gui.image_restore_variants,
    )


def test_gui_config_trims_the_lut_path_and_hides_the_terminal_progress_bar() -> None:
    config = gui_session_config(AppSettings(lut_path="  lut.cube  "))

    assert config.lut_path == "lut.cube"
    assert config.disable_progress is True
    assert gui_session_config(AppSettings(lut_path="   ")).lut_path is None


@pytest.mark.parametrize(("secondary", "routing", "expected"), [
    ("rtx-super-res", False, "rtx-super-res"),
    ("unet-4x", False, "none"),
    ("tvai", False, "none"),
    ("unet-4x", True, "none"),
    ("rtx-super-res", True, "rtx-super-res"),
])
def test_gui_ltx_keeps_only_the_secondary_restoration_it_supports(secondary, routing, expected) -> None:
    settings = AppSettings(restoration_model="ltx", secondary_restoration=secondary, ltx_auto_split=routing)
    assert gui_session_config(settings).secondary_restoration == expected


@pytest.mark.parametrize(("model", "expected"), [("basicvsrpp", True), ("ltx", True), ("none", False)])
def test_gui_restores_only_scenes_with_mosaics_only_with_a_restoration_model(model, expected) -> None:
    assert gui_session_config(AppSettings(restoration_model=model, auto_segments=True)).auto_segments is expected


def test_gui_image_session_requires_installed_sd15_bundle(monkeypatch) -> None:
    from jasna.locales import t
    from jasna.restorer import sd15_download

    monkeypatch.setattr(sd15_download, "bundle_present", lambda _path: False)

    with pytest.raises(FileNotFoundError, match=t("interactive_model_missing")):
        build_image_session(AppSettings(), log=None)


@pytest.mark.parametrize(
    ("overrides", "has_ranges", "streaming", "expected"),
    [
        ({}, True, False, []),
        ({"restoration_model_name": "ltx", "secondary_restoration": "rtx-super-res"}, False, False, []),
        ({"restoration_model_name": "ltx", "secondary_restoration": "tvai", "denoise_strength": "low"}, False, False,
         ["ltx_secondary", "ltx_denoise"]),
        ({"restoration_model_name": "ltx", "ltx_auto_split_percent": 10.0, "secondary_restoration": "unet-4x",
          "denoise_strength": "high"}, False, False, ["ltx_secondary"]),
        ({"restoration_model_name": "ltx", "secondary_restoration": "tvai", "tvai_denoise": True}, False, False,
         ["ltx_secondary", "tvai_denoise_without_tvai"]),
        ({"secondary_restoration": "tvai", "tvai_denoise": True}, False, False, []),
        ({"tvai_denoise": True}, False, False, ["tvai_denoise_without_tvai"]),
        ({"restoration_model_name": "none", "restoration_model_path": None, "secondary_restoration": "unet-4x",
          "denoise_strength": "low"}, True, False,
         ["ranges_need_restoration_model", "secondary_without_restoration_model", "denoise_without_restoration_model"]),
        ({"upscale_model": "span", "frame_generation": "2x", "fmp4": True}, True, False,
         ["ranges_with_upscale", "ranges_with_frame_generation", "ranges_with_fmp4"]),
        ({"upscale_model": "span", "frame_generation": "2x", "fmp4": True, "retarget_high_fps": "on"}, False, True,
         ["streaming_with_retarget", "streaming_with_fmp4", "streaming_with_frame_generation", "streaming_with_upscale"]),
        ({"restoration_model_name": "ltx"}, True, True, ["ranges_with_streaming", "streaming_with_ltx"]),
        ({"restoration_model_name": "none", "restoration_model_path": None}, False, True,
         ["streaming_without_restoration_model"]),
    ],
)
def test_option_problems_name_each_option_a_job_cannot_use(overrides, has_ranges, streaming, expected) -> None:
    from factories import session_config

    problems = session_config(**overrides).option_problems(has_ranges=has_ranges, streaming=streaming)

    assert [problem.key for problem in problems] == expected


@pytest.mark.parametrize(
    ("mode_args", "model", "keeps_source_rate", "halves"),
    [
        ([], "ltx", False, True),
        ([], "ltx", True, False),
        ([], "basicvsrpp", False, False),
        (["--retarget-high-fps", "on"], "basicvsrpp", False, True),
        (["--retarget-high-fps", "on"], "basicvsrpp", True, True),
        (["--retarget-high-fps", "off"], "ltx", False, False),
    ],
    ids=["default-ltx", "default-ltx-ranges", "default-basicvsrpp", "on", "on-ranges", "off"],
)
def test_60_fps_is_reduced_to_30_by_default_only_for_whole_video_ltx(
    mode_args, model, keeps_source_rate, halves
) -> None:
    config = _cli_config([*mode_args, "--restoration-model-name", model])

    assert config.frame_rate(video_metadata(fps=60), keeps_source_rate=keeps_source_rate).active is halves


@pytest.mark.parametrize("mode", ["auto", "on"])
def test_double_rate_deinterlacing_is_never_reduced_to_30_fps(mode) -> None:
    config = _cli_config(["--retarget-high-fps", mode, "--restoration-model-name", "ltx"])
    fields = field_rate_metadata(video_metadata(fps=30, interlaced_field_order="tff"))

    assert not config.frame_rate(fields, keeps_source_rate=False).active


@pytest.mark.parametrize("percent", [0.0, -5.0, 101.0])
def test_ltx_auto_split_is_a_percentage_above_zero(percent) -> None:
    from factories import session_config

    with pytest.raises(ValueError, match="LTX auto split"):
        session_config(ltx_auto_split_percent=percent)
