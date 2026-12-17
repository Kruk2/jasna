# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from pathlib import Path

import pytest

from jasna.locales import t
from jasna.gui.models import AppSettings
from jasna.gui.validation import validate_gui_start


def test_validate_gui_start_non_tvai_returns_empty() -> None:
    settings = AppSettings(secondary_restoration="none")
    assert validate_gui_start(settings, [], ltx_available=True) == []


def test_validate_gui_start_custom_post_export_requires_command() -> None:
    settings = AppSettings(secondary_restoration="none", post_export_action="command", post_export_command="")
    assert t("error_post_export_command_required") in validate_gui_start(settings, [], ltx_available=True)


@pytest.mark.parametrize(("height", "refused"), [(1200, False), (1201, True), (0, True)])
def test_validate_gui_start_refuses_a_custom_upscale_height_out_of_range(height, refused) -> None:
    settings = AppSettings(secondary_restoration="none", upscale_model="span", upscale_height=height)
    error = t("error_upscale_height", min=480, max=4320)
    assert (error in validate_gui_start(settings, [], ltx_available=True)) is refused


def test_validate_gui_start_tvai_missing_env_vars(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("TVAI_MODEL_DATA_DIR", raising=False)
    monkeypatch.delenv("TVAI_MODEL_DIR", raising=False)

    ffmpeg = tmp_path / "ffmpeg.exe"
    ffmpeg.write_bytes(b"")
    settings = AppSettings(secondary_restoration="tvai", tvai_ffmpeg_path=str(ffmpeg))

    errors = validate_gui_start(settings, [], ltx_available=True)
    assert t("error_tvai_data_dir_not_set") in errors
    assert t("error_tvai_model_dir_not_set") in errors


def test_validate_gui_start_tvai_env_dirs_must_exist(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TVAI_MODEL_DATA_DIR", str(tmp_path / "missing_data"))
    monkeypatch.setenv("TVAI_MODEL_DIR", str(tmp_path / "missing_model"))

    ffmpeg = tmp_path / "ffmpeg.exe"
    ffmpeg.write_bytes(b"")
    settings = AppSettings(secondary_restoration="tvai", tvai_ffmpeg_path=str(ffmpeg))

    errors = validate_gui_start(settings, [], ltx_available=True)
    assert len(errors) == 2
    assert str(tmp_path / "missing_data") in errors[0]
    assert str(tmp_path / "missing_model") in errors[1]


def test_validate_gui_start_tvai_ffmpeg_path_must_exist(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    model_dir = tmp_path / "models"
    data_dir.mkdir()
    model_dir.mkdir()
    monkeypatch.setenv("TVAI_MODEL_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TVAI_MODEL_DIR", str(model_dir))

    settings = AppSettings(secondary_restoration="tvai", tvai_ffmpeg_path=str(tmp_path / "missing_ffmpeg.exe"))
    errors = validate_gui_start(settings, [], ltx_available=True)
    assert len(errors) == 1
    assert str(tmp_path / "missing_ffmpeg.exe") in errors[0]


def test_validate_gui_start_tvai_ok(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    model_dir = tmp_path / "models"
    data_dir.mkdir()
    model_dir.mkdir()
    monkeypatch.setenv("TVAI_MODEL_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TVAI_MODEL_DIR", str(model_dir))

    ffmpeg = tmp_path / "ffmpeg.exe"
    ffmpeg.write_bytes(b"")

    settings = AppSettings(secondary_restoration="tvai", tvai_ffmpeg_path=str(ffmpeg))
    assert validate_gui_start(settings, [], ltx_available=True) == []


def test_validate_gui_start_blocks_ltx_ranges_only_when_ltx_cannot_run() -> None:
    from jasna.gui.models import JobItem
    from jasna.segments import SegmentRange, SegmentRestoration

    whole = JobItem(path=Path("whole.mp4"))
    standard = JobItem(path=Path("standard.mp4"), segments=(SegmentRange(1.0, 2.0),))
    ltx_range = JobItem(path=Path("cut.mp4"), segments=(SegmentRange(1.0, 2.0, SegmentRestoration("ltx", 3)),))
    ltx = AppSettings(restoration_model="ltx", secondary_restoration="tvai")

    assert validate_gui_start(ltx, [whole, standard, ltx_range], ltx_available=True) == []
    assert validate_gui_start(AppSettings(), [whole, standard, ltx_range], ltx_available=False) == [
        t("error_ltx_ranges_unavailable", files="cut.mp4")
    ]
    assert validate_gui_start(ltx, [whole, standard], ltx_available=False) == [
        t("error_ltx_ranges_unavailable", files="whole.mp4, standard.mp4")
    ]


def test_validate_gui_start_needs_a_restoration_model_for_ranges() -> None:
    from jasna.gui.models import JobItem
    from jasna.segments import SegmentRange

    whole = JobItem(path=Path("whole.mp4"))
    ranged = JobItem(path=Path("cut.mp4"), segments=(SegmentRange(1.0, 2.0),))
    none = AppSettings(restoration_model="none", secondary_restoration="tvai")

    assert validate_gui_start(none, [whole], ltx_available=False) == []
    assert validate_gui_start(none, [whole, ranged], ltx_available=True) == [
        t("error_ranges_need_restoration_model", files="cut.mp4")
    ]


def test_validate_gui_start_names_the_videos_whose_ranges_cannot_use_a_setting() -> None:
    from jasna.gui.models import JobItem
    from jasna.segments import SegmentRange

    whole = JobItem(path=Path("whole.mp4"))
    ranged = JobItem(path=Path("cut.mp4"), segments=(SegmentRange(1.0, 2.0),))
    settings = AppSettings(upscale_model="span", frame_generation="2x", fmp4=True)

    assert validate_gui_start(settings, [whole], ltx_available=True) == []
    assert validate_gui_start(settings, [whole, ranged], ltx_available=True) == [
        t("error_ranges_with_upscale", files="cut.mp4"),
        t("error_ranges_with_frame_generation", files="cut.mp4"),
    ]


@pytest.mark.parametrize("denoise_strength", ["none", "medium"])
@pytest.mark.parametrize("secondary_restoration", ["none", "unet-4x", "tvai", "rtx-super-res"])
@pytest.mark.parametrize(
    ("restoration_model", "auto_split", "tvai_checked"),
    [
        ("basicvsrpp", False, True),
        ("basicvsrpp", True, True),
        ("ltx", False, False),
        ("ltx", True, False),
    ],
)
def test_validate_gui_start_checks_tvai_only_when_the_job_keeps_it(
    monkeypatch, restoration_model, auto_split, tvai_checked, secondary_restoration, denoise_strength
) -> None:
    monkeypatch.delenv("TVAI_MODEL_DATA_DIR", raising=False)
    monkeypatch.delenv("TVAI_MODEL_DIR", raising=False)
    settings = AppSettings(
        restoration_model=restoration_model,
        ltx_auto_split=auto_split,
        secondary_restoration=secondary_restoration,
        denoise_strength=denoise_strength,
    )

    errors = validate_gui_start(settings, [], ltx_available=True)

    assert (t("error_tvai_data_dir_not_set") in errors) is (tvai_checked and secondary_restoration == "tvai")


def test_validate_gui_start_needs_the_lut_file_to_exist(tmp_path: Path) -> None:
    lut = tmp_path / "look.cube"
    settings = AppSettings(lut_path=f" {lut} ")

    assert validate_gui_start(settings, [], ltx_available=True) == [t("error_lut_not_found", path=str(lut))]
    lut.touch()
    assert validate_gui_start(settings, [], ltx_available=True) == []
