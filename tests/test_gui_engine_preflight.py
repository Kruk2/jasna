# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from factories import write_dated_source
from jasna.gui import engine_preflight
from jasna.locales import TRANSLATIONS
from jasna.gui.models import AppSettings, JobItem
from jasna.mosaic.detection_registry import detection_model_weights_path
from jasna.segments import SegmentRange, SegmentRestoration
from jasna.session_config import DEFAULT_DETECTION_MODEL_NAME


@pytest.fixture(autouse=True)
def _nvidia_preflight_in_an_empty_model_folder(monkeypatch, tmp_path, cuda_capability, cuda_total_memory):
    import torch

    cuda_capability((8, 9))
    cuda_total_memory(24 << 30)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("jasna.media.video_encoder.gpu_encoder_failure", lambda device, codec: None)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model_weights").mkdir()
    for name in (DEFAULT_DETECTION_MODEL_NAME, "rfdetr-v5", "lada-yolo-v4"):
        detection_model_weights_path(name).touch()


def run_engine_preflight(settings: AppSettings, *jobs: JobItem):
    """The preflight of ``jobs``, by default one video job over the whole video."""
    return engine_preflight.run_engine_preflight(settings, jobs or (JobItem(path=Path("in.mp4")),))


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")


def test_engine_preflight_import_does_not_load_torch() -> None:
    code = "import sys\nimport jasna.gui.engine_preflight\nassert 'torch' not in sys.modules\n"

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


def test_preflight_detects_missing_engines() -> None:
    settings = AppSettings()
    res = run_engine_preflight(settings)

    keys = {r.key for r in res.requirements}
    assert "rfdetr" in keys
    assert "basicvsrpp" in keys
    assert {r.key for r in res.missing} == {"rfdetr", "basicvsrpp"}


def test_preflight_no_warning_when_all_expected_engines_exist() -> None:
    settings = AppSettings()
    first = run_engine_preflight(settings)
    for req in first.requirements:
        for p in req.paths:
            _touch(p)

    res = run_engine_preflight(settings)
    assert res.missing == ()


def test_preflight_counts_engines_from_before_names_carried_the_gpu() -> None:
    from jasna.engine_paths import legacy_engine_path

    settings = AppSettings(secondary_restoration="unet-4x")
    for req in run_engine_preflight(settings).requirements:
        for p in req.paths:
            _touch(legacy_engine_path(p, "sm89"))

    assert run_engine_preflight(settings).missing == ()


def test_preflight_uses_fixed_batch_path_for_rfdetr_v5() -> None:
    settings = AppSettings(
        detection_model="rfdetr-v5",
        compile_basicvsrpp=False,
    )

    result = run_engine_preflight(settings)

    requirement = next(
        item for item in result.requirements if item.key == "rfdetr"
    )
    assert ".bs4." in requirement.paths[0].name
    assert ".bs1-" not in requirement.paths[0].name


def test_preflight_basicvsrpp_missing_then_found() -> None:
    settings = AppSettings(max_clip_size=60, compile_basicvsrpp=True, fp16_mode=True)
    res = run_engine_preflight(settings)

    basic_req = next(r for r in res.requirements if r.key == "basicvsrpp")
    assert not basic_req.exists
    assert len(basic_req.paths) == 6

    for p in basic_req.paths:
        _touch(p)

    res2 = run_engine_preflight(settings)
    basic_req2 = next(r for r in res2.requirements if r.key == "basicvsrpp")
    assert basic_req2.exists


@pytest.mark.parametrize(("total_memory", "fp16"), [((4 << 30) - 1, True), (24 << 30, False)], ids=["under-4-gib", "fp32"])
def test_preflight_needs_no_basicvsrpp_engines_where_basicvsrpp_runs_on_pytorch(
    cuda_total_memory, total_memory, fp16
) -> None:
    cuda_total_memory(total_memory)

    result = run_engine_preflight(AppSettings(compile_basicvsrpp=True, fp16_mode=fp16))

    assert {r.key for r in result.requirements} == {"rfdetr"}


def test_preflight_unet4x_encrypted_engine_satisfies(monkeypatch) -> None:
    """Frozen builds ship the encrypted unet-4x engine (.enc); preflight must accept it
    instead of always looking for the plaintext engine and warning about compilation."""
    import jasna.engine_paths as ep
    monkeypatch.setattr(ep, "unet4x_plaintext_available", lambda: False)

    settings = AppSettings(secondary_restoration="unet-4x", fp16_mode=True)

    res = run_engine_preflight(settings)
    unet_req = next(r for r in res.requirements if r.key == "unet_4x")
    assert not unet_req.exists

    enc_engine = ep.get_unet4x_encrypted_engine_path(fp16=True, gpu="sm89")
    _touch(enc_engine)

    res2 = run_engine_preflight(settings)
    unet_req2 = next(r for r in res2.requirements if r.key == "unet_4x")
    assert unet_req2.exists
    assert unet_req2.paths == (enc_engine,)


def test_preflight_uses_yolo_engine_name_when_selected() -> None:
    settings = AppSettings(detection_model="lada-yolo-v4")
    res = run_engine_preflight(settings)

    keys = {r.key for r in res.requirements}
    assert "yolo" in keys
    assert "rfdetr" not in keys

    yolo_req = next(r for r in res.requirements if r.key == "yolo")
    suffix = ".bs4.fp16.sm89.win.engine" if os.name == "nt" else ".bs4.fp16.sm89.linux.engine"
    assert yolo_req.paths == (Path("model_weights") / f"lada_mosaic_detection_model_v4_fast{suffix}",)


@pytest.mark.parametrize("secondary", ["none", "unet-4x"])
@pytest.mark.parametrize("gpu", ["amd", "no-usable-cuda"])
def test_preflight_off_nvidia_has_no_engine_requirements(monkeypatch, gpu, secondary) -> None:
    import torch

    # AMD runs RF-DETR (rfdetr torch model) and YOLO through PyTorch and skips BasicVSR++ TensorRT,
    # and without a usable NVIDIA GPU nothing can run on TensorRT: nothing needs precompiling.
    if gpu == "amd":
        monkeypatch.setattr(torch.version, "hip", "7.1")
    else:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: pytest.fail("initialized CUDA"))

    result = run_engine_preflight(AppSettings(compile_basicvsrpp=True, secondary_restoration=secondary))

    assert result.requirements == ()
    assert result.missing == ()


@pytest.mark.parametrize("routing", [True, False])
def test_ltx_preflight_needs_no_basicvsrpp_engine_for_the_small_mosaics_it_routes(routing) -> None:
    settings = AppSettings(restoration_model="ltx", ltx_auto_split=routing, secondary_restoration="unet-4x")

    assert {r.key for r in run_engine_preflight(settings).requirements} == {"rfdetr"}


def test_ltx_preflight_needs_basicvsrpp_for_a_range_restored_with_it() -> None:
    job = JobItem(path=Path("in.mp4"), segments=(SegmentRange(0.0, 1.0, SegmentRestoration("basicvsrpp", None)),))

    result = run_engine_preflight(AppSettings(restoration_model="ltx", ltx_auto_split=False), job)

    assert {r.key for r in result.requirements} == {"rfdetr", "basicvsrpp"}


@pytest.mark.parametrize("model", ["span", "realplksr"])
def test_preflight_needs_the_upscaler_engines_for_each_video_size(tmp_path, model) -> None:
    job = JobItem(path=write_dated_source(tmp_path / "source.mp4"))
    settings = AppSettings(upscale_model=model, upscale_height=1080)

    upscaler = next(r for r in run_engine_preflight(settings, job).missing if r.key == model)
    for path in upscaler.paths:
        _touch(path)

    assert model not in {r.key for r in run_engine_preflight(settings, job).missing}


def test_an_unreadable_video_does_not_hide_the_upscaler_engines_of_the_others(tmp_path) -> None:
    unreadable = JobItem(path=tmp_path / "deleted.mp4")
    readable = JobItem(path=write_dated_source(tmp_path / "source.mp4"))

    missing = run_engine_preflight(AppSettings(upscale_model="span", upscale_height=1080), unreadable, readable).missing

    assert "span" in {r.key for r in missing}


@pytest.mark.parametrize("language", sorted(TRANSLATIONS))
def test_first_run_warning_names_every_missing_engine_in_the_ui_language(gui_language, language) -> None:
    from jasna.gui.engine_preflight import first_run_warning
    from jasna.locales import t

    gui_language(language)

    message = first_run_warning(("rfdetr", "yolo", "basicvsrpp", "unet_4x", "span", "realplksr"))

    assert message.startswith(t("engine_first_run_body"))
    assert "_" not in message.split(t("engine_first_run_missing"))[1]
