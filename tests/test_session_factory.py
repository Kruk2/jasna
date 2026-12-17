# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jasna.engine_paths import default_restoration_model_path
from jasna.segments import SegmentRange, SegmentRestoration
from conftest import requires_gpu
from factories import FakeLtxWorker, session_config, video_metadata
from jasna.session_config import SessionConfig
from jasna.session_factory import RestorationSession, build_pipeline, build_restoration_session, changes_whole_video

pytestmark = pytest.mark.usefixtures("nvidia_vendor")


_SECONDARY_RESTORER_CLASSES = {
    "tvai": "jasna.restorer.tvai_secondary_restorer.TvaiSecondaryRestorer",
    "unet-4x": "jasna.restorer.unet4x_secondary_restorer.Unet4xSecondaryRestorer",
    "rtx-super-res": "jasna.restorer.rtx_superres_secondary_restorer.RtxSuperresSecondaryRestorer",
}


def _build_session(
    config: SessionConfig,
    *,
    amd: bool = False,
):
    """Mocks the configured secondary restorer only: the TensorRT ones import only on NVIDIA builds."""
    compile_result = MagicMock(use_basicvsrpp_tensorrt=True)
    secondary_class = _SECONDARY_RESTORER_CLASSES.get(config.secondary_restoration)
    with (
        patch("jasna.accelerator.is_amd_device", return_value=amd),
        patch("jasna.accelerator.log_amd_backend"),
        patch("jasna.ltx.transformer.require_kernels"),
        patch(
            "jasna.engine_compiler.ensure_engines_compiled",
            return_value=compile_result,
        ) as compiled,
        patch("jasna.restorer.basicvsrpp_mosaic_restorer.BasicvsrppMosaicRestorer") as restorer_cls,
        patch("jasna.restorer.restoration_pipeline.RestorationPipeline") as pipeline_cls,
        patch(secondary_class) if secondary_class else nullcontext() as secondary_cls,
    ):
        session = build_restoration_session(
            config,
            log_callback=None,
        )
    return session, compiled, restorer_cls, pipeline_cls, secondary_cls


def test_session_without_secondary() -> None:
    session, compiled, _, pipeline_cls, *_ = _build_session(session_config())

    assert session.restoration_pipeline is pipeline_cls.return_value
    request = compiled.call_args.args[0]
    assert (request.basicvsrpp, request.detection, request.unet4x) == (True, True, False)
    assert pipeline_cls.call_args.kwargs["secondary_restorer"] is None


@pytest.mark.parametrize("compile_basicvsrpp", [True, False])
def test_the_basicvsrpp_engine_is_requested_unless_its_compile_is_turned_off(compile_basicvsrpp) -> None:
    from jasna.session_factory import engine_requests

    requests = engine_requests(session_config(compile_basicvsrpp=compile_basicvsrpp), frozenset({"basicvsrpp"}), None)

    assert any(request.basicvsrpp for request in requests) is compile_basicvsrpp


def test_an_ltx_job_routing_small_mosaics_never_requests_the_basicvsrpp_engine() -> None:
    from jasna.session_factory import engine_requests

    config = session_config(restoration_model_name="ltx", ltx_auto_split_percent=9.0, compile_basicvsrpp=True)

    assert not any(request.basicvsrpp for request in engine_requests(config, frozenset({"ltx"}), None))


class _UnchangedCrops:
    """Stands in for BasicVSR++: gives the crops back as they came."""

    def __init__(self, **_options) -> None:
        pass

    def raw_process(self, crops: list):
        import torch

        return torch.stack(crops).float().div(255.0)


def test_each_denoise_option_smooths_the_restored_crops_more_than_the_one_before() -> None:
    import torch

    crops = torch.randint(120, 137, (1, 3, 32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    restored = {}
    for option in ("none", "low", "medium", "high"):
        with (
            patch("jasna.engine_compiler.ensure_engines_compiled"),
            patch("jasna.restorer.basicvsrpp_mosaic_restorer.BasicvsrppMosaicRestorer", _UnchangedCrops),
        ):
            session = build_restoration_session(session_config(denoise_strength=option), log_callback=None)
        restored[option] = session.restoration_pipeline.restore_crops(crops)

    assert torch.equal(restored["none"], crops)
    roughness = [float(frames.float().diff(dim=-1).abs().mean()) for frames in restored.values()]
    assert roughness == sorted(set(roughness), reverse=True)


def test_session_selects_tvai_secondary() -> None:
    session, _, _, pipeline_cls, tvai_cls = _build_session(
        session_config(secondary_restoration="tvai", tvai_scale=2, tvai_workers=1, tvai_denoise=True)
    )

    assert tvai_cls.call_args.kwargs["tvai_args"] == "model=iris-2:scale=2:noise=0"
    assert pipeline_cls.call_args.kwargs["secondary_restorer"] is tvai_cls.return_value


@pytest.mark.parametrize("amd", [False, True])
def test_session_selects_unet_secondary(amd) -> None:
    session, compiled, _, pipeline_cls, unet_cls = _build_session(
        session_config(secondary_restoration="unet-4x"), amd=amd,
    )

    assert pipeline_cls.call_args.kwargs["secondary_restorer"] is unet_cls.return_value
    assert compiled.call_args.args[0].unet4x is True
    assert unet_cls.call_args.kwargs["fp16"] is True


def test_session_selects_rtx_secondary_with_its_levels() -> None:
    pytest.importorskip("tensorrt")
    session, _, _, pipeline_cls, rtx_cls = _build_session(
        session_config(secondary_restoration="rtx-super-res", rtx_denoise="none", rtx_deblur="low")
    )

    assert pipeline_cls.call_args.kwargs["secondary_restorer"] is rtx_cls.return_value
    kwargs = rtx_cls.call_args.kwargs
    assert kwargs["scale"] == 4
    assert kwargs["quality"] == "high"
    assert kwargs["denoise"] == "none"
    assert kwargs["deblur"] == "low"


def test_ltx_routing_loads_basicvsrpp_for_the_small_mosaics() -> None:
    session, *_ = _build_session(
        session_config(restoration_model_name="ltx", ltx_trial=True, ltx_auto_split_percent=10.0, denoise_strength="low")
    )

    assert session.ltx_files is not None
    assert session.restoration_pipeline is not None


def test_ltx_runs_rtx_super_res_without_auto_split() -> None:
    session, *_ = _build_session(
        session_config(restoration_model_name="ltx", ltx_trial=True, secondary_restoration="rtx-super-res")
    )

    assert session.ltx_super_res is not None
    assert session.restoration_pipeline is None


@pytest.mark.parametrize(
    ("vendor", "secondary", "reason"),
    [
        ("amd", "tvai", "Secondary restoration 'tvai' is not available in the AMD build yet"),
        ("amd", "rtx-super-res", "Secondary restoration 'rtx-super-res' is not available in the AMD build yet"),
        ("cpu", "unet-4x", "Secondary restoration 'unet-4x' needs a GPU"),
        ("amd", "unet-4x", None),
        ("nvidia", "tvai", None),
    ],
)
def test_a_secondary_restorer_the_gpu_cannot_run_names_the_cause(vendor, secondary, reason) -> None:
    from jasna.accelerator import AcceleratorVendor
    from jasna.session_factory import secondary_restoration_unavailable_reason

    assert secondary_restoration_unavailable_reason(AcceleratorVendor(vendor), secondary) == reason


def test_every_job_is_checked_even_when_it_reuses_a_session() -> None:
    from jasna.accelerator import AcceleratorVendor
    from jasna.session_factory import build_job_pipeline

    config = session_config(secondary_restoration="rtx-super-res")
    with (
        patch("jasna.accelerator.vendor_for_device", return_value=AcceleratorVendor.AMD),
        pytest.raises(ValueError, match="not available in the AMD build"),
    ):
        build_job_pipeline(
            config, _empty_session(), Path("in.mp4"), Path("out.mp4"), None,
            progress_callback=None, keeps_ltx_worker=lambda: False, streaming=False,
        )


@pytest.mark.parametrize(
    ("has_ranges", "auto_segments", "streaming", "problem"),
    [
        (True, False, False, "Ranges cannot be combined with upscaling"),
        (False, True, False, "Ranges cannot be combined with upscaling"),
        (False, False, True, "Upscaling is only for exported files"),
    ],
    ids=["ranges", "scenes with mosaics restored whole", "streaming"],
)
def test_a_job_whose_options_cannot_be_combined_does_not_start(has_ranges, auto_segments, streaming, problem) -> None:
    from jasna.segment_job import SegmentJob
    from jasna.session_factory import build_job_pipeline

    config = session_config(upscale_model="span", auto_segments=auto_segments)
    segment_job = SegmentJob(config, MagicMock(), video_metadata()) if has_ranges else None

    with pytest.raises(ValueError, match=problem):
        build_job_pipeline(
            config, _empty_session(), Path("in.mp4"), Path("out.mp4"), segment_job,
            progress_callback=None, keeps_ltx_worker=lambda: False, streaming=streaming,
        )


class _ClosingRestorer:
    name = "closing"

    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def test_session_close_closes_restorers() -> None:
    import torch

    from jasna.restorer.restoration_pipeline import RestorationPipeline

    primary, secondary = _ClosingRestorer(), _ClosingRestorer()
    pipeline = RestorationPipeline(primary, secondary_restorer=secondary)
    session = RestorationSession(device=torch.device("cpu"), restoration_pipeline=pipeline, log_callback=None)

    session.close()

    assert (primary.closed, secondary.closed) == (1, 1)


def _empty_session() -> RestorationSession:
    import torch

    return RestorationSession(device=torch.device("cpu"), restoration_pipeline=None, log_callback=None)


def test_a_session_hands_its_idle_ltx_worker_to_one_job_only() -> None:
    session, worker = _empty_session(), FakeLtxWorker()
    session.ltx_worker = worker

    assert session.take_ltx_worker() is worker
    assert session.take_ltx_worker() is None
    assert not worker.stopped


def test_a_session_starts_over_when_its_idle_ltx_worker_has_died(caplog) -> None:
    session, worker = _empty_session(), FakeLtxWorker()
    worker.died = True
    session.ltx_worker = worker

    assert session.take_ltx_worker() is None
    assert worker.stopped and "has stopped" in caplog.text


def test_closing_a_session_stops_the_idle_ltx_worker_it_holds() -> None:
    session, worker = _empty_session(), FakeLtxWorker()
    session.ltx_worker = worker

    session.close()

    assert worker.stopped and session.ltx_worker is None


def test_session_reuses_its_detector_until_detection_settings_change() -> None:
    session = RestorationSession(device=MagicMock(), restoration_pipeline=MagicMock(), log_callback=None)

    with (
        patch("jasna.engine_compiler.ensure_engines_compiled"),
        patch("jasna.mosaic.detection_registry.build_detection_model") as build,
    ):
        build.side_effect = lambda *args, **kwargs: MagicMock()
        first = session.detection_model_for(session_config())
        again = session.detection_model_for(session_config(max_clip_size=30))
        changed = session.detection_model_for(session_config(detection_score_threshold=0.5))

    assert again is first
    assert changed is not first
    first.close.assert_called_once_with()
    assert build.call_count == 2
    assert build.call_args.kwargs["score_threshold"] == 0.5

    session.close()
    changed.close.assert_called_once_with()


def test_build_pipeline_loads_a_segment_model_the_session_lacks() -> None:
    import torch

    session = RestorationSession(device=torch.device("cuda:0"), restoration_pipeline=MagicMock(), log_callback=None)
    segments = (SegmentRange(1, 2), SegmentRange(3, 4, SegmentRestoration("ltx", 9)))

    with (
        patch("jasna.accelerator.is_nvidia_device", return_value=True),
        patch("jasna.ltx.transformer.require_kernels"),
        patch("jasna.engine_compiler.ensure_engines_compiled"),
        patch("jasna.ltx.model_files.LtxModelFiles.from_dir") as from_dir,
        patch("jasna.pipeline.Pipeline"),
    ):
        build_pipeline(session_config(), session, Path("in.mp4"), Path("out.mp4"), segments=segments)
        build_pipeline(session_config(), session, Path("in.mp4"), Path("out.mp4"), segments=segments)

    from_dir.assert_called_once_with(
        default_restoration_model_path("ltx"), "distilled", fast=False, previous=False, encoder="auto", decoder="auto"
    )
    assert session.ltx_files is from_dir.return_value


def test_a_session_without_a_restoration_model_loads_no_model() -> None:
    config = session_config(restoration_model_name="none", restoration_model_path=None, frame_generation="2x")

    with patch("jasna.accelerator.supports_frame_generation", return_value=True):
        session, compiled, *_ = _build_session(config)

    assert (session.restoration_pipeline, session.ltx_files, session.detection_model_for(config)) == (None, None, None)
    assert not compiled.called


@pytest.mark.parametrize(
    ("overrides", "metadata", "changes"),
    [
        ({}, {}, False),
        ({"frame_generation": "2x"}, {}, True),
        ({"upscale_model": "span"}, {}, True),
        ({"upscale_model": "span", "upscale_height": 1080}, {"video_height": 1080}, False),
        ({"lut_path": "warm.cube"}, {}, True),
        ({"sharpen_strength": 0.3}, {}, True),
        ({"deinterlace": "fast"}, {"interlaced_field_order": "tff"}, True),
        ({"deinterlace": "fast"}, {}, False),
        ({"deinterlace": "double"}, {"interlaced_field_order": "tff"}, True),
        ({"deinterlace": "double"}, {}, False),
        ({"retarget_high_fps": "on"}, {"fps": 60}, True),
        ({"retarget_high_fps": "on"}, {}, False),
    ],
    ids=[
        "nothing", "frame-generation", "upscale", "already-tall", "lut", "sharpen", "interlaced", "progressive",
        "interlaced-double", "progressive-double", "60-fps", "24-fps",
    ],
)
def test_changes_whole_video(overrides, metadata, changes) -> None:
    config = session_config(**{"deinterlace": "off", **overrides})

    assert changes_whole_video(config, video_metadata(**metadata)) is changes


def test_build_pipeline_keeps_a_session_that_holds_the_job_model() -> None:
    pipeline = MagicMock()
    session = RestorationSession(device=MagicMock(), restoration_pipeline=pipeline, log_callback=None)

    with patch("jasna.pipeline.Pipeline"):
        build_pipeline(session_config(), session, Path("in.mp4"), Path("out.mp4"), segments=(SegmentRange(1, 2),))

    assert session.restoration_pipeline is pipeline
    assert session.ltx_files is None


@pytest.mark.parametrize(
    ("nvidia", "capability", "allowed"),
    [(True, (12, 0), True), (True, (8, 9), False), (False, (12, 0), False)],
)
def test_fast_ltx_needs_a_blackwell_nvidia_gpu(nvidia, capability, allowed) -> None:
    import torch

    from jasna.session_factory import _ltx_model_files

    config = session_config(restoration_model_name="ltx", ltx_fast=True, ltx_trial=True)
    with (
        patch("jasna.ltx.transformer.require_kernels"),
        patch("jasna.accelerator.is_nvidia_device", return_value=nvidia),
        patch("torch.cuda.get_device_capability", return_value=capability),
    ):
        if allowed:
            from jasna.ltx.model_files import LtxModelFiles

            assert isinstance(_ltx_model_files(config, torch.device("cuda:0")), LtxModelFiles)
        else:
            with pytest.raises(ValueError, match="Blackwell"):
                _ltx_model_files(config, torch.device("cuda:0"))


def test_fast_ltx_refuses_unsupported_hardware_before_loading_kernels(monkeypatch):
    import torch
    from jasna.session_factory import _ltx_model_files

    monkeypatch.setattr("jasna.accelerator.is_nvidia_device", lambda device: False)
    monkeypatch.setattr("jasna.ltx.transformer.require_kernels", lambda device: pytest.fail("loaded unsupported kernels"))
    config = session_config(restoration_model_name="ltx", ltx_fast=True, ltx_trial=True)
    with pytest.raises(ValueError, match="Blackwell"):
        _ltx_model_files(config, torch.device("cuda:0"))


@pytest.mark.parametrize("architecture", ["gfx1031", "gfx1152"])
def test_ltx_refuses_amd_gpus_without_its_prebuilt_kernels(monkeypatch, architecture):
    """#661: an RX 6700 XT failed mid-job with hipErrorInvalidKernelFile instead of a clear refusal."""
    import torch
    from jasna.session_factory import _ltx_model_files

    monkeypatch.setattr("jasna.accelerator.is_amd_device", lambda device: True)
    monkeypatch.setattr("jasna.accelerator.amd_gpu_architecture", lambda device: architecture)
    monkeypatch.setattr("jasna.ltx.transformer.require_kernels", lambda device: pytest.fail("loaded unsupported kernels"))
    config = session_config(restoration_model_name="ltx", ltx_trial=True)
    with pytest.raises(ValueError, match=rf"^LTX can't run on this AMD GPU \({architecture}\): .*BasicVSR\+\+"):
        _ltx_model_files(config, torch.device("cuda:0"))


def _find_mosaic_segments(tmp_path, scenes, *, output_name="out.mp4", **config_overrides):
    """``find_mosaic_segments`` of a solid-colour video of ``scenes``, white counting as a mosaic;
    returns the result and the detector."""
    import torch

    from factories import BrightnessDetector, FixedDetectorSession, write_scene_source
    from jasna.session_factory import find_mosaic_segments

    source = write_scene_source(tmp_path / "scenes.mp4", scenes)
    detector = BrightnessDetector()
    session = FixedDetectorSession(
        device=torch.device("cuda:0"), restoration_pipeline=None, log_callback=None, detector=detector
    )
    config = session_config(
        codec="h264", auto_segments=True, detection_score_threshold=0.5, deinterlace="off", **config_overrides
    )
    found = find_mosaic_segments(config, session, source, tmp_path / output_name, on_progress=lambda *_progress: None)
    return found, detector


@requires_gpu
def test_a_scan_restores_only_the_scene_with_mosaics_and_copies_the_rest(tmp_path) -> None:
    from jasna.segment_job import SegmentJob

    found, _detector = _find_mosaic_segments(tmp_path, [("black", 2), ("white", 2), ("black", 2)])

    assert isinstance(found, SegmentJob)
    assert [(segment.start, segment.end) for segment in found.splice_plan.segments] == [pytest.approx((2.0, 4.0))]
    assert [span.kind for span in found.splice_plan.spans] == ["copy", "render", "copy"]


@requires_gpu
def test_a_scan_without_mosaics_finds_nothing_to_restore(tmp_path) -> None:
    from jasna.segment_job import NoMosaics

    found, detector = _find_mosaic_segments(tmp_path, [("black", 3)])

    assert found == NoMosaics()
    assert sum(detector.batch_sizes) > 0


@requires_gpu
def test_ltx_with_the_cpu_encoder_restores_the_whole_video_without_a_scan(tmp_path) -> None:
    from jasna.segment_job import WholeVideo

    found, detector = _find_mosaic_segments(
        tmp_path, [("black", 2), ("white", 2)], restoration_model_name="ltx", encoder_vendor="cpu"
    )

    assert isinstance(found, WholeVideo)
    assert "CPU video encoder" in found.reason
    assert detector.batch_sizes == []


@requires_gpu
def test_a_video_smart_rendering_refuses_restores_the_whole_video_without_a_scan(tmp_path) -> None:
    from jasna.segment_job import WholeVideo

    found, detector = _find_mosaic_segments(tmp_path, [("black", 2), ("white", 2)], output_name="out.avi")

    assert isinstance(found, WholeVideo)
    assert "MP4, MOV, and MKV" in found.reason
    assert detector.batch_sizes == []


def test_auto_fallback_allows_whole_video_fragmented_mp4():
    from jasna.session_factory import build_job_pipeline

    from factories import FixedDetectorSession

    session = FixedDetectorSession(device=_empty_session().device, restoration_pipeline=MagicMock(), log_callback=None)
    pipeline = build_job_pipeline(
        session_config(auto_segments=True, fmp4=True), session, Path("in.mp4"), Path("out.mp4"), None,
        progress_callback=None, keeps_ltx_worker=lambda: False, streaming=False,
    )
    assert pipeline.config.fmp4 and not pipeline.segments


def test_spark_offers_gpu_models_without_nvidia_vfx(monkeypatch) -> None:
    from jasna.accelerator import AcceleratorVendor, supports_frame_generation
    from jasna.session_factory import secondary_restorations_for, upscale_models_for

    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda device: (12, 1))
    assert not supports_frame_generation("cuda:0")
    assert secondary_restorations_for(AcceleratorVendor.NVIDIA) == ("none", "unet-4x", "tvai")
    assert upscale_models_for(AcceleratorVendor.NVIDIA, "linux") == ("none", "span", "realplksr")
