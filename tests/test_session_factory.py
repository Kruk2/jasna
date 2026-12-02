from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from jasna.engine_paths import default_restoration_model_path
from jasna.segments import SegmentRange, SegmentRestoration
from factories import session_config, video_metadata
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


def test_session_selects_tvai_secondary() -> None:
    session, _, _, pipeline_cls, tvai_cls = _build_session(
        session_config(secondary_restoration="tvai", tvai_scale=2, tvai_workers=1, tvai_denoise=True)
    )

    assert tvai_cls.call_args.kwargs["tvai_args"] == "model=iris-2:scale=2:noise=0"
    assert pipeline_cls.call_args.kwargs["secondary_restorer"] is tvai_cls.return_value


def test_tvai_denoise_requires_tvai_secondary() -> None:
    with pytest.raises(ValueError, match="requires secondary restoration 'tvai'"):
        _build_session(session_config(tvai_denoise=True))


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


def test_ltx_allows_secondary_restoration_only_with_auto_split() -> None:
    ltx = session_config(restoration_model_name="ltx", ltx_trial=True, secondary_restoration="unet-4x")
    with pytest.raises(ValueError, match="only with LTX auto split"):
        _build_session(ltx)

    session, *_ = _build_session(replace(ltx, ltx_auto_split_percent=12.0))

    assert session.ltx_files is not None
    assert session.ltx_super_res is None


def test_ltx_runs_rtx_super_res_without_auto_split() -> None:
    session, *_ = _build_session(
        session_config(restoration_model_name="ltx", ltx_trial=True, secondary_restoration="rtx-super-res")
    )

    assert session.ltx_super_res is not None
    assert session.restoration_pipeline is None


@pytest.mark.parametrize("secondary", ["tvai", "rtx-super-res"])
def test_amd_rejects_secondary_restoration(secondary) -> None:
    from jasna.accelerator import AcceleratorVendor

    # Rejected before the restorer is built, so its NVIDIA-only module never needs to import.
    with (patch("jasna.accelerator.vendor_for_device", return_value=AcceleratorVendor.AMD),
          patch("jasna.accelerator.log_amd_backend"),
          pytest.raises(ValueError, match="not available in the AMD build")):
        build_restoration_session(session_config(secondary_restoration=secondary), log_callback=None)


def test_amd_disables_basicvsrpp_compilation() -> None:
    _, compiled, *_ = _build_session(session_config(), amd=True)

    assert compiled.call_args.args[0].basicvsrpp is False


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
        default_restoration_model_path("ltx"), "distilled", fast=False, encoder="auto", decoder="auto"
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


def _auto_split(config, *, samples, validate=None, plan_error=None, max_b_frames=0):
    from fractions import Fraction
    from tempfile import TemporaryDirectory

    from jasna.media.splice import KeyframeIndex
    from jasna.session_factory import ltx_auto_split

    session = MagicMock()
    progress = MagicMock()
    with (
        TemporaryDirectory() as temp,
        patch("jasna.media.probe.restoration_metadata", return_value=MagicMock(codec_name="h264" if max_b_frames else "hevc", duration=6.0, num_frames=180, time_base=Fraction(1,30), interlaced_field_order=None, field_rate=False)),
        patch("jasna.media.splice.validate_smart_render", side_effect=validate),
        patch(
            "jasna.media.splice.probe_keyframes",
            return_value=KeyframeIndex((0, 60, 120), Fraction(1, 30), 0, 180, max_b_frames=max_b_frames),
        ),
        patch("jasna.mosaic_scan.scan_mosaic_sizes", return_value=samples) as scan,
    ):
        source, output = Path(temp) / "in.mp4", Path(temp) / "out.mp4"
        source.touch()
        if plan_error is not None:
            with patch("jasna.media.splice.build_splice_plan", side_effect=plan_error):
                return ltx_auto_split(config, session, source, output, progress_callback=progress), scan
        return ltx_auto_split(config, session, source, output, progress_callback=progress), scan


def _samples(sizes):
    from jasna.mosaic_scan import MosaicSamples

    return MosaicSamples(times=(1.0, 3.0), scores=(0.9, 0.9), sizes=sizes, stride=1.0)


def test_ltx_auto_split_sends_big_mosaics_to_ltx_and_keeps_the_source_codec() -> None:
    config = session_config(restoration_model_name="ltx", ltx_seed=3, ltx_auto_split_percent=12.0)
    split, scan = _auto_split(config, samples=_samples((0.05, 0.3)))
    assert split.config == config
    assert split.splice_plan.segments == (
        SegmentRange(0.5, 2.0, SegmentRestoration("basicvsrpp", None)),
        SegmentRange(2.0, 4.5, SegmentRestoration("ltx", 3)),
    )
    assert len(split.splice_plan.render_spans) == 2
    assert scan.call_args.kwargs["batch_size"] == config.batch_size


def test_ltx_auto_split_gives_the_source_codec_its_default_cq_not_settings_meant_for_another(caplog) -> None:
    from jasna.accelerator import vendor_for_device
    from jasna.media.encoder_settings import encoder_cq_spec

    config = session_config(
        restoration_model_name="ltx", ltx_auto_split_percent=12.0, codec="av1", encoder_settings={"cq": 38, "tune": "uhq"}
    )
    split, _ = _auto_split(config, samples=_samples((0.05, 0.3)))
    default_cq = encoder_cq_spec("hevc", vendor_for_device(config.device)).default
    assert (split.config.codec, split.config.encoder_settings) == ("hevc", {"cq": default_cq})
    assert "source codec HEVC" in caplog.text and "for AV1" in caplog.text


@pytest.mark.parametrize(
    "overrides",
    [dict(restoration_model_name="ltx", ltx_auto_split_percent=None), dict(ltx_auto_split_percent=12.0)],
)
def test_ltx_auto_split_is_off_without_the_setting_or_for_basicvsrpp(overrides) -> None:
    split, scan = _auto_split(session_config(**overrides), samples=_samples((0.3, 0.3)))
    assert split is None
    scan.assert_not_called()


def test_ltx_auto_split_falls_back_to_the_whole_video(caplog) -> None:
    from jasna.media.splice import SmartRenderCompatibilityError

    config = session_config(restoration_model_name="ltx", ltx_auto_split_percent=12.0)
    split, scan = _auto_split(config, samples=_samples((0.3, 0.3)), validate=SmartRenderCompatibilityError("VFR"))
    assert split is None
    scan.assert_not_called()
    assert "VFR" in caplog.text

    split, _ = _auto_split(config, samples=_samples((0.3, 0.3)), plan_error=SmartRenderCompatibilityError("one span"))
    assert split is None

    split, _ = _auto_split(config, samples=MagicMock(times=(1.0,), scores=(0.0,), sizes=(0.0,), stride=1.0))
    assert split is None
    assert "no mosaics" in caplog.text


def test_ltx_auto_split_restores_the_whole_video_with_ltx_past_the_encoder_b_frame_cap(caplog) -> None:
    config = session_config(restoration_model_name="ltx", ltx_auto_split_percent=12.0)
    split, scan = _auto_split(config, samples=_samples((0.3, 0.3)), max_b_frames=5)
    assert split is None
    scan.assert_not_called()
    assert "5 consecutive B-frames" in caplog.text


def _h264_source(max_b_frames):
    from fractions import Fraction

    from jasna.media.splice import KeyframeIndex
    from jasna.session_factory import SpliceSource

    index = KeyframeIndex((0, 60, 120), Fraction(1, 30), 0, 180, max_b_frames=max_b_frames)
    return SpliceSource(MagicMock(duration=6.0), "h264", index)


def test_ranges_give_the_source_codec_its_default_cq_not_settings_meant_for_another() -> None:
    from jasna.media.encoder_settings import encoder_cq_spec
    from jasna.session_factory import plan_segment_job

    config = session_config(codec="av1", encoder_settings={"cq": 38, "tune": "uhq"})
    job = plan_segment_job(config, Path("in.mp4"), _h264_source(0), (SegmentRange(1, 2),))

    assert job.config.codec == "h264"
    assert job.config.encoder_settings == {"cq": encoder_cq_spec("h264", config.encoder_vendor).default}


@pytest.mark.parametrize(("mode", "kept"), [("auto", "off"), ("off", "off"), ("on", "on")])
def test_a_job_with_ranges_keeps_the_source_frame_rate_on_auto(mode, kept) -> None:
    from jasna.session_factory import plan_segment_job

    config = session_config(codec="h264", retarget_high_fps=mode)
    job = plan_segment_job(config, Path("in.mp4"), _h264_source(0), (SegmentRange(1, 2),))

    assert job.config.retarget_high_fps == kept


def test_a_job_with_ranges_writes_a_regular_mp4_because_its_parts_are_assembled_afterwards(caplog) -> None:
    from jasna.session_factory import plan_segment_job

    job = plan_segment_job(session_config(codec="h264", fmp4=True), Path("in.mp4"), _h264_source(0), (SegmentRange(1, 2),))

    assert job.config.fmp4 is False
    assert "Fragmented MP4 is not available with segment processing" in caplog.text


def test_ranges_the_user_set_win_over_the_ltx_auto_split() -> None:
    from jasna.session_factory import plan_job, plan_segment_job

    config = session_config(restoration_model_name="ltx", ltx_auto_split_percent=12.0, codec="h264")
    ranges_job = plan_segment_job(config, Path("in.mp4"), _h264_source(0), (SegmentRange(1, 2),))
    missing = Path("missing.mp4")

    assert plan_job(config, MagicMock(), missing, Path("out.mp4"), ranges_job, progress_callback=None) is ranges_job
    assert plan_job(session_config(), MagicMock(), missing, Path("out.mp4"), None, progress_callback=None) is None


@pytest.mark.parametrize("model", ["ltx", "basicvsrpp"])
def test_ltx_ranges_past_the_encoder_b_frame_cap_fail_before_any_work(model) -> None:
    from jasna.media.splice import SmartRenderCompatibilityError
    from jasna.session_factory import plan_segment_job

    config = session_config(restoration_model_name=model, codec="h264")
    ltx_range = SegmentRange(2.5, 3.0, SegmentRestoration("ltx", 1))
    with pytest.raises(SmartRenderCompatibilityError, match="LTX ranges cannot be cut out"):
        plan_segment_job(config, Path("in.mp4"), _h264_source(5), (ltx_range,))


@pytest.mark.parametrize(
    ("encoder_vendor", "max_b_frames", "whole"), [("nvidia", 4, False), ("nvidia", 5, True), ("cpu", 0, True)]
)
def test_basicvsrpp_ranges_reencode_the_whole_video_past_the_b_frame_cap_or_on_the_cpu(
    encoder_vendor, max_b_frames, whole
) -> None:
    from jasna.session_factory import plan_segment_job

    config = session_config(codec="h264", encoder_vendor=encoder_vendor)
    job = plan_segment_job(config, Path("in.mp4"), _h264_source(max_b_frames), (SegmentRange(2.5, 3.0),))
    assert job.reencodes_whole_video is whole


def test_ltx_ranges_fail_before_any_work_with_the_cpu_encoder() -> None:
    from jasna.media.splice import SmartRenderCompatibilityError
    from jasna.session_factory import plan_segment_job

    config = session_config(restoration_model_name="ltx", codec="h264", encoder_vendor="cpu")
    ltx_range = SegmentRange(2.5, 3.0, SegmentRestoration("ltx", 1))
    with pytest.raises(SmartRenderCompatibilityError, match="CPU video encoder cannot cut LTX ranges"):
        plan_segment_job(config, Path("in.mp4"), _h264_source(0), (ltx_range,))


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


@pytest.mark.parametrize(
    ("lut_path", "sharpen_strength", "deinterlace", "field_order", "unrestored"),
    [
        (None, 0.0, "fast", None, "copy"),
        ("look.cube", 0.0, "fast", None, "reencode"),
        (None, 0.3, "fast", None, "reencode"),
        (None, 0.0, "fast", "tff", "reencode"),
        (None, 0.0, "off", "tff", "copy"),
    ],
)
def test_a_lut_sharpening_or_deinterlacing_encodes_the_parts_between_ranges_again(
    lut_path, sharpen_strength, deinterlace, field_order, unrestored
) -> None:
    from fractions import Fraction

    from jasna.media.splice import KeyframeIndex
    from jasna.session_factory import SpliceSource, plan_segment_job

    spliced = SpliceSource(
        video_metadata(duration=6.0, interlaced_field_order=field_order),
        "hevc",
        KeyframeIndex((0, 60, 120), Fraction(1, 30), 0, 180),
    )
    config = session_config(
        lut_path=lut_path, sharpen_strength=sharpen_strength, deinterlace=deinterlace, codec="hevc"
    )
    job = plan_segment_job(config, Path("in.mp4"), spliced, (SegmentRange(2.5, 3.0),))
    assert [span.kind for span in job.splice_plan.spans] == [unrestored, "render", unrestored]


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
