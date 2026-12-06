from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from factories import session_config, video_metadata
from jasna.media.encoder_settings import encoder_cq_spec
from jasna.media.splice import KeyframeIndex, SmartRenderCompatibilityError
from jasna.segment_job import SpliceSource, plan_segment_job
from jasna.segments import SegmentRange, SegmentRestoration

pytestmark = pytest.mark.usefixtures("nvidia_vendor")


def _h264_source(max_b_frames):
    index = KeyframeIndex((0, 60, 120), Fraction(1, 30), 0, 180, max_b_frames=max_b_frames)
    return SpliceSource(MagicMock(duration=6.0), "h264", index)


def test_ranges_give_the_source_codec_its_default_cq_not_settings_meant_for_another() -> None:
    config = session_config(codec="av1", encoder_settings={"cq": 38, "tune": "uhq"})
    job = plan_segment_job(config, Path("in.mp4"), _h264_source(0), (SegmentRange(1, 2),))

    assert job.config.codec == "h264"
    assert job.config.encoder_settings == {"cq": encoder_cq_spec("h264", config.encoder_vendor).default}


def test_a_job_with_ranges_writes_a_regular_mp4_because_its_parts_are_assembled_afterwards(caplog) -> None:
    job = plan_segment_job(session_config(codec="h264", fmp4=True), Path("in.mp4"), _h264_source(0), (SegmentRange(1, 2),))

    assert job.config.fmp4 is False
    assert "Fragmented MP4 is not available with segment processing" in caplog.text


@pytest.mark.parametrize("model", ["ltx", "basicvsrpp"])
def test_ltx_ranges_past_the_encoder_b_frame_cap_fail_before_any_work(model) -> None:
    config = session_config(restoration_model_name=model, codec="h264")
    ltx_range = SegmentRange(2.5, 3.0, SegmentRestoration("ltx", 1))
    with pytest.raises(SmartRenderCompatibilityError, match="LTX ranges cannot be cut out"):
        plan_segment_job(config, Path("in.mp4"), _h264_source(5), (ltx_range,))


@pytest.mark.parametrize(
    ("encoder_vendor", "max_b_frames", "whole"),
    [("nvidia", 4, False), ("nvidia", 5, True), ("amd", 3, False), ("amd", 4, True), ("cpu", 0, True)],
)
def test_basicvsrpp_ranges_reencode_the_whole_video_past_the_b_frame_cap_or_on_the_cpu(
    encoder_vendor, max_b_frames, whole
) -> None:
    config = session_config(codec="h264", encoder_vendor=encoder_vendor)
    job = plan_segment_job(config, Path("in.mp4"), _h264_source(max_b_frames), (SegmentRange(2.5, 3.0),))
    assert job.reencodes_whole_video is whole


def test_ltx_ranges_fail_before_any_work_with_the_cpu_encoder() -> None:
    config = session_config(restoration_model_name="ltx", codec="h264", encoder_vendor="cpu")
    ltx_range = SegmentRange(2.5, 3.0, SegmentRestoration("ltx", 1))
    with pytest.raises(SmartRenderCompatibilityError, match="CPU video encoder cannot cut LTX ranges"):
        plan_segment_job(config, Path("in.mp4"), _h264_source(0), (ltx_range,))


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
