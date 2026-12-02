from __future__ import annotations

from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
import subprocess

import pytest

from factories import video_metadata
from jasna.accelerator import AcceleratorVendor
from jasna.os_utils import resolve_executable
from jasna.media.probe import VideoMetadata, get_video_meta_data
from jasna.media.splice import (
    KeyframeIndex,
    SmartRenderCompatibilityError,
    _analyze_packet_reordering,
    _clean_cut_keyframes,
    _is_safe_random_access_packet,
    build_splice_plan,
    resolve_smart_encoder_settings,
    validate_smart_render,
)
from jasna.segments import SegmentRange, SegmentRestoration


def _metadata(codec: str = "h264", **overrides) -> VideoMetadata:
    values = dict(
        video_file="input.mp4", video_height=1080, video_width=1920, codec_name=codec,
        pixel_format="yuv420p", profile="High", field_order="progressive",
    )
    values.update(overrides)
    return video_metadata(fps=30, num_frames=180, **values)


def _index(points=(0, 60, 120), end=180) -> KeyframeIndex:
    return KeyframeIndex(tuple(points), Fraction(1, 30), 0, end)


def test_plan_expands_to_keyframes_but_keeps_exact_effect_range() -> None:
    plan = build_splice_plan([SegmentRange(2.5, 3.0)], _index(), duration=6)
    assert [(span.kind, span.start_pts, span.end_pts) for span in plan.spans] == [
        ("copy", 0, 60),
        ("render", 60, 120),
        ("copy", 120, 180),
    ]
    assert plan.render_spans[0].effect_ranges == ((75, 90),)


def test_plan_merges_two_selections_in_one_gop_bridge() -> None:
    plan = build_splice_plan(
        [SegmentRange(2.2, 2.4), SegmentRange(3.0, 3.2)],
        _index(),
        duration=6,
    )
    assert len(plan.render_spans) == 1
    assert plan.render_spans[0].effect_ranges == ((66, 72), (90, 96))



def test_plan_rejects_two_models_in_one_render_span() -> None:
    ltx = SegmentRestoration("ltx", 1)
    with pytest.raises(SmartRenderCompatibilityError) as exc:
        build_splice_plan(
            [SegmentRange(2.2, 2.4, ltx), SegmentRange(3.0, 3.2, SegmentRestoration("basicvsrpp", None))],
            _index(),
            duration=6,
        )
    assert exc.value.reason == "mixed_models"


def test_plan_splits_models_that_meet_at_a_keyframe() -> None:
    ltx, basic = SegmentRestoration("ltx", 1), SegmentRestoration("basicvsrpp", None)
    plan = build_splice_plan(
        [SegmentRange(1.0, 2.0, basic), SegmentRange(2.0, 3.0, ltx), SegmentRange(4.5, 5.0, ltx)],
        _index(points=(0, 60, 120, 150)),
        duration=6,
    )
    assert [(span.kind, span.start_pts, span.end_pts) for span in plan.spans] == [
        ("render", 0, 60),
        ("render", 60, 150),
        ("copy", 150, 180),
    ]
    assert [[segment.restoration for segment in segments] for segments in plan.render_span_segments()] == [
        [basic],
        [ltx, ltx],
    ]


def test_plan_keeps_each_segment_behind_its_render_span_effect_range() -> None:
    first, third = SegmentRestoration("ltx", 1), SegmentRestoration("ltx", 3)
    plan = build_splice_plan(
        [SegmentRange(2.2, 2.4, first), SegmentRange(3.0, 3.2), SegmentRange(5.0, 5.5, third)],
        _index(points=(0, 60, 120, 150)),
        duration=6,
    )
    assert [[segment.restoration for segment in segments] for segments in plan.render_span_segments()] == [
        [first, None],
        [third],
    ]

def test_plan_offsets_effect_pts_by_stream_start_time() -> None:
    index = KeyframeIndex((900, 960, 1020), Fraction(1, 30), 900, 1080)
    plan = build_splice_plan([SegmentRange(2.5, 3)], index, duration=6)
    assert plan.render_spans[0].effect_ranges == ((975, 990),)
    assert plan.render_spans[0].start_pts == 960


def test_plan_of_a_mid_gop_cut_starts_at_the_stream_start_and_copies_only_from_keyframes() -> None:
    index = KeyframeIndex((-30, 30, 90, 150), Fraction(1, 30), 0, 180)
    head = build_splice_plan([SegmentRange(0.2, 0.5)], index, duration=6)
    later = build_splice_plan([SegmentRange(1.5, 2.0)], index, duration=6)
    assert [(span.kind, span.start_pts, span.end_pts) for span in head.spans] == [
        ("render", 0, 30),
        ("copy", 30, 180),
    ]
    assert [(span.kind, span.start_pts, span.end_pts) for span in later.spans] == [
        ("reencode", 0, 30),
        ("render", 30, 90),
        ("copy", 90, 180),
    ]


@pytest.mark.parametrize(
    ("points", "first_copyable"), [((0, 60, 120), 0), ((-30, 30, 90), 30), ((-60, -30), 180)]
)
def test_stream_copy_starts_at_the_first_keyframe_past_a_hidden_lead_in(points, first_copyable) -> None:
    assert KeyframeIndex(points, Fraction(1, 30), 0, 180).first_copyable_pts == first_copyable


def test_keyframe_seconds_put_a_mid_gop_cuts_lead_in_keyframe_at_the_stream_start() -> None:
    index = KeyframeIndex((870, 930, 990), Fraction(1, 30), 900, 1080)
    assert index.keyframe_seconds() == (0.0, 1.0, 3.0)


def test_plan_rejects_when_only_full_reencode_is_possible() -> None:
    with pytest.raises(SmartRenderCompatibilityError, match="entire video"):
        build_splice_plan([SegmentRange(2, 3)], _index(points=(0,)), duration=6)


def test_plan_rejects_range_shorter_than_timestamp_interval() -> None:
    with pytest.raises(SmartRenderCompatibilityError, match="timestamp interval"):
        build_splice_plan([SegmentRange(2.001, 2.01)], _index(), duration=6)


def test_packet_reordering_detects_flat_and_hierarchical_b_frames() -> None:
    assert _analyze_packet_reordering((0, 4, 1, 2, 3, 8, 5, 6, 7)) == (3, False)
    assert _analyze_packet_reordering((0, 5, 3, 1, 2, 4, 10, 8, 6, 7, 9)) == (4, True)


@pytest.mark.parametrize(
    ("packet_pts", "clean"),
    [
        ([0, 3, 1, 2, 4, 7, 5, 6], [0, 4]),
        ([0, 5, 1, 2, 4, 7, 3, 6], [0]),  # a frame decoded before the second keyframe shows after it
        ([0, 3, 1, 4, 2, 7, 5, 6], [0]),  # a frame decoded after the second keyframe shows before it
    ],
)
def test_clean_cut_keyframes_split_the_stream_in_time(packet_pts: list[int], clean: list[int]) -> None:
    keyframe_positions = [0, packet_pts.index(4)]
    assert _clean_cut_keyframes(packet_pts, keyframe_positions) == clean


def test_smart_h264_settings_match_source_structure() -> None:
    index = KeyframeIndex(
        (0, 60, 120),
        Fraction(1, 30),
        0,
        180,
        max_b_frames=3,
        uses_b_references=False,
    )

    settings = resolve_smart_encoder_settings(
        "h264",
        _metadata("h264", profile="Main"),
        index,
        {"cq": 22, "profile": "high", "g": 250, "bf": 4, "b_ref_mode": "middle"},
        vendor=AcceleratorVendor.NVIDIA,
    )

    assert settings == {
        "cq": 22,
        "profile": "main",
        "g": 60,
        "bf": 3,
        "b_ref_mode": "disabled",
    }


@pytest.mark.parametrize("uses_b_references", [False, True])
def test_smart_h264_amf_settings_match_source_structure(
    uses_b_references: bool,
) -> None:
    index = KeyframeIndex(
        (0, 60, 120),
        Fraction(1, 30),
        0,
        180,
        max_b_frames=3,
        uses_b_references=uses_b_references,
    )

    settings = resolve_smart_encoder_settings(
        "h264",
        _metadata("h264", profile="Main"),
        index,
        {"cq": 22, "profile": "high", "g": 250, "bf": 2},
        vendor=AcceleratorVendor.AMD,
    )

    assert settings == {
        "cq": 22,
        "profile": "main",
        "g": 60,
        "bf": 3,
        "bf_ref": int(uses_b_references),
        "pa_adaptive_mini_gop": 0,
    }


@pytest.mark.parametrize("source_profile", ["Baseline", "Constrained Baseline"])
def test_smart_h264_amf_uses_amf_baseline_profile(source_profile: str) -> None:
    settings = resolve_smart_encoder_settings(
        "h264",
        _metadata("h264", profile=source_profile),
        _index(),
        {},
        vendor=AcceleratorVendor.AMD,
    )

    assert settings["profile"] == "constrained_baseline"


@pytest.mark.parametrize(
    ("vendor", "max_b_frames", "cap"),
    [(AcceleratorVendor.AMD, 4, 3), (AcceleratorVendor.NVIDIA, 8, 4)],
)
def test_smart_h264_rejects_more_b_frames_than_the_encoder_accepts(vendor, max_b_frames, cap) -> None:
    index = KeyframeIndex(
        (0, 60, 120),
        Fraction(1, 30),
        0,
        180,
        max_b_frames=max_b_frames,
        uses_b_references=True,
    )

    with pytest.raises(
        SmartRenderCompatibilityError,
        match=f"{vendor.value} H.264 smart rendering supports at most {cap} consecutive B-frames; source uses {max_b_frames}",
    ):
        resolve_smart_encoder_settings(
            "h264",
            _metadata("h264"),
            index,
            {},
            vendor=vendor,
        )


@pytest.mark.parametrize("codec", ["hevc", "av1"])
@pytest.mark.parametrize(
    "vendor",
    [AcceleratorVendor.NVIDIA, AcceleratorVendor.AMD],
)
def test_smart_settings_match_source_gop_for_other_codecs(
    codec: str,
    vendor: AcceleratorVendor,
) -> None:
    settings = resolve_smart_encoder_settings(
        codec,
        _metadata(codec),
        _index(),
        {"cq": 22, "g": 250, "bf": 4},
        vendor=vendor,
    )

    assert settings == {"cq": 22, "g": 60, "bf": 4}


def test_smart_h264_settings_reject_unknown_source_profile() -> None:
    with pytest.raises(SmartRenderCompatibilityError, match="H.264 profile"):
        resolve_smart_encoder_settings(
            "h264",
            _metadata("h264", profile="Extended"),
            _index(),
            {},
            vendor=AcceleratorVendor.NVIDIA,
        )


@pytest.mark.parametrize("codec", ["h264", "hevc", "av1"])
def test_validation_accepts_supported_source_matched_codecs(codec: str) -> None:
    assert validate_smart_render(
        _metadata(codec), output_path="out.mp4", codec=codec, retarget_high_fps=False, encoder_vendor=AcceleratorVendor.NVIDIA
    ) == codec


@pytest.mark.parametrize(("vendor", "codec", "width", "height", "refused"), [
    (AcceleratorVendor.NVIDIA, "h264", 4096, 2160, False),
    (AcceleratorVendor.NVIDIA, "h264", 4320, 2160, True),
    (AcceleratorVendor.AMD, "h264", 2160, 4320, True),
    (AcceleratorVendor.CPU, "h264", 4320, 2160, False),
    (AcceleratorVendor.NVIDIA, "hevc", 8192, 4096, False),
    (AcceleratorVendor.NVIDIA, "hevc", 8640, 4320, True),
    (AcceleratorVendor.AMD, "av1", 4320, 8640, True),
    (AcceleratorVendor.CPU, "hevc", 8640, 4320, False),
])
def test_validation_refuses_sources_past_the_gpu_encoder_size(vendor, codec, width, height, refused) -> None:
    metadata = _metadata(codec, video_width=width, video_height=height)
    with pytest.raises(SmartRenderCompatibilityError, match="Restore the whole video") if refused else nullcontext():
        validate_smart_render(
            metadata, output_path="out.mp4", codec=codec, retarget_high_fps=False, encoder_vendor=vendor
        )


def test_validation_rejects_codec_mismatch() -> None:
    with pytest.raises(SmartRenderCompatibilityError, match="match the input codec"):
        validate_smart_render(
            _metadata("h264"), output_path="out.mp4", codec="hevc", retarget_high_fps=False, encoder_vendor=AcceleratorVendor.NVIDIA
        )


def test_validation_rejects_unsupported_h264_profile() -> None:
    with pytest.raises(SmartRenderCompatibilityError, match="H.264 profile"):
        validate_smart_render(
            _metadata("h264", profile="Extended"),
            output_path="out.mp4",
            codec="h264",
            retarget_high_fps=False,
            encoder_vendor=AcceleratorVendor.NVIDIA,
        )


def test_validation_accepts_variable_frame_rate() -> None:
    metadata = _metadata(video_fps=90.0, average_fps=24.7, video_fps_exact=Fraction(90))
    assert validate_smart_render(
        metadata, output_path="out.mp4", codec="h264", retarget_high_fps=False, encoder_vendor=AcceleratorVendor.NVIDIA
    ) == "h264"


def test_variable_frame_rate_gop_size_counts_frames_at_the_mean_rate() -> None:
    metadata = _metadata("hevc", video_fps=90.0, average_fps=24.0, video_fps_exact=Fraction(90))
    index = KeyframeIndex((0, 2000, 4000), Fraction(1, 1000), 0, 6000)

    settings = resolve_smart_encoder_settings("hevc", metadata, index, {}, vendor=AcceleratorVendor.NVIDIA)

    assert settings == {"g": 48}


def test_validation_rejects_active_retargeting() -> None:
    fps = Fraction(60_000, 1_001)
    with pytest.raises(SmartRenderCompatibilityError, match="frame-rate retargeting"):
        validate_smart_render(
            _metadata(video_fps=float(fps), average_fps=float(fps), video_fps_exact=fps),
            output_path="out.mp4",
            codec="h264",
            retarget_high_fps=True,
            encoder_vendor=AcceleratorVendor.NVIDIA,
        )


@pytest.mark.parametrize("fps", [Fraction(30, 1), Fraction(30_000, 1_001)])
def test_validation_allows_retarget_option_when_source_rate_is_unchanged(fps: Fraction) -> None:
    metadata = _metadata(video_fps=float(fps), average_fps=float(fps), video_fps_exact=fps)
    assert validate_smart_render(
        metadata, output_path="out.mp4", codec="h264", retarget_high_fps=True, encoder_vendor=AcceleratorVendor.NVIDIA
    ) == "h264"


def _field_order_bt_source(tmp_path: Path, *, interlaced: bool) -> Path:
    encoded = tmp_path / "encoded.mp4"
    interlace_args = ["-flags", "+ilme+ildct", "-top", "1"] if interlaced else []
    subprocess.run(
        [
            resolve_executable("ffmpeg"), "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", *interlace_args, str(encoded),
        ],
        check=True,
    )
    flagged = tmp_path / "flagged.mkv"
    subprocess.run(
        [resolve_executable("ffmpeg"), "-y", "-loglevel", "error", "-i", str(encoded),
         "-c", "copy", "-field_order", "bt", "-metadata", "title=JASNA-TAG", str(flagged)],
        check=True,
    )
    return flagged


@pytest.mark.parametrize("interlaced", [False, True])
def test_validation_checks_frames_when_the_stream_is_flagged_interlaced(tmp_path, interlaced: bool) -> None:
    metadata = get_video_meta_data(str(_field_order_bt_source(tmp_path, interlaced=interlaced)))
    assert metadata.field_order in {"bt", "tt"}
    if interlaced:
        with pytest.raises(SmartRenderCompatibilityError, match="progressive"):
            validate_smart_render(
                metadata, output_path="out.mp4", codec="h264", retarget_high_fps=False, encoder_vendor=AcceleratorVendor.NVIDIA
            )
    else:
        assert validate_smart_render(
            metadata, output_path="out.mp4", codec="h264", retarget_high_fps=False, encoder_vendor=AcceleratorVendor.NVIDIA
        ) == "h264"


def test_validation_samples_frames_of_a_flagged_source_with_non_utf8_tags(tmp_path) -> None:
    source = _field_order_bt_source(tmp_path, interlaced=False)
    data = source.read_bytes()
    assert b"JASNA-TAG" in data
    source.write_bytes(data.replace(b"JASNA-TAG", b"JASNA\x90TAG"))
    metadata = get_video_meta_data(str(source))
    assert metadata.field_order in {"bt", "tt"}

    assert validate_smart_render(
        metadata, output_path="out.mp4", codec="h264", retarget_high_fps=False, encoder_vendor=AcceleratorVendor.NVIDIA
    ) == "h264"


def _length_prefixed(unit: bytes) -> bytes:
    return len(unit).to_bytes(4, "big") + unit


@pytest.mark.parametrize(
    ("packet", "codec", "length_prefixed", "safe"),
    [
        (_length_prefixed(bytes([19 << 1, 1])), "hevc", True, True),
        (_length_prefixed(bytes([21 << 1, 1])), "hevc", True, False),
        (_length_prefixed(b"\x65\x88"), "h264", True, True),
        (_length_prefixed(b"\x65" + bytes(255)), "h264", True, True),
        (b"\x00\x00\x00\x01\x65\x88", "h264", False, True),
    ],
    ids=["hevc-idr", "hevc-cra", "h264-idr", "h264-idr-length-looks-like-annex-b", "annex-b-h264-idr"],
)
def test_random_access_classifier_accepts_only_idr_pictures(packet, codec, length_prefixed, safe) -> None:
    assert _is_safe_random_access_packet(packet, codec, 4, length_prefixed=length_prefixed) is safe


def test_segment_render_span_widens_one_segment_to_its_keyframes() -> None:
    from fractions import Fraction

    from jasna.media.splice import KeyframeIndex, SpliceSpan, segment_render_span
    from jasna.segments import SegmentRange

    index = KeyframeIndex(pts=(0, 2000, 4000), time_base=Fraction(1, 1000), start_pts=0, end_pts=6000)

    assert segment_render_span(SegmentRange(2.5, 3.0), index) == SpliceSpan("render", 2000, 4000, ((2500, 3000),))
    assert segment_render_span(SegmentRange(4.5, 6.0), index) == SpliceSpan("render", 4000, 6000, ((4500, 6000),))
