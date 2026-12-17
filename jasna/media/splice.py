# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import bisect
import itertools
import logging
import math
import os
import subprocess
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Literal

import av
from av.stream import Discard

from jasna.accelerator import AcceleratorVendor
from jasna.media.encoder_settings import CODEC_NAMES, GPU_MAX_SIDE
from jasna.media.frame_rate import resolve_frame_rate_retarget
from jasna.media.probe import NATIVE_420_FORMATS, VideoMetadata, resolve_video_start_pts, sampled_frames
from jasna.media.audio_utils import aac_reencode_args
from jasna.media.container_utils import (
    CREATION_TIME,
    MOV_SUFFIXES,
    OUTPUT_MUXERS,
    EditLeadIn,
    has_later_edit_lead_in,
    keyframe_seek_pts,
    log_stream_plan,
    output_creation_time,
    source_stream_plan,
    video_start_delay,
)
from jasna.os_utils import find_executable, resolve_executable, retry_while_file_busy, subprocess_no_window_kwargs
from jasna.segments import SegmentRange, normalize_segments
from jasna.settings_tag import with_source_comment

log = logging.getLogger(__name__)

SUPPORTED_SMART_CODECS = frozenset({"h264", "hevc", "av1"})
_FIELD_ORDER_SAMPLE_FRAMES = 8
H264_SMART_PROFILES = {
    "baseline": "baseline",
    "constrained baseline": "baseline",
    "main": "main",
    "high": "high",
}
_AMF_H264_SMART_PROFILES = {
    **H264_SMART_PROFILES,
    "baseline": "constrained_baseline",
    "constrained baseline": "constrained_baseline",
}


class SmartRenderCompatibilityError(ValueError):
    def __init__(self, message: str, *, reason: str = "generic") -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class KeyframeIndex:
    pts: tuple[int, ...]
    time_base: Fraction
    start_pts: int
    end_pts: int
    max_b_frames: int = 0
    uses_b_references: bool = False
    monotonic_dts: bool = False
    """Every video packet after the first with a dts has a dts no later than its pts and no
    earlier than the packet before it, so once a packet's dts reaches a time no later packet
    shows anything earlier."""
    random_access_pts: tuple[int, ...] = ()
    """Every random-access keyframe, also those ``pts`` leaves out as cut points; they set
    how often re-encoded parts get a keyframe."""
    late_pts: tuple[tuple[int, tuple[int, ...]], ...] = ()
    """(cut keyframe, pts of the frames decoded before it but stamped after it) for each cut
    keyframe that has such frames: a source can stamp a keyframe too early (#951). Those frames
    belong to the part before the keyframe."""

    def late_pts_before(self, keyframe_pts: int) -> tuple[int, ...]:
        return dict(self.late_pts).get(keyframe_pts, ())

    def decode_start_pts(self, keyframe_pts: int) -> int:
        """Where decoding from ``keyframe_pts`` starts: at the keyframe before it when it has
        late frames, so all of them come out before it and none can be taken for it."""
        if not self.late_pts_before(keyframe_pts):
            return keyframe_pts
        position = bisect.bisect_left(self.random_access_pts, keyframe_pts)
        return self.random_access_pts[position - 1] if position else self.start_pts

    def seconds_for_pts(self, pts: int) -> float:
        return float((int(pts) - self.start_pts) * self.time_base)

    @property
    def first_copyable_pts(self) -> int:
        """Where stream copy may start. An MP4 cut mid-GOP shows video from before its
        first keyframe at or after the stream start: that keyframe is hidden lead-in."""
        if self.pts[0] >= self.start_pts:
            return self.start_pts
        position = bisect.bisect_left(self.pts, self.start_pts)
        return self.pts[position] if position < len(self.pts) else self.end_pts


SpanKind = Literal["copy", "render", "reencode"]


@dataclass(frozen=True)
class SpliceSpan:
    kind: SpanKind  # "reencode": encoded again without restoring, since it cannot be copied as it is
    start_pts: int
    end_pts: int
    effect_ranges: tuple[tuple[int, int], ...] = ()

    @property
    def is_render(self) -> bool:
        return self.kind == "render"


@dataclass(frozen=True)
class SplicePlan:
    index: KeyframeIndex
    spans: tuple[SpliceSpan, ...]
    segments: tuple[SegmentRange, ...]

    @property
    def render_spans(self) -> tuple[SpliceSpan, ...]:
        return tuple(span for span in self.spans if span.is_render)

    def render_span_segments(self) -> tuple[tuple[SegmentRange, ...], ...]:
        """Per render span, the segment behind each of its effect ranges."""
        remaining = iter(self.segments)
        return tuple(tuple(next(remaining) for _ in span.effect_ranges) for span in self.render_spans)

    def reencoding_copies(self) -> SplicePlan:
        """This plan with every copy span encoded again, so a color LUT or sharpening
        covers it as well."""
        return replace(
            self, spans=tuple(replace(span, kind="reencode") if span.kind == "copy" else span for span in self.spans)
        )


def _models(segments: tuple[SegmentRange, ...] | list[SegmentRange]) -> set[str]:
    """The models ``segments`` name; segments still on the job's model match any."""
    return {segment.restoration.model for segment in segments if segment.restoration is not None}


def require_one_model(segments: tuple[SegmentRange, ...]) -> None:
    """One render span is restored by one model."""
    if len(_models(segments)) > 1:
        raise SmartRenderCompatibilityError(
            "Ranges restored by different models are too close together to split the video "
            "between them; move them apart or use one model for both",
            reason="mixed_models",
        )


def canonical_codec(name: str) -> str:
    value = str(name).lower()
    if value in {"h265", "h.265"}:
        return "hevc"
    if value in {"avc", "h.264"}:
        return "h264"
    if value == "av01":
        return "av1"
    return value


def validate_smart_render(
    metadata: VideoMetadata,
    *,
    output_path: str | Path,
    codec: str,
    retarget_high_fps: bool,
    encoder_vendor: AcceleratorVendor,
) -> str:
    input_codec = canonical_codec(metadata.codec_name)
    output_codec = canonical_codec(codec)
    if input_codec not in SUPPORTED_SMART_CODECS:
        raise SmartRenderCompatibilityError(
            f"Smart rendering does not support input codec {metadata.codec_name!r}; "
            "supported codecs are H.264, HEVC, and AV1"
        )
    if output_codec != input_codec:
        raise SmartRenderCompatibilityError(
            f"Smart rendering requires the output codec to match the input codec "
            f"({input_codec}); selected {output_codec}"
        )
    suffix = Path(output_path).suffix.lower()
    if suffix not in OUTPUT_MUXERS:
        raise SmartRenderCompatibilityError(
            f"Smart rendering supports MP4, MOV, and MKV output, not {suffix or 'an extensionless file'}"
        )
    if resolve_frame_rate_retarget(
        metadata.video_fps_exact,
        enabled=retarget_high_fps,
        measured_fps=metadata.average_fps,
    ).active:
        raise SmartRenderCompatibilityError(
            "Smart rendering cannot be combined with frame-rate retargeting"
        )
    if find_executable("ffmpeg") is None:
        raise SmartRenderCompatibilityError("Smart rendering requires ffmpeg")

    pixel_format = metadata.pixel_format.lower()
    if pixel_format not in NATIVE_420_FORMATS:
        raise SmartRenderCompatibilityError(
            f"Smart rendering requires 4:2:0 input; pixel format {pixel_format!r} is unsupported"
        )
    field_order = metadata.field_order.lower()
    if field_order not in {"", "unknown", "progressive"} and not _sampled_frames_are_progressive(metadata):
        raise SmartRenderCompatibilityError("Smart rendering currently requires progressive video")
    if input_codec == "h264" and metadata.is_10bit:
        raise SmartRenderCompatibilityError("10-bit H.264 smart rendering is not supported")
    max_side = GPU_MAX_SIDE.get(input_codec)
    if (
        max_side is not None
        and encoder_vendor is not AcceleratorVendor.CPU
        and max(metadata.video_width, metadata.video_height) > max_side
    ):
        raise SmartRenderCompatibilityError(
            f"GPU {CODEC_NAMES[input_codec]} encoders stop at {max_side} pixels, and this video is "
            f"{metadata.video_width}x{metadata.video_height}. Restore the whole video instead of parts."
        )
    if input_codec == "h264" and str(metadata.profile or "").strip().lower() not in H264_SMART_PROFILES:
        raise SmartRenderCompatibilityError(
            f"Smart rendering cannot match H.264 profile {metadata.profile!r}"
        )
    return input_codec


def _sampled_frames_are_progressive(metadata: VideoMetadata) -> bool:
    """A container can flag a progressive stream as interlaced; the frames themselves decide."""
    with av.open(metadata.video_file, metadata_errors="replace") as container:
        stream = container.streams.video[0]
        return not any(
            frame.interlaced_frame
            for frames in sampled_frames(
                container, stream, metadata.start_pts, metadata.time_base, metadata.duration,
                _FIELD_ORDER_SAMPLE_FRAMES,
            )
            for frame in frames
        )


def _analyze_packet_reordering(packet_pts: tuple[int, ...] | list[int]) -> tuple[int, bool]:
    anchor_pts: int | None = None
    reordered_pts: list[int] = []
    max_b_frames = 0
    uses_b_references = False

    for pts in packet_pts:
        if anchor_pts is not None and pts < anchor_pts:
            reordered_pts.append(pts)
            continue
        if reordered_pts:
            max_b_frames = max(max_b_frames, len(reordered_pts))
            uses_b_references |= reordered_pts != sorted(reordered_pts)
        anchor_pts = pts
        reordered_pts = []

    if reordered_pts:
        max_b_frames = max(max_b_frames, len(reordered_pts))
        uses_b_references |= reordered_pts != sorted(reordered_pts)
    return max_b_frames, uses_b_references


def _source_gop_size(index: KeyframeIndex, mean_fps: float) -> int | None:
    intervals = tuple(
        current - previous
        for previous, current in zip(index.random_access_pts, index.random_access_pts[1:])
        if current > previous
    )
    if not intervals:
        return None
    return max(1, round(max(intervals) * index.time_base * mean_fps))


def _nvenc_h264_settings(
    profile: str,
    index: KeyframeIndex,
) -> dict[str, object]:
    return {
        "profile": H264_SMART_PROFILES[profile],
        "bf": index.max_b_frames,
        "b_ref_mode": (
            "middle"
            if index.uses_b_references and index.max_b_frames >= 2
            else "disabled"
        ),
    }


def _amf_h264_settings(
    profile: str,
    index: KeyframeIndex,
) -> dict[str, object]:
    return {
        "profile": _AMF_H264_SMART_PROFILES[profile],
        "bf": index.max_b_frames,
        "bf_ref": int(index.uses_b_references and index.max_b_frames >= 2),
        "pa_adaptive_mini_gop": 0,
    }


# Most consecutive B-frames each vendor's H.264 encoder accepts; a smart render
# must match the source's count, so sources above this are re-encoded whole.
H264_SMART_MAX_B_FRAMES = {
    AcceleratorVendor.NVIDIA: 4,
    AcceleratorVendor.AMD: 3,
}


def h264_b_frames_over_cap(codec: str, index: KeyframeIndex, vendor: AcceleratorVendor) -> bool:
    """Whether the vendor's encoder cannot match the source's B-frames, so a range job
    re-encodes the whole video instead of cutting its ranges out."""
    cap = H264_SMART_MAX_B_FRAMES.get(vendor)
    return canonical_codec(codec) == "h264" and cap is not None and index.max_b_frames > cap


def must_reencode_whole_video(codec: str, index: KeyframeIndex, encoder_vendor: AcceleratorVendor) -> bool:
    """Whether a range job re-encodes the whole video: the CPU encoders are not matched to
    the source's stream, so their parts cannot sit between copied ones, and neither can the
    GPU encoder's past its H.264 B-frame cap."""
    return encoder_vendor is AcceleratorVendor.CPU or h264_b_frames_over_cap(codec, index, encoder_vendor)


_H264_SETTINGS_BY_VENDOR = {
    AcceleratorVendor.NVIDIA: _nvenc_h264_settings,
    AcceleratorVendor.AMD: _amf_h264_settings,
}


def resolve_smart_encoder_settings(
    codec: str,
    metadata: VideoMetadata,
    index: KeyframeIndex,
    settings: dict[str, object],
    *,
    vendor: AcceleratorVendor,
) -> dict[str, object]:
    """The encoder settings that make cut-out parts match the source stream. For a source
    ``validate_smart_render`` accepted and ``must_reencode_whole_video`` does not send to a
    full re-encode."""
    resolved = dict(settings)
    source_gop_size = _source_gop_size(index, metadata.mean_fps)
    if source_gop_size is not None:
        resolved["g"] = source_gop_size

    if canonical_codec(codec) != "h264":
        return resolved

    profile = str(metadata.profile or "").strip().lower()
    resolved.update(_H264_SETTINGS_BY_VENDOR[vendor](profile, index))
    return resolved


def probe_keyframes(path: str | Path, metadata: VideoMetadata) -> KeyframeIndex:
    keyframe_positions: list[int] = []
    packet_pts: list[int] = []
    previous_dts: int | None = None
    monotonic_dts = True
    with av.open(str(path), metadata_errors="replace") as container:
        stream = container.streams.video[0]
        codec = canonical_codec(metadata.codec_name)
        length_size, length_prefixed = _nal_framing(stream, codec)
        time_base = Fraction(stream.time_base)
        start_pts = resolve_video_start_pts(stream.start_time, metadata.start_pts)
        frame_ticks = max(1, round(1 / (metadata.mean_fps * time_base)))
        packets_end: int | None = None
        for packet in container.demux(stream):
            if packet.size:
                monotonic_dts = monotonic_dts and _dts_in_order(packet, previous_dts)
                previous_dts = packet.dts
            if packet.pts is not None:
                packet_pts.append(int(packet.pts))
                packet_end = int(packet.pts) + (int(packet.duration) if packet.duration else frame_ticks)
                packets_end = packet_end if packets_end is None else max(packets_end, packet_end)
            if (
                packet.pts is not None
                and packet.is_keyframe
                and _is_safe_random_access_packet(
                    bytes(packet),
                    codec,
                    length_size,
                    length_prefixed=length_prefixed,
                )
            ):
                keyframe_positions.append(len(packet_pts) - 1)
        stream_duration = stream.duration

    # AV1 copies cut by time, so only H.264/HEVC parts can be cut in decode order.
    cuts = (
        [(pts, ()) for pts in _clean_cut_keyframes(packet_pts, keyframe_positions)]
        if codec == "av1"
        else _decode_order_cut_keyframes(packet_pts, keyframe_positions)
    )
    keyframes = sorted({pts for pts, _ in cuts})
    late_pts = tuple((pts, late) for pts, late in cuts if late)
    random_access_pts = sorted({packet_pts[position] for position in keyframe_positions})
    if not keyframes:
        raise SmartRenderCompatibilityError("No random-access video keyframes were found")
    if stream_duration is not None:
        end_pts = start_pts + int(stream_duration)
    else:
        end_pts = start_pts + round(float(metadata.duration) / time_base)
    # The recorded duration can end before the last frame (seen in MP4 edit lists);
    # dropping that frame would also break the B-frames that reference it.
    if packets_end is not None:
        end_pts = max(end_pts, packets_end)
    if end_pts <= keyframes[-1]:
        end_pts = keyframes[-1] + frame_ticks
    max_b_frames, uses_b_references = _analyze_packet_reordering(packet_pts)
    return KeyframeIndex(
        tuple(keyframes),
        time_base,
        start_pts,
        int(end_pts),
        max_b_frames=max_b_frames,
        uses_b_references=uses_b_references,
        monotonic_dts=monotonic_dts,
        random_access_pts=tuple(random_access_pts),
        late_pts=late_pts,
    )


def _clean_cut_keyframes(packet_pts: list[int], keyframe_positions: list[int]) -> list[int]:
    """The pts of the keyframes (at ``keyframe_positions`` in decode order) that split the
    stream in time: every packet decoded before shows earlier, every packet after shows
    later. A cut at any other keyframe puts a frame into the wrong part (#922)."""
    shown_before = [-math.inf, *itertools.accumulate(packet_pts, max)]
    shown_after = [*itertools.accumulate(reversed(packet_pts), min)][::-1] + [math.inf]
    return [
        packet_pts[position]
        for position in keyframe_positions
        if shown_before[position] < packet_pts[position] < shown_after[position + 1]
    ]


def _decode_order_cut_keyframes(
    packet_pts: list[int], keyframe_positions: list[int]
) -> list[tuple[int, tuple[int, ...]]]:
    """(pts, late frames' pts) of the keyframes (at ``keyframe_positions`` in decode order) a cut
    in decode order splits into the right parts: every packet decoded after shows at or after
    it, every packet decoded before the previous keyframe shows before it. Packets of the GOP
    just before may show at or after it (#951: the keyframe is stamped too early); these late
    frames stay in the part before."""
    shown_before = [-math.inf, *itertools.accumulate(packet_pts, max)]
    shown_after = [*itertools.accumulate(reversed(packet_pts), min)][::-1] + [math.inf]
    cuts = []
    for previous, position in zip([0, *keyframe_positions], keyframe_positions):
        keyframe = packet_pts[position]
        if shown_before[previous] < keyframe <= shown_after[position + 1]:
            cuts.append((keyframe, tuple(pts for pts in packet_pts[previous:position] if pts >= keyframe)))
    return cuts


def _dts_in_order(packet: av.Packet, previous_dts: int | None) -> bool:
    # FFmpeg derives Matroska's dts from the pts once it knows the reorder delay, so only the
    # packets before that may lack one.
    if packet.dts is None:
        return previous_dts is None
    if packet.pts is None or packet.dts > packet.pts:
        return False
    return previous_dts is None or packet.dts >= previous_dts


def _nal_framing(stream: av.VideoStream, codec: str) -> tuple[int, bool]:
    """NAL length-field size and whether packets are length-prefixed (avcC/hvcC) rather
    than Annex B."""
    extradata = bytes(stream.codec_context.extradata or b"")
    if codec == "h264" and len(extradata) > 4 and extradata[0] == 1:
        return (extradata[4] & 0x03) + 1, True
    if codec == "hevc" and len(extradata) > 21 and extradata[0] == 1:
        return (extradata[21] & 0x03) + 1, True
    return 4, False


def _nal_units(
    data: bytes,
    *,
    codec: str,
    length_size: int,
    length_prefixed: bool,
) -> tuple[tuple[int, int], ...]:
    """(offset of the unit's start code or length field, NAL unit type) per unit."""
    units: list[tuple[int, int]] = []
    if not length_prefixed:
        starts: list[tuple[int, int]] = []
        position = data.find(b"\x00\x00\x01")
        while position >= 0:
            if position > 0 and data[position - 1] == 0:
                starts.append((position - 1, 4))
            else:
                starts.append((position, 3))
            position = data.find(b"\x00\x00\x01", position + 3)
        for index, (start, prefix) in enumerate(starts):
            end = starts[index + 1][0] if index + 1 < len(starts) else len(data)
            if start + prefix < end:
                units.append((start, data[start + prefix]))
    else:
        offset = 0
        while offset + length_size <= len(data):
            size = int.from_bytes(data[offset:offset + length_size], "big")
            if size <= 0 or offset + length_size + size > len(data):
                break
            units.append((offset, data[offset + length_size]))
            offset += length_size + size
    if codec == "h264":
        return tuple((offset, header & 0x1F) for offset, header in units)
    return tuple((offset, (header >> 1) & 0x3F) for offset, header in units)


_VCL_NAL_TYPES = {"h264": frozenset(range(1, 6)), "hevc": frozenset(range(0, 32))}
# NAL units that may only open an access unit (H.264 7.4.1.2.3, HEVC 7.4.2.4.4).
_ACCESS_UNIT_START_NAL_TYPES = {
    "h264": frozenset({6, 7, 8, 9, *range(14, 19)}),
    "hevc": frozenset({32, 33, 34, 35, 39, *range(41, 45), *range(48, 56)}),
}


def _next_access_unit_offset(
    data: bytes,
    *,
    codec: str,
    length_size: int,
    length_prefixed: bool,
) -> int:
    """Where NAL units of the next picture begin in a packet that carries them after its
    own picture (some muxers store the next AUD/SEI there); ``len(data)`` when none do."""
    units = _nal_units(data, codec=codec, length_size=length_size, length_prefixed=length_prefixed)
    vcl = [i for i, (_, nal_type) in enumerate(units) if nal_type in _VCL_NAL_TYPES[codec]]
    after_picture = units[vcl[-1] + 1:] if vcl else ()
    return next(
        (offset for offset, nal_type in after_picture if nal_type in _ACCESS_UNIT_START_NAL_TYPES[codec]),
        len(data),
    )


def _is_safe_random_access_packet(
    data: bytes,
    codec: str,
    length_size: int,
    *,
    length_prefixed: bool,
) -> bool:
    if codec == "av1":
        return True
    nal_types = [
        nal_type
        for _, nal_type in _nal_units(data, codec=codec, length_size=length_size, length_prefixed=length_prefixed)
    ]
    if codec == "h264":
        return 5 in nal_types
    return any(16 <= nal_type <= 20 for nal_type in nal_types)


def segment_render_span(segment: SegmentRange, index: KeyframeIndex) -> SpliceSpan:
    """The render span of one segment alone: from the keyframe at or before it to the
    keyframe at or after it, with the segment as its one effect range."""
    effect_start = index.start_pts + round(segment.start / index.time_base)
    effect_end = index.start_pts + round(segment.end / index.time_base)
    if effect_end <= effect_start:
        raise SmartRenderCompatibilityError(
            "A selected range is shorter than one video timestamp interval",
            reason="range_too_short",
        )
    left_index = bisect.bisect_right(index.pts, effect_start) - 1
    if left_index < 0:
        raise SmartRenderCompatibilityError(
            "The first selected segment begins before the first random-access keyframe",
            reason="before_first_keyframe",
        )
    render_start = max(index.pts[left_index], index.start_pts)
    right_index = bisect.bisect_left(index.pts, effect_end)
    render_end = index.pts[right_index] if right_index < len(index.pts) else index.end_pts
    if render_end <= render_start:
        render_end = index.end_pts
    return SpliceSpan("render", render_start, render_end, ((effect_start, effect_end),))


def build_splice_plan(
    segments: tuple[SegmentRange, ...] | list[SegmentRange],
    index: KeyframeIndex,
    *,
    duration: float,
) -> SplicePlan:
    normalized = normalize_segments(segments, duration=duration)
    if not normalized:
        raise ValueError("smart rendering requires at least one segment")

    expanded: list[tuple[int, int, list[tuple[int, int]]]] = []
    for segment in normalized:
        span = segment_render_span(segment, index)
        expanded.append((span.start_pts, span.end_pts, list(span.effect_ranges), [segment]))

    merged: list[tuple[int, int, list[tuple[int, int]], list[SegmentRange]]] = []
    for start, end, effects, owners in expanded:
        if merged and (
            start < merged[-1][1]
            or (start == merged[-1][1] and len(_models(merged[-1][3] + owners)) <= 1)
        ):
            old_start, old_end, old_effects, old_owners = merged[-1]
            merged[-1] = (old_start, max(old_end, end), old_effects + effects, old_owners + owners)
        else:
            merged.append((start, end, effects, owners))
    for *_, owners in merged:
        require_one_model(tuple(owners))

    spans: list[SpliceSpan] = []
    copy_from = index.first_copyable_pts

    def add_unrendered(start: int, end: int) -> None:
        if start < min(end, copy_from):
            spans.append(SpliceSpan("reencode", start, min(end, copy_from)))
            start = copy_from
        if start < end:
            spans.append(SpliceSpan("copy", start, end))

    cursor = index.start_pts
    for start, end, effects, _owners in merged:
        add_unrendered(cursor, start)
        spans.append(SpliceSpan("render", start, end, tuple(effects)))
        cursor = end
    add_unrendered(cursor, index.end_pts)
    if (
        len(spans) == 1
        and spans[0].is_render
        and sum(segment.duration for segment in normalized) < duration - float(index.time_base)
    ):
        raise SmartRenderCompatibilityError(
            "The selected ranges have no usable safe video cut points, so they would "
            "require re-encoding the entire video",
            reason="whole_video_reencode",
        )
    return SplicePlan(index=index, spans=tuple(spans), segments=normalized)


def _run_ffmpeg(args: list[str], *, purpose: str) -> str:
    """Run ffmpeg at log level error and return what it printed."""
    command = [resolve_executable("ffmpeg"), "-hide_banner", "-y", "-loglevel", "error", *args]
    completed = subprocess.run(
        command,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **subprocess_no_window_kwargs(),
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "unknown ffmpeg error").strip()
        raise RuntimeError(f"Failed to {purpose}: {detail}")
    return completed.stderr


def _seconds(value: float) -> str:
    return f"{max(0.0, float(value)):.9f}"


def create_copy_fragment(
    source: Path,
    span: SpliceSpan,
    index: KeyframeIndex,
    destination: Path,
    *,
    codec: str,
) -> None:
    if canonical_codec(codec) == "av1":
        start = index.seconds_for_pts(span.start_pts)
        duration = float((span.end_pts - span.start_pts) * index.time_base)
        # Without -seek_timestamp, -ss and -t count from the earliest stream; the video may start after the audio.
        args = [
            "-seek_timestamp", "1",
            "-ss", _seconds(float(span.start_pts * index.time_base)),
            "-i", str(source),
            "-t", _seconds(duration),
            "-map", "0:v:0",
            "-an",
            "-c:v", "copy",
            "-avoid_negative_ts", "make_zero",
            "-f", "nut",
            str(destination),
        ]
        _run_ffmpeg(args, purpose=f"copy AV1 smart-render span at {start:.3f}s")
        return
    codec = canonical_codec(codec)
    with (
        av.open(str(source), metadata_errors="replace") as src,
        av.open(str(destination), "w", format="nut") as dst,
    ):
        in_stream = src.streams.video[0]
        out_stream = dst.add_stream_from_template(in_stream)
        length_size, length_prefixed = _nal_framing(in_stream, codec)
        src.seek(keyframe_seek_pts(src, in_stream, span.start_pts), stream=in_stream, backward=True)
        # A part between cut keyframes runs from its keyframe's packet to the next one's in decode
        # order: frames decoded before a keyframe but stamped after it stay in the part before (#951).
        started = span.start_pts not in index.pts
        ends_at_keyframe = span.end_pts in index.pts
        carried = b""
        first_pts = None
        for packet in src.demux(in_stream):
            if not packet.size:
                continue
            if index.monotonic_dts and packet.dts is not None and packet.dts >= span.end_pts:
                break
            if ends_at_keyframe and packet.is_keyframe and packet.pts == span.end_pts:
                break
            data = bytes(packet)
            cut = _next_access_unit_offset(
                data, codec=codec, length_size=length_size, length_prefixed=length_prefixed
            )
            access_unit, carried = carried + data[:cut], data[cut:]
            started = started or (packet.is_keyframe and packet.pts == span.start_pts)
            if (
                packet.pts is None
                or not started
                or packet.pts < span.start_pts
                or (packet.pts >= span.end_pts and not ends_at_keyframe)
            ):
                continue
            if first_pts is None:
                first_pts = packet.pts
            if access_unit != data:
                packet = _repacked(packet, access_unit)
            packet.pts -= span.start_pts
            if packet.dts is not None:
                packet.dts -= span.start_pts
            packet.stream = out_stream
            dst.mux(packet)
    # A copy missing its keyframe decodes nothing until the next one: fail instead of losing that GOP.
    if span.start_pts in index.pts and first_pts != span.start_pts:
        raise RuntimeError(
            f"Could not copy the video from its keyframe at {index.seconds_for_pts(span.start_pts):.3f}s; "
            "the source's timestamps do not allow an exact cut there"
        )


def _repacked(packet: av.Packet, payload: bytes) -> av.Packet:
    repacked = av.Packet(payload)
    repacked.pts, repacked.dts = packet.pts, packet.dts
    repacked.duration, repacked.time_base = packet.duration, packet.time_base
    repacked.is_keyframe = packet.is_keyframe
    return repacked


_MPEGTS_NULL_PACKET = b"\x47\x1f\xff\x10" + b"\xff" * 184


def fragment_format(codec: str) -> tuple[str, str]:
    """The muxer and file suffix normalized smart-render fragments of ``codec`` are written in."""
    return ("mpegts", ".ts") if codec in {"h264", "hevc"} else ("matroska", ".mkv")


def normalize_fragment(source: Path, destination: Path, *, codec: str) -> None:
    bitstream_filter = {
        "h264": "h264_mp4toannexb,dump_extra=freq=keyframe",
        "hevc": "hevc_mp4toannexb,dump_extra=freq=keyframe",
        "av1": "av1_metadata=td=insert,dump_extra=freq=keyframe",
    }[codec]
    muxer, _ = fragment_format(codec)
    if muxer == "mpegts":
        # MP4 shortens the track if a copied tail has more decode delay than the
        # first part. Give each part at least two frames of lead, keeping every PTS.
        bitstream_filter += ",setts=pts=PTS:dts='DTS-if(eq(N,0),st(0,max(0,2*DURATION-STARTPTS+STARTDTS)),ld(0))'"
    container_args = ["-muxdelay", "0"] if muxer == "mpegts" else ["-avoid_negative_ts", "make_zero"]
    _run_ffmpeg(
        [
            "-i", str(source),
            "-map", "0:v:0",
            "-map_metadata", "-1",
            "-an",
            "-c:v", "copy",
            "-bsf:v", bitstream_filter,
            *container_args,
            "-f", muxer,
            str(destination),
        ],
        purpose=f"normalize smart-render fragment {source.name}",
    )
    if muxer == "mpegts":
        # ffmpeg can't recognize a TS shorter than ~11 packets, so concat would skip a span of a few
        # tiny frames (#733). Null packets (PID 0x1FFF) carry nothing and every demuxer drops them.
        with retry_while_file_busy(lambda: destination.open("ab")) as fragment:
            fragment.write(_MPEGTS_NULL_PACKET * 16)


def _quote_concat_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "'\\''")


def concatenate_fragments(
    fragments: list[tuple[Path, Fraction | float]],
    *,
    manifest: Path,
    destination: Path,
    codec: str,
) -> None:
    lines = ["ffconcat version 1.0"]
    # ffconcat stores durations in microseconds. Round absolute boundaries so the
    # sub-microsecond remainder carries into the next part instead of accumulating.
    elapsed = Fraction()
    start_us = 0
    for path, duration in fragments:
        elapsed += Fraction(duration)
        end_us = round(elapsed * 1_000_000)
        seconds, micros = divmod(end_us - start_us, 1_000_000)
        lines.append(f"file '{_quote_concat_path(path)}'")
        lines.append(f"duration {seconds}.{micros:06d}")
        start_us = end_us
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    muxer, _ = fragment_format(codec)
    muxer_args = ["-muxdelay", "0"] if muxer == "mpegts" else []
    errors = _run_ffmpeg(
        [
            "-f", "concat",
            "-safe", "0",
            "-i", str(manifest),
            "-map", "0:v:0",
            "-an",
            "-c:v", "copy",
            *muxer_args,
            "-f", muxer,
            str(destination),
        ],
        purpose="concatenate smart-render video fragments",
    )
    if "Impossible to open" in errors:
        # The concat demuxer skips a fragment it can't open and still exits 0.
        raise RuntimeError(f"Failed to concatenate smart-render video fragments: {errors.strip()}")


def mux_final_output(
    video: Path,
    source: Path,
    destination: Path,
    *,
    codec: str,
    comment: str,
) -> None:
    """Mux the assembled ``video`` with every stream, tag and chapter of ``source``; ``comment``
    replaces the source's comment tag, which it keeps inside (``settings_tag.with_source_comment``)."""
    temporary = destination.with_name(f".{destination.stem}.smart-render{destination.suffix}")
    # MOV and MP4 each take audio codecs the other refuses (FLAC, Opus vs. QuickTime ones): keep the source's kind.
    audio_suffix = ".mov" if source.suffix.lower() == ".mov" else ".mp4"
    audio_without_lead_in = destination.with_name(f".{destination.stem}.smart-render-audio{audio_suffix}")
    try:
        args = _final_mux_args(
            video, source, destination, codec=codec, comment=comment, audio_without_lead_in=audio_without_lead_in
        )
        args.append(str(temporary))
        _run_ffmpeg(args, purpose=f"mux smart-render output {destination.name}")
        retry_while_file_busy(lambda: os.replace(temporary, destination))
    finally:
        for leftover in (temporary, audio_without_lead_in):
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                log.warning("Could not remove temporary output %s", leftover)


def _final_mux_args(
    video: Path, source: Path, destination: Path, *, codec: str, comment: str, audio_without_lead_in: Path
) -> list[str]:
    """``mux_final_output``'s ffmpeg arguments up to the output file. Source audio whose copy
    would carry a later edit's lead-in is first copied to ``audio_without_lead_in`` without it."""
    output_format = OUTPUT_MUXERS[destination.suffix.lower()]
    with av.open(str(source), metadata_errors="replace") as container:
        comment = with_source_comment(comment, container.metadata)
        log.info("%s settings: %s", destination.name, comment)
        primary_video = container.streams.video[0]
        # ffmpeg starts each input at its earliest stream: the assembled video at 0, the source's
        # audio where it began, so a video that began later needs that delay put back.
        args = [
            "-itsoffset", _seconds(video_start_delay(container, primary_video)),
            "-i", str(video),
            "-i", str(source),
        ]
        plan = source_stream_plan(
            container,
            video_index=primary_video.index,
            output_format=output_format,
            output_suffix=destination.suffix,
        )
        log_stream_plan(plan, destination.suffix)
        carried = [action for action in plan if action.kind != "skip"]
        lead_in_audio = [
            action.stream.index
            for action in carried
            if action.kind in ("copy", "copy_adts_to_asc")
            and action.stream.type == "audio"
            and has_later_edit_lead_in(action.stream)
        ]
        if lead_in_audio:
            _copy_audio_without_later_edit_lead_in(source, lead_in_audio, audio_without_lead_in)
            with av.open(str(audio_without_lead_in)) as copied:
                # ffmpeg starts this input at its own first audio too: put back where it began in the source.
                copied_audio_delay = Fraction(copied.start_time - container.start_time, av.time_base)
            args += ["-itsoffset", _seconds(copied_audio_delay), "-i", str(audio_without_lead_in)]
        args += ["-map", "0:v:0"]
        for action in carried:
            if action.stream.index in lead_in_audio:
                args += ["-map", f"2:{lead_in_audio.index(action.stream.index)}"]
            else:
                args += ["-map", f"1:{action.stream.index}"]

        creation_time = output_creation_time(datetime.now(timezone.utc))
        args += [
            "-map_metadata", "1",
            "-metadata", f"comment={comment}",
            "-metadata", f"{CREATION_TIME}={creation_time}",
            "-map_metadata:s:v:0", "1:s:v:0",
            "-map_chapters", "1",
            "-c", "copy",
        ]
        for output_index, action in enumerate(carried, start=1):
            args += [
                f"-map_metadata:s:{output_index}",
                f"1:s:{action.stream.index}",
            ]
        for output_index, stream in enumerate([primary_video, *(action.stream for action in carried)]):
            if CREATION_TIME in stream.metadata:
                args += [f"-metadata:s:{output_index}", f"{CREATION_TIME}={creation_time}"]
        audio = [action for action in carried if action.stream.type == "audio"]
        for output_index, action in enumerate(audio):
            if action.kind == "encode":
                args += aac_reencode_args(output_index)
            elif action.kind == "copy_adts_to_asc":
                args += [f"-bsf:a:{output_index}", "aac_adtstoasc"]
        subtitles = [action for action in carried if action.stream.type == "subtitle"]
        for output_index, action in enumerate(subtitles):
            if action.kind == "encode":
                args += [f"-c:s:{output_index}", action.codec]
    if destination.suffix.lower() in MOV_SUFFIXES:
        tag = {"h264": "avc3", "hevc": "hev1", "av1": "av01"}[codec]
        args += ["-tag:v:0", tag, "-movflags", "+faststart"]
    return args


def _copy_audio_without_later_edit_lead_in(source: Path, stream_indices: list[int], destination: Path) -> None:
    """Copy the audio streams at ``stream_indices`` of ``source`` into a MOV or MP4 (by the suffix of
    ``destination``), leaving out every later edit's lead-in (``EditLeadIn``). The copy keeps each
    stream's start, so the opening lead-in stays hidden behind it."""
    with (
        av.open(str(source), metadata_errors="replace") as src,
        av.open(str(destination), "w") as dst,
    ):
        for stream in src.streams:
            if stream.index not in stream_indices:
                stream.discard = Discard.all  # the demuxer then reads only the audio's own bytes
        copies = {index: dst.add_stream_from_template(src.streams[index], opaque=True) for index in stream_indices}
        for index, copy in copies.items():
            # The final mux takes each copied stream's disposition from this file.
            copy.disposition = src.streams[index].disposition
        lead_ins = {index: EditLeadIn() for index in stream_indices}
        for packet in src.demux([src.streams[index] for index in stream_indices]):
            if packet.size and not lead_ins[packet.stream.index].is_later(packet):
                packet.stream = copies[packet.stream.index]
                dst.mux(packet)
