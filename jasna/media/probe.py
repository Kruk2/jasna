# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Video stream metadata read through ffprobe."""
from __future__ import annotations

import itertools
import json
import logging
import subprocess
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

from jasna.os_utils import resolve_executable, subprocess_no_window_kwargs
from jasna.session_config import DeinterlaceName

if TYPE_CHECKING:
    from av.video.reformatter import Colorspace as AvColorspace, ColorRange as AvColorRange

logger = logging.getLogger(__name__)

FieldOrder = Literal["tff", "bff"]

_SAMPLE_POINTS = (0.0, 0.25, 0.5, 0.75)
_FIELD_ORDER_SAMPLE_FRAMES = 24
_COMBED_SHARE = 0.3
_DEINTERLACE_HELPS_SHARE = 0.25
_COMB_RATIO_DROP = 0.05
# Columns of the picture centre the combing test reads; enough texture, a fraction of the work.
_COMB_SAMPLE_WIDTH = 640
# Interlaced formats end at 1080i, so taller videos skip the picture check.
_INTERLACED_MAX_HEIGHT = 1088


# 8- and 10-bit 4:2:0, the layouts hardware decoding and smart rendering read; "" is a stream
# whose pixel format ffprobe could not name.
NATIVE_420_FORMATS = frozenset({"", "yuv420p", "yuvj420p", "nv12", "yuv420p10le", "p010le"})


class UnsupportedVideoError(Exception):
    pass


@dataclass(frozen=True)
class ColorSpace:
    """A YUV matrix Jasna converts: the name its RGB kernels use, the ffprobe names it reads
    from, and the H.273 matrix, primaries and transfer codes an output of it is tagged with."""
    name: str
    ffprobe_names: frozenset[str]
    matrix: int
    primaries: int
    transfer: int


# Keyed by PyAV ``Colorspace`` member name.
COLOR_SPACES = {
    "ITU709": ColorSpace("bt709", frozenset({"bt709"}), 1, 1, 1),
    "ITU601": ColorSpace("bt601", frozenset({"bt601", "bt470bg", "smpte170m"}), 6, 6, 6),
    # bt2020nc matrix, bt2020 primaries, bt2020-10 transfer
    "BT2020": ColorSpace("bt2020", frozenset({"bt2020", "bt2020nc", "bt2020_ncl"}), 9, 9, 14),
}
# RGB-coded video ("gbr") is converted to YUV by Jasna, so it takes the untagged default.
_UNTAGGED_MATRICES = frozenset({"", "unknown", "gbr"})


def color_space_of(color_space: AvColorspace) -> ColorSpace:
    return COLOR_SPACES[color_space.name]


def probed_color_space_name(ffprobe_name: str, width: int, height: int) -> str:
    """The ``COLOR_SPACES`` key of a stream's ffprobe matrix name. Untagged video follows the
    players' convention: BT.709 from 1280 wide or above 576 lines (HD), BT.601 below. So does a
    matrix Jasna has no conversion for, with a warning."""
    ffprobe_name = ffprobe_name.lower()
    for key, color_space in COLOR_SPACES.items():
        if ffprobe_name in color_space.ffprobe_names:
            return key
    default = "ITU709" if width >= 1280 or height > 576 else "ITU601"
    if ffprobe_name not in _UNTAGGED_MATRICES:
        logger.warning(
            "Color space %r is not supported; reading the video as %s, so its colors can be slightly off",
            ffprobe_name,
            COLOR_SPACES[default].name,
        )
    return default


@dataclass
class VideoMetadata:
    video_file: str
    video_height: int
    video_width: int
    video_fps: float
    average_fps: float
    video_fps_exact: Fraction
    codec_name: str
    duration: float
    time_base: Fraction
    start_pts: int
    color_range: AvColorRange
    color_space: AvColorspace
    num_frames: int
    is_10bit: bool
    sample_aspect_ratio: Fraction = Fraction(1, 1)
    pixel_format: str = ""
    profile: str = ""
    field_order: str = ""
    color_primaries: str = ""
    color_transfer: str = ""
    stereo_layout: str = ""
    spherical_projection: str = ""
    video_bitrate: int = 0
    interlaced_field_order: FieldOrder | None = None
    field_rate: bool = False
    """Each field of the interlaced picture is a frame of its own (double-rate deinterlacing):
    ``time_base`` is half the file's, so ``start_pts``, the frame rates and ``num_frames`` count
    fields. The ``coded_*`` properties give the file's own values."""
    constant_frame_ticks: int | None = None
    """How long every frame lasts, in ``time_base`` ticks, when the container gives all frames
    one duration and their timestamps keep to that pace (``constant_frame_ticks``); None on
    variable-frame-rate video. Such a video is paced by that duration even where a frame's own
    timestamp is off it."""

    @property
    def coded_time_base(self) -> Fraction:
        return self.time_base * 2 if self.field_rate else self.time_base

    @property
    def coded_start_pts(self) -> int:
        return self.start_pts // 2 if self.field_rate else self.start_pts

    @property
    def coded_num_frames(self) -> int:
        return self.num_frames // 2 if self.field_rate else self.num_frames

    @property
    def mean_fps(self) -> float:
        """Frames per second on average. On variable-frame-rate video ``video_fps`` (r_frame_rate)
        is only the timestamp grid and can be far above the rate frames arrive at."""
        return self.average_fps or self.video_fps


# Packets read from the start of a video to tell whether every frame lasts the same time.
_PACING_PROBE_PACKETS = 300
# The last of those packets can precede frames shown before them (B-frames), so the highest
# timestamps read have gaps that later packets fill.
_PACING_REORDER_TAIL = 16
# How far the frame duration may be from the frame rate's and from the timestamps' average
# pace: this share of it, or the half tick a coarse time base rounds by.
_PACING_RATE_TOLERANCE = 0.005
# A timestamp this many frames off the even pace no longer belongs to it.
PACING_MAX_FRAMES_OFF = 2


def constant_frame_ticks(
    packets: Sequence[tuple[int | None, int | None]], frame_ticks: Fraction
) -> int | None:
    """The ticks every frame lasts, from the ``(pts, duration)`` of a video's first packets and
    one frame of its frame rate in ticks; None when its frames are not paced by one duration:
    durations that differ by more than a tick of rounding or are not the frame rate's,
    timestamps that run at another rate, or one more than ``PACING_MAX_FRAMES_OFF`` frames off
    the even pace."""
    if any(pts is None or not duration for pts, duration in packets):
        return None
    shown = sorted(pts for pts, _ in packets)[:-_PACING_REORDER_TAIL]
    durations = Counter(duration for _, duration in packets)
    if len(shown) < 2 or max(durations) - min(durations) > 1:
        return None
    ticks = durations.most_common(1)[0][0]
    pace = (shown[-1] - shown[0]) / (len(shown) - 1)
    close = max(0.5, ticks * _PACING_RATE_TOLERANCE)
    if abs(frame_ticks - ticks) > close or abs(pace - ticks) > close:
        return None
    furthest = max(abs(pts - shown[0] - index * pace) for index, pts in enumerate(shown))
    return ticks if furthest <= PACING_MAX_FRAMES_OFF * ticks else None


def resolve_video_start_pts(stream_start_time: int | None, metadata_start_pts: int) -> int:
    if stream_start_time is not None:
        return int(stream_start_time)
    return metadata_start_pts

def _frame_count_from_container(path: str) -> int:
    import cv2
    cap = cv2.VideoCapture(path)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return int(frame_count)


def is_stream_10bit(json_video_stream: dict) -> bool:
    bprs = json_video_stream.get('bits_per_raw_sample')
    if isinstance(bprs, (int, float)):
        return int(bprs) == 10
    if isinstance(bprs, str) and bprs.strip() == "10":
        return True
    pix_fmt = (json_video_stream.get('pix_fmt') or '').lower()
    ten_bit_markers = (
        'p10',
        'p010',
        'v210',
        'rgb10', 'bgr10', 'x2rgb10', 'x2bgr10', 'yuv10', 'gray10'
    )
    return any(marker in pix_fmt for marker in ten_bit_markers)

def parse_sample_aspect_ratio(json_video_stream: dict) -> Fraction:
    text = json_video_stream.get('sample_aspect_ratio') or ''
    num, sep, den = text.partition(':')
    if sep and num.isdigit() and den.isdigit() and int(num) > 0 and int(den) > 0:
        return Fraction(int(num), int(den))
    return Fraction(1, 1)


def parse_video_bitrate(json_video_stream: dict, json_video_format: dict) -> int:
    """Video bitrate in bits/s, or 0 when no source reports one."""
    tags = json_video_stream.get("tags") or {}
    candidates = (
        json_video_stream.get("bit_rate"),
        tags.get("BPS"),
        tags.get("BPS-eng"),
        # Container rate counts audio too, so it slightly overstates the video
        # stream. Matroska muxers routinely omit the per-stream rate, and an
        # ceiling that is a few percent loose beats having none at all.
        json_video_format.get("bit_rate"),
    )
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            value = int(float(candidate))
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 0


def parse_spatial_metadata(json_video_stream: dict) -> tuple[str, str]:
    stereo_layout = ""
    spherical_projection = ""
    for side_data in json_video_stream.get("side_data_list") or ():
        side_data_type = str(side_data.get("side_data_type") or "").lower()
        if side_data_type == "stereo 3d":
            stereo_layout = str(side_data.get("type") or "")
        elif side_data_type == "spherical mapping":
            spherical_projection = str(side_data.get("projection") or "")
    tags = json_video_stream.get("tags") or {}
    if not stereo_layout:
        stereo_layout = str(tags.get("stereo_mode") or "")
    if not spherical_projection:
        spherical_projection = str(tags.get("projection") or "")
    return stereo_layout, spherical_projection


def _ffprobe_video_json(path: str, *options: str) -> dict:
    cmd = [resolve_executable("ffprobe"), "-v", "error", "-print_format", "json", "-select_streams", "v", *options, path]
    p = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        **subprocess_no_window_kwargs(),
    )
    out, err = p.communicate()
    if p.returncode != 0:
        stdout_text = (out or b"").decode(errors="replace")
        stderr_text = (err or b"").decode(errors="replace")
        logger.error(
            "ffprobe failed (exit code %s). stdout:\n%s\nstderr:\n%s",
            p.returncode,
            stdout_text,
            stderr_text,
        )
        raise RuntimeError(f"error running ffprobe: {stderr_text.strip()}. Code: {p.returncode}, cmd: {cmd}")
    return json.loads(out)


def _video_packet_count(path: str) -> int:
    """Reads the whole file, so only for videos whose container gives no frame count or duration."""
    json_output = _ffprobe_video_json(path, "-count_packets", "-show_entries", "stream=nb_read_packets")
    return int(json_output["streams"][0]["nb_read_packets"])


def _comb_ratio(luma) -> float:
    """How much rows differ from their neighbour against rows two apart: about 0.65 on
    progressive pictures, higher where the two fields of a frame disagree."""
    neighbour = (luma[1:-1] - luma[:-2]).abs().float().mean()
    two_apart = (luma[2:] - luma[:-2]).abs().float().mean()
    return float(neighbour / two_apart.clamp_min(1e-3))


def sampled_frames(
    container, stream, start_pts: int, time_base: Fraction, duration: float, count: int
) -> Iterator[list]:
    """Up to ``count`` decoded frames from each of four points of the video, each run starting at
    the keyframe shown at or before its point. A point whose frames fail to decode (a damaged
    packet) is left out."""
    import av

    from jasna.media.container_utils import keyframe_seek_pts

    for fraction in _SAMPLE_POINTS:
        target_pts = start_pts + int(duration * fraction / time_base)
        container.seek(keyframe_seek_pts(container, stream, target_pts), stream=stream, backward=True)
        try:
            frames = list(itertools.islice(container.decode(stream), count))
        except av.InvalidDataError as error:
            logger.debug("Skipped a damaged sample point of %s: %s", container.name, error)
            continue
        yield frames


def combed_field_order(path: str, start_pts: int, time_base: Fraction, duration: float) -> FieldOrder | None:
    """The field order of a video whose picture is interlaced, or None when it is progressive.

    Containers and frame flags call progressive video interlaced and the other way round, so
    the picture decides, a few frames at four points of the video. It counts as interlaced when
    FFmpeg's ``idet`` votes at least ``_COMBED_SHARE`` of the frames it decides on interlaced and
    deinterlacing visibly removes combing from at least ``_DEINTERLACE_HELPS_SHARE`` of the
    frames. ``idet`` alone also votes for smooth moving gradients; the second test rejects them.
    The order is ``idet``'s majority."""
    import av
    import torch

    from jasna.media.container_utils import idle_decoder_threads
    from jasna.media.deinterlace import bwdif_plane

    votes = {"tff": 0, "bff": 0, "progressive": 0, "undetermined": 0}
    helped = judged = 0
    with av.open(path, metadata_errors="replace") as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        try:
            for frames in sampled_frames(container, stream, start_pts, time_base, duration, _FIELD_ORDER_SAMPLE_FRAMES):
                graph = av.filter.Graph()
                source = graph.add_buffer(template=stream)
                idet = graph.add("idet")
                sink = graph.add("buffersink")
                source.link_to(idet)
                idet.link_to(sink)
                graph.configure()
                lumas = []
                for frame in frames:
                    graph.push(frame)
                    while True:
                        try:
                            votes[graph.pull().metadata["lavfi.idet.single.current_frame"]] += 1
                        except (av.BlockingIOError, av.EOFError):
                            break
                    luma = torch.from_numpy(frame.to_ndarray(format="gray")).to(torch.int32)
                    left = max(0, (luma.shape[1] - _COMB_SAMPLE_WIDTH) // 2)
                    lumas.append(luma[:, left:left + _COMB_SAMPLE_WIDTH])
                for index in range(1, len(lumas) - 1):
                    rebuilt = bwdif_plane(lumas[index - 1], lumas[index], lumas[index + 1], 0, False, False, 255)
                    helped += _comb_ratio(lumas[index]) - _comb_ratio(rebuilt) > _COMB_RATIO_DROP
                    judged += 1
        finally:
            idle_decoder_threads(stream.codec_context)
    combed = votes["tff"] + votes["bff"]
    decided = combed + votes["progressive"]
    if not decided or combed < _COMBED_SHARE * decided or helped < _DEINTERLACE_HELPS_SHARE * judged:
        return None
    return "tff" if votes["tff"] >= votes["bff"] else "bff"


def get_video_meta_data(path: str) -> VideoMetadata:
    from av.video.reformatter import Colorspace as AvColorspace, ColorRange as AvColorRange
    json_output = _ffprobe_video_json(
        path, "-show_streams", "-show_format",
        "-show_entries", "packet=stream_index,pts,duration", "-read_intervals", f"%+#{_PACING_PROBE_PACKETS}",
    )
    json_video_stream = json_output["streams"][0]
    json_video_format = json_output["format"]
    first_packets = [
        (packet.get("pts"), packet.get("duration"))
        for packet in json_output.get("packets", ())
        if packet.get("stream_index") == json_video_stream["index"]
    ]

    # avg_frame_rate is 0/0 when ffprobe cannot count the frames.
    avg_num, avg_den = (int(num) for num in json_video_stream['avg_frame_rate'].split("/"))
    average_fps = avg_num / avg_den if avg_den else float(avg_num)
    fps_exact = Fraction(json_video_stream['r_frame_rate'])
    fps = float(fps_exact)
    time_base = Fraction(json_video_stream['time_base'])
    start_pts = int(json_video_stream.get('start_pts') or 0)
    range_name = (json_video_stream.get("color_range") or "").lower()
    color_range = (
        AvColorRange.JPEG
        if range_name in {"pc", "jpeg", "full"}
        else AvColorRange.MPEG
    )
    width, height = int(json_video_stream["width"]), int(json_video_stream["height"])
    color_space = AvColorspace[
        probed_color_space_name(json_video_stream.get("color_space") or "", width, height)
    ]

    num_frames = int(json_video_stream.get('nb_frames', 0))
    if num_frames == 0:
        num_frames = _frame_count_from_container(path)
    if num_frames <= 0:
        num_frames = _video_packet_count(path)
    container_duration = json_video_stream.get('duration') or json_video_format.get('duration')
    duration = float(container_duration) if container_duration else num_frames / (average_fps or fps)
    is_10bit = is_stream_10bit(json_video_stream)
    stereo_layout, spherical_projection = parse_spatial_metadata(json_video_stream)

    metadata = VideoMetadata(
        video_file=path,
        video_height=height,
        video_width=width,
        video_fps=fps,
        average_fps=average_fps,
        video_fps_exact=fps_exact,
        codec_name=json_video_stream['codec_name'],
        duration=duration,
        time_base=time_base,
        start_pts=start_pts,
        color_range=color_range,
        color_space=color_space,
        num_frames=num_frames,
        is_10bit=is_10bit,
        sample_aspect_ratio=parse_sample_aspect_ratio(json_video_stream),
        pixel_format=str(json_video_stream.get("pix_fmt") or ""),
        profile=str(json_video_stream.get("profile") or ""),
        field_order=str(json_video_stream.get("field_order") or ""),
        color_primaries=str(json_video_stream.get("color_primaries") or ""),
        color_transfer=str(json_video_stream.get("color_transfer") or ""),
        stereo_layout=stereo_layout,
        spherical_projection=spherical_projection,
        video_bitrate=parse_video_bitrate(json_video_stream, json_video_format),
        constant_frame_ticks=constant_frame_ticks(first_packets, 1 / (fps_exact * time_base)),
    )
    return metadata


def restoration_metadata(path: str, deinterlace: DeinterlaceName) -> VideoMetadata:
    """The probe result a restoration job reads the video with: with deinterlacing on, it also
    says whether the picture is interlaced, which takes a second or two of decoding. With
    ``double`` an interlaced video counts in fields (``VideoMetadata.field_rate``)."""
    metadata = get_video_meta_data(path)
    if deinterlace == "off" or metadata.video_height > _INTERLACED_MAX_HEIGHT:
        return metadata
    field_order = combed_field_order(path, metadata.start_pts, metadata.time_base, metadata.duration)
    metadata = replace(metadata, interlaced_field_order=field_order)
    return field_rate_metadata(metadata) if deinterlace == "double" and field_order is not None else metadata


def field_rate_metadata(metadata: VideoMetadata) -> VideoMetadata:
    """``metadata`` of an interlaced video counted in fields, one frame each."""
    return replace(
        metadata,
        field_rate=True,
        time_base=metadata.time_base / 2,
        start_pts=metadata.start_pts * 2,
        video_fps=metadata.video_fps * 2,
        average_fps=metadata.average_fps * 2,
        video_fps_exact=metadata.video_fps_exact * 2,
        num_frames=metadata.num_frames * 2,
    )
