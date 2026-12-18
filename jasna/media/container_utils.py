# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from io import BytesIO
from typing import Literal

import av
from av.codec.codec import Properties

from jasna.media.audio_utils import needs_audio_reencode

logger = logging.getLogger(__name__)

_MOV_FORMATS = frozenset({"mov", "mp4", "m4a", "3gp", "3g2", "mj2"})
OUTPUT_MUXERS = {".mp4": "mp4", ".mkv": "matroska", ".mov": "mov"}
"""The video file types Jasna writes, by suffix, and the FFmpeg muxer of each."""
MOV_SUFFIXES = frozenset(suffix for suffix, muxer in OUTPUT_MUXERS.items() if muxer in _MOV_FORMATS)
CREATION_TIME = "creation_time"


def video_start_delay(container: av.container.InputContainer, video: av.VideoStream) -> float:
    """Seconds from the start of ``container`` (its earliest stream) to the start of ``video``."""
    if video.start_time is None or container.start_time is None:
        return 0.0
    return float(video.start_time * video.time_base - Fraction(container.start_time, av.time_base))


@dataclass(frozen=True)
class StreamAction:
    """What an output does with one source stream: ``copy`` it (``copy_adts_to_asc``: through
    FFmpeg's ``aac_adtstoasc`` filter), ``encode`` it to ``codec``, or ``skip`` it for ``reason``."""

    stream: av.stream.Stream
    kind: Literal["copy", "copy_adts_to_asc", "encode", "skip"]
    codec: str | None = None
    reason: str | None = None


def source_stream_plan(
    source: av.container.InputContainer,
    *,
    video_index: int,
    output_format: str,
    output_suffix: str,
) -> list[StreamAction]:
    """The action for every stream of ``source`` an ``output_format`` output carries besides the
    video at ``video_index``. A MOV chapter track is left out: the muxer rebuilds it from the chapters."""
    source_formats = set(source.format.name.split(","))
    chapters = source.chapters()
    # A copy needs what PyAV's add_stream_from_template accepts, which is wider than
    # supported_codecs for muxers that cannot say (MPEG-TS), so ask a throwaway output.
    with av.open(BytesIO(), "w", format=output_format) as probe:
        return [
            _stream_action(stream, probe, output_suffix)
            for stream in source.streams
            if stream.index != video_index
            and not is_mov_chapter_stream(stream, source_formats=source_formats, chapters=chapters)
        ]


def _stream_action(
    stream: av.stream.Stream,
    probe: av.container.OutputContainer,
    output_suffix: str,
) -> StreamAction:
    output_formats = set(probe.format.name.split(","))
    if stream.type == "attachment" and "matroska" not in output_formats:
        return StreamAction(stream, "skip", reason=f"{output_suffix} output does not support attachments")
    if stream.codec_context is None and stream.type != "attachment":
        return StreamAction(stream, "skip", reason="it has no copyable codec")
    if stream.type == "audio" and needs_audio_reencode(
        stream.codec_context.name, output_suffix, probe.supported_codecs
    ):
        return StreamAction(stream, "encode", codec="aac")
    try:
        probe.add_stream_from_template(stream, opaque=True)
    except ValueError as exc:
        transcode_codec = subtitle_transcode_codec(
            stream.codec_context.name,
            output_formats=output_formats,
            supported_codecs=probe.supported_codecs,
        )
        if stream.type != "subtitle" or transcode_codec is None:
            return StreamAction(stream, "skip", reason=str(exc))
        return StreamAction(stream, "encode", codec=transcode_codec)
    if (
        stream.type == "audio"
        and stream.codec_context.name == "aac"
        and output_formats & {"mp4", "mov"}
        and stream.codec_context.extradata
    ):
        return StreamAction(stream, "copy_adts_to_asc")
    return StreamAction(stream, "copy")


def log_stream_plan(plan: list[StreamAction], output_suffix: str) -> None:
    for action in plan:
        if action.kind == "skip":
            logger.warning("Skipping %s stream %s: %s", action.stream.type, action.stream.index, action.reason)
        elif action.kind == "encode":
            logger.info(
                "re-encoding %s %s -> %s for %s",
                action.stream.type,
                action.stream.codec_context.name,
                action.codec,
                output_suffix,
            )


def is_mov_chapter_stream(
    stream,
    *,
    source_formats: Collection[str],
    chapters: Collection[object],
) -> bool:
    if (
        not chapters
        or not set(source_formats) & _MOV_FORMATS
        or stream.type != "data"
        or stream.codec_context is not None
        or getattr(stream, "name", None) != "bin_data"
    ):
        return False
    handler = stream.metadata.get("handler_name", "").casefold()
    return "subtitle" in handler or "chapter" in handler


def output_creation_time(processed_at: datetime) -> str:
    """The ``creation_time`` an output claims: when Jasna wrote it, not when the source was
    made, so restored files sort by processing date. FFmpeg's form: UTC ISO 8601, microseconds, Z."""
    return processed_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def with_output_creation_time(source_tags: Mapping[str, str], creation_time: str) -> dict[str, str]:
    """``source_tags`` copied to an output stream, a ``creation_time`` among them replaced."""
    return {key: creation_time if key == CREATION_TIME else value for key, value in source_tags.items()}


# Tags that describe how the source stream was encoded (its encoder, Matroska statistics);
# wrong once Jasna encodes the stream again. mkvmerge may suffix them with a language.
_SOURCE_ENCODING_TAGS = frozenset({
    "ENCODER", "VENDOR_ID", "BPS", "DURATION", "NUMBER_OF_FRAMES", "NUMBER_OF_BYTES",
    "_STATISTICS_TAGS", "_STATISTICS_WRITING_APP", "_STATISTICS_WRITING_DATE_UTC",
})


def reencoded_stream_tags(source_tags: Mapping[str, str], creation_time: str) -> dict[str, str]:
    """``with_output_creation_time`` for a stream Jasna encodes again: without the source's encoding tags."""
    return {
        key: value
        for key, value in with_output_creation_time(source_tags, creation_time).items()
        if key.upper().split("-", 1)[0] not in _SOURCE_ENCODING_TAGS
    }


def subtitle_transcode_codec(
    codec_name: str | None,
    *,
    output_formats: Collection[str],
    supported_codecs: Collection[str],
) -> str | None:
    if not codec_name or codec_name in supported_codecs:
        return None
    try:
        codec = av.Codec(codec_name, "r")
    except ValueError:
        return None
    if not codec.properties & Properties.TEXT_SUB.value:
        return None
    if "webm" in output_formats:
        candidate = "webvtt"
    elif set(output_formats) & {"mp4", "mov"}:
        candidate = "mov_text"
    elif "matroska" in output_formats:
        candidate = "ass"
    else:
        return None
    return candidate if candidate in supported_codecs else None


class EditLeadIn:
    """Spots the lead-in FFmpeg's MOV reader hands out before every edit of a track but the first:
    up to a second of audio to prime the decoder, marked discard and stamped back over the edit
    before. A copy hides only the lead-in before the track's first kept packet (behind the output's
    start offset); a later one would be heard again (#982). Takes one stream's packets or index
    entries in order."""

    def __init__(self) -> None:
        self._started = False

    def is_later(self, packet: av.Packet | av.index.IndexEntry) -> bool:
        if not packet.is_discard:
            self._started = True
            return False
        return self._started


def has_later_edit_lead_in(stream: av.stream.Stream) -> bool:
    """Whether a copy of ``stream`` would carry a later edit's lead-in. Reads only the index the
    demuxer built when it opened the file."""
    lead_in = EditLeadIn()
    return any(lead_in.is_later(entry) for entry in stream.index_entries)


def demux_video(container, stream):
    # ASF video packets carry only a decode timestamp. VC-1 Advanced cannot
    # signal whether it uses B-frames, so FFmpeg assumes a one-frame delay and
    # fills each pts with the next packet's dts: video would start one frame
    # late. Windows Media encoders write each frame's own time, as VALI reads it.
    restamp = container.format.name == "asf" and stream.codec_context.name == "vc1"
    for packet in container.demux(stream):
        if restamp:
            packet.pts = packet.dts
        yield packet


def keyframe_seek_pts(container, stream, target_pts: int) -> int:
    """The timestamp to seek ``stream`` to so demuxing starts at a keyframe shown at or before
    ``target_pts``. Most demuxers land a seek on such a keyframe. MPEG-TS seeks by decode time
    and takes every packet for a keyframe, so its seek lands mid-GOP, past a keyframe whose
    B-frames delay its pts. A target a few frames before such a keyframe can also land on that
    keyframe, shown after the target. In both cases, step back until a keyframe shown at or
    before the target shows up and seek to its decode time."""
    container.seek(target_pts, stream=stream, backward=True)
    landing = next(demux_video(container, stream), None)
    if landing is None or (landing.is_keyframe and (landing.pts is None or landing.pts <= target_pts)):
        return target_pts
    step = round(1 / stream.time_base)
    while True:
        seek_pts = target_pts - step
        container.seek(seek_pts, stream=stream, backward=True)
        keyframe_dts = None
        landing_dts = None
        for packet in demux_video(container, stream):
            if packet.dts is None:
                continue
            if landing_dts is None:
                landing_dts = packet.dts
            if packet.dts > target_pts:
                break
            if packet.is_keyframe and packet.pts is not None and packet.pts <= target_pts:
                keyframe_dts = packet.dts
        if keyframe_dts is not None:
            return keyframe_dts
        # A seek before the first packet lands on it: the whole start was searched.
        if landing_dts is None or landing_dts > seek_pts:
            return seek_pts
        step *= 2


def keyframe_pts_before(path: str, target_pts: int) -> int:
    """The pts of the keyframe a decoder seeking to ``target_pts`` in ``path`` starts at, as the
    readers seek (``keyframe_seek_pts``). ``target_pts`` when the seek fails or finds no packet with
    a pts: the reader's own seek then decides, and falls back to reading when it fails too."""
    try:
        with av.open(path, metadata_errors="replace") as container:
            stream = container.streams.video[0]
            container.seek(keyframe_seek_pts(container, stream, target_pts), stream=stream, backward=True)
            packet = next(demux_video(container, stream), None)
    except av.FFmpegError as error:
        logger.warning("Cannot find the keyframe before pts %d: %s", target_pts, error)
        return target_pts
    return target_pts if packet is None or packet.pts is None else packet.pts


def idle_decoder_threads(codec_context: av.CodecContext) -> None:
    """Let the decoder's worker threads finish before its context is freed. PyAV frees a context
    while holding the GIL; with FFmpeg logging on (``log_ffmpeg_errors``) a worker that logs at
    that moment waits for the GIL, and the free waits for the worker."""
    if codec_context.is_open:
        codec_context.flush_buffers()
