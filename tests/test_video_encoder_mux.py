"""Behavioral tests for the PyAV-based VideoEncoder muxing: color tags,
audio copy vs aac fallback, metadata/disposition, faststart, pts passthrough.
Requires a CUDA GPU and an ffmpeg binary for fixture generation."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from dataclasses import replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import psutil
import pytest
import torch

from conftest import requires_gpu
from jasna.accelerator import AcceleratorVendor, is_nvidia_device, vendor_for_device
from jasna.media.probe import get_video_meta_data
from jasna.media.audio_utils import needs_audio_reencode
from jasna.media.encoder_options import resolve_encoder_options
from jasna.media.splice import probe_keyframes
from jasna.media.video_decoder import VideoReader
from jasna.media import video_encoder as video_encoder_module
from jasna.media.video_encoder import VideoEncoder
from jasna.os_utils import resolve_executable
from jasna.smart_render import fragment_encoder_that_opens

from factories import (
    creation_times,
    video_frame_times,
    write_dated_source,
    write_non_utf8_metadata_source,
    write_unknown_codec_audio_source,
)

pytestmark = requires_gpu

DEVICE = torch.device("cuda:0")
# AMF encodes HEVC only from 384 px wide and AV1 from 320 px (R9700); NVENC takes less.
SOURCE_SIZE = "384x256"


_EXPECTED_STREAM = {
    "hevc": ("hevc", "Main 10", "yuv420p10le"),
    "h264": ("h264", "High", "yuv420p"),
    "av1": ("av1", "Main", "yuv420p10le"),
    "prores": ("prores", "HQ", "yuv422p10le"),
}


def _av1_probe(tmp_path_factory) -> str | None:
    """One minimal AV1 encoder open; returns the failure text when the GPU has no AV1 encoder."""

    tmp = tmp_path_factory.mktemp("av1probe")
    src = _make_source(tmp, "probe_src.mp4", acodec=None)
    metadata = get_video_meta_data(str(src))
    frame = torch.zeros((3, metadata.video_height, metadata.video_width), dtype=torch.uint8, device=DEVICE)
    try:
        with VideoEncoder(
            str(tmp / "probe.mp4"), device=DEVICE, encoder_vendor=vendor_for_device(DEVICE), metadata=metadata, codec="av1", encoder_settings={}
        ) as enc:
            for i in range(8):
                enc.encode(frame.clone(), i * 512)
    except RuntimeError as exc:
        if "Failed to open av1 encoder" in str(exc):
            return str(exc)
        raise
    return None


@pytest.fixture(scope="session")
def av1_capability(tmp_path_factory):
    failure = _av1_probe(tmp_path_factory)
    if failure is not None:
        pytest.skip(f"AV1 encoding unavailable on this GPU: {failure}")


@pytest.fixture
def require_codec(request):
    def _require(codec: str):
        if codec == "av1":
            request.getfixturevalue("av1_capability")

    return _require


def _make_source(
    tmp_path: Path,
    name: str,
    acodec: str | None = "aac",
    extra: list[str] | None = None,
    *,
    rate: str = "12",
    duration: float = 2,
) -> Path:
    out = tmp_path / name
    cmd = [
        resolve_executable("ffmpeg"), "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={SOURCE_SIZE}:rate={rate}:duration={duration}",
    ]
    if acodec:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}", "-c:a", acodec]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    cmd += extra or []
    cmd.append(str(out))
    subprocess.run(cmd, check=True)
    return out


def _make_count_only_stereo_pcm_source(tmp_path: Path) -> Path:
    duration = 0.5
    sample_rate = 48_000
    audio = tmp_path / "count-only-stereo.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(int(duration * sample_rate) * 2 * 2))

    source = tmp_path / "count-only-stereo.mkv"
    subprocess.run(
        [
            resolve_executable("ffmpeg"),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={SOURCE_SIZE}:rate=12:duration={duration}",
            "-guess_layout_max",
            "0",
            "-i",
            str(audio),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            str(source),
        ],
        check=True,
    )
    return source


def _make_rich_source(tmp_path: Path) -> Path:
    base = _make_source(tmp_path, "rich-base.mkv")
    subtitle = tmp_path / "rich-subtitle.srt"
    subtitle.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nOpening subtitle\n",
        encoding="utf-8",
    )
    attachment = tmp_path / "rich-font.txt"
    attachment.write_bytes(b"font payload")
    ffmetadata = tmp_path / "rich-chapters.ffmeta"
    ffmetadata.write_text(
        ";FFMETADATA1\n"
        "title=Source title\n"
        "[CHAPTER]\n"
        "TIMEBASE=1/1000\n"
        "START=0\n"
        "END=1000\n"
        "title=Opening\n"
        "[CHAPTER]\n"
        "TIMEBASE=1/1000\n"
        "START=1000\n"
        "END=2000\n"
        "title=Main\n",
        encoding="utf-8",
    )
    source = tmp_path / "rich-source.mkv"
    cmd = [
        resolve_executable("ffmpeg"), "-y", "-loglevel", "error",
        "-i", str(base),
        "-f", "ffmetadata", "-i", str(ffmetadata),
        "-i", str(subtitle),
        "-map", "0:v:0",
        "-map", "0:a:0",
        "-map", "2:s:0",
        "-map_metadata", "1",
        "-map_chapters", "1",
        "-metadata:s:v:0", "language=jpn",
        "-metadata:s:s:0", "language=pol",
        "-metadata:s:s:0", "title=Signs",
        "-disposition:s:0", "default+forced",
        "-c", "copy",
        "-c:s", "srt",
        "-attach", str(attachment),
        "-metadata:s:t:0", "mimetype=text/plain",
        "-metadata:s:t:0", f"filename={attachment.name}",
        str(source),
    ]
    subprocess.run(cmd, check=True)
    return source


def _transcode(
    src: Path,
    dst: Path,
    codec: str = "hevc",
    *,
    encoder_settings: dict[str, object] | None = None,
    fmp4: bool = False,
) -> None:
    metadata = get_video_meta_data(str(src))
    with (
        VideoReader(str(src), batch_size=4, device=DEVICE, metadata=metadata, deinterlace="off") as reader,
        VideoEncoder(
            str(dst),
            device=DEVICE,
            encoder_vendor=vendor_for_device(DEVICE),
            metadata=metadata,
            codec=codec,
            encoder_settings=encoder_settings or {},
            fmp4=fmp4,
        ) as encoder,
    ):
        for frames, pts_list in reader.frames():
            for i, pts in enumerate(pts_list):
                encoder.encode(frames[i], pts)


def _run_unaligned_pitch_probe(src: str, dst: str, codec: str, width: int) -> None:
    metadata = replace(
        get_video_meta_data(src),
        video_width=width,
        video_height=480,
        num_frames=12,
    )
    frame = _gradient_frame(0, 480, width)
    with VideoEncoder(
        dst,
        device=DEVICE,
        encoder_vendor=vendor_for_device(DEVICE),
        metadata=metadata,
        codec=codec,
        encoder_settings={},
    ) as encoder:
        for index in range(12):
            encoder.encode(frame.clone(), index * 512)


@pytest.mark.parametrize("width", [852, 854, 860])
@pytest.mark.parametrize("codec", ["hevc", "h264", "av1"])
def test_unaligned_pitch_encodes_in_isolated_process(
    tmp_path,
    codec,
    width,
    require_codec,
    request,
):
    require_codec(codec)
    if codec == "av1" and width % 8 and vendor_for_device(DEVICE) is AcceleratorVendor.AMD:
        request.applymarker(
            pytest.mark.xfail(strict=True, reason="av1_amf pads the coded and render width to a multiple of 8")
        )
    src = _make_source(tmp_path, "pitch-src.mp4", acodec=None)
    dst = tmp_path / f"pitch-{codec}-{width}.mp4"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "pitch-probe",
        str(src),
        str(dst),
        codec,
        str(width),
    ]
    result = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[1],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    with av.open(str(dst)) as container:
        video = container.streams.video[0]
        assert video.width == width
        assert video.height == 480
        frames = list(container.decode(video))
        assert len(frames) == 12
        rgb = frames[0].to_ndarray(format="rgb24")
        assert rgb[:, -width // 4 :, 0].mean() > rgb[:, : width // 4, 0].mean() + 100
        assert rgb[-120:, :, 1].mean() > rgb[:120, :, 1].mean() + 100


def test_color_tags_and_frame_count(tmp_path):
    src = _make_source(tmp_path, "src.mp4")
    dst = tmp_path / "out.mp4"
    _transcode(src, dst)

    with av.open(str(dst)) as c:
        v = c.streams.video[0]
        assert v.codec_context.name == "hevc"
        assert v.codec_tag == "hvc1"
        assert int(v.codec_context.color_range) == 1  # tv/mpeg
        # The untagged source is SD, so it reads and is tagged as BT.601.
        assert (int(v.codec_context.colorspace), int(v.codec_context.color_primaries), int(v.codec_context.color_trc)) == (6, 6, 6)
        n = sum(1 for _ in c.decode(v))
        assert n == 24


def test_hevc_main_profile_gives_eight_bit_output(tmp_path):
    src = _make_source(tmp_path, "src.mp4", acodec=None)
    dst = tmp_path / "main.mp4"
    _transcode(src, dst, encoder_settings={"profile": "main"})

    with av.open(str(dst)) as c:
        ctx = c.streams.video[0].codec_context
        assert (ctx.profile, ctx.pix_fmt) == ("Main", "yuv420p")


def test_smart_fragment_keeps_periodic_random_access_points(tmp_path):
    src = _make_source(tmp_path, "smart-src.mp4", acodec=None, duration=3)
    metadata = get_video_meta_data(str(src))
    dst = tmp_path / "smart-part.nut"

    with (
        VideoReader(str(src), batch_size=4, device=DEVICE, metadata=metadata, deinterlace="off") as reader,
        VideoEncoder(
            str(dst),
            device=DEVICE,
            encoder_vendor=vendor_for_device(DEVICE),
            metadata=metadata,
            codec="hevc",
            encoder_settings={"g": "12"},
            smart_fragment=True,
        ) as encoder,
    ):
        for frames, pts_list in reader.frames():
            for index, pts in enumerate(pts_list):
                encoder.encode(frames[index], pts)

    output_metadata = get_video_meta_data(str(dst))
    keyframes = probe_keyframes(dst, output_metadata)

    assert len(keyframes.pts) >= 3
    if not is_nvidia_device(DEVICE):
        return  # hevc_amf encodes no B-frames
    with av.open(str(dst)) as container:
        stream = container.streams.video[0]
        assert any(
            packet.pts is not None
            and packet.dts is not None
            and packet.pts != packet.dts
            for packet in container.demux(stream)
        )


@pytest.mark.parametrize(
    ("source_rate", "target_rate", "expected_frames"),
    [
        ("60", Fraction(30, 1), 60),
        ("60000/1001", Fraction(30_000, 1_001), 60),
    ],
)
def test_half_rate_output_preserves_duration_and_audio_sync(
    tmp_path,
    source_rate,
    target_rate,
    expected_frames,
):
    src = _make_source(tmp_path, "src.mp4", rate=source_rate)
    metadata = get_video_meta_data(str(src))
    dst = tmp_path / "out.mp4"

    with (
        VideoReader(
            str(src),
            batch_size=8,
            device=DEVICE,
            metadata=metadata,
            frame_stride=2,
            deinterlace="off",
        ) as reader,
        VideoEncoder(
            str(dst),
            device=DEVICE,
            encoder_vendor=vendor_for_device(DEVICE),
            metadata=metadata,
            codec="hevc",
            encoder_settings={},
            output_fps=target_rate,
        ) as encoder,
    ):
        for frames, pts_list in reader.frames():
            for i, pts in enumerate(pts_list):
                encoder.encode(frames[i], pts)

    with av.open(str(dst)) as container:
        video = container.streams.video[0]
        audio = container.streams.audio[0]
        frames = list(container.decode(video))
        assert video.average_rate == target_rate
        assert len(frames) == expected_frames
        assert float(video.duration * video.time_base) == pytest.approx(2.0, abs=0.05)
        assert float(audio.duration * audio.time_base) == pytest.approx(2.0, abs=0.05)
        frame_seconds = [float(frame.pts * frame.time_base) for frame in frames]
        assert frame_seconds[1] - frame_seconds[0] == pytest.approx(
            float(1 / target_rate),
            abs=float(video.time_base),
        )

    def stream_start_skew(path: Path) -> float:
        with av.open(str(path)) as container:
            video = container.streams.video[0]
            audio = container.streams.audio[0]
            video_start = float((video.start_time or 0) * video.time_base)
            audio_start = float((audio.start_time or 0) * audio.time_base)
            return video_start - audio_start

    assert stream_start_skew(dst) == pytest.approx(stream_start_skew(src), abs=0.05)


def test_aborted_output_ends_with_its_last_encoded_frame(tmp_path):
    src = _make_source(tmp_path, "src.mp4", duration=4)
    metadata = get_video_meta_data(str(src))
    dst = tmp_path / "out.mp4"

    encoder = VideoEncoder(str(dst), device=DEVICE, encoder_vendor=vendor_for_device(DEVICE), metadata=metadata, codec="hevc", encoder_settings={})
    with VideoReader(str(src), batch_size=12, device=DEVICE, metadata=metadata, deinterlace="off") as reader:
        encoder.__enter__()
        frames, pts_list = next(reader.frames())
        for frame, pts in zip(frames, pts_list):
            encoder.encode(frame, pts)
        encoder.abort()

    with av.open(str(dst)) as container:
        video, audio = container.streams.video[0], container.streams.audio[0]
        assert len(list(container.decode(video))) == len(pts_list)
        container.seek(0)
        audio_seconds = sum(float(packet.duration * packet.time_base) for packet in container.demux(audio) if packet.duration)
    assert audio_seconds < 2.0


def test_anamorphic_sar_preserved(tmp_path):
    src = _make_source(tmp_path, "src.mp4", extra=["-vf", "setsar=8/9"])
    metadata = get_video_meta_data(str(src))
    assert metadata.sample_aspect_ratio == Fraction(8, 9)

    dst = tmp_path / "out.mp4"
    _transcode(src, dst)

    with av.open(str(dst)) as c:
        assert c.streams.video[0].sample_aspect_ratio == Fraction(8, 9)


def test_square_pixels_keep_default_sar(tmp_path):
    src = _make_source(tmp_path, "src.mp4")
    dst = tmp_path / "out.mp4"
    _transcode(src, dst)

    with av.open(str(dst)) as c:
        sar = c.streams.video[0].sample_aspect_ratio
        assert sar is None or sar == Fraction(1, 1)


def test_source_with_timecode_track_muxes(tmp_path):
    src = _make_source(tmp_path, "timecode.mp4", extra=["-timecode", "01:00:00:00"])
    with av.open(str(src)) as source:
        assert any(stream.type == "data" for stream in source.streams)

    dst = tmp_path / "out.mp4"
    _transcode(src, dst)

    with av.open(str(dst)) as output:
        assert len(output.streams.video) == 1
        assert len(output.streams.audio) == 1
        assert sum(1 for _ in output.decode(video=0)) == 24
        assert output.streams.video[0].metadata["timecode"] == "01:00:00:00"


@pytest.mark.parametrize("suffix", [".mkv", ".mp4"])
def test_audio_stream_without_codec_is_left_out(tmp_path, suffix):
    src = write_unknown_codec_audio_source(tmp_path / "src.mkv")
    dst = tmp_path / f"out{suffix}"

    _transcode(src, dst)

    with av.open(str(dst)) as output:
        assert [stream.codec_context.name for stream in output.streams.audio] == ["aac"]


def test_count_only_stereo_pcm_copies_to_mp4_with_explicit_layout(tmp_path):
    src = _make_count_only_stereo_pcm_source(tmp_path)
    dst = tmp_path / "out.mp4"

    with av.open(str(src)) as container:
        audio = container.streams.audio[0]
        assert audio.codec_context.layout.name == "2 channels"
        source_samples = np.concatenate(
            [frame.to_ndarray() for frame in container.decode(audio)], axis=1
        )

    _transcode(src, dst, codec="h264")

    with av.open(str(dst)) as container:
        audio = container.streams.audio[0]
        assert audio.codec_context.name == "pcm_s16le"
        assert audio.codec_context.layout.name == "stereo"
        output_samples = np.concatenate(
            [frame.to_ndarray() for frame in container.decode(audio)], axis=1
        )

    assert np.array_equal(output_samples, source_samples)
    data = dst.read_bytes()
    assert data.index(b"moov") < data.index(b"mdat")


@pytest.mark.parametrize("suffix", [".mkv", ".mp4"])
def test_wma_audio_the_container_cannot_hold_is_reencoded_to_aac(tmp_path, suffix):
    src = _make_source(tmp_path, "src.avi", acodec="wmav2")
    dst = tmp_path / f"out{suffix}"
    _transcode(src, dst)

    with av.open(str(dst)) as c:
        assert len(c.streams.audio) == 1
        a = c.streams.audio[0]
        assert a.codec_context.name == "aac"
        assert a.codec_context.layout.name == "mono"
        packet_times = [
            float(packet.pts * a.time_base)
            for packet in c.demux(a)
            if packet.pts is not None
        ]
        c.seek(0)
        samples = sum(frame.samples for frame in c.decode(a))
    aac_frame_seconds = 1024 / a.codec_context.sample_rate
    assert samples / a.codec_context.sample_rate == pytest.approx(2.0, abs=0.2)
    assert all(
        later - earlier == pytest.approx(aac_frame_seconds, abs=0.002)
        for earlier, later in zip(packet_times, packet_times[1:])
    )


@pytest.mark.parametrize("codec", ["hevc", "h264", "av1"])
def test_audio_reencoded_when_incompatible(tmp_path, codec, require_codec):
    require_codec(codec)
    assert needs_audio_reencode("vorbis", ".mp4", {"vorbis", "aac"})
    src = _make_source(tmp_path, "src.mkv", acodec="libvorbis")
    dst = tmp_path / "out.mp4"
    _transcode(src, dst, codec=codec)

    with av.open(str(dst)) as c:
        a = c.streams.audio[0]
        assert a.codec_context.name == "aac"
        assert float(a.duration * a.time_base) == pytest.approx(2.0, abs=0.2)


@pytest.mark.parametrize(("suffix", "dated_tags"), [(".mp4", 3), (".mkv", 1)])
def test_output_claims_the_processing_time_not_the_sources(tmp_path, suffix, dated_tags):
    src = write_dated_source(tmp_path / f"src{suffix}")
    dst = tmp_path / f"out{suffix}"

    started = datetime.now(timezone.utc).replace(microsecond=0)
    _transcode(src, dst)
    finished = datetime.now(timezone.utc)

    claimed = creation_times(dst)
    assert len(claimed) == dated_tags
    assert all(started <= moment <= finished for moment in claimed)


@pytest.mark.parametrize("suffix", [".mp4", ".mkv", ".mov"])
def test_video_stream_does_not_claim_the_source_encoder(tmp_path, suffix):
    src = _make_source(tmp_path, f"src{suffix}", extra=["-metadata:s:v:0", "language=jpn"])
    with av.open(str(src)) as c:
        assert "libx264" in str(c.streams.video[0].metadata)
    dst = tmp_path / f"out{suffix}"

    _transcode(src, dst)

    with av.open(str(dst)) as c:
        video_tags = c.streams.video[0].metadata
    assert "libx264" not in str(video_tags)
    assert video_tags["language"] == "jpn"


@pytest.mark.parametrize("suffix", [".mp4", ".mkv", ".mov"])
def test_settings_replace_the_source_comment_and_keep_its_text(tmp_path, suffix):
    src = _make_source(tmp_path, f"src{suffix}", extra=["-metadata", "comment=source comment"])
    dst = tmp_path / f"out{suffix}"
    metadata = get_video_meta_data(str(src))
    settings = {"jasna": "test", "output": {"codec": "hevc"}}
    with (
        VideoReader(str(src), batch_size=4, device=DEVICE, metadata=metadata, deinterlace="off") as reader,
        VideoEncoder(
            str(dst), device=DEVICE, encoder_vendor=vendor_for_device(DEVICE), metadata=metadata, codec="hevc", encoder_settings={}, settings=settings
        ) as encoder,
    ):
        for frames, pts_list in reader.frames():
            for i, pts in enumerate(pts_list):
                encoder.encode(frames[i], pts)

    with av.open(str(dst)) as c:
        comments = [value for key, value in c.metadata.items() if key.lower() == "comment"]
    assert [json.loads(comment) for comment in comments] == [
        {
            "jasna": "test",
            "output": {"codec": "hevc", "encoder": encoder.encoder_name, "encoder_options": encoder.encoder_options},
            "source_comment": "source comment",
        }
    ]


@pytest.mark.parametrize(
    ("suffix", "expected_subtitle_codec", "expected_attachments"),
    [(".mkv", "srt", 1), (".mp4", "mov_text", 0)],
)
def test_container_structure_preserved(
    tmp_path,
    suffix,
    expected_subtitle_codec,
    expected_attachments,
):
    src = _make_rich_source(tmp_path)
    dst = tmp_path / f"rich-output{suffix}"

    _transcode(src, dst)

    with av.open(str(dst)) as container:
        assert container.metadata["title"] == "Source title"
        assert [chapter["metadata"]["title"] for chapter in container.chapters()] == [
            "Opening",
            "Main",
        ]
        assert container.streams.video[0].metadata["language"] == "jpn"
        assert len(container.streams.audio) == 1
        assert len(container.streams.subtitles) == 1
        output_subtitle = container.streams.subtitles[0]
        assert output_subtitle.codec_context.name == expected_subtitle_codec
        assert output_subtitle.metadata["language"] == "pol"
        assert (
            output_subtitle.metadata.get("title")
            or output_subtitle.metadata.get("name")
        ) == "Signs"
        assert output_subtitle.disposition.default
        assert output_subtitle.disposition.forced
        subtitle_text = b"".join(
            getattr(rect, "ass", b"") + getattr(rect, "text", b"")
            for packet in container.demux(output_subtitle)
            if packet.size
            for rect in packet.decode()
        )
        assert b"Opening subtitle" in subtitle_text
        assert len(container.streams.attachments) == expected_attachments
        if expected_attachments:
            output_attachment = container.streams.attachments[0]
            assert output_attachment.name == "rich-font.txt"
            assert output_attachment.mimetype == "text/plain"
            assert output_attachment.data == b"font payload"


def test_smart_fragment_leaves_out_the_source_chapters(tmp_path):
    src = _make_rich_source(tmp_path)
    metadata = get_video_meta_data(str(src))
    dst = tmp_path / "part.nut"

    with (
        VideoReader(str(src), batch_size=4, device=DEVICE, metadata=metadata, deinterlace="off") as reader,
        VideoEncoder(
            str(dst), device=DEVICE, encoder_vendor=vendor_for_device(DEVICE), metadata=metadata, codec="hevc", encoder_settings={}, smart_fragment=True
        ) as encoder,
    ):
        for frames, pts_list in reader.frames():
            for index, pts in enumerate(pts_list):
                encoder.encode(frames[index], pts)

    with av.open(str(src)) as source, av.open(str(dst)) as fragment:
        assert len(source.chapters()) == 2
        assert fragment.chapters() == []


def test_faststart_moov_before_mdat(tmp_path):
    src = _make_source(tmp_path, "src.mp4")
    dst = tmp_path / "out.mp4"
    _transcode(src, dst)

    data = dst.read_bytes()
    assert data.index(b"moov") < data.index(b"mdat")
    assert b"moof" not in data


def _transcode_fragmented(src: Path, dst: Path, gop: int) -> None:
    _transcode(src, dst, encoder_settings={"g": str(gop)}, fmp4=True)


def _box_offsets(data: bytes, box: bytes) -> list[int]:
    offsets = []
    start = data.find(box)
    while start != -1:
        offsets.append(start - 4)
        start = data.find(box, start + 1)
    return offsets


@pytest.mark.parametrize("acodec", ["aac", "ac3"])
def test_fmp4_writes_moov_up_front_then_fragments(tmp_path, acodec):
    src = _make_source(tmp_path, "src.mkv", acodec=acodec)
    dst = tmp_path / "out.mp4"
    _transcode_fragmented(src, dst, gop=8)

    data = dst.read_bytes()
    assert data.index(b"moov") < data.index(b"moof")
    assert len(_box_offsets(data, b"moof")) > 1
    with av.open(str(dst)) as container:
        assert container.streams.video[0].codec_tag == "hvc1"


@pytest.mark.parametrize("acodec", ["aac", "ac3"])
def test_fmp4_truncated_output_still_decodes(tmp_path, acodec):
    src = _make_source(tmp_path, "src.mkv", acodec=acodec)
    dst = tmp_path / "out.mp4"
    _transcode_fragmented(src, dst, gop=8)

    data = dst.read_bytes()
    partial = tmp_path / "partial.mp4"
    partial.write_bytes(data[: _box_offsets(data, b"moof")[-1]])

    with av.open(str(partial)) as container:
        decoded = sum(1 for _ in container.decode(video=0))
    assert decoded > 0


@pytest.mark.parametrize(
    ("acodec", "suffix", "fmp4"),
    [
        ("ac3", ".mp4", True),
        ("eac3", ".mp4", True),
        ("ac3", ".mp4", False),
        ("ac3", ".mov", True),
        ("ac3", ".mkv", False),
    ],
)
def test_ac3_family_audio_is_copied(tmp_path, acodec, suffix, fmp4):
    src = _make_source(tmp_path, "src.mkv", acodec=acodec)
    dst = tmp_path / f"out{suffix}"
    _transcode(src, dst, fmp4=fmp4)

    with av.open(str(dst)) as container:
        audio = container.streams.audio[0]
        assert audio.codec_context.name == acodec
        assert sum(1 for _ in container.decode(video=0)) == 24
        container.seek(0)
        samples = sum(frame.samples for frame in container.decode(audio))
    assert samples / audio.codec_context.sample_rate == pytest.approx(2.0, abs=0.1)


def test_video_pts_deltas_passthrough(tmp_path):
    src = _make_source(tmp_path, "src.mp4")
    dst = tmp_path / "out.mp4"
    _transcode(src, dst)

    src_seconds = [float(time) for time in video_frame_times(src)]
    dst_seconds = [float(time) for time in video_frame_times(dst)]
    assert len(src_seconds) == len(dst_seconds)
    assert src_seconds == pytest.approx(dst_seconds, abs=1e-6)


def test_av_skew_preserved(tmp_path):
    src = _make_source(tmp_path, "src.mp4")
    dst = tmp_path / "out.mp4"
    _transcode(src, dst)

    def _skew(path):
        with av.open(str(path)) as c:
            v, a = c.streams.video[0], c.streams.audio[0]
            v_start = float((v.start_time or 0) * v.time_base)
            a_start = float((a.start_time or 0) * a.time_base)
            return v_start - a_start

    assert _skew(dst) == pytest.approx(_skew(src), abs=0.05)


def test_b_frame_h264_encode_of_a_mid_gop_cut_keeps_only_the_shown_frames(tmp_path):
    # The cut keeps the GOP's lead-in as discarded packets; their frames reached
    # h264_amf with negative pts, which it rejects with B-frames (ERANGE).
    full = _make_source(tmp_path, "full.mp4", acodec=None, duration=4, extra=["-bf", "3", "-g", "24"])
    src = tmp_path / "cut.mp4"
    subprocess.run(
        [resolve_executable("ffmpeg"), "-y", "-loglevel", "error", "-ss", "1.5", "-i", str(full), "-c", "copy", str(src)],
        check=True,
    )
    with av.open(str(src)) as container:
        shown_pts = [frame.pts for frame in container.decode(video=0)]
    metadata = get_video_meta_data(str(src))
    dst = tmp_path / "out.mp4"

    decoded_pts = []
    with (
        VideoReader(str(src), batch_size=4, device=DEVICE, metadata=metadata, deinterlace="off") as reader,
        VideoEncoder(str(dst), device=DEVICE, encoder_vendor=vendor_for_device(DEVICE), metadata=metadata, codec="h264", encoder_settings={"bf": 3}) as encoder,
    ):
        for frames, pts_list in reader.frames():
            for index, pts in enumerate(pts_list):
                encoder.encode(frames[index], pts)
            decoded_pts += pts_list

    assert decoded_pts == shown_pts
    with av.open(str(dst)) as container:
        assert sum(1 for _ in container.decode(video=0)) == len(shown_pts)


def test_a_fragment_encoder_asked_for_b_frames_the_gpu_cannot_make_encodes_without_them(tmp_path):
    # #975: AMF on a Radeon refused the source's B-frames only when the encoder opened, after hours of LTX.
    src = _make_source(tmp_path, "src.mp4", acodec=None)
    metadata = get_video_meta_data(str(src))
    vendor = vendor_for_device(DEVICE)
    spec, options = resolve_encoder_options(vendor, "h264", metadata, {}, smart_fragment=True)
    # More consecutive B-frames than any GPU H.264 encoder makes (NVENC at most 7, AMF 3).
    spec, options = fragment_encoder_that_opens(DEVICE, vendor, metadata, (spec, {**options, "bf": "16"}))
    dst = tmp_path / "fragment.nut"

    with (
        VideoReader(str(src), batch_size=4, device=DEVICE, metadata=metadata, deinterlace="off") as reader,
        VideoEncoder(
            str(dst), device=DEVICE, encoder_vendor=vendor, metadata=metadata, codec="h264",
            encoder_settings={}, smart_fragment=True, resolved=(spec, options),
        ) as encoder,
    ):
        for frames, pts_list in reader.frames():
            for index, pts in enumerate(pts_list):
                encoder.encode(frames[index], pts)

    assert options["bf"] == "0"
    with av.open(str(dst)) as container:
        assert sum(1 for _ in container.decode(video=0)) == metadata.num_frames


def test_zero_frame_job_closes_without_writing_an_output(tmp_path):
    src = _make_source(tmp_path, "src.mp4")
    metadata = get_video_meta_data(str(src))
    dst = tmp_path / "out.mp4"

    with VideoEncoder(str(dst), device=DEVICE, encoder_vendor=vendor_for_device(DEVICE), metadata=metadata, codec="hevc", encoder_settings={}):
        pass
    VideoEncoder(str(dst), device=DEVICE, encoder_vendor=vendor_for_device(DEVICE), metadata=metadata, codec="hevc", encoder_settings={})

    assert not dst.exists()


def test_mkv_output_supported(tmp_path):
    src = _make_source(tmp_path, "src.mp4")
    dst = tmp_path / "out.mkv"
    _transcode(src, dst)

    with av.open(str(dst)) as c:
        assert c.streams.video[0].codec_context.name == "hevc"
        assert c.streams.video[0].average_rate == Fraction(12, 1)
        assert c.streams.audio[0].codec_context.name == "aac"


def _gradient_frame(i: int, h: int, w: int) -> torch.Tensor:
    row = torch.linspace(0, 255, w, device=DEVICE)
    col = torch.linspace(0, 255, h, device=DEVICE).unsqueeze(1)
    frame = torch.empty((3, h, w), device=DEVICE)
    frame[0] = row.expand(h, w)
    frame[1] = col.expand(h, w)
    frame[2] = float((i * 9) % 256)
    return frame.to(torch.uint8)


_VFR_PTS_STEPS = [512, 512, 700, 300, 512, 1024, 256, 512, 512, 900, 400, 512]


def _encode_synthetic_vfr(tmp_path: Path, codec: str, suffix: str) -> tuple[Path, list[int], Fraction]:
    src = _make_source(tmp_path, "vfr_meta_src.mp4", acodec=None)
    metadata = get_video_meta_data(str(src))
    h, w = metadata.video_height, metadata.video_width
    dst = tmp_path / f"vfr_{codec}{suffix}"
    pts_list = []
    pts = 0
    for step in _VFR_PTS_STEPS + _VFR_PTS_STEPS:
        pts_list.append(pts)
        pts += step
    with VideoEncoder(str(dst), device=DEVICE, encoder_vendor=vendor_for_device(DEVICE), metadata=metadata, codec=codec, encoder_settings={}) as enc:
        if enc.vendor is AcceleratorVendor.NVIDIA:
            assert enc._cuda_ctx.cuda_stream == enc.stream.cuda_stream
        for i, p in enumerate(pts_list):
            enc.encode(_gradient_frame(i, h, w), p)
    return dst, pts_list, metadata.time_base


@pytest.mark.parametrize("suffix", [".mp4", ".mkv"])
@pytest.mark.parametrize("codec", ["hevc", "h264", "av1"])
def test_codec_smoke_matrix(tmp_path, codec, suffix, require_codec):
    require_codec(codec)
    dst, in_pts, src_tb = _encode_synthetic_vfr(tmp_path, codec, suffix)
    name, profile, pix_fmt = _EXPECTED_STREAM[codec]

    with av.open(str(dst)) as c:
        v = c.streams.video[0]
        ctx = v.codec_context
        assert ctx.codec.canonical_name == name
        assert ctx.pix_fmt == pix_fmt
        assert int(ctx.color_range) == 1  # tv/mpeg
        # The untagged source is SD, so it reads and is tagged as BT.601.
        assert (int(ctx.colorspace), int(ctx.color_primaries), int(ctx.color_trc)) == (6, 6, 6)
        assert ctx.profile == profile

        frames = [f for p in c.demux(v) for f in p.decode()]
        assert len(frames) == len(in_pts)

        out_pts = sorted(f.pts for f in frames)
        out_seconds = [float((p - out_pts[0]) * v.time_base) for p in out_pts]
        in_seconds = [float((p - in_pts[0]) * src_tb) for p in in_pts]
        # The container may quantize pts to its own time base (1 ms for MKV).
        tolerance = float(v.time_base) + 1e-6
        for a, b in zip(out_seconds, in_seconds):
            assert a == pytest.approx(b, abs=tolerance)

    # NVENC's bf=4/b_ref_mode=middle defaults must yield B-frames: reordering
    # shows up as pts != dts on at least one packet. AV1 hides reordering behind
    # show_existing_frame, so its packets stay in presentation order. The AMF
    # defaults set no B-frames.
    if codec != "av1" and is_nvidia_device(DEVICE):
        with av.open(str(dst)) as c:
            v = c.streams.video[0]
            assert any(
                p.pts is not None and p.dts is not None and p.pts != p.dts
                for p in c.demux(v)
            )

    if suffix == ".mp4":
        data = dst.read_bytes()
        assert data.index(b"moov") < data.index(b"mdat")


@pytest.mark.parametrize("codec", ["hevc", "h264", "av1"])
def test_codec_round_trip_pixels(tmp_path, codec, require_codec):
    require_codec(codec)
    dst, in_pts, _ = _encode_synthetic_vfr(tmp_path, codec, ".mp4")
    metadata = get_video_meta_data(str(dst))
    src = _make_source(tmp_path, "rt_ref_src.mp4", acodec=None)
    ref_meta = get_video_meta_data(str(src))
    h, w = ref_meta.video_height, ref_meta.video_width

    with VideoReader(str(dst), batch_size=8, device=DEVICE, metadata=metadata, deinterlace="off") as reader:
        batch, _ = next(iter(reader.frames()))
    decoded = batch[0].float()
    expected = _gradient_frame(0, h, w).float()
    assert (decoded - expected).abs().mean().item() < 4.0


@pytest.mark.parametrize("codec", ["hevc", "h264", "av1"])
def test_compatible_audio_and_tags_are_copied(tmp_path, codec, require_codec):
    require_codec(codec)
    src = _make_source(
        tmp_path, "src.mp4",
        extra=["-metadata", "title=jasna-test", "-metadata:s:a:0", "language=pol"],
    )
    dst = tmp_path / "out.mp4"
    _transcode(src, dst, codec=codec)

    with av.open(str(dst)) as c:
        assert c.streams.video[0].codec_context.codec.canonical_name == _EXPECTED_STREAM[codec][0]
        a = c.streams.audio[0]
        assert a.codec_context.name == "aac"  # compatible aac is copied
        assert float(a.duration * a.time_base) == pytest.approx(2.0, abs=0.15)
        assert a.metadata.get("language") == "pol"
        assert c.metadata.get("title") == "jasna-test"
        n = sum(1 for _ in c.decode(c.streams.video[0]))
        assert n == 24  # delayed video/audio packets drained

    data = dst.read_bytes()
    assert data.index(b"moov") < data.index(b"mdat")


if __name__ == "__main__" and len(sys.argv) == 6 and sys.argv[1] == "pitch-probe":
    _run_unaligned_pitch_probe(
        sys.argv[2],
        sys.argv[3],
        sys.argv[4],
        int(sys.argv[5]),
    )


def test_source_with_non_utf8_tags_transcodes_and_keeps_tags(tmp_path):
    src = write_non_utf8_metadata_source(tmp_path / "bad-tags.mp4")
    dst = tmp_path / "out.mp4"
    _transcode(src, dst)

    with av.open(str(dst), metadata_errors="replace") as c:
        assert c.metadata["title"] == "JASNA�TAG"
        assert c.chapters()[0]["metadata"]["title"] == "JASNA�TAG"
        assert c.streams.audio


@pytest.mark.parametrize(("codec", "suffix"), [("hevc", ".mkv"), ("h264", ".mkv"), ("av1", ".mkv"), ("prores", ".mov")])
def test_cpu_encoder_writes_the_frames_it_was_given(tmp_path, codec, suffix):
    src = _make_source(tmp_path, "cpu_src.mp4", acodec=None)
    metadata = get_video_meta_data(str(src))
    h, w = metadata.video_height, metadata.video_width
    dst = tmp_path / f"cpu_{codec}{suffix}"
    frames = [_gradient_frame(i, h, w) for i in range(6)]
    with VideoEncoder(
        str(dst), device=DEVICE, encoder_vendor=AcceleratorVendor.CPU, metadata=metadata, codec=codec, encoder_settings={}
    ) as encoder:
        for i, frame in enumerate(frames):
            encoder.encode(frame, i * 512)

    name, profile, pix_fmt = _EXPECTED_STREAM[codec]
    with av.open(str(dst)) as container:
        ctx = container.streams.video[0].codec_context
        assert (ctx.codec.canonical_name, ctx.profile, ctx.pix_fmt) == (name, profile, pix_fmt)
        decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert len(decoded) == len(frames)
    for got, sent in zip(decoded, frames):
        error = np.abs(got.astype(np.int16) - sent.permute(1, 2, 0).cpu().numpy().astype(np.int16))
        assert error.mean() < 3
    # libx264 and libx265 sign their streams; SVT-AV1 and ProRes leave no such mark.
    if codec in {"hevc", "h264"}:
        assert {"hevc": b"x265", "h264": b"x264"}[codec] in dst.read_bytes()


@pytest.mark.skipif(sys.platform == "win32", reason="PyTorch has no expandable segments on Windows")
def test_gpu_encoder_test_fails_on_memory_nvenc_cannot_register():
    """PyTorch's expandable segments give NVENC device memory it cannot register (#509), so a job
    with them encodes on the CPU instead of failing at its first frame."""
    if not is_nvidia_device(DEVICE):
        pytest.skip("NVENC only")
    probe = (
        "from jasna.media.video_encoder import gpu_encoder_failure, resolve_encoder_vendor;"
        "print(gpu_encoder_failure('cuda:0', 'hevc'));"
        "print(resolve_encoder_vendor('gpu', 'cuda:0', 'hevc').value)"
    )

    def run(alloc_conf: str) -> list[str]:
        env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": alloc_conf}
        result = subprocess.run(
            [sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=60,
            cwd=Path(__file__).resolve().parents[1],
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.splitlines()

    assert run("expandable_segments:False") == ["None", "nvidia"]
    failure, vendor = run("expandable_segments:True")
    assert failure.startswith("hevc_nvenc: ") and vendor == "cpu"


def test_ffv1_keeps_every_pixel_of_the_converted_frames(tmp_path):
    src = _make_source(tmp_path, "ffv1_src.mp4", acodec=None)
    metadata = get_video_meta_data(str(src))
    h, w = metadata.video_height, metadata.video_width
    frames = [_gradient_frame(i, h, w) for i in range(3)]
    outputs = {}
    for codec in ("ffv1", "h264"):
        outputs[codec] = tmp_path / f"lossless_{codec}.mkv"
        with VideoEncoder(
            str(outputs[codec]), device=DEVICE, encoder_vendor=AcceleratorVendor.CPU, metadata=metadata,
            codec=codec,
            encoder_settings={} if codec == "ffv1" else {"cq": 0, "profile": "high444", "maxrate": 0, "x264-params": "qp=0"},
        ) as encoder:
            for i, frame in enumerate(frames):
                encoder.encode(frame, i * 512)

    def planes(path):
        with av.open(str(path)) as container:
            assert container.streams.video[0].codec_context.codec.canonical_name == path.stem.split("_")[1]
            return [frame.to_ndarray(format="yuv420p") for frame in container.decode(video=0)]

    # x264 at QP 0 is lossless too, so both files hold the exact YUV frames Jasna converted.
    assert [p.tobytes() for p in planes(outputs["ffv1"])] == [p.tobytes() for p in planes(outputs["h264"])]


def _open_paths() -> set[str]:
    return {Path(file.path).resolve().as_posix() for file in psutil.Process().open_files()}


def test_encoder_closes_the_source_when_the_output_cannot_be_opened(tmp_path, monkeypatch):
    src = _make_source(tmp_path, "leak_src.mp4", acodec=None)
    open_container = av.open

    def no_output(file, mode="r", **kwargs):
        if mode == "w":
            raise OSError("disk full")
        return open_container(file, mode, **kwargs)

    monkeypatch.setattr(av, "open", no_output)
    encoder = VideoEncoder(
        str(tmp_path / "out.mkv"), device=DEVICE, encoder_vendor=AcceleratorVendor.CPU,
        metadata=get_video_meta_data(str(src)), codec="h264", encoder_settings={},
    )
    with pytest.raises(OSError, match="disk full"), encoder:
        pass
    assert src.resolve().as_posix() not in _open_paths()


def test_encoder_closes_the_output_when_its_conversion_cannot_start(tmp_path, monkeypatch):
    src = _make_source(tmp_path, "leak_src.mp4", acodec=None)
    dst = tmp_path / "out.mkv"

    def no_stream(_device):
        raise RuntimeError("no stream")

    monkeypatch.setattr(video_encoder_module, "new_stream", no_stream)
    encoder = VideoEncoder(
        str(dst), device=DEVICE, encoder_vendor=AcceleratorVendor.CPU,
        metadata=get_video_meta_data(str(src)), codec="h264", encoder_settings={},
    )
    with pytest.raises(RuntimeError, match="no stream"), encoder:
        pass
    assert not {src.resolve().as_posix(), dst.resolve().as_posix()} & _open_paths()
