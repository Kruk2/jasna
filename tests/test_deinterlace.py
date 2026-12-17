# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import subprocess
from fractions import Fraction

import av
import numpy as np
import pytest
import torch
from av.video.reformatter import ColorRange as AvColorRange, VideoReformatter

from conftest import requires_gpu
from jasna.media.deinterlace import Deinterlacer, bwdif_plane
from jasna.media.probe import get_video_meta_data, restoration_metadata
from jasna.media.splice import SmartRenderCompatibilityError
from jasna.media.video_decoder import VideoReader
from jasna.media.yuv_to_rgb import YuvToRgbConverter
from jasna.os_utils import resolve_executable
from jasna.segment_job import splice_source
from factories import session_config, write_interlaced_source

def _bwdif_graph(width: int, height: int, pixel_format: str, field_order: str, mode: str):
    graph = av.filter.Graph()
    source = graph.add_buffer(width=width, height=height, format=pixel_format, time_base=Fraction(1, 25))
    bwdif = graph.add("bwdif", f"mode={mode}:parity={field_order}:deint=all")
    sink = graph.add("buffersink")
    source.link_to(bwdif)
    bwdif.link_to(sink)
    graph.configure()
    return graph


def _drain(graph) -> list:
    frames = []
    while True:
        try:
            frames.append(graph.pull())
        except (av.BlockingIOError, av.EOFError):
            return frames


def _ffmpeg_bwdif(frames: list[av.VideoFrame], field_order: str, mode: str) -> list[av.VideoFrame]:
    graph = _bwdif_graph(frames[0].width, frames[0].height, frames[0].format.name, field_order, mode)
    out = []
    for frame in frames:
        graph.push(frame)
        out += _drain(graph)
    graph.push(None)
    return out + _drain(graph)


def _plane(frame: av.VideoFrame, index: int, dtype) -> np.ndarray:
    plane = frame.planes[index]
    item = np.dtype(dtype).itemsize
    rows = np.frombuffer(plane, dtype=dtype).reshape(plane.height, plane.line_size // item)
    return rows[:, : plane.width].astype(np.int32)


_FIELDS = {"send_frame": (0,), "send_field": (0, 1)}


@pytest.mark.parametrize(("pixel_format", "dtype", "peak"), [("yuv420p", np.uint8, 255), ("yuv420p10le", np.uint16, 1023)])
@pytest.mark.parametrize("field_order", ["tff", "bff"])
@pytest.mark.parametrize("height", [8, 36])
@pytest.mark.parametrize("mode", ["send_frame", "send_field"])
def test_bwdif_plane_matches_ffmpeg_on_every_frame(pixel_format, dtype, peak, field_order, height, mode) -> None:
    rng = np.random.default_rng(height)
    width, count = 24, 5
    frames = []
    for index in range(count):
        frame = av.VideoFrame.from_ndarray(
            rng.integers(0, peak + 1, (height * 3 // 2, width)).astype(dtype), format=pixel_format
        )
        frame.pts = index
        frames.append(frame)
    expected = _ffmpeg_bwdif(frames, field_order, mode)
    first_parity = 0 if field_order == "tff" else 1
    fields = _FIELDS[mode]

    assert len(expected) == count * len(fields)
    for plane_index in range(3):
        planes = [torch.from_numpy(_plane(frame, plane_index, dtype)) for frame in frames]
        for index in range(count):
            for field in fields:
                rebuilt = bwdif_plane(
                    planes[index - 1] if index else None,
                    planes[index],
                    planes[min(index + 1, count - 1)],
                    first_parity ^ field,
                    field == 1,
                    (index == 0 and field == 0) or (index == count - 1 and field == 1),
                    peak,
                )
                np.testing.assert_array_equal(
                    rebuilt.numpy(), _plane(expected[index * len(fields) + field], plane_index, dtype)
                )


@pytest.mark.parametrize("intra", [True, False])
def test_single_chroma_row_has_no_other_field_to_interpolate(intra):
    row = torch.tensor([[19, 201]], dtype=torch.int32)
    rebuilt = bwdif_plane(None, row, row, 1, False, intra, 255)
    assert torch.equal(rebuilt, row)


def _rebuilt_frames(deinterlacer: Deinterlacer, frames: torch.Tensor, fields: tuple[int, ...]) -> list[torch.Tensor]:
    rebuilt = []

    def rebuild() -> None:
        for field in fields:
            deinterlacer.rebuild(field)
            rebuilt.append(deinterlacer.output.clone().cpu())

    for frame in frames:
        deinterlacer.slot().copy_(frame)
        if deinterlacer.push():
            rebuild()
    deinterlacer.finish()
    rebuild()
    return rebuilt


@requires_gpu
@pytest.mark.parametrize("is_10bit", [False, True])
@pytest.mark.parametrize("field_order", ["tff", "bff"])
@pytest.mark.parametrize("fields", [(0,), (0, 1)])
@pytest.mark.parametrize("height", [2, 64])
def test_gpu_kernel_matches_the_torch_path(is_10bit: bool, field_order: str, fields: tuple[int, ...], height: int) -> None:
    width = 96
    peak = 1023 if is_10bit else 255
    codes = torch.randint(0, peak + 1, (4, height * 3 // 2, width), generator=torch.Generator().manual_seed(1))
    frames = (codes << 6).to(torch.uint16) if is_10bit else codes.to(torch.uint8)

    gpu = _rebuilt_frames(Deinterlacer(height, width, is_10bit, field_order, torch.device("cuda:0")), frames.cuda(), fields)
    cpu = _rebuilt_frames(Deinterlacer(height, width, is_10bit, field_order, torch.device("cpu")), frames, fields)

    assert len(gpu) == len(cpu) == 4 * len(fields)
    for gpu_frame, cpu_frame in zip(gpu, cpu):
        assert torch.equal(gpu_frame, cpu_frame)


@pytest.mark.parametrize("coded_interlaced", [True, False])
@pytest.mark.parametrize("field_order", ["tff", "bff"])
def test_probe_finds_combed_video_from_the_picture(tmp_path, field_order: str, coded_interlaced: bool) -> None:
    source = write_interlaced_source(tmp_path / "combed.mp4", field_order, coded_interlaced=coded_interlaced)
    metadata = restoration_metadata(str(source), "fast")

    if not coded_interlaced:
        assert metadata.field_order == "progressive"
    assert metadata.interlaced_field_order == field_order


@pytest.mark.parametrize("source", ["gradients=size=384x256:rate=30:speed=0.05", "testsrc=size=384x256:rate=30"])
@pytest.mark.parametrize("deinterlace", ["fast", "double"])
def test_probe_reports_a_progressive_picture_as_not_interlaced(tmp_path, source: str, deinterlace: str) -> None:
    path = str(_progressive_source(tmp_path, source))
    metadata = restoration_metadata(path, deinterlace)

    assert metadata.interlaced_field_order is None
    assert metadata == get_video_meta_data(path)


def test_double_counts_an_interlaced_video_in_fields(tmp_path) -> None:
    source = str(write_interlaced_source(tmp_path / "combed.mp4", "tff", coded_interlaced=True))
    frames = get_video_meta_data(source)
    fields = restoration_metadata(source, "double")

    assert fields.field_rate
    assert (fields.num_frames, fields.video_fps_exact, fields.time_base, fields.start_pts, fields.duration) == (
        2 * frames.num_frames, 2 * frames.video_fps_exact, frames.time_base / 2, 2 * frames.start_pts, frames.duration
    )
    assert (fields.coded_num_frames, fields.coded_time_base, fields.coded_start_pts) == (
        frames.num_frames, frames.time_base, frames.start_pts
    )


def _with_damaged_first_gop(tmp_path):
    """The interlaced test video with a keyframe every 12 frames, one packet of its first GOP
    damaged so the decoder rejects it."""
    source = write_interlaced_source(tmp_path / "combed.mp4", "tff", coded_interlaced=True)
    short_gops = tmp_path / "short_gops.mp4"
    subprocess.run(
        [resolve_executable("ffmpeg"), "-y", "-loglevel", "error", "-i", str(source), "-c:v", "libx264",
         "-crf", "12", "-g", "12", "-flags", "+ilme+ildct", "-top", "1", str(short_gops)],
        check=True,
    )
    damaged = tmp_path / "damaged.mp4"
    with av.open(str(short_gops)) as original, av.open(str(damaged), "w") as copy:
        stream = original.streams.video[0]
        copied = copy.add_stream_from_template(stream)
        for index, packet in enumerate(original.demux(stream)):
            if packet.size == 0:
                continue
            if index == 2:
                # A NAL unit length past the end of the packet.
                broken = av.Packet(b"\xff\xff\xff\xff" + bytes(packet)[4:])
                broken.pts, broken.dts, broken.time_base = packet.pts, packet.dts, packet.time_base
                packet = broken
            packet.stream = copied
            copy.mux(packet)
    return damaged


def test_interlace_checks_skip_a_sample_point_that_fails_to_decode(tmp_path) -> None:
    damaged = _with_damaged_first_gop(tmp_path)

    assert restoration_metadata(str(damaged), "fast").interlaced_field_order == "tff"
    with pytest.raises(SmartRenderCompatibilityError, match="requires progressive video"):
        splice_source(session_config(deinterlace="off"), damaged, tmp_path / "out.mp4")


def test_probe_skips_the_picture_test_when_deinterlacing_is_off(tmp_path) -> None:
    source = write_interlaced_source(tmp_path / "combed.mp4", "tff", coded_interlaced=True)
    assert restoration_metadata(str(source), "off").interlaced_field_order is None


def _progressive_source(tmp_path, source: str):
    path = tmp_path / "progressive.mp4"
    subprocess.run(
        [resolve_executable("ffmpeg"), "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"{source}:duration=2",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


def test_probe_ignores_an_interlaced_flag_on_a_progressive_picture(tmp_path) -> None:
    flagged = tmp_path / "flagged.mkv"
    subprocess.run(
        [resolve_executable("ffmpeg"), "-y", "-loglevel", "error",
         "-i", str(_progressive_source(tmp_path, "gradients=size=384x256:rate=30:speed=0.05")),
         "-c", "copy", "-field_order", "tt", str(flagged)],
        check=True,
    )
    metadata = restoration_metadata(str(flagged), "fast")

    assert metadata.field_order == "tt"
    assert metadata.interlaced_field_order is None


def _read(
    path, metadata, backend: str, deinterlace: str, frame_stride: int = 1, seek_ts: float | None = None
) -> tuple[torch.Tensor, list[int]]:
    with VideoReader(
        str(path), 4, torch.device("cuda:0"), metadata,
        frame_stride=frame_stride, decode_backend=backend, deinterlace=deinterlace,
    ) as reader:
        batches = [(batch.cpu(), pts) for batch, pts in reader.frames(seek_ts)]
    return torch.cat([batch for batch, _ in batches]), [p for _, pts in batches for p in pts]


def _ffmpeg_deinterlaced_rgb(path, metadata, field_order: str, mode: str) -> tuple[torch.Tensor, list[int]]:
    """The source run through FFmpeg's own bwdif, then the reader's YUV to RGB conversion, and
    FFmpeg's pts (in half the source time base)."""
    device = torch.device("cuda:0")
    converter = YuvToRgbConverter(
        metadata.video_height, metadata.video_width, metadata.color_space, False, False, device
    )
    reformatter = VideoReformatter()
    height = metadata.video_height
    with av.open(str(path)) as container:
        decoded = list(container.decode(video=0))
    rgb = []
    deinterlaced = _ffmpeg_bwdif(decoded, field_order, mode)
    for frame in deinterlaced:
        nv12 = reformatter.reformat(
            frame, format="nv12", src_color_range=AvColorRange.MPEG, dst_color_range=AvColorRange.MPEG
        )
        width = metadata.video_width
        y_plane, uv_plane = (np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)[:, :width] for plane in nv12.planes)
        y = torch.from_numpy(y_plane.copy()).to(device)
        uv = torch.from_numpy(uv_plane.copy()).to(device).view(height // 2, width // 2, 2)
        out = torch.empty((3, height, width), dtype=torch.uint8, device=device)
        converter.convert_into(y, uv, out)
        rgb.append(out.cpu())
    return torch.stack(rgb), [frame.pts for frame in deinterlaced]


@requires_gpu
@pytest.mark.parametrize("field_order", ["tff", "bff"])
@pytest.mark.parametrize(("deinterlace", "mode"), [("fast", "send_frame"), ("double", "send_field")])
def test_every_backend_reads_interlaced_video_as_ffmpeg_bwdif_shows_it(
    tmp_path, field_order: str, deinterlace: str, mode: str
) -> None:
    source = write_interlaced_source(tmp_path / "interlaced.mp4", field_order, coded_interlaced=True)
    metadata = restoration_metadata(str(source), deinterlace)
    expected, ffmpeg_pts = _ffmpeg_deinterlaced_rgb(source, metadata, field_order, mode)
    # FFmpeg's output time base is half the source's at either rate.
    expected_pts = ffmpeg_pts if metadata.field_rate else [pts // 2 for pts in ffmpeg_pts]

    for backend in ("vali", "pyav-hw", "pyav-sw"):
        frames, pts = _read(source, metadata, backend, deinterlace)
        assert pts == expected_pts, backend
        assert torch.equal(frames, expected), backend


@requires_gpu
def test_off_keeps_the_interlaced_frames(tmp_path) -> None:
    source = write_interlaced_source(tmp_path / "interlaced.mp4", "tff", coded_interlaced=True)
    metadata = restoration_metadata(str(source), "fast")
    with av.open(str(source)) as container:
        first = next(container.decode(video=0))
    frames, _ = _read(source, metadata, "pyav-sw", "off")
    deinterlaced, _ = _read(source, metadata, "pyav-sw", "fast")

    assert first.interlaced_frame
    assert not torch.equal(frames, deinterlaced)


@requires_gpu
@pytest.mark.parametrize("backend", ["vali", "pyav-sw"])
@pytest.mark.parametrize("deinterlace", ["fast", "double"])
def test_a_frame_stride_keeps_every_nth_deinterlaced_frame(tmp_path, backend: str, deinterlace: str) -> None:
    source = write_interlaced_source(tmp_path / "interlaced.mp4", "tff", coded_interlaced=True)
    metadata = restoration_metadata(str(source), deinterlace)
    every, every_pts = _read(source, metadata, backend, deinterlace)
    strided, strided_pts = _read(source, metadata, backend, deinterlace, frame_stride=3)

    assert strided_pts == every_pts[::3]
    assert torch.equal(strided, every[::3])


@requires_gpu
@pytest.mark.parametrize("backend", ["vali", "pyav-hw", "pyav-sw"])
@pytest.mark.parametrize("deinterlace", ["fast", "double"])
def test_a_seek_deinterlaces_like_a_pass_from_the_start(tmp_path, backend: str, deinterlace: str) -> None:
    source = write_interlaced_source(tmp_path / "interlaced.mp4", "tff", coded_interlaced=True)
    metadata = restoration_metadata(str(source), deinterlace)
    every, every_pts = _read(source, metadata, backend, deinterlace)
    sought, sought_pts = _read(source, metadata, backend, deinterlace, seek_ts=1.0)

    first = every_pts.index(sought_pts[0])
    assert first > 0
    assert sought_pts == every_pts[first:]
    assert torch.equal(sought, every[first:])


def test_smart_rendering_is_refused_at_double_frame_rate_only_for_interlaced_video(tmp_path) -> None:
    combed = write_interlaced_source(tmp_path / "combed.mp4", "tff", coded_interlaced=False)
    progressive = _progressive_source(tmp_path, "testsrc=size=384x256:rate=30")
    config = session_config(deinterlace="double")

    with pytest.raises(SmartRenderCompatibilityError, match="double frame rate"):
        splice_source(config, combed, tmp_path / "out.mp4")
    assert splice_source(config, progressive, tmp_path / "out.mp4").metadata.num_frames == 60


@requires_gpu
@pytest.mark.parametrize(("frame_generation", "rate"), [("none", 2), ("2x", 4)])
def test_double_rate_job_makes_a_frame_of_each_field_and_keeps_the_duration(
    tmp_path, frame_generation: str, rate: int
) -> None:
    from jasna.accelerator import supports_frame_generation
    from jasna.session_factory import build_pipeline, build_restoration_session

    if frame_generation != "none" and not supports_frame_generation("cuda:0"):
        pytest.skip("frame generation needs an RTX 40-series or newer GPU")
    source = write_interlaced_source(tmp_path / "interlaced.mp4", "tff", coded_interlaced=True)
    output = tmp_path / "output.mp4"
    config = session_config(
        device="cuda:0",
        restoration_model_name="none",
        restoration_model_path=None,
        detection_model_path=tmp_path / "missing.onnx",
        frame_generation=frame_generation,
        deinterlace="double",
        codec="hevc",
        encoder_settings={},
        disable_progress=True,
    )
    session = build_restoration_session(config, log_callback=None)
    try:
        build_pipeline(config, session, source, output).run()
    finally:
        session.close()

    frames, restored = get_video_meta_data(str(source)), get_video_meta_data(str(output))
    assert restored.num_frames == rate * frames.num_frames
    assert restored.video_fps_exact == rate * frames.video_fps_exact
    assert restored.duration == pytest.approx(frames.duration, abs=0.001)
