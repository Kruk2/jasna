from fractions import Fraction

import av
import numpy as np
import pytest
import torch
from av.video.reformatter import ColorRange as AvColorRange, VideoReformatter

from jasna.media.deinterlace import Deinterlacer, bwdif_plane
from jasna.media.probe import get_video_meta_data
from jasna.media.video_decoder import VideoReader
from jasna.media.yuv_to_rgb import YuvToRgbConverter
from factories import write_dated_source, write_interlaced_source

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _bwdif_graph(width: int, height: int, pixel_format: str, field_order: str):
    graph = av.filter.Graph()
    source = graph.add_buffer(width=width, height=height, format=pixel_format, time_base=Fraction(1, 25))
    bwdif = graph.add("bwdif", f"mode=send_frame:parity={field_order}:deint=all")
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


def _ffmpeg_bwdif(frames: list[av.VideoFrame], field_order: str) -> list[av.VideoFrame]:
    graph = _bwdif_graph(frames[0].width, frames[0].height, frames[0].format.name, field_order)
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


@pytest.mark.parametrize(("pixel_format", "dtype", "peak"), [("yuv420p", np.uint8, 255), ("yuv420p10le", np.uint16, 1023)])
@pytest.mark.parametrize("field_order", ["tff", "bff"])
@pytest.mark.parametrize("height", [8, 36])
def test_bwdif_plane_matches_ffmpeg_on_every_frame(pixel_format, dtype, peak, field_order, height) -> None:
    rng = np.random.default_rng(height)
    width, count = 24, 5
    frames = []
    for index in range(count):
        frame = av.VideoFrame.from_ndarray(
            rng.integers(0, peak + 1, (height * 3 // 2, width)).astype(dtype), format=pixel_format
        )
        frame.pts = index
        frames.append(frame)
    expected = _ffmpeg_bwdif(frames, field_order)
    kept_parity = 0 if field_order == "tff" else 1
    sample_bytes = np.dtype(dtype).itemsize

    assert len(expected) == count
    for plane_index in range(3):
        planes = [torch.from_numpy(_plane(frame, plane_index, dtype)) for frame in frames]
        for index in range(count):
            rebuilt = bwdif_plane(
                planes[index - 1] if index else None,
                planes[index],
                planes[min(index + 1, count - 1)],
                kept_parity,
                peak,
                sample_bytes,
            )
            np.testing.assert_array_equal(rebuilt.numpy(), _plane(expected[index], plane_index, dtype))


def _rebuilt_frames(deinterlacer: Deinterlacer, frames: torch.Tensor) -> list[torch.Tensor]:
    rebuilt = []
    for frame in frames:
        deinterlacer.slot().copy_(frame)
        if deinterlacer.push(True):
            rebuilt.append(deinterlacer.output.clone().cpu())
    deinterlacer.finish()
    return rebuilt + [deinterlacer.output.clone().cpu()]


@needs_gpu
@pytest.mark.parametrize("is_10bit", [False, True])
@pytest.mark.parametrize("field_order", ["tff", "bff"])
def test_gpu_kernel_matches_the_torch_path(is_10bit: bool, field_order: str) -> None:
    height, width = 64, 96
    peak = 1023 if is_10bit else 255
    codes = torch.randint(0, peak + 1, (4, height * 3 // 2, width), generator=torch.Generator().manual_seed(1))
    frames = (codes << 6).to(torch.uint16) if is_10bit else codes.to(torch.uint8)

    gpu = _rebuilt_frames(Deinterlacer(height, width, is_10bit, field_order, torch.device("cuda:0")), frames.cuda())
    cpu = _rebuilt_frames(Deinterlacer(height, width, is_10bit, field_order, torch.device("cpu")), frames)

    assert len(gpu) == len(cpu) == 4
    for gpu_frame, cpu_frame in zip(gpu, cpu):
        assert torch.equal(gpu_frame, cpu_frame)


@pytest.mark.parametrize("field_order", ["tff", "bff"])
def test_probe_takes_the_field_order_from_the_frames(tmp_path, field_order: str) -> None:
    metadata = get_video_meta_data(str(write_interlaced_source(tmp_path / "interlaced.mp4", field_order)))
    assert metadata.interlaced_field_order == field_order


def test_probe_reports_progressive_video_as_not_interlaced(tmp_path) -> None:
    assert get_video_meta_data(str(write_dated_source(tmp_path / "progressive.mp4"))).interlaced_field_order is None


def _read(path, metadata, backend: str, deinterlace: str, frame_stride: int = 1) -> tuple[torch.Tensor, list[int]]:
    with VideoReader(
        str(path), 4, torch.device("cuda:0"), metadata,
        frame_stride=frame_stride, decode_backend=backend, deinterlace=deinterlace,
    ) as reader:
        batches = [(batch.cpu(), pts) for batch, pts in reader.frames()]
    return torch.cat([batch for batch, _ in batches]), [p for _, pts in batches for p in pts]


def _ffmpeg_deinterlaced_rgb(path, metadata, field_order: str) -> torch.Tensor:
    """The source run through FFmpeg's own bwdif, then the reader's YUV to RGB conversion."""
    device = torch.device("cuda:0")
    converter = YuvToRgbConverter(
        metadata.video_height, metadata.video_width, metadata.color_space, False, False, device
    )
    reformatter = VideoReformatter()
    height = metadata.video_height
    with av.open(str(path)) as container:
        decoded = list(container.decode(video=0))
    rgb = []
    for frame in _ffmpeg_bwdif(decoded, field_order):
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
    return torch.stack(rgb)


@needs_gpu
@pytest.mark.parametrize("field_order", ["tff", "bff"])
def test_every_backend_reads_interlaced_video_as_ffmpeg_bwdif_shows_it(tmp_path, field_order: str) -> None:
    source = write_interlaced_source(tmp_path / "interlaced.mp4", field_order)
    metadata = get_video_meta_data(str(source))
    expected = _ffmpeg_deinterlaced_rgb(source, metadata, field_order)
    _, source_pts = _read(source, metadata, "pyav-sw", "off")

    for backend in ("vali", "pyav-hw", "pyav-sw"):
        frames, pts = _read(source, metadata, backend, "fast")
        assert pts == source_pts
        assert torch.equal(frames, expected), backend


@needs_gpu
def test_off_keeps_the_interlaced_frames(tmp_path) -> None:
    source = write_interlaced_source(tmp_path / "interlaced.mp4", "tff")
    metadata = get_video_meta_data(str(source))
    with av.open(str(source)) as container:
        first = next(container.decode(video=0))
    frames, _ = _read(source, metadata, "pyav-sw", "off")
    deinterlaced, _ = _read(source, metadata, "pyav-sw", "fast")

    assert first.interlaced_frame
    assert not torch.equal(frames, deinterlaced)


@needs_gpu
@pytest.mark.parametrize("backend", ["vali", "pyav-sw"])
def test_a_frame_stride_keeps_every_nth_deinterlaced_frame(tmp_path, backend: str) -> None:
    source = write_interlaced_source(tmp_path / "interlaced.mp4", "tff")
    metadata = get_video_meta_data(str(source))
    every, every_pts = _read(source, metadata, backend, "fast")
    strided, strided_pts = _read(source, metadata, backend, "fast", frame_stride=3)

    assert strided_pts == every_pts[::3]
    assert torch.equal(strided, every[::3])
