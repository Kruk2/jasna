# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import re
import sys
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import av
import psutil
import pytest
import torch
from av.codec.context import ThreadType

import jasna.media.video_decoder as module
from conftest import requires_gpu, requires_nvidia
from jasna.accelerator import AcceleratorVendor
from factories import (
    video_metadata,
    write_dated_source,
    write_deeper_reorder_after_sps_change_h264_source,
    write_picture_size_change_h264_source,
    write_unbounded_reorder_h264_source,
)

TEST_CLIP = Path("assets/test_clip1_1080p.mp4")

def _metadata():
    return video_metadata(
        fps=30, num_frames=30, video_file="input.mp4", video_width=16, video_height=16, codec_name="h264"
    )


def _reader(
    monkeypatch, vendor: AcceleratorVendor, backend: str = "auto", file: str = "input.mp4"
) -> module.VideoReader:
    monkeypatch.setattr(module, "vendor_for_device", lambda _device: vendor)
    monkeypatch.setattr(module, "current_stream", lambda _device: None)
    return module.VideoReader(file, 4, torch.device("cuda:0"), _metadata(), decode_backend=backend, deinterlace="off")


@requires_gpu
def test_auto_backend_falls_back_to_pyav_hwaccel_when_vali_fails(monkeypatch, caplog, tmp_path) -> None:
    def broken_vali(*args, **kwargs):
        raise module.VideoDecodeError("vali is broken")

    monkeypatch.setattr(module, "_ValiFrameSource", broken_vali)
    reader = _reader(monkeypatch, AcceleratorVendor.NVIDIA, file=str(write_dated_source(tmp_path / "source.mp4")))
    with caplog.at_level("WARNING"), reader:
        hwaccel = reader._source.video_stream.codec_context.is_hwaccel
    assert "falling back to PyAV" in caplog.text
    assert hwaccel


def test_forced_vali_backend_raises_on_failure(monkeypatch) -> None:
    def broken_vali(*args, **kwargs):
        raise RuntimeError("no decoder")

    monkeypatch.setattr(module, "_ValiFrameSource", broken_vali)
    reader = _reader(monkeypatch, AcceleratorVendor.NVIDIA, "vali")
    with pytest.raises(module.VideoDecodeError, match="no decoder"):
        reader.__enter__()


def test_amd_rejects_vali(monkeypatch) -> None:
    reader = _reader(monkeypatch, AcceleratorVendor.AMD, "vali")
    with pytest.raises(module.VideoDecodeError, match="use one of: auto, pyav-hw, pyav-sw"):
        reader.__enter__()


@pytest.mark.parametrize("vendor", [AcceleratorVendor.NVIDIA, AcceleratorVendor.AMD])
def test_pyav_sw_backend_decodes_on_the_cpu_without_hardware_decoders(monkeypatch, caplog, tmp_path, vendor) -> None:
    source = write_dated_source(tmp_path / "source.mp4")
    monkeypatch.setattr(module, "vendor_for_device", lambda _device: vendor)
    monkeypatch.setattr(module, "current_stream", lambda _device: None)
    reader = module.VideoReader(str(source), 4, torch.device("cuda:0"), _metadata(), decode_backend="pyav-sw", deinterlace="off")

    with caplog.at_level("INFO", logger=module.__name__), reader:
        context = reader._source.video_stream.codec_context
        decoding = (context.thread_type, context.is_hwaccel)

    assert decoding == (ThreadType.AUTO, False)
    assert "AMF" not in caplog.text and "NVDEC" not in caplog.text


@pytest.mark.parametrize(
    ("backend", "codec", "pixel_format", "vendor", "expected"),
    [
        ("auto", "h264", "yuv420p", AcceleratorVendor.NVIDIA, "vali"),
        ("auto", "hevc", "yuv420p10le", AcceleratorVendor.NVIDIA, "vali"),
        ("auto", "h264", "", AcceleratorVendor.NVIDIA, "vali"),
        # Issue #811: NVDEC shows stale or green pictures for VC-1 skipped frames.
        ("auto", "vc1", "yuv420p", AcceleratorVendor.NVIDIA, "pyav-sw"),
        ("auto", "vc1", "yuv420p", AcceleratorVendor.AMD, "pyav-hw"),
        ("auto", "h264", "yuv420p", AcceleratorVendor.AMD, "pyav-hw"),
        ("pyav-hw", "vc1", "yuv420p", AcceleratorVendor.NVIDIA, "pyav-hw"),
        ("pyav-hw", "h264", "yuv420p", AcceleratorVendor.AMD, "pyav-hw"),
        ("vali", "vc1", "yuv420p", AcceleratorVendor.NVIDIA, "vali"),
        # Hardware frames are read as NV12/P010, which these formats are not.
        ("auto", "h264", "yuv422p10le", AcceleratorVendor.NVIDIA, "pyav-sw"),
        ("auto", "hevc", "yuv420p12le", AcceleratorVendor.NVIDIA, "pyav-sw"),
        ("auto", "hevc", "yuv444p", AcceleratorVendor.AMD, "pyav-sw"),
        ("pyav-hw", "hevc", "yuv422p", AcceleratorVendor.NVIDIA, "pyav-sw"),
        ("vali", "hevc", "yuv422p", AcceleratorVendor.NVIDIA, "vali"),
    ],
)
def test_decode_path(backend, codec, pixel_format, vendor, expected) -> None:
    assert module._decode_path(backend, codec, pixel_format, vendor) == expected


def test_pyav_source_closes_the_file_when_decoder_setup_fails(monkeypatch, tmp_path) -> None:
    def broken_setup(_self, _ctx):
        raise RuntimeError("no decoder")

    monkeypatch.setattr(module._PyAvFrameSource, "_setup_amf_decoder", broken_setup)
    path = write_dated_source(tmp_path / "source.mp4")
    with pytest.raises(RuntimeError, match="no decoder"):
        module._PyAvFrameSource(
            str(path), 4, torch.device("cuda:0"), _metadata(), 1, AcceleratorVendor.AMD, False, None
        )
    assert str(path.resolve()) not in {file.path for file in psutil.Process().open_files()}


def test_pyav_source_skips_frames_without_planes(monkeypatch, tmp_path) -> None:
    # FFmpeg's VC-1 NVDEC hwaccel returns one empty frame when a stream starts
    # with a P frame (a cut that is not keyframe aligned).
    empty = av.VideoFrame()
    picture = av.VideoFrame(16, 16, "yuv420p")
    path = str(write_dated_source(tmp_path / "source.mp4"))
    source = module._PyAvFrameSource(
        path, 4, torch.device("cuda:0"), _metadata(), 1, AcceleratorVendor.NVIDIA, True, None
    )
    monkeypatch.setattr(source, "_decode_packet", lambda _packet, errors: ([empty, picture], errors))
    frames = list(source._decoded_frames(None))
    source.close(error_in_flight=False)
    assert frames and all(frame is picture for frame in frames)


@pytest.mark.parametrize(
    ("opened", "first", "frame"),
    [
        ((352, 288, "nv12"), (352, 288, "nv12"), (352, 288, "nv12")),
        ((352, 288, "nv12"), (368, 288, "nv12"), (368, 288, "nv12")),
    ],
    ids=["opened-size", "larger-than-opened-throughout"],
)
def test_hardware_frame_that_fits_the_opened_video_is_read(opened, first, frame) -> None:
    layouts = (module._FrameLayout(*layout) for layout in (opened, first, frame))
    assert module._hardware_frame_problem(*layouts, 512) is None


@pytest.mark.parametrize(
    ("opened", "first", "frame", "row_pitch", "named"),
    [
        ((352, 288, "nv12"), (352, 288, "nv12"), (176, 144, "nv12"), 256, "from 352x288 nv12 to 176x144 nv12"),
        ((352, 288, "nv12"), (352, 288, "nv12"), (704, 576, "nv12"), 768, "from 352x288 nv12 to 704x576 nv12"),
        ((352, 288, "nv12"), (176, 144, "nv12"), (176, 144, "nv12"), 256, "176x144, smaller than the 352x288"),
        ((352, 288, "p010le"), (352, 288, "nv12"), (352, 288, "nv12"), 512, "nv12, but the file reports p010le"),
        # The CUDA hwaccel allows FFmpeg's software fallback, which hands over CPU frames.
        ((352, 288, "nv12"), (352, 288, "nv12"), (352, 288, "yuv420p"), 352, "from 352x288 nv12 to 352x288 yuv420p"),
        ((352, 288, "p010le"), (352, 288, "p010le"), (352, 288, "p010le"), 512, "512 bytes apart, less than the 704"),
    ],
    ids=["smaller-midway", "larger-midway", "smaller-than-opened", "other-bit-depth", "cpu-frame-midway", "short-rows"],
)
def test_hardware_frame_that_does_not_fit_the_opened_video_is_refused(opened, first, frame, row_pitch, named) -> None:
    layouts = (module._FrameLayout(*layout) for layout in (opened, first, frame))
    assert named in module._hardware_frame_problem(*layouts, row_pitch)


@requires_nvidia
def test_pyav_hw_refuses_a_picture_size_change_midway(tmp_path) -> None:
    from jasna.media.probe import get_video_meta_data

    path = str(write_picture_size_change_h264_source(tmp_path / "source.mp4"))
    shown_pts = []
    with module.VideoReader(
        path, batch_size=1, device=torch.device("cuda", 0), metadata=get_video_meta_data(path),
        decode_backend="pyav-hw", deinterlace="off",
    ) as reader:
        with pytest.raises(
            module.VideoDecodeError, match=f"{re.escape(path)} near .*from 352x288 nv12 to 176x144 nv12"
        ):
            for _batch, pts in reader.frames():
                shown_pts.extend(pts)
    assert len(shown_pts) == 15


def test_frames_before_the_stream_start_are_dropped_before_the_stride() -> None:
    # An MP4 cut mid-GOP keeps the GOP's lead-in before the stream start; VALI and the
    # AMF decoders still return those frames.
    shown = module._shown_frames(iter([-1024, -512, 0, 512, 1024]), lambda pts: pts, 0, 2)
    assert list(shown) == [0, 1024]


@pytest.mark.parametrize(
    ("time_base", "start_pts", "keyframe_pts", "frame_duration"),
    [
        # Issue #709: 0.7 µs past a whole microsecond on a 1/10000000 time base.
        (Fraction(1, 10_000_000), 0, 15_066_374_667, 333_333),
        (Fraction(1, 10_000_000), 6_666_667, 40_666_667, 333_333),
        (Fraction(1, 90_000), 0, 135_135, 3003),
        (Fraction(1, 90_000), 126_000, 396_396, 3003),
        (Fraction(1, 90_000), -6006, 135_135, 3003),
        (Fraction(1, 1000), 0, 4067, 33),
    ],
)
@requires_gpu
def test_vali_seek_starts_decoding_at_or_before_the_span_first_frame(
    time_base, start_pts, keyframe_pts, frame_duration
) -> None:
    seek_ts = float((keyframe_pts - start_pts) * time_base)
    seconds = module._vali_seek_seconds(seek_ts, start_pts, time_base)
    # VALI's TsFromTime rounds to whole µs and rescales to the stream time base; its seek adds
    # the stream start for the file seek, and it skips decoded frames below the bare value.
    vali_pts = round(Fraction(round(seconds * 1_000_000), 1_000_000) / time_base)
    file_seek_pts, skip_below_pts = vali_pts + start_pts, vali_pts
    assert file_seek_pts <= keyframe_pts
    assert skip_below_pts <= keyframe_pts
    assert keyframe_pts - frame_duration < max(file_seek_pts, skip_below_pts)


class _FakeVali:
    class TaskExecInfo:
        END_OF_STREAM = "END_OF_STREAM"
        FAIL = SimpleNamespace(name="FAIL")

    class PixelFormat:
        NV12 = SimpleNamespace(name="NV12")
        P10 = SimpleNamespace(name="P10")
        P12 = SimpleNamespace(name="P12")

    class PacketData:
        def __init__(self):
            self.pts = None

    class SeekContext:
        def __init__(self, seek_ts):
            self.seek_ts = seek_ts

    class Surface:
        @staticmethod
        def Make(format, width, height, gpu_id):
            memory = torch.zeros(height * 3 // 2 * width, dtype=torch.uint8, device="cuda:0")
            plane = SimpleNamespace(Pitch=width, GpuMem=memory.data_ptr(), ElemSize=1)
            return SimpleNamespace(Planes=[plane], memory=memory)


def _install_fake_vali(monkeypatch, script, fmt=None):
    """script: list of (success, info, pts, message) consumed per decode call."""
    calls = []

    class PyDecoder:
        def __init__(self, file, opts, gpu_id, stream):
            self.opts = opts
            self.IsAccelerated = True
            self.Format = fmt or _FakeVali.PixelFormat.NV12
            self.Width = 16
            self.Height = 16

        def DecodeSingleSurfaceAsyncDetailed(self, surf, pkt_data, seek_ctx=None):
            calls.append(seek_ctx)
            success, info, pts, message = script.pop(0)
            pkt_data.pts = pts
            return success, SimpleNamespace(info=info, message=message)

    fake = SimpleNamespace(
        PyDecoder=PyDecoder,
        TaskExecInfo=_FakeVali.TaskExecInfo,
        PixelFormat=_FakeVali.PixelFormat,
        PacketData=_FakeVali.PacketData,
        SeekContext=_FakeVali.SeekContext,
        Surface=_FakeVali.Surface,
    )
    monkeypatch.setitem(sys.modules, "python_vali", fake)
    monkeypatch.setattr(module, "_create_blocking_cuda_stream", lambda device: (None, torch.cuda.Stream(device)))
    converter = MagicMock(height=16, width=16)
    monkeypatch.setattr(module, "YuvToRgbConverter", MagicMock(return_value=converter))
    return calls, converter


def _frame(pts: int, message: str = ""):
    return (True, None, pts, message)


_EOF = (False, _FakeVali.TaskExecInfo.END_OF_STREAM, None, "")


def _vali_source(batch_size: int = 2, frame_stride: int = 1, file: str = "input.mp4") -> module._ValiFrameSource:
    return module._ValiFrameSource(file, batch_size, torch.device("cuda:0"), _metadata(), frame_stride, None)


@requires_gpu
def test_vali_source_batches_and_final_partial_batch(monkeypatch) -> None:
    script = [_frame(pts) for pts in (0, 512, 1024, 2048, 4096)] + [_EOF]
    _install_fake_vali(monkeypatch, script)
    source = _vali_source(batch_size=2)
    batches = list(source.frames(None))
    assert [pts for _batch, pts in batches] == [[0, 512], [1024, 2048], [4096]]
    assert [tuple(batch.shape) for batch, _pts in batches] == [
        (2, 3, 16, 16),
        (2, 3, 16, 16),
        (1, 3, 16, 16),
    ]


@requires_gpu
def test_vali_source_drops_the_lead_in_before_the_stream_start(monkeypatch) -> None:
    script = [_frame(pts) for pts in (-1024, -512, 0, 512, 1024)] + [_EOF]
    _calls, converter = _install_fake_vali(monkeypatch, script)
    source = _vali_source(batch_size=4, frame_stride=2)
    batches = list(source.frames(None))
    assert [pts for _batch, pts in batches] == [[0, 1024]]
    assert converter.convert_into.call_count == 2


@requires_gpu
def test_vali_source_tolerates_sleeping_disk_on_open(monkeypatch) -> None:
    _install_fake_vali(monkeypatch, [_EOF])
    assert int(_vali_source().decoder.opts["timeout"]) >= 30_000


@requires_gpu
def test_vali_source_frame_stride_skips_conversion(monkeypatch) -> None:
    script = [_frame(pts) for pts in (0, 1, 2, 3, 4, 5)] + [_EOF]
    _calls, converter = _install_fake_vali(monkeypatch, script)
    source = _vali_source(batch_size=4, frame_stride=2)
    batches = list(source.frames(None))
    assert [pts for _batch, pts in batches] == [[0, 2, 4]]
    assert converter.convert_into.call_count == 3


@requires_gpu
def test_vali_source_logs_recovered_corruption(monkeypatch, caplog) -> None:
    script = [_frame(0), _frame(512, "recovered after 1 corrupt packet(s)"), _EOF]
    _install_fake_vali(monkeypatch, script)
    source = _vali_source(batch_size=4)
    with caplog.at_level("WARNING"):
        batches = list(source.frames(None))
    assert [pts for _batch, pts in batches] == [[0, 512]]
    assert "Recovered video corruption" in caplog.text


@requires_gpu
def test_vali_source_hard_decode_failure_names_where_it_happened(monkeypatch) -> None:
    script = [
        _frame(0),
        _frame(30 * 3723),
        (False, _FakeVali.TaskExecInfo.FAIL, None, "too many consecutive corrupt packets"),
    ]
    _install_fake_vali(monkeypatch, script)
    source = _vali_source(batch_size=4)
    with pytest.raises(module.VideoDecodeError, match="near 01:02:03.*too many consecutive corrupt packets"):
        list(source.frames(None))


@requires_gpu
def test_vali_source_reads_a_seek_to_the_start_from_its_first_frame(monkeypatch) -> None:
    # VALI's own seek to 0 jumps to the next keyframe when the first one lies before
    # the stream start (an MP4 cut mid-GOP).
    script = [_frame(0), _frame(512), _EOF]
    calls, _converter = _install_fake_vali(monkeypatch, script)
    source = _vali_source(batch_size=4)
    batches = list(source.frames(0.0))
    assert [pts for _batch, pts in batches] == [[0, 512]]
    assert calls == [None, None, None]


@requires_gpu
def test_vali_source_seek_discards_smoke_frame(monkeypatch, tmp_path) -> None:
    script = [_frame(0), _frame(30720), _frame(31232), _EOF]
    calls, _converter = _install_fake_vali(monkeypatch, script)
    source = _vali_source(batch_size=2, file=str(write_dated_source(tmp_path / "source.mp4")))
    batches = list(source.frames(2.0))
    assert [pts for _batch, pts in batches] == [[30720, 31232]]
    assert calls[0] is None
    assert isinstance(calls[1], _FakeVali.SeekContext) and calls[1].seek_ts == 2.0
    assert calls[2] is None


@requires_gpu
def test_vali_source_rejects_unsupported_surface_format(monkeypatch) -> None:
    script = [_frame(0), _EOF]
    _install_fake_vali(monkeypatch, script, fmt=_FakeVali.PixelFormat.P12)
    with pytest.raises(module.VideoDecodeError, match="P12"):
        _vali_source()


def _vali_fork_available() -> bool:
    try:
        import python_vali as vali
    except ImportError:
        return False
    return hasattr(vali.PyDecoder, "DecodeSingleSurfaceAsyncDetailed")


@pytest.mark.skipif(
    not torch.cuda.is_available() or not TEST_CLIP.exists() or not _vali_fork_available(),
    reason="needs a GPU, the test clip and the python_vali fork",
)
def test_vali_backend_matches_pyav_hw_output() -> None:
    from jasna.media.probe import get_video_meta_data

    metadata = get_video_meta_data(str(TEST_CLIP))
    device = torch.device("cuda", 0)

    def first_batch(backend):
        with module.VideoReader(
            str(TEST_CLIP), batch_size=4, device=device, metadata=metadata, decode_backend=backend,
            deinterlace="off",
        ) as reader:
            batch, pts = next(reader.frames())
            return batch.clone(), pts

    vali_batch, vali_pts = first_batch("vali")
    pyav_batch, pyav_pts = first_batch("pyav-hw")
    assert vali_pts == pyav_pts
    assert torch.equal(vali_batch, pyav_batch)


@pytest.mark.skipif(
    not torch.cuda.is_available() or not _vali_fork_available(),
    reason="needs a GPU and the python_vali fork",
)
@pytest.mark.parametrize(
    "write_source",
    [write_unbounded_reorder_h264_source, write_deeper_reorder_after_sps_change_h264_source],
    ids=["sps-without-reorder-limit", "deeper-reorder-after-sps-change"],
)
def test_vali_keeps_frame_order_of_reordered_h264(tmp_path, write_source) -> None:
    from jasna.media.probe import get_video_meta_data

    path = str(write_source(tmp_path / "source.mp4"))
    metadata = get_video_meta_data(path)
    device = torch.device("cuda", 0)

    def frame_levels(backend):
        with module.VideoReader(path, batch_size=8, device=device, metadata=metadata, decode_backend=backend, deinterlace="off") as reader:
            return torch.cat([batch.float().mean(dim=(1, 2, 3)) for batch, _pts in reader.frames()]).cpu()

    vali_levels = frame_levels("vali")
    software_levels = frame_levels("pyav-sw")
    assert vali_levels.shape == software_levels.shape
    torch.testing.assert_close(vali_levels, software_levels, atol=2, rtol=0)


@requires_gpu
def test_vali_source_seek_with_stride_reanchors_at_seek(monkeypatch, tmp_path) -> None:
    script = [_frame(0)] + [_frame(pts) for pts in (30720, 31232, 31744, 32256)] + [_EOF]
    _install_fake_vali(monkeypatch, script)
    source = _vali_source(batch_size=2, frame_stride=2, file=str(write_dated_source(tmp_path / "source.mp4")))
    batches = list(source.frames(2.0))
    assert [pts for _batch, pts in batches] == [[30720, 31744]]


@pytest.mark.skipif(
    not torch.cuda.is_available() or not TEST_CLIP.exists() or not _vali_fork_available(),
    reason="needs a GPU, the test clip and the python_vali fork",
)
@pytest.mark.parametrize("backend", ["vali", "pyav-hw", "pyav-sw"])
def test_batch_written_after_queued_work_of_a_non_default_consumer_stream(backend: str) -> None:
    from jasna.media.probe import get_video_meta_data

    metadata = get_video_meta_data(str(TEST_CLIP))
    device = torch.device("cuda", 0)
    with (
        module.VideoReader(
            str(TEST_CLIP), batch_size=4, device=device, metadata=metadata, decode_backend=backend,
            deinterlace="off",
        ) as reader,
        closing(reader.frames()) as frames,
    ):
        next(frames)
        expected = next(frames)[0].clone()

    consumer = torch.cuda.Stream(device)
    with (
        torch.cuda.stream(consumer),
        module.VideoReader(
            str(TEST_CLIP), batch_size=4, device=device, metadata=metadata, decode_backend=backend,
            deinterlace="off",
        ) as reader,
        closing(reader.frames()) as frames,
    ):
        next(frames)
        sevens = torch.full_like(expected, 7)
        recycled = torch.empty_like(expected)
        recycled_ptr = recycled.data_ptr()
        torch.cuda._sleep(2_000_000_000)
        recycled.copy_(sevens)
        del recycled
        batch, _ = next(frames)
        consumer.synchronize()
        assert batch.data_ptr() == recycled_ptr
        assert torch.equal(batch, expected)
