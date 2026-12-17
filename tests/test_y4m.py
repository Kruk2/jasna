# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import errno
import io
import os
import subprocess
import sys
import threading
from fractions import Fraction
from unittest.mock import patch

import av
import numpy as np
import pytest
import torch

from conftest import requires_gpu
from factories import session_config, video_metadata
from jasna.media.probe import UnsupportedVideoError
from jasna.media.video_encoder import planar_frame
from jasna.media.y4m import (
    FRAME_MARKER,
    STDOUT_OUTPUT,
    VideoPipeClosedError,
    Y4mOutput,
    frame_rate_drift_frames,
    require_constant_frame_rate,
    y4m_header,
)
from jasna.session_factory import build_pipeline, build_restoration_session

HEIGHT, WIDTH = 4, 6


def _host_frame(ten_bit: bool) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    """A packed NV12/P010 host frame and the Y, U and V sample values it holds."""
    peak = 1023 if ten_bit else 255
    y = (np.arange(HEIGHT * WIDTH).reshape(HEIGHT, WIDTH) * 37) % peak
    u = (np.arange(HEIGHT * WIDTH // 4).reshape(HEIGHT // 2, WIDTH // 2) * 91 + 5) % peak
    v = (np.arange(HEIGHT * WIDTH // 4).reshape(HEIGHT // 2, WIDTH // 2) * 53 + 900) % peak
    chroma = np.stack([u, v], axis=-1).reshape(HEIGHT // 2, WIDTH)
    packed = np.concatenate([y, chroma])
    if ten_bit:
        return torch.from_numpy((packed << 6).astype(np.uint16)), y, u, v
    return torch.from_numpy(packed.astype(np.uint8)), y, u, v


@pytest.mark.parametrize(("ten_bit", "pix_fmt"), [(False, "yuv420p"), (True, "yuv420p10le")])
@pytest.mark.parametrize("full_range", [False, True])
def test_y4m_stream_reads_back_in_ffmpeg_with_its_rate_aspect_range_and_samples(ten_bit, pix_fmt, full_range):
    packed, y, u, v = _host_frame(ten_bit)
    body = planar_frame(packed, HEIGHT, "p010le" if ten_bit else "nv12")
    header = y4m_header(WIDTH, HEIGHT, Fraction(30000, 1001), Fraction(4, 3), ten_bit=ten_bit, full_range=full_range)
    stream = io.BytesIO(header + (FRAME_MARKER + body.tobytes()) * 2)

    with av.open(stream, format="yuv4mpegpipe") as container:
        video = container.streams.video[0]
        frames = list(container.decode(video))
        assert (video.average_rate, video.sample_aspect_ratio) == (Fraction(30000, 1001), Fraction(4, 3))
        assert (video.codec_context.pix_fmt, video.codec_context.color_range) == (pix_fmt, 2 if full_range else 1)
    assert len(frames) == 2
    planes = [frames[1].to_ndarray()[:HEIGHT], frames[1].to_ndarray()[HEIGHT:].reshape(2, HEIGHT // 2, WIDTH // 2)]
    np.testing.assert_array_equal(planes[0], y)
    np.testing.assert_array_equal(planes[1], np.stack([u, v]))


@pytest.mark.parametrize(("average_fps", "duration"), [(29.5, 600.0), (30.3, 60.0)])
def test_variable_frame_rate_video_does_not_stream_as_y4m(average_fps, duration):
    with pytest.raises(UnsupportedVideoError, match="variable frame rate"):
        require_constant_frame_rate(video_metadata(fps=30, average_fps=average_fps, duration=duration))


@pytest.mark.parametrize(
    ("average_fps", "duration", "drift"),
    [
        (449 / 15, 15.0, 1.0),  # the last frame missing from a 15 s clip
        (0.0, 600.0, 0.0),  # measured rate unknown
    ],
)
def test_frame_rate_drift_counts_the_frames_the_end_moves(average_fps, duration, drift):
    metadata = video_metadata(fps=30, average_fps=average_fps, duration=duration)

    assert frame_rate_drift_frames(metadata) == pytest.approx(drift)


def test_a_closed_reader_stops_the_job_once_and_drops_later_frames():
    read_end, write_end = os.pipe()
    os.close(read_end)
    stop = threading.Event()
    output = Y4mOutput(os.fdopen(write_end, "wb"), stop)

    output.write(b"x" * (1 << 20))
    output.write(FRAME_MARKER)
    output.flush()

    assert (output.closed, stop.is_set()) == (True, True)


class _WindowsClosedPipe(io.FileIO):
    """A pipe whose reader exited, as Windows reports it: EINVAL instead of EPIPE."""

    def write(self, data):
        raise OSError(errno.EINVAL, "Invalid argument")


def test_a_reader_closed_on_windows_stops_the_job(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    stop = threading.Event()
    output = Y4mOutput(_WindowsClosedPipe(tmp_path / "pipe", "wb"), stop)

    output.write(FRAME_MARKER)

    assert (output.closed, stop.is_set()) == (True, True)


_CLAIM_STDOUT = """
import os
import subprocess
import sys
from jasna.media.y4m import video_stdout
video = video_stdout()
print("printed")
os.write(1, b"native ")
os.system("echo child")
subprocess.run([sys.executable, "-c", "print('python child')"], check=True)
video.write(b"VIDEO")
video.flush()
"""


def test_claiming_stdout_sends_every_other_writer_to_stderr():
    result = subprocess.run([sys.executable, "-c", _CLAIM_STDOUT], capture_output=True, check=True, timeout=120)

    assert result.stdout == b"VIDEO"
    assert result.stderr.split() == [b"printed", b"native", b"child", b"python", b"child"]


FRAMES = 24


def _ffv1_source(path, pix_fmt: str):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "gradients=size=320x240:rate=24000/1001",
         "-frames:v", str(FRAMES), "-vf", "setsar=4/3", "-pix_fmt", pix_fmt, "-c:v", "ffv1", str(path)],
        check=True,
    )
    return path


def _identity_lut(path):
    corners = [f"{r} {g} {b}" for b in (0, 1) for g in (0, 1) for r in (0, 1)]
    path.write_text("\n".join(["LUT_3D_SIZE 2", *corners]))
    return path


def _run_into_ffmpeg(tmp_path, source, reader_args: list[str]):
    """Restore ``source`` with ``--output -`` while ffmpeg reads the Y4M from its stdin."""
    config = session_config(
        device="cuda:0", restoration_model_name="none", restoration_model_path=None,
        detection_model_path=tmp_path / "missing.onnx", lut_path=str(_identity_lut(tmp_path / "identity.cube")),
        deinterlace="off", codec="hevc", encoder_vendor="cpu", encoder_settings={}, disable_progress=True,
    )
    reader = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "yuv4mpegpipe", "-i", "-", *reader_args], stdin=subprocess.PIPE
    )
    session = build_restoration_session(config, log_callback=None)
    try:
        with patch("jasna.pipeline.video_stdout", return_value=reader.stdin):
            build_pipeline(config, session, source, STDOUT_OUTPUT).run()
    finally:
        session.close()
        reader.stdin.close()
        reader.wait(timeout=60)


def _planes(path) -> tuple[list[np.ndarray], object]:
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        frames = [frame.to_ndarray() for frame in container.decode(video)]
        return frames, (video.codec_context.width, video.codec_context.height, video.average_rate,
                        video.sample_aspect_ratio, video.codec_context.pix_fmt)


@requires_gpu
@pytest.mark.parametrize("pix_fmt", ["yuv420p", "yuv420p10le"])
def test_restored_y4m_pipes_into_ffmpeg_with_every_frame(tmp_path, pix_fmt):
    source = _ffv1_source(tmp_path / "source.mkv", pix_fmt)
    received = tmp_path / "received.mkv"

    _run_into_ffmpeg(tmp_path, source, ["-c:v", "ffv1", str(received)])

    (expected, source_format), (got, received_format) = _planes(source), _planes(received)
    assert received_format == source_format
    assert len(got) == len(expected) == FRAMES
    # The frames pass through 8-bit RGB, so 10-bit samples come back within about one 8-bit step.
    one_eight_bit_step = 4 if pix_fmt == "yuv420p10le" else 1
    error = np.abs(np.stack(got).astype(np.int32) - np.stack(expected).astype(np.int32))
    assert error.mean() < one_eight_bit_step


@requires_gpu
def test_a_reader_that_exits_early_stops_the_job_with_a_clear_error(tmp_path):
    source = _ffv1_source(tmp_path / "source.mkv", "yuv420p")

    with pytest.raises(VideoPipeClosedError, match="closed it before the end"):
        _run_into_ffmpeg(tmp_path, source, ["-frames:v", "1", "-f", "null", "-"])
