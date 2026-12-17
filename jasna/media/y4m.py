# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Uncompressed Y4M (YUV4MPEG2) video on stdout, for piping Jasna into another encoder."""
from __future__ import annotations

import errno
import functools
import os
import sys
import threading
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO

from jasna.media.probe import UnsupportedVideoError, VideoMetadata
from jasna.os_utils import STD_OUTPUT_HANDLE, set_os_std_handle

STDOUT_OUTPUT = Path("-")
"""The ``--output`` that writes Y4M to stdout."""

FRAME_MARKER = b"FRAME\n"
_VFR_DRIFT_FRAMES = 2


@functools.cache
def video_stdout() -> BinaryIO:
    """The process's stdout, kept for the video alone. From the first call on, file descriptor 1,
    ``sys.stdout`` and Windows' standard output handle write to stderr, so prints, progress bars,
    native libraries and child processes cannot write into the video."""
    sys.stdout.flush()
    video = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    set_os_std_handle(STD_OUTPUT_HANDLE, sys.stderr.fileno())
    sys.stdout = sys.stderr
    return video


def y4m_header(
    width: int, height: int, fps: Fraction, sample_aspect_ratio: Fraction, *, ten_bit: bool, full_range: bool
) -> bytes:
    """The stream header as FFmpeg's yuv4mpegpipe muxer writes it for progressive 4:2:0 video."""
    chroma = "C420p10 XYSCSS=420P10" if ten_bit else "C420jpeg XYSCSS=420JPEG"
    color_range = "FULL" if full_range else "LIMITED"
    return (
        f"YUV4MPEG2 W{width} H{height} F{fps.numerator}:{fps.denominator} Ip "
        f"A{sample_aspect_ratio.numerator}:{sample_aspect_ratio.denominator} {chroma} XCOLORRANGE={color_range}\n"
    ).encode("ascii")


def frame_rate_drift_frames(metadata: VideoMetadata) -> float:
    """How many frames apart the nominal and the measured frame rate put the end of the video;
    an unknown measured rate counts as none."""
    if not metadata.average_fps:
        return 0.0
    return abs(metadata.average_fps - metadata.video_fps) * metadata.duration


def require_constant_frame_rate(metadata: VideoMetadata) -> None:
    """Y4M and streaming send frames without timestamps, so a variable frame rate video would
    play at the wrong speed."""
    if frame_rate_drift_frames(metadata) > _VFR_DRIFT_FRAMES:
        raise UnsupportedVideoError(
            f"This video has a variable frame rate ({metadata.average_fps:.3f} fps on average, "
            f"{metadata.video_fps:.3f} fps nominal), and Y4M output and streaming need a constant one. "
            "Save to a video file instead, or convert the video to a constant frame rate first."
        )


class VideoPipeClosedError(RuntimeError):
    pass


def _reader_exited(error: OSError) -> bool:
    """Writing to a pipe whose reader exited fails with EPIPE, or with EINVAL on Windows."""
    return isinstance(error, BrokenPipeError) or (sys.platform == "win32" and error.errno == errno.EINVAL)


class Y4mOutput:
    """Y4M video written to ``stream``. When the program reading it exits (a broken pipe), ``stop``
    is set so the job stops, later writes are dropped and ``closed`` turns true."""

    def __init__(self, stream: BinaryIO, stop: threading.Event):
        self._stream = stream
        self._stop = stop
        self.closed = False

    def write(self, *chunks) -> None:
        for chunk in chunks:
            self._guarded(self._stream.write, chunk)

    def flush(self) -> None:
        self._guarded(self._stream.flush)

    def _guarded(self, action, *args) -> None:
        if self.closed:
            return
        try:
            action(*args)
        except OSError as error:
            if not _reader_exited(error):
                raise
            self.closed = True
            self._stop.set()
            # What is still buffered goes nowhere, instead of failing again when Python exits.
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, self._stream.fileno())
            os.close(devnull)
