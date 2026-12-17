# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import torch

from jasna.media.video_encoder import VideoEncoder
from jasna.progressbar import Progressbar

if TYPE_CHECKING:
    from jasna.media.frames import FrameSource, FrameWriter


class OfflineFrameWriter:
    """Writes a job's frames to its encoder, which opens on the first one."""

    def __init__(self, encoder_ctx: VideoEncoder, encode_heartbeat: list[float]):
        self._encoder_ctx = encoder_ctx
        self._encode_heartbeat = encode_heartbeat
        self._entered = False

    def write(self, frame: torch.Tensor, pts: int) -> None:
        if not self._entered:
            self._encoder_ctx.__enter__()
            self._entered = True
        self._encoder_ctx.encode(frame, pts)
        self._encode_heartbeat[0] = time.monotonic()

    def after_write(self, frames_written: int, stop_event: threading.Event) -> None:
        pass

    def finish(self) -> None:
        if self._entered:
            self._entered = False
            self._encoder_ctx.__exit__(None, None, None)

    def close(self) -> None:
        """After ``finish`` a no-op; otherwise the job stopped or failed, and the output ends
        where it got to instead of looking complete."""
        if self._entered:
            self._entered = False
            self._encoder_ctx.abort()


def write_decoded_frames(
    frames: FrameSource, writer: FrameWriter, progress: Progressbar, cancel: threading.Event
) -> None:
    """Write every frame ``frames`` decodes, as it is, and finish ``writer``; a cancel stops at
    the next batch and leaves the output unfinished."""
    try:
        for batch, pts in frames():
            if cancel.is_set():
                return
            for frame, frame_pts in zip(batch, pts):
                writer.write(frame, frame_pts)
            progress.update(len(pts))
        writer.finish()
    finally:
        writer.close()
