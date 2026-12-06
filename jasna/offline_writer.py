from __future__ import annotations

import threading
import time

import torch

from jasna.media.video_encoder import VideoEncoder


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
