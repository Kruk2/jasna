"""Decoded frame batches of a video file and the writer finished frames go to."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Protocol

import torch

from jasna.session_config import DecodeBackendName, DeinterlaceName

FrameBatches = Iterator[tuple[torch.Tensor, list[int]]]


FrameSource = Callable[[], FrameBatches]


class FrameWriter(Protocol):
    """``finish`` once every frame is written; ``close`` (also after ``finish``) releases it."""

    def write(self, frame: torch.Tensor, pts: int) -> None: ...

    def finish(self) -> None: ...

    def close(self) -> None: ...


def video_frames(
    path: Path,
    metadata,
    *,
    batch_size: int,
    device: torch.device,
    frame_stride: int,
    decode_backend: DecodeBackendName,
    deinterlace: DeinterlaceName,
    seek_ts: float | None,
    end_pts: int | None,
) -> FrameSource:
    """Decoded batches of ``path`` from the keyframe at ``seek_ts`` (the start when None),
    stopping before ``end_pts`` (the end when None)."""
    from jasna.media.video_decoder import VideoReader

    def frames() -> FrameBatches:
        with VideoReader(
            str(path),
            batch_size,
            device,
            metadata,
            frame_stride=frame_stride,
            decode_backend=decode_backend,
            deinterlace=deinterlace,
        ) as reader:
            for batch, pts in reader.frames(seek_ts):
                if end_pts is None:
                    yield batch, pts
                    continue
                keep = next((i for i, p in enumerate(pts) if int(p) >= end_pts), len(pts))
                if keep:
                    yield batch[:keep], pts[:keep]
                if keep < len(pts):
                    return

    return frames
