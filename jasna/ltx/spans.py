# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""What an LTX run restores: segments (pts ranges with their seeds), the decoded spans holding them and
their frames, batched per segment."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction

import torch

from jasna.gpu_memory import gpu_refused_allocation
from jasna.ltx.inference import Cancelled
from jasna.media.frames import FrameBatches, FrameSource, FrameWriter

WHOLE_VIDEO_PTS = (-(1 << 63), (1 << 63) - 1)


@dataclass(frozen=True)
class LtxSegment:
    """The frames with ``start_pts <= pts < end_pts``; every window draws noise from ``seed``."""

    start_pts: int
    end_pts: int
    seed: int

    def contains(self, pts: int) -> bool:
        return self.start_pts <= pts < self.end_pts


@dataclass(frozen=True)
class FrameNumbers:
    """A frame's 0-based number in the whole input from its pts, whatever stretch was decoded."""

    start_pts: int
    time_base: Fraction
    fps: float

    @classmethod
    def of_video(cls, metadata) -> FrameNumbers:
        return cls(metadata.start_pts, metadata.time_base, metadata.mean_fps)

    def frame_number(self, pts: int) -> int:
        return round((int(pts) - self.start_pts) * self.time_base * self.fps)


@dataclass(frozen=True)
class LtxSpan:
    """``frames`` decodes a stretch of video holding ``segments``; every frame goes to the
    writer ``open_writer`` makes when the span is composed, a frame outside the segments
    unchanged and without the LUT."""

    frames: FrameSource
    segments: tuple[LtxSegment, ...]
    open_writer: Callable[[], FrameWriter]


def check_cancel(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise Cancelled()


def segment_slices(
    batches: FrameBatches, segments: Sequence[LtxSegment]
) -> Iterator[tuple[int | None, torch.Tensor, list[int]]]:
    """Split reader batches at segment boundaries without copying frames. Encode and compose
    work frame by frame, so they can keep a smaller batch when the reader runs low on VRAM."""
    for frames, pts in batches:
        owners = [next((i for i, s in enumerate(segments) if s.contains(int(p))), None) for p in pts]
        start = 0
        while start < len(pts):
            stop = start + 1
            while stop < len(pts) and owners[stop] == owners[start]:
                stop += 1
            yield owners[start], frames[start:stop], pts[start:stop]
            start = stop


def segment_batches(
    batches: FrameBatches, segments: Sequence[LtxSegment], batch_size: int
) -> Iterator[tuple[int | None, torch.Tensor, list[int]]]:
    """``(segment index, frames, pts)`` in decode order. A segment's frames come in batches
    of ``batch_size`` counted from its first frame (the last may be short), so detection
    sees the same batches wherever decoding started, unless the GPU refuses joining smaller
    reader batches; frames outside every segment come as decoded with index None."""
    owner: int | None = None
    pending: list[tuple[torch.Tensor, list[int]]] = []

    def full_batches(flush: bool) -> Iterator[tuple[int | None, torch.Tensor, list[int]]]:
        count = sum(len(pts) for _, pts in pending)
        if count == 0 or (count < batch_size and not flush):
            return
        if len(pending) == 1:
            frames, pts = pending[0]
        else:
            try:
                frames = torch.cat([chunk for chunk, _ in pending])
            except RuntimeError as error:
                if not gpu_refused_allocation(error):
                    raise
                # The reader shrank its batch for lack of memory: detect on its chunks as they are.
                for frames, pts in pending:
                    yield owner, frames, pts
                pending.clear()
                return
            pts = [p for _, chunk_pts in pending for p in chunk_pts]
        pending.clear()
        whole = len(pts) if flush else len(pts) - len(pts) % batch_size
        for start in range(0, whole, batch_size):
            yield owner, frames[start : start + batch_size], pts[start : start + batch_size]
        if whole < len(pts):
            pending.append((frames[whole:], pts[whole:]))

    for segment, frames, pts in segment_slices(batches, segments):
        if segment != owner:
            yield from full_batches(flush=True)
            owner = segment
        if owner is None:
            yield None, frames, pts
        else:
            pending.append((frames, pts))
            yield from full_batches(flush=False)
    yield from full_batches(flush=True)
