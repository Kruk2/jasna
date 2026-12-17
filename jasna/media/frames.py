# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Decoded frame batches of a video file and the writer finished frames go to."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Protocol

import torch

from jasna.session_config import DecodeBackendName, DeinterlaceName

FrameBatches = Iterator[tuple[torch.Tensor, list[int]]]


FrameSource = Callable[[], FrameBatches]


@dataclass(frozen=True)
class SeekableFrames:
    """Whole video, optionally starting at an exact presentation timestamp. ``keyframe_before``
    gives the pts of the keyframe a read from a pts starts decoding at."""

    from_pts: Callable[[int | None], FrameBatches]
    time_base: Fraction
    keyframe_before: Callable[[int], int]

    def __call__(self) -> FrameBatches:
        return self.from_pts(None)


@dataclass(frozen=True)
class SpanCut:
    """Which decoded frames belong to a span that ends before ``end_pts``. Spans start and end at
    keyframes in decode order: frames decoded before a keyframe but stamped at or after it (late
    frames, #951) belong to the part before it, and a decoder returns them before the keyframe.
    So the span keeps the end keyframe's late frames, and a span whose start keyframe has late
    frames is decoded from the keyframe before: it drops every frame before ``start_pts`` and the
    start keyframe's late frames."""

    end_pts: int
    start_pts: int | None = None
    late_at_start: tuple[int, ...] = ()
    late_at_end: tuple[int, ...] = ()


def frames_in_span(batches: FrameBatches, cut: SpanCut | None) -> FrameBatches:
    """The frames of ``batches`` that ``cut`` keeps; every frame when None."""
    if cut is None:
        yield from batches
        return
    leading, trailing = Counter(cut.late_at_start), Counter(cut.late_at_end)
    started = False
    for batch, pts in batches:
        first = 0
        for position, value in enumerate(int(p) for p in pts):
            if not started:
                if cut.start_pts is not None and value < cut.start_pts:
                    first = position + 1
                    continue
                if leading[value]:
                    leading[value] -= 1
                    first = position + 1
                    continue
                started = True
            if value >= cut.end_pts:
                if not trailing[value]:
                    if first < position:
                        yield batch[first:position], pts[first:position]
                    return
                trailing[value] -= 1
        if first < len(pts):
            yield batch[first:], pts[first:]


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
    cut: SpanCut | None,
) -> FrameSource:
    """Decoded batches of ``path`` from the keyframe at ``seek_ts`` (the start when None), the
    frames of the span ``cut`` (every frame to the end when None)."""
    from jasna.media.video_decoder import VideoReader

    def frames(start_pts: int | None = None) -> FrameBatches:
        with VideoReader(
            str(path),
            batch_size,
            device,
            metadata,
            frame_stride=frame_stride,
            decode_backend=decode_backend,
            deinterlace=deinterlace,
        ) as reader:
            seconds = seek_ts if start_pts is None else float((start_pts - reader.start_pts) * metadata.time_base)
            yield from frames_in_span(reader.frames(seconds), cut)

    def keyframe_before(target_pts: int) -> int:
        from jasna.media.container_utils import keyframe_pts_before

        return keyframe_pts_before(str(path), target_pts)

    # A seek lands on a coded frame, which can be one field off at double rate.
    if seek_ts is None and cut is None and not metadata.field_rate:
        return SeekableFrames(frames, metadata.time_base, keyframe_before)
    return frames
