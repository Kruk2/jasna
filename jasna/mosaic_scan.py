# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Mosaic sampling for the segment editor's scan, ``--scan-output`` and jobs that
restore only the scenes with mosaics.

A scan samples one frame every ``stride`` seconds and keeps, per sample, the best
detection score and a low-res mask of every detection.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from jasna.segments import SegmentRange, normalize_segments
from jasna.session_config import DecodeBackendName, DeinterlaceName

if TYPE_CHECKING:
    from jasna.media.probe import VideoMetadata
    from jasna.vr180 import StereoLayout

SCAN_MASK_HW = (90, 160)


def scan_sample_stride(fps: float, *, seconds: float) -> int:
    """Frame stride for one detection sample roughly every ``seconds``."""

    return max(1, round(float(fps) * float(seconds)))


def scan_batch(detector, batch, batch_size: int, *, mask_hw: tuple[int, int] | None = SCAN_MASK_HW):
    """Host scores and optional device masks for the decoded frames, dropping the detector padding."""
    from jasna.tensor_utils import pad_batch_with_last

    scores, masks = detector.scan_scores_masks(pad_batch_with_last(batch, batch_size=batch_size), mask_hw=mask_hw)
    # Reading scores now bounds GPU work. Otherwise AMD's decode stream holds every unfinished RGB batch.
    return scores[:len(batch)].tolist(), masks[:len(batch)] if masks is not None else None


def sample_seconds(pts: int, start_pts: int, time_base: float) -> float:
    """The video time of a decoded frame's ``pts``."""
    return max(0.0, (pts - start_pts) * time_base)


def sampled_batches(reader, *, seek_ts: float | None = None) -> Iterator[tuple[object, list[float]]]:
    """The decoded batches of an open ``VideoReader``, each with its frames' video times in seconds."""
    time_base = float(reader.metadata.time_base)
    for batch, pts_list in reader.frames(seek_ts=seek_ts):
        yield batch, [sample_seconds(pts, reader.start_pts, time_base) for pts in pts_list]


def scan_batches(detector, reader, *, seek_ts: float | None = None) -> Iterator[tuple[list[float], list[float], object]]:
    """Per decoded batch of an open ``VideoReader``: its frames' video times and ``scan_batch``'s
    scores and masks of those frames (the padding dropped)."""
    for batch, times in sampled_batches(reader, seek_ts=seek_ts):
        scores, masks = scan_batch(detector, batch, reader.batch_size)
        yield times, scores, masks


SCAN_PARALLEL_DECODERS = 2
SCAN_PARALLEL_MIN_PIXELS = 3840 * 2160
SCAN_PARALLEL_MIN_DURATION = 10.0


def scan_decoder_count(
    video_width: int,
    video_height: int,
    duration: float,
    *,
    amd: bool,
) -> int:
    """Parallel decoders for a scan.

    Scans of 4K+ material are NVDEC-bound while the GPU has more than one
    NVDEC unit (NVDEC decodes every frame regardless of stride), so split the
    video across decoders. Smaller resolutions are detection- or
    loop-overhead-bound and AMD decode sessions are not known to be safe to
    duplicate, so those stay on one decoder.
    """

    if amd or duration < SCAN_PARALLEL_MIN_DURATION:
        return 1
    if video_width * video_height < SCAN_PARALLEL_MIN_PIXELS:
        return 1
    return SCAN_PARALLEL_DECODERS


def segment_sample_indices(
    times: list[float], start: float, end: float, *, is_last: bool
) -> list[int]:
    """Indices of samples a segment owns: ``start <= t < end`` (last segment
    keeps everything from ``start``)."""

    # A decoded PTS and the same frame snapped by FPS can differ by a rounding error.
    return [i for i, t in enumerate(times) if t >= start - 1e-9 and (is_last or t < end - 1e-9)]


def split_sampled_batches(
    path: Path,
    metadata: VideoMetadata,
    *,
    decoders: int,
    batch_size: int,
    device,
    frame_stride: int,
    decode_backend: DecodeBackendName,
    deinterlace: DeinterlaceName,
    stop: threading.Event,
    scan_range: SegmentRange | None = None,
) -> Iterator[tuple[int, object, list[float]]]:
    """Split the selected range or whole video equally across decoder threads.
    Yield ``(part, batch, times)`` in arrival order, each batch holding only
    the frames its part owns (``segment_sample_indices``). Setting ``stop`` ends the decoders after
    their current batch; an error, or closing the generator, stops and drains them before it leaves."""
    from jasna.media.video_decoder import VideoReader

    start = scan_range.start if scan_range else 0.0
    end = scan_range.end if scan_range else float(metadata.duration)
    bounds = [start + (end - start) * index / decoders for index in range(decoders)] + [end]
    batches: queue.Queue = queue.Queue(maxsize=decoders + 1)

    def decode_part(index: int) -> None:
        start_s, end_s = bounds[index], bounds[index + 1]
        # Only a whole-video scan can read past a rounded container duration.
        is_last = scan_range is None and index == decoders - 1
        try:
            reader = VideoReader(
                str(path),
                batch_size,
                device,
                metadata,
                frame_stride=frame_stride,
                decode_backend=decode_backend,
                deinterlace=deinterlace,
            )
            with reader:
                for batch, sample_times in sampled_batches(reader, seek_ts=start_s or None):
                    if stop.is_set():
                        break
                    keep = segment_sample_indices(sample_times, start_s, end_s, is_last=is_last)
                    if keep:
                        if len(keep) < len(sample_times):
                            batch = batch[keep]
                        batches.put((index, batch, [sample_times[i] for i in keep]))
                    if not is_last and sample_times[-1] >= end_s:
                        break
        except BaseException as exc:
            batches.put((index, exc, None))
            return
        batches.put((index, None, None))

    threads = [
        threading.Thread(target=decode_part, args=(index,), name=f"scan-decode-{index}", daemon=True)
        for index in range(decoders)
    ]
    active = decoders
    try:
        for thread in threads:
            thread.start()
        while active:
            index, payload, sample_times = batches.get()
            if payload is None:
                active -= 1
                continue
            if isinstance(payload, BaseException):
                raise payload
            yield index, payload, sample_times
    except BaseException:
        stop.set()
        while any(thread.is_alive() for thread in threads):
            try:
                batches.get(timeout=0.1)
            except queue.Empty:
                pass
        raise
    for thread in threads:
        thread.join()


def segments_from_scores(
    times: tuple[float, ...] | list[float],
    scores: tuple[float, ...] | list[float],
    *,
    threshold: float,
    stride: float,
    duration: float,
    pad: float | None = None,
    scan_range: SegmentRange | None = None,
) -> tuple[SegmentRange, ...]:
    """Merge above-threshold samples into padded, normalized time ranges."""

    if len(times) != len(scores):
        raise ValueError("times and scores must have the same length")
    stride = float(stride)
    if stride <= 0:
        raise ValueError("stride must be greater than zero")
    if pad is None:
        pad = stride / 2
    lower = scan_range.start if scan_range else 0.0
    upper = scan_range.end if scan_range else duration
    hits = []
    for seconds, score in zip(times, scores):
        if score < threshold:
            continue
        start = max(lower, float(seconds) - pad)
        end = min(upper, float(seconds) + stride + pad)
        if end > start:
            hits.append(SegmentRange(start, end))
    return normalize_segments(hits, duration=duration)


SCENE_JOIN_SECONDS = 1.0
"""Mosaic scenes closer than this become one range: a cut between them would save little."""


def mosaic_segments(
    times: Sequence[float],
    scores: Sequence[float],
    *,
    threshold: float,
    duration: float,
    bridged_frames: int,
    min_frames: int,
) -> tuple[SegmentRange, ...]:
    """The ranges a job restores when it restores only the scenes with mosaics, from every frame's
    start time and best detection score. A frame scoring ``threshold`` or more is a hit. Hits less than
    ``SCENE_JOIN_SECONDS`` apart, or with no more than ``bridged_frames`` frames between them (the
    detection gap the job's tracker bridges), are one run; a run spanning fewer than ``min_frames``
    frames is dropped like the tracker drops so short a mosaic. Each range covers its frames whole."""
    from jasna.tracking.clip_tracker import shorter_than_min_duration

    def frame_end(index: int) -> float:
        return float(times[index + 1]) if index + 1 < len(times) else float(duration)

    runs: list[list[int]] = []
    for index, score in enumerate(scores):
        if score < threshold:
            continue
        if runs:
            last = runs[-1][1]
            if index - last - 1 <= bridged_frames or float(times[index]) - frame_end(last) < SCENE_JOIN_SECONDS:
                runs[-1][1] = index
                continue
        runs.append([index, index])
    segments = []
    for first, last in runs:
        if shorter_than_min_duration(last - first + 1, min_frames):
            continue
        start, end = max(0.0, float(times[first])), min(float(duration), frame_end(last))
        if end > start:
            segments.append(SegmentRange(start, end))
    return tuple(segments)


@dataclass(frozen=True)
class MosaicBox:
    """One mosaic of a scan mask: its box as fractions of the frame and its size, the
    longest side as a fraction of the frame height."""

    left: float
    top: float
    width: float
    height: float
    size: float


def mosaic_boxes(mask: np.ndarray, *, aspect: float) -> list[MosaicBox]:
    """The mosaics of one scan mask (uint8 [H, W] covering a frame ``aspect`` wide per unit of height)."""
    import cv2

    mask_h, mask_w = mask.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(mask, dtype=np.uint8))
    return [
        MosaicBox(x / mask_w, y / mask_h, w / mask_w, h / mask_h, max(w / mask_w * aspect, h / mask_h))
        for x, y, w, h, _ in stats[1:]
    ]


@dataclass(frozen=True)
class MosaicRegions:
    """One sample's boxes in full-frame coordinates and the largest size in eye heights."""

    size: float
    boxes: tuple[MosaicBox, ...]


def mosaic_regions(
    masks: np.ndarray, *, frame_width: int, frame_height: int, stereo: StereoLayout | None
) -> Iterator[MosaicRegions]:
    """Keep the connected regions of each scan mask, longest side first."""
    aspect = frame_width / frame_height
    scale = frame_height / stereo.eye_h if stereo is not None else 1.0
    for mask in masks:
        boxes = mosaic_boxes(mask, aspect=aspect)
        boxes.sort(key=lambda box: box.size, reverse=True)
        yield MosaicRegions(scale * boxes[0].size if boxes else 0.0, tuple(boxes))


@dataclass(frozen=True)
class MosaicSamples:
    """Sample times in seconds, best detection scores and mosaic regions."""

    times: tuple[float, ...]
    scores: tuple[float, ...]
    regions: tuple[MosaicRegions, ...]
    stride: float


def scan_mosaic_sizes(
    detector,
    path: Path,
    metadata,
    *,
    interval: float,
    stereo: StereoLayout | None,
    batch_size: int,
    device,
    decode_backend: DecodeBackendName,
    deinterlace: DeinterlaceName,
    disable_progress: bool,
    on_progress: Callable[[float], None],
) -> MosaicSamples:
    """Sample the video for ``--scan-output`` every ``interval`` seconds, or every frame at zero."""
    import torch
    from tqdm import tqdm

    from jasna.media.video_decoder import VideoReader
    from jasna.vr180 import stereo_detector

    detector = stereo_detector(detector, stereo)
    frame_stride = scan_sample_stride(metadata.video_fps, seconds=interval)
    times: list[float] = []
    scores: list[float] = []
    regions: list[MosaicRegions] = []
    total = max(1, int(metadata.num_frames) // frame_stride)
    reader = VideoReader(
        str(path),
        batch_size,
        device,
        metadata,
        frame_stride=frame_stride,
        decode_backend=decode_backend,
        deinterlace=deinterlace,
    )
    with reader, tqdm(total=total, desc="Mosaic scan", unit="sample", disable=disable_progress) as bar:
        for batch_times, batch_scores, batch_masks in scan_batches(detector, reader):
            times.extend(batch_times)
            scores.extend(batch_scores)
            regions.extend(
                mosaic_regions(
                    batch_masks.to(torch.uint8).cpu().numpy(),
                    frame_width=int(metadata.video_width),
                    frame_height=int(metadata.video_height),
                    stereo=stereo,
                )
            )
            bar.update(len(batch_times))
            on_progress(min(1.0, len(times) / total))
    return MosaicSamples(tuple(times), tuple(scores), tuple(regions), frame_stride / float(metadata.video_fps))


def scan_frame_scores(
    detector,
    path: Path,
    metadata: VideoMetadata,
    *,
    stereo: StereoLayout | None,
    batch_size: int,
    device,
    decode_backend: DecodeBackendName,
    deinterlace: DeinterlaceName,
    disable_progress: bool,
    on_progress: Callable[[float, float], None],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Every frame's start time and best ``detector`` score (per eye for stereo VR), in time order,
    for ``mosaic_segments``. Big videos are read by ``scan_decoder_count`` decoders.
    ``on_progress`` gets the fraction done and the seconds left after each batch."""
    import time

    from tqdm import tqdm

    from jasna.accelerator import is_amd_device
    from jasna.vr180 import stereo_detector

    detector = stereo_detector(detector, stereo)
    decoders = scan_decoder_count(
        int(metadata.video_width), int(metadata.video_height), float(metadata.duration), amd=is_amd_device(device)
    )
    times: list[list[float]] = [[] for _ in range(decoders)]
    scores: list[list[float]] = [[] for _ in range(decoders)]
    total = max(1, int(metadata.num_frames))
    done = 0
    started = time.monotonic()
    batches = split_sampled_batches(
        path,
        metadata,
        decoders=decoders,
        batch_size=batch_size,
        device=device,
        frame_stride=1,
        decode_backend=decode_backend,
        deinterlace=deinterlace,
        stop=threading.Event(),
    )
    with closing(batches), tqdm(total=total, desc="Finding scenes with mosaics", unit="frame", disable=disable_progress) as bar:
        for part, batch, batch_times in batches:
            batch_scores, _ = scan_batch(detector, batch, batch_size, mask_hw=None)
            times[part].extend(batch_times)
            scores[part].extend(batch_scores)
            done += len(batch_times)
            bar.update(len(batch_times))
            fraction = min(1.0, done / total)
            on_progress(fraction, (time.monotonic() - started) * (1 - fraction) / fraction)
    return (
        tuple(t for part in times for t in part),
        tuple(score for part in scores for score in part),
    )


def scan_report(
    samples: MosaicSamples,
    metadata: VideoMetadata,
    *,
    version: str,
    input_path: str,
    detection_model: str,
    threshold: float,
) -> dict:
    """The JSON of ``--scan-output``: every sample, and the ranges the segment editor marks
    for ``threshold``, each with the size of its biggest mosaic."""
    rows = list(zip(samples.times, samples.scores, samples.regions, strict=True))
    sample_rows = []
    for t, score, regions in rows:
        row: dict = {"t": round(t, 3), "score": round(score, 3), "size": round(regions.size, 3)}
        if regions.boxes:
            row["boxes"] = [
                [round(box.left, 5), round(box.top, 5), round(box.width, 5), round(box.height, 5)]
                for box in regions.boxes
            ]
        sample_rows.append(row)
    ranges = segments_from_scores(
        samples.times, samples.scores, threshold=threshold, stride=samples.stride, duration=metadata.duration
    )
    return {
        "jasna": version,
        "input": input_path,
        "duration": round(metadata.duration, 3),
        "fps": round(metadata.video_fps, 3),
        "width": metadata.video_width,
        "height": metadata.video_height,
        "detection_model": detection_model,
        "detection_score_threshold": threshold,
        "interval": round(samples.stride, 3),
        "samples": sample_rows,
        "ranges": [
            {
                "start": round(span.start, 3),
                "end": round(span.end, 3),
                "max_size": round(max((r.size for t, _, r in rows if span.start <= t < span.end), default=0.0), 3),
            }
            for span in ranges
        ],
    }
