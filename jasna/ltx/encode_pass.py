# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The encode pass: every planned window's reference crops onto its canvas, VAE-encoded on a thread of
its own while the frame loop decodes and crops the next windows. A BasicVSR++ track's windows are
restored there instead and stored in place of their latents."""

from __future__ import annotations

import functools
import logging
import math
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from jasna.gpu_memory import gpu_refused_allocation, gpu_runs_low, log_memory_decision, log_process_memory, read_gpu_memory
from jasna.ltx.compose import crop_to_canvas
from jasna.ltx.inference import (
    PendingReply,
    WorkerEncoder,
    vae_pixels,
)
from jasna.ltx.plan import TrackPlan
from jasna.ltx.windows import Window, latent_frames, window_work
from jasna.ltx.progress import StageBar
from jasna.ltx.resume_files import LatentStore, saved_pts
from jasna.ltx.spans import WHOLE_VIDEO_PTS, LtxSpan, check_cancel, segment_slices
from jasna.media.frames import SeekableFrames
from jasna.memory_costs import ENCODE_GPU_RESERVE, OFFLOADER_HEADROOM
from jasna.models.ltx_vae.loader import encoder_has_a_graph_per_window_length
from jasna.vr_projection import RegionProjector

logger = logging.getLogger(__name__)

SEEK_GAP_SECONDS = 10
"""Avoid reopening the decoder and reading from a previous keyframe for short gaps."""

ENCODE_AHEAD = 2
"""Filled LTX windows an encode pass keeps encoding or queued while its frame loop fills the next
ones; each keeps its pixels (~95 MB at 512 px) until it is encoded."""
RESTORE_AHEAD = 8
"""Filled BasicVSR++ windows an encode pass keeps restoring or queued the same way (~24 MB each)."""


EncodedFrames = Mapping[tuple[int, int], int]
"""(canvas, window frames) -> the frames its windows are encoded at (``encoded_frames``)."""


def shared_encoder_lengths(windows: Mapping[int, int], full_window_seconds: float, graph_seconds: float) -> dict[int, int]:
    """For every window length in ``windows`` (length -> windows of one canvas) the length its
    windows are encoded at: its own, or a longer one of them whose graph it shares. The encoder is
    causal, so a window padded with its last frame gives the latent frames of its own encode (to
    rounding); sharing costs the encode of the padding (``full_window_seconds`` per full window)
    and saves ``graph_seconds``, the load of the graph it no longer needs
    (``speed.encoder_graph_seconds``). Picks the lengths with the least of both; an unknown
    encode speed (0) keeps every length."""
    lengths = sorted(windows)
    if full_window_seconds <= 0:
        return {length: length for length in lengths}
    # cheapest[i]: (seconds, the kept length before lengths[i]) with lengths[i] kept and all below it placed
    cheapest: list[tuple[float, int | None]] = []
    for kept, length in enumerate(lengths):
        choices = [(graph_seconds + _padding_seconds(lengths[:kept], length, windows, full_window_seconds), None)]
        for before in range(kept):
            padding = _padding_seconds(lengths[before + 1 : kept], length, windows, full_window_seconds)
            choices.append((cheapest[before][0] + graph_seconds + padding, before))
        cheapest.append(min(choices, key=lambda choice: choice[0]))
    encoded = {}
    kept: int | None = len(lengths) - 1
    while kept is not None:
        before = cheapest[kept][1]
        for length in lengths[(before + 1 if before is not None else 0) : kept + 1]:
            encoded[length] = lengths[kept]
        kept = before
    return encoded


def _padding_seconds(shorter: Sequence[int], length: int, windows: Mapping[int, int], full_window_seconds: float) -> float:
    return full_window_seconds * sum(windows[short] * (window_work(length) - window_work(short)) for short in shorter)


def encoded_frames(
    plans: Sequence[TrackPlan], full_window_seconds: Callable[[int], float], graph_seconds: float
) -> dict[tuple[int, int], int]:
    """The frames every LTX window of ``plans`` is encoded at, by (canvas, window frames):
    ``shared_encoder_lengths`` of each canvas, given its ``full_window_seconds(canvas)``."""
    counts: dict[int, Counter[int]] = {}
    for plan in plans:
        if plan.restorer == "ltx":
            for window in plan.windows:
                counts.setdefault(window.canvas, Counter())[window.frames] += 1
    return {
        (canvas, length): shared
        for canvas, windows in counts.items()
        for length, shared in shared_encoder_lengths(windows, full_window_seconds(canvas), graph_seconds).items()
    }


def graph_sharing_window_seconds(device: torch.device, bar: StageBar) -> Callable[[int], float]:
    """``full_window_seconds`` for ``encoded_frames``: the pass's profiled seconds per full window
    where the encoder on ``device`` has a graph per window length, else 0: an eager encoder
    loads nothing per length, so its windows keep their own."""
    return bar.full_window_seconds if encoder_has_a_graph_per_window_length(device) else lambda canvas: 0.0


def encoder_graphs(device: torch.device, encoded: EncodedFrames) -> set[tuple[int, int]]:
    """The ``(canvas, frames)`` of the compiled graphs an encode pass at ``encoded`` runs; none
    for an eager encoder."""
    if not encoder_has_a_graph_per_window_length(device):
        return set()
    return {(canvas, frames) for (canvas, _), frames in encoded.items()}


def encode_gpu_window_bytes(device: torch.device) -> int:
    """Bytes of window pixels an encode pass keeps on ``device``: what the GPU has free beyond
    ``ENCODE_GPU_RESERVE``, none on the CPU."""
    if device.type != "cuda":
        return 0
    reading = read_gpu_memory(device)
    held = max(0, reading.usable - ENCODE_GPU_RESERVE.bytes)
    log_memory_decision("encode windows on gpu", held, **reading.figures(), reserve=ENCODE_GPU_RESERVE.bytes)
    return held


class _WindowBuffers:
    """``[3, frames, canvas, canvas]`` uint8 pixels for the open windows, reused once a
    window is encoded, so no window stacks its frames or faults in fresh pages. The first ones up
    to ``gpu_bytes`` live on ``device``, where the frame loop queues its crops without waiting for
    each to reach host memory behind the encoder's kernels; the rest live in host memory. Each window
    reads the card as it takes its buffer: once the whole card runs low (``gpu_runs_low``; the LTX
    worker beside it grows while the pass runs), the GPU buffers go back and later windows use host memory."""

    def __init__(self, device: torch.device, gpu_bytes: int) -> None:
        self._device = device
        self._gpu_bytes_left = gpu_bytes
        self._on_gpu = gpu_bytes > 0
        self._free: dict[tuple[int, ...], list[torch.Tensor]] = {}
        self._host: list[torch.Tensor] = []

    def _leave_the_gpu_when_low(self) -> None:
        reading = read_gpu_memory(self._device)
        if not gpu_runs_low(reading):
            return
        spare = sum(pixels.nbytes for spares in self._free.values() for pixels in spares)
        self._free.clear()
        self._on_gpu = False
        self._gpu_bytes_left = 0
        # Hands the spares to the driver: the LTX worker that filled the card cannot use this process's cache.
        torch.cuda.empty_cache()
        log_memory_decision("encode windows", "using RAM, GPU low", **reading.figures(),
                            headroom=OFFLOADER_HEADROOM.bytes, spare=spare)

    def take(self, frames: int, canvas: int) -> torch.Tensor:
        if self._on_gpu:
            self._leave_the_gpu_when_low()
        shape = (3, frames, canvas, canvas)
        free = self._free.setdefault(shape, [])
        if free:
            return free.pop()
        size = math.prod(shape)
        if size <= self._gpu_bytes_left:
            try:
                pixels = torch.empty(shape, dtype=torch.uint8, device=self._device)
            except RuntimeError as error:
                if not gpu_refused_allocation(error):
                    raise
                self._gpu_bytes_left = 0
                log_memory_decision("encode windows", "using RAM after GPU refusal", requested=size)
            else:
                self._gpu_bytes_left -= size
                return pixels
        for index, pixels in enumerate(self._host):
            if pixels.shape == shape:
                return self._host.pop(index)
        return torch.empty(shape, dtype=torch.uint8)

    def give_back(self, pixels: torch.Tensor) -> None:
        if pixels.is_cuda:
            if self._on_gpu:
                self._free[tuple(pixels.shape)].append(pixels)
        else:
            # Keep enough spares for the pipeline, not a set for every length and canvas.
            self._host.append(pixels)
            del self._host[:-ENCODE_AHEAD]


def _copy_canvas(window_pixels: torch.Tensor, position: int, real_frames: int, canvas: torch.Tensor) -> None:
    """``canvas`` into frame ``position``; the last real frame also fills the padding frames."""
    last = position == real_frames - 1
    window_pixels[:, position : window_pixels.shape[1] if last else position + 1].copy_(canvas.unsqueeze(1))


class _WindowEncodes:
    """Encodes filled windows on a thread of its own (on CUDA on a stream of its own), so the frame
    loop decodes and crops the next windows while the encoder runs; once ``ENCODE_AHEAD`` LTX windows
    wait, ``submit`` first finishes the oldest. Pixels on the GPU are read once the frame loop's
    stream has cropped them. A window whose buffer is longer than the window (``encoded_frames``)
    keeps the latent frames of its own length. A window's buffer goes back once its latent is in
    host memory; the latent then goes to its store on a thread of its own, so the encoder overlaps bounded writes to disk
    (each write ends with an fsync, ~30 ms on a hard disk). The worker's encoder gets each window's
    host copy from the encode thread while its latent comes back on a thread of its own, so the
    next window crosses the pipe while the worker encodes the last one. A BasicVSR++ window is
    restored by ``basicvsrpp`` and its uint8 frames stored instead, on a thread, stream and queue
    (``RESTORE_AHEAD``) of their own: restores and encodes run side by side, neither waits for the other."""

    def __init__(
        self,
        encoder,
        basicvsrpp: Callable[[torch.Tensor], torch.Tensor] | None,
        buffers: _WindowBuffers,
        device: torch.device,
        bar: StageBar,
    ) -> None:
        self._encoder = encoder
        self._basicvsrpp = basicvsrpp
        self._buffers = buffers
        self._device = device
        self._bar = bar
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LtxEncode")
        self._restores = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LtxRestore")
        self._receives = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LtxEncodeReceive")
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LtxLatentWrite")
        self._stream = torch.cuda.Stream(device) if device.type == "cuda" else None
        self._restore_stream = torch.cuda.Stream(device) if device.type == "cuda" else None
        self._encoding: list[tuple[Future[None], Window, torch.Tensor]] = []
        self._restoring: list[tuple[Future[None], Window, torch.Tensor]] = []
        self._writes: list[Future[None]] = []
        self._write_lock = threading.Lock()

    def _save(self, store: LatentStore, window: Window, value: torch.Tensor) -> None:
        # Both producers feed one disk thread. Slow storage must not queue a video's worth of crops.
        with self._write_lock:
            if len(self._writes) >= ENCODE_AHEAD:
                self._writes.pop(0).result()
            self._writes.append(self._writer.submit(store.put, window.index, value))

    def submit(self, store: LatentStore, window: Window, window_pixels: torch.Tensor, *, basicvsrpp: bool) -> None:
        # Sample while the filled window and its queued predecessors are still live.
        log_process_memory("app during encode")
        queued, ahead = (self._restoring, RESTORE_AHEAD) if basicvsrpp else (self._encoding, ENCODE_AHEAD)
        while len(queued) >= ahead:
            self._finish_oldest(queued)
        cropped = None
        if window_pixels.is_cuda:
            cropped = torch.cuda.Event()
            cropped.record()
        if basicvsrpp:
            encode = self._restores.submit(self._restore, store, window, window_pixels, cropped)
        elif isinstance(self._encoder, WorkerEncoder):
            sent = self._thread.submit(self._send, window_pixels, cropped)
            encode = self._receives.submit(self._receive, sent, store, window, window_pixels.shape[1])
        else:
            encode = self._thread.submit(self._encode, store, window, window_pixels, cropped)
        queued.append((encode, window, window_pixels))

    def _cropped_pixels(
        self, window_pixels: torch.Tensor, cropped: torch.cuda.Event | None, stream: torch.cuda.Stream | None
    ) -> torch.Tensor:
        if cropped is not None:
            stream.wait_event(cropped)
            window_pixels.record_stream(stream)
        return window_pixels

    def _encode(
        self, store: LatentStore, window: Window, window_pixels: torch.Tensor, cropped: torch.cuda.Event | None
    ) -> None:
        with torch.cuda.stream(self._stream), self._bar.window(window.canvas, window_pixels.shape[1]), torch.inference_mode():
            pixels = vae_pixels(self._cropped_pixels(window_pixels, cropped, self._stream), self._device).unsqueeze(0)
            latent = _own_latent_frames(self._encoder(pixels), window, window_pixels.shape[1]).cpu()
        self._save(store, window, latent)

    def _restore(
        self, store: LatentStore, window: Window, window_pixels: torch.Tensor, cropped: torch.cuda.Event | None
    ) -> None:
        with torch.cuda.stream(self._restore_stream), torch.inference_mode():
            crops = self._cropped_pixels(window_pixels, cropped, self._restore_stream)[:, : window.real_frames].to(self._device)
            restored = self._basicvsrpp(crops.permute(1, 0, 2, 3)).cpu()
        self._save(store, window, restored)

    def _send(self, window_pixels: torch.Tensor, cropped: torch.cuda.Event | None) -> PendingReply:
        with torch.cuda.stream(self._stream):
            pixels = self._cropped_pixels(window_pixels, cropped, self._stream).unsqueeze(0).cpu()
        return self._encoder.send(pixels)

    def _receive(self, sent: Future[PendingReply], store: LatentStore, window: Window, encoded: int) -> None:
        reply = sent.result()
        with self._bar.window(window.canvas, encoded):
            (latent,) = reply.tensors()
        self._save(store, window, _own_latent_frames(latent, window, encoded))

    def _finish_oldest(self, queued: list[tuple[Future[None], Window, torch.Tensor]]) -> None:
        future, window, window_pixels = queued.pop(0)
        future.result()
        if queued is self._encoding:
            self._bar.windows_done(window.canvas, window.work)
        self._buffers.give_back(window_pixels)

    def finish(self) -> None:
        for queued in (self._encoding, self._restoring):
            while queued:
                self._finish_oldest(queued)
        for write in self._writes:
            write.result()
        self._writes.clear()

    def close(self) -> None:
        self._thread.shutdown(cancel_futures=True)
        self._restores.shutdown(cancel_futures=True)
        # every window sent to the worker is read to its end: the replies behind it wait for that
        self._receives.shutdown()
        self._writer.shutdown()


def gap_seek_frame(
    pts: np.ndarray, current: int, upcoming: int, gap_ticks: int, keyframe_before: Callable[[int], int]
) -> int:
    """``upcoming`` when reading jumps there from frame ``current``: the gap is at least ``gap_ticks``
    and the seek decodes from a keyframe (``keyframe_before`` of a pts) after frame ``current``.
    Else ``current``, keep reading: with rare keyframes the seek would decode read frames again."""
    if upcoming <= current or int(pts[upcoming]) - int(pts[current]) < gap_ticks:
        return current
    return upcoming if keyframe_before(int(pts[upcoming])) > int(pts[current]) else current


def _own_latent_frames(latent: torch.Tensor, window: Window, encoded: int) -> torch.Tensor:
    """The latent ``[1, C, T, h, w]`` of ``window`` encoded at ``encoded`` frames, without the
    latent frames of the padding beyond its own length."""
    return latent if encoded == window.frames else latent[:, :, : latent_frames(window.frames)]


class _SegmentEncoder:
    def __init__(
        self,
        plans: list[TrackPlan],
        store: LatentStore,
        buffers: _WindowBuffers,
        encodes: _WindowEncodes,
        projector: RegionProjector | None,
        encoded_frames: EncodedFrames,
    ) -> None:
        self._encoded_frames = encoded_frames
        self._pending = iter(sorted((w for plan in plans for w in plan.windows), key=lambda w: w.start))
        self._basicvsrpp = {w.index for plan in plans if plan.restorer == "basicvsrpp" for w in plan.windows}
        self._upcoming = next(self._pending, None)
        self._active: dict[int, tuple[Window, torch.Tensor]] = {}
        self._projector = projector
        self._store = store
        self._buffers = buffers
        self._encodes = encodes
        self._frame_idx = 0

    def frame(self, frame: torch.Tensor) -> None:
        while self._upcoming is not None and self._upcoming.start == self._frame_idx:
            window = self._upcoming
            frames = window.frames if window.index in self._basicvsrpp else self._encoded_frames[(window.canvas, window.frames)]
            self._active[window.index] = (window, self._buffers.take(frames, window.canvas))
            self._upcoming = next(self._pending, None)
        for index, (window, window_pixels) in list(self._active.items()):
            position = self._frame_idx - window.start
            _copy_canvas(window_pixels, position, window.real_frames, crop_to_canvas(frame, window.crops[position], self._projector))
            if position == window.real_frames - 1:
                self._encodes.submit(self._store, window, window_pixels, basicvsrpp=index in self._basicvsrpp)
                del self._active[index]
        self._frame_idx += 1

    def _next_frame(self, pts: np.ndarray, gap_ticks: int, keyframe_before: Callable[[int], int]) -> int:
        if self._active:
            return self._frame_idx
        if self._upcoming is None:
            return len(pts)
        return gap_seek_frame(pts, self._frame_idx, self._upcoming.start, gap_ticks, keyframe_before)

    def encode_video(self, frames: SeekableFrames, pts: np.ndarray, bar: StageBar, cancel: threading.Event) -> None:
        """Read through short gaps and overlapping windows. After a seek, check the scan timestamps
        before accepting each batch, including when a high frame rate input is read with a stride."""
        import av
        from jasna.media.video_decoder import VideoDecodeError

        gap_ticks = math.ceil(SEEK_GAP_SECONDS / frames.time_base)
        keyframe_before = functools.cache(frames.keyframe_before)
        allow_seek = True
        while self._frame_idx < len(pts):
            check_cancel(cancel)
            start = self._next_frame(pts, gap_ticks, keyframe_before) if allow_seek else 0
            if start > self._frame_idx:
                bar.skip_frames(start - self._frame_idx)
                self._frame_idx = start
                if start == len(pts):
                    return
            index = start
            try:
                with closing(frames.from_pts(int(pts[start]) if start else None)) as batches:
                    for batch, times in batches:
                        check_cancel(cancel)
                        if start and times != pts[index : index + len(batch)].tolist():
                            raise VideoDecodeError("timestamps after seek differ from scan")
                        # A failed seek restarts at zero. Keep the windows already filled.
                        offset = max(0, self._frame_idx - index)
                        index += len(batch)
                        if offset >= len(batch):
                            continue
                        for frame in batch[offset:]:
                            self.frame(frame)
                        bar.update(len(batch) - offset)
                        if allow_seek and self._next_frame(pts, gap_ticks, keyframe_before) > self._frame_idx:
                            break
                    else:
                        if start and self._frame_idx < len(pts):
                            raise VideoDecodeError("video ended before the scanned frames")
                        return
            except (av.FFmpegError, VideoDecodeError) as error:
                if not start:
                    raise
                logger.warning("Cannot seek during LTX encode (%s). Reading sequentially.", error)
                allow_seek = False

    def finish(self) -> None:
        if self._active or self._upcoming is not None:
            raise RuntimeError("the video ended before every planned window was filled")


def encode_spans(
    spans: Iterable[tuple[LtxSpan, Sequence[list[TrackPlan]], Sequence[LatentStore]]],
    encoder,
    *,
    directory: Path,
    device: torch.device,
    bar: StageBar,
    cancel: threading.Event,
    projector: RegionProjector | None,
    basicvsrpp: Callable[[torch.Tensor], torch.Tensor] | None,
    encoded_frames: EncodedFrames,
) -> None:
    """Share threads, streams and buffers across spans. Save each window's reference latent
    at its planned encode length, or the restored crops for BasicVSR++ tracks."""
    buffers = _WindowBuffers(device, encode_gpu_window_bytes(device))
    encodes = _WindowEncodes(encoder, basicvsrpp, buffers, device, bar)
    try:
        for span, plans, stores in spans:
            encoders = [
                _SegmentEncoder(p, store, buffers, encodes, projector, encoded_frames) for p, store in zip(plans, stores)
            ]
            whole = len(span.segments) == 1 and (span.segments[0].start_pts, span.segments[0].end_pts) == WHOLE_VIDEO_PTS
            if whole and isinstance(span.frames, SeekableFrames) and (pts := saved_pts(span, directory)) is not None:
                encoders[0].encode_video(span.frames, pts, bar, cancel)
            else:
                for owner, batch, _pts in segment_slices(span.frames(), span.segments):
                    check_cancel(cancel)
                    bar.update(len(batch))
                    if owner is not None:
                        for frame in batch:
                            encoders[owner].frame(frame)
            encodes.finish()
            for segment_encoder in encoders:
                segment_encoder.finish()
    finally:
        encodes.close()
