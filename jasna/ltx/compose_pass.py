# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The compose pass: windows decoded ahead on a thread of their own while each frame composites the
decoded windows covering it and goes to the span's writer. A BasicVSR++ track's windows are read
back restored from the references and blended the same way."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing

import torch

from jasna.gpu_memory import log_memory_decision
from jasna.ltx.compose import Candidate, composite_frame
from jasna.ltx.inference import (
    PendingReply,
    WorkerDecoder,
    decoded_frames,
)
from jasna.ltx.camera import feather_pixels
from jasna.ltx.plan import TrackPlan
from jasna.ltx.windows import Window, crossfade_weights
from jasna.ltx.progress import StageBar
from jasna.ltx.resume_files import LatentStore
from jasna.ltx.spans import LtxSpan, check_cancel, segment_slices
from jasna.ltx.super_res import LtxSuperRes, enlarged_windows, upscaled_crop
from jasna.ltx.vram_budget import DecodeBudget, FixedDecodeBudget, FreeVramBudget
from jasna.memory_costs import GPU_WINDOWS_MIN_FREE
from jasna.vr_projection import RegionProjector

DECODE_AHEAD = 2
"""Windows a compose pass keeps decoding or decoded ahead of the frames while they wait in host
memory (~95 MB each at 512 px)."""


GPU_DECODE_AHEAD = 16
"""Windows kept decoding or decoded ahead while they wait on the GPU (from
``GPU_WINDOWS_MIN_FREE`` of budget on): enough for the decoder to work through stretches
with few windows, where the frames run at video decode and encode speed, instead of waiting."""


def _decode_free_bytes(budget: DecodeBudget, canvas: int, empty_caches: Callable[[], None]) -> int:
    """The budget a window decodes with. Under ``GPU_WINDOWS_MIN_FREE`` the allocators' cached
    blocks go back to the driver first, so they count as free; from it on, and for a budget that
    never reads the free VRAM (segments), freeing them (which waits for the whole GPU) would
    change neither the tile layout nor where the window waits, so they stay cached."""
    fixed = isinstance(budget, FixedDecodeBudget)
    free, figures = _granted(budget, canvas)
    read = free
    emptied = free < GPU_WINDOWS_MIN_FREE.bytes and not fixed
    if emptied:
        empty_caches()
        free, figures = _granted(budget, canvas)
    log_memory_decision("decode budget", free, canvas=f"{canvas}px", kind="fixed" if fixed else "free", read=read,
                        emptied=emptied, **figures)
    return free


def _granted(budget: DecodeBudget, canvas: int) -> tuple[int, dict[str, int]]:
    """``budget`` for a ``canvas`` window, with the figures of the reading a free-VRAM budget took and its plan grant."""
    if isinstance(budget, FreeVramBudget):
        granted, reading = budget.granted(canvas)
        return granted, {**reading.figures(), "plan": budget.grant}
    return budget(canvas), {}


def _held_device(device: torch.device, free: int) -> torch.device:
    """Where a decoded window waits: in host memory while its budget is under
    ``GPU_WINDOWS_MIN_FREE``, since a frame can need every open window of its tracks and
    holding them on the GPU would shrink the next decode's budget; from there on on the GPU."""
    held = device if device.type == "cuda" and free >= GPU_WINDOWS_MIN_FREE.bytes else torch.device("cpu")
    log_memory_decision("decoded window place", "gpu" if held.type == "cuda" else "host", budget=free,
                        needs=GPU_WINDOWS_MIN_FREE.bytes)
    return held


def _decode_window(
    decoder, latent: torch.Tensor, seed: int, canvas: int, budget: DecodeBudget, device: torch.device
) -> torch.Tensor:
    """Decoded window as uint8 ``[F, 3, S, S]``, held where ``_held_device`` says."""
    free = _decode_free_bytes(budget, canvas, torch.cuda.empty_cache)
    with torch.inference_mode():
        return decoded_frames(decoder, latent, seed, free, device, limit_cache=False).to(_held_device(device, free))


def _send_window_decode(
    decoder: WorkerDecoder, latent: torch.Tensor, seed: int, canvas: int, budget: DecodeBudget
) -> tuple[PendingReply, int]:
    """Send one window to the worker's decoder and return, with its budget, once its result
    header is in: the worker has finished it, so the next window's budget is read while no
    decode runs there, as in this process, and goes out while this window's frames still cross
    the pipe. A budget under ``GPU_WINDOWS_MIN_FREE`` is read again once the worker's allocator
    has handed its cache back. This process keeps its own: its compose frames run beside the
    decode and reuse those blocks, so they are not free for the worker (an 8 GB card ran this
    process out of memory)."""
    free = _decode_free_bytes(budget, canvas, decoder.release_cache)
    reply = decoder.send_window(latent, seed, free)
    reply.answered()
    return reply, free


def _decode_shares(windows: list[Window]) -> dict[int, list[tuple[int, float]]]:
    """Per segment frame, the ``(canvas, full windows)`` of each window decode it counts: a window
    counts as decoding from the start of the window ``DECODE_AHEAD`` before it (the first ones
    from frame 0) to its own start (on the GPU it may decode earlier), so its decode counts
    evenly over those frames, or all at its start when there are none."""
    shares: dict[int, list[tuple[int, float]]] = {}
    submitted = [0] * DECODE_AHEAD + [window.start for window in windows]
    for window, start in zip(windows, submitted):
        frames = range(start, window.start) or range(window.start, window.start + 1)
        for frame_idx in frames:
            shares.setdefault(frame_idx, []).append((window.canvas, window.work / len(frames)))
    return shares


class _SegmentComposer:
    def __init__(
        self,
        plans: list[TrackPlan],
        decoder,
        finals: LatentStore,
        references: LatentStore,
        *,
        seed: int,
        feather: int,
        budget: DecodeBudget,
        device: torch.device,
        bar: StageBar,
        decodes: ThreadPoolExecutor,
        receives: ThreadPoolExecutor,
        latent_reads: ThreadPoolExecutor,
        stream: torch.cuda.Stream | None,
        super_res: LtxSuperRes | None,
        projector: RegionProjector | None,
    ) -> None:
        self._weights: dict[int, torch.Tensor] = {}
        self._tracks: dict[int, TrackPlan] = {}
        for plan in plans:
            for window, weight in zip(plan.windows, crossfade_weights(plan.windows)):
                self._weights[window.index] = weight
                self._tracks[window.index] = plan
        windows = sorted((w for plan in plans for w in plan.windows), key=lambda w: w.start)
        ltx_windows = [w for w in windows if self._tracks[w.index].restorer == "ltx"]
        self._super_res = super_res
        self._projector = projector
        self._upscaled = enlarged_windows(ltx_windows) if super_res is not None else set()
        self._pending = iter(windows)
        self._upcoming = next(self._pending, None)
        self._covering: list[Window] = []
        self._decoded: dict[int, torch.Tensor] = {}
        self._decoder = decoder
        self._finals = finals
        self._references = references
        self._seed = seed
        self._feather = feather
        self._budget = budget
        self._device = device
        self._bar = bar
        self._frame_idx = 0
        self._decodes = decodes
        self._receives = receives
        self._latent_reads = latent_reads
        self._window_thread = receives if isinstance(decoder, WorkerDecoder) else decodes
        self._stream = stream
        self._decode_order = iter(windows)
        self._decode_shares = _decode_shares(ltx_windows)
        self._decoding: dict[int, Future[tuple[torch.Tensor, torch.cuda.Event | None]]] = {}
        self._ahead = DECODE_AHEAD

    def _decode(
        self, window: Window, latent: Future[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        """The decoded window, and on CUDA an event its decode stream records after it: the decode
        thread starts the next window while the GPU still finishes this one."""
        latent = latent.result()
        with torch.cuda.stream(self._stream), self._bar.window(window.canvas, window.frames):
            video = _decode_window(
                self._decoder,
                latent,
                self._seed,
                window.canvas,
                self._budget,
                self._device,
            )
        return video, self._decoded_mark()

    def _decoded_mark(self) -> torch.cuda.Event | None:
        if self._stream is None:
            return None
        decoded = torch.cuda.Event()
        decoded.record(self._stream)
        return decoded

    def _send_decode(self, window: Window, latent: Future[torch.Tensor]) -> tuple[PendingReply, int]:
        """The worker's decode of ``window`` up to its result header (``_send_window_decode``), on
        the decode thread, so windows go out in start order."""
        latent = latent.result()
        with self._bar.window(window.canvas, window.frames):
            return _send_window_decode(self._decoder, latent, self._seed, window.canvas, self._budget)

    def _receive_decode(
        self, sent: Future[tuple[PendingReply, int]]
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        """The frames of a window the worker decoded, read on a thread of their own while the next
        window decodes there."""
        reply, free = sent.result()
        with torch.cuda.stream(self._stream):
            video = reply.tensors()[0].to(_held_device(self._device, free))
        return video, self._decoded_mark()

    def _decode_ahead(self) -> None:
        """Queue the next windows in start order until ``DECODE_AHEAD`` are decoding or wait
        unused, so they decode back to back while the frames before their starts are
        composited and written; ``GPU_DECODE_AHEAD`` while the last window taken waits on the GPU.
        Each latent is read from disk on a thread of its own while the windows before it decode,
        so the decoder never waits for the disk. The worker's decodes go out on the decode thread
        and their frames come back on the receive thread, so the next window decodes in the worker
        while the last one's frames cross the pipe."""
        while len(self._decoding) < self._ahead and (window := next(self._decode_order, None)) is not None:
            if self._tracks[window.index].restorer == "basicvsrpp":
                self._decoding[window.index] = self._latent_reads.submit(self._restored_window, window.index)
                continue
            latent = self._latent_reads.submit(self._finals.get, window.index)
            if isinstance(self._decoder, WorkerDecoder):
                sent = self._decodes.submit(self._send_decode, window, latent)
                self._decoding[window.index] = self._receives.submit(self._receive_decode, sent)
            else:
                self._decoding[window.index] = self._decodes.submit(self._decode, window, latent)

    def _restored_window(self, index: int) -> tuple[torch.Tensor, None]:
        """A BasicVSR++ window's uint8 ``[F, 3, 256, 256]`` frames, in host memory."""
        return self._references.get(index), None

    def _decoded_window(self, window: Window) -> torch.Tensor:
        with self._bar.waiting():
            video, decoded = self._decoding.pop(window.index).result()
        if decoded is not None:
            torch.cuda.current_stream(self._device).wait_event(decoded)
        if video.is_cuda:
            # decoded on the decode stream, read by this stream's frames: keep its memory from the
            # next decode until they ran
            video.record_stream(torch.cuda.current_stream(video.device))
        if self._tracks[window.index].restorer == "ltx":
            self._ahead = GPU_DECODE_AHEAD if video.is_cuda else DECODE_AHEAD
        self._decode_ahead()
        return video

    def _drop_window(self, index: int) -> None:
        del self._decoded[index]

    @property
    def done(self) -> bool:
        """Every window has covered its last frame: the segment's frames left need none."""
        return self._upcoming is None and all(window.stop <= self._frame_idx for window in self._covering)

    def release_windows(self) -> None:
        """Drop every window still held, on the thread that made them, once the windows queued there are
        done; decodes in this process that have not started never run."""
        self._covering.clear()
        if not isinstance(self._decoder, WorkerDecoder):
            for decoding in self._decoding.values():
                decoding.cancel()
        held = {*self._decoded, *self._decoding}
        routed = {index for index in held if self._tracks[index].restorer == "basicvsrpp"}
        self._latent_reads.submit(self._drop_windows, routed)
        self._window_thread.submit(self._drop_windows, held - routed)

    def _drop_windows(self, indices: set[int]) -> None:
        for index in indices:
            self._decoded.pop(index, None)
            self._decoding.pop(index, None)

    def frame(self, frame: torch.Tensor) -> torch.Tensor:
        frame_idx = self._frame_idx
        if frame_idx == 0:
            self._decode_ahead()
        while self._upcoming is not None and self._upcoming.start == frame_idx:
            self._covering.append(self._upcoming)
            self._upcoming = next(self._pending, None)
        for window in [w for w in self._covering if w.stop <= frame_idx]:
            self._covering.remove(window)
            if window.index in self._decoded and not self._decoded[window.index].is_cuda:
                # Windows' allocator keeps host memory committed when another thread frees it
                made_on = self._latent_reads if self._tracks[window.index].restorer == "basicvsrpp" else self._window_thread
                made_on.submit(self._drop_window, window.index)
            else:
                self._decoded.pop(window.index, None)
        candidates = []
        for window in self._covering:
            if window.index not in self._decoded:
                self._decoded[window.index] = self._decoded_window(window)
            local = frame_idx - window.start
            track = self._tracks[window.index]
            canvas, crop = self._decoded[window.index][local].to(self._device, non_blocking=True), window.crops[local]
            if window.index in self._upscaled:
                canvas, crop = self._super_res.upscale(canvas), upscaled_crop(crop)
            candidates.append(
                Candidate(
                    canvas=canvas,
                    crop=crop,
                    weight=float(self._weights[window.index][local]),
                    track=track.track_id,
                    polygons=track.polygons[frame_idx - track.start],
                    presence=track.presence[frame_idx - track.start],
                )
            )
        for canvas, share in self._decode_shares.get(frame_idx, ()):
            self._bar.windows_done(canvas, share)
        self._frame_idx += 1
        return composite_frame(frame, candidates, feather=self._feather, projector=self._projector)


def compose_span(
    span: LtxSpan,
    plans: Sequence[list[TrackPlan]],
    decoder,
    finals: Sequence[LatentStore],
    references: Sequence[LatentStore],
    *,
    decode_stream: torch.cuda.Stream | None,
    frame_stream: torch.cuda.Stream | None,
    frame_h: int,
    budget: DecodeBudget,
    device: torch.device,
    bar: StageBar,
    cancel: threading.Event,
    super_res: LtxSuperRes | None,
    projector: RegionProjector | None,
) -> None:
    """Write every frame of ``span``: segment frames composited, the rest unchanged. Windows
    decode ``DECODE_AHEAD`` ahead on a thread; on CUDA on a stream of their own, below the priority of the
    frames' stream, whose short kernels would otherwise queue behind the decode's. The video is read
    on a thread of its own too: the reader waits for each batch's conversion on the host, and on the
    frame loop that wait also took every composite queued before the batch."""
    from jasna.media.video_decoder import BatchPrefetcher

    feather = feather_pixels(frame_h)
    decodes = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LtxDecode")
    receives = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LtxDecodeReceive")
    latent_reads = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LtxLatentRead")
    composers = [
        _SegmentComposer(
            p, decoder, store, restored, seed=segment.seed, feather=feather, budget=budget, device=device,
            bar=bar, decodes=decodes, receives=receives, latent_reads=latent_reads, stream=decode_stream,
            super_res=super_res, projector=projector,
        )
        for p, store, restored, segment in zip(plans, finals, references, span.segments)
    ]
    active = None
    try:
        with torch.cuda.stream(frame_stream):
            writer = span.open_writer()
            try:
                with closing(BatchPrefetcher(span.frames(), device)) as frames:
                    for owner, batch, pts in segment_slices(iter(frames), span.segments):
                        check_cancel(cancel)
                        composer = None if owner is None else composers[owner]
                        # frames come in decode order, which can leave a segment and come back to it
                        if active is not None and active is not composer and active.done:
                            active.release_windows()
                        active = composer
                        for frame, frame_pts in zip(batch, pts):
                            writer.write(frame if composer is None else composer.frame(frame), frame_pts)
                        bar.update(len(batch))
                writer.finish()
            finally:
                writer.close()
    finally:
        for composer in composers:
            composer.release_windows()
        # sends to the worker not yet out are cancelled; decodes here were, and the drops behind them must run
        decodes.shutdown(cancel_futures=isinstance(decoder, WorkerDecoder))
        # every window sent to the worker is read to its end: the replies behind it wait for that
        receives.shutdown()
        # The final BasicVSR++ window must also be freed on its reader thread.
        latent_reads.shutdown()
