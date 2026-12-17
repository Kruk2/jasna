# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Restore video with the LTX model in four passes, one model on the GPU at a time.

1. scan: decode, detect mosaics and scene cuts, plan tracks, cameras and windows;
2. encode: crop every window's frames onto its canvas and VAE-encode them;
3. denoise: run each track's windows through the transformer in lockstep;
4. compose: decode each window's latent when the video reaches it, composite, write.

With routing (``BasicvsrppRouting``) a small mosaic's track is restored by BasicVSR++ in the
encode pass instead: its windows' restored crops are kept where latents are, skip denoise,
and compose blends them like decoded windows.

The unit of work is a segment: the frames of one pts range, planned on their own with
frame indices from the segment's first frame, so a segment restores the same way whatever
surrounds it. A whole video is one segment. Spans are the decoded stretches holding the
segments. Scan and compose read the full span. Whole-video encode can seek across
long gaps between planned windows. Per-window latents (1-2 MB) are kept in a
disk directory between passes, so memory does not grow with length. Offline jobs keep
that directory to resume; previews and speed tests use temporary directories.
"""

from __future__ import annotations

import itertools
import logging
import threading
from array import array
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from jasna.accelerator import release_blas_workspaces
from jasna.gpu_memory import gpu_refused_allocation, log_process_memory, stall_memory
from jasna.ltx import speed
from jasna.ltx.compose_pass import compose_span
from jasna.ltx.encode_pass import encode_spans, encoded_frames, encoder_graphs, graph_sharing_window_seconds
from jasna.ltx.inference import BrokenResultError, ModelRuntime, broken_positions
from jasna.ltx.model_files import LtxModelFiles
from jasna.ltx.plan import TrackPlan, ltx_plans, plan_summary, plan_video, plan_window_lines
from jasna.ltx.progress import (
    SPEED_TEST_FRAMES,
    SPEED_TEST_MIN_FRAMES,
    Progress,
    StageBar,
    StallWatch,
    timing_marks,
)
from jasna.ltx.regions import regions_per_frame
from jasna.ltx.resume_files import (
    LatentStore,
    final_stores,
    plan_path,
    plans_to_arrays,
    saved_frames,
    saved_plans,
    span_stores,
)
from jasna.ltx.sampler import LtxTransformer
from jasna.ltx.spans import (
    WHOLE_VIDEO_PTS,
    FrameBatches,
    FrameNumbers,
    FrameSource,
    FrameWriter,
    LtxSegment,
    LtxSpan,
    check_cancel,
    segment_batches,
)
from jasna.ltx.super_res import LtxSuperRes
from jasna.ltx.tracks import Region
from jasna.ltx.vram_budget import DecodeBudget, FixedDecodeBudget, free_vram_budget
from jasna.ltx.windows import WINDOW_HOP
from jasna.media.frames import SeekableFrames
from jasna.mosaic.detections import Detections
from jasna.os_utils import atomic_write, scratch_folder
from jasna.tracking.scene_detector import SceneCutDetector
from jasna.vr180 import StereoLayout
from jasna.vr_projection import RegionProjector

logger = logging.getLogger(__name__)


def scan_span(
    frames: FrameSource,
    segments: Sequence[LtxSegment],
    detector,
    *,
    batch_size: int,
    frame_h: int,
    frame_w: int,
    stereo: StereoLayout | None,
    large_canvas: bool,
    window_hop: int,
    bar: StageBar,
    cancel: threading.Event,
    max_gap: int,
    min_duration: int,
    frame_numbers: FrameNumbers,
    basicvsrpp_below: float | None,
    scene_detection: bool,
) -> list[list[TrackPlan]]:
    """The track plans of each segment, frame indices counted from the segment's first frame.
    Each plan is logged, its windows (debug) in ``frame_numbers`` of the whole input."""
    regions: list[list[list[Region]]] = [[] for _ in segments]
    cuts: list[set[int]] = [set() for _ in segments]
    input_frames: list[list[int]] = [[] for _ in segments]
    scenes = [SceneCutDetector() if scene_detection else None for _ in segments]
    for owner, batch, pts in segment_batches(frames(), segments, batch_size):
        check_cancel(cancel)
        if owner is not None:
            if scenes[owner] is not None:
                cuts[owner].update(len(regions[owner]) + offset for offset in scenes[owner].find_cuts(batch))
            regions[owner].extend(regions_per_frame(detector(batch, target_hw=(frame_h, frame_w)), frame_h, frame_w))
            input_frames[owner].extend(frame_numbers.frame_number(p) for p in pts)
        bar.update(len(batch))
    plans = []
    for segment_regions, segment_cuts, segment_frames in zip(regions, cuts, input_frames):
        segment_plans = plan_video(
            segment_regions,
            segment_cuts,
            frame_w=frame_w,
            frame_h=frame_h,
            stereo=stereo,
            large_canvas=large_canvas,
            window_hop=window_hop,
            max_gap=max_gap,
            min_duration=min_duration,
            basicvsrpp_below=basicvsrpp_below,
        )
        logger.info(plan_summary(len(segment_regions), len(segment_cuts), segment_plans))
        for line in plan_window_lines(segment_plans, segment_cuts, segment_frames):
            logger.debug(line)
        plans.append(segment_plans)
    return plans


DENOISE_BATCH_WINDOWS = 32
"""Windows of consecutive tracks denoised in one call: a step then fetches each transformer
block once for all of them (a streamed block crosses PCIe once), not once per track. Also
the most work a cancelled run denoises again."""


def track_batches(plans: Sequence[TrackPlan]) -> Iterator[list[TrackPlan]]:
    """Consecutive tracks of one canvas and window hop, up to ``DENOISE_BATCH_WINDOWS`` windows
    together; a longer track goes alone."""
    batch: list[TrackPlan] = []
    for plan in plans:
        windows = sum(len(p.windows) for p in batch) + len(plan.windows)
        same = batch and (batch[0].windows[0].canvas, batch[0].window_hop) == (plan.windows[0].canvas, plan.window_hop)
        if batch and (not same or windows > DENOISE_BATCH_WINDOWS):
            yield batch
            batch = []
        batch.append(plan)
    if batch:
        yield batch


def denoise_tracks(
    plans: Sequence[TrackPlan], transformer: LtxTransformer, references: LatentStore, *, seed: int,
    advance: Callable[[int], None],
) -> list[torch.Tensor]:
    """The final latents of the windows of ``plans`` (one ``track_batches`` batch), in window order,
    as the runtime saves them. Latents that are not all finite raise ``BrokenResultError`` before
    any is stored, so a resume denoises these tracks again."""
    windows = [window for plan in plans for window in plan.windows]
    chain_starts = set(itertools.accumulate((len(plan.windows) for plan in plans[:-1]), initial=0))
    try:
        latents = transformer.denoise_chain(
            [references.get(w.index) for w in windows],
            [seed] * len(windows),
            plans[0].window_hop,
            advance,
            chain_starts,
        )
    except BrokenResultError as error:  # the worker checked its windows
        broken = error.positions
    else:
        broken = broken_positions(latents)
    if broken:
        logger.error(
            "LTX denoise gave non-finite latents: tracks %s, windows %s",
            [plan.track_id for plan in plans], [windows[position].index for position in broken],
        )
        raise BrokenResultError(broken)
    return latents


@dataclass(frozen=True)
class BasicvsrppRouting:
    """Tracks whose largest mosaic side stays under ``below`` of the frame height go to
    BasicVSR++: ``restore`` turns a window's uint8 ``[F, 3, 256, 256]`` crops on the GPU into
    restored ones. ``release`` frees its VRAM once the encode pass is over (the denoise pass
    keeps more blocks on the GPU and the decoder needs fewer tiles); ``restore`` loads it again."""

    below: float
    restore: Callable[[torch.Tensor], torch.Tensor]
    release: Callable[[], None]


@dataclass(frozen=True)
class LtxRender:
    """What every pass needs besides the spans: the detector, the model files, the frame
    size, where a stereo VR frame keeps its eyes (None for flat video), detection batch
    size, the 768 px decision, the frames between window starts, the decode budget per
    canvas, the speed profile key (``speed.model_profile_key``; decode tiling follows the budget, so the key names it),
    the GPU, the speed profile file (``speed.py``), the max detection gap a track bridges
    (``track_max_gap``), the fewest frames a kept track spans, the super resolution of
    windows compose enlarges (``super_res.py``), if any, the VR fisheye/gnomonic
    projector crops are seen through, if any, the input's frame numbers the plan logs and
    the BasicVSR++ routing of small mosaics, if on."""

    detector: Callable
    files: LtxModelFiles
    frame_h: int
    frame_w: int
    stereo: StereoLayout | None
    batch_size: int
    large_canvas: bool
    window_hop: int
    budget: DecodeBudget
    speed_key: str
    device: torch.device
    speed_profile: Path
    max_gap: int
    min_duration: int
    super_res: LtxSuperRes | None
    vr_projector: RegionProjector | None
    frame_numbers: FrameNumbers
    routing: BasicvsrppRouting | None
    scene_detection: bool


@dataclass(frozen=True)
class PreparedSpan:
    """A span planned and encoded: per segment its track plans and reference latents (a
    BasicVSR++ window's restored crops). Neither depends on the seed, so one prepared span
    can be denoised with many seeds. ``windows`` counts the LTX windows."""

    span: LtxSpan
    plans: tuple[list[TrackPlan], ...]
    references: tuple[LatentStore, ...]

    @property
    def windows(self) -> int:
        return sum(len(plan.windows) for segment_plans in self.plans for plan in ltx_plans(segment_plans))

    @property
    def largest_canvas(self) -> int:
        return max(
            window.canvas for segment_plans in self.plans for plan in ltx_plans(segment_plans) for window in plan.windows
        )


def prepare_spans(
    spans: Sequence[LtxSpan], render: LtxRender, directory: Path, *, progress: Progress, cancel: threading.Event,
    runtime: ModelRuntime,
) -> list[PreparedSpan]:
    """Scan and VAE-encode every span; reference latents go to ``directory``. ``runtime`` denoises
    next, so its worker starts and opens the transformer file during the scan; it holds no model on
    the GPU before the encoder loads."""
    worker_ready = None
    if not all(plan_path(span, directory).is_file() for span in spans):
        starting = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LtxWorkerStart")
        worker_ready = starting.submit(runtime.prepare_transformer)
        starting.shutdown(wait=False)
    try:
        prepared = _scan_spans(spans, render, directory, progress=progress, cancel=cancel, worker_ready=worker_ready)
    except BaseException:
        _settle(worker_ready)
        raise
    finals = final_stores(prepared, directory)
    _forget_unreadable_saves(prepared, finals, runtime, worker_ready, progress=progress, cancel=cancel)
    pending = []
    reused: Counter[int] = Counter()  # full windows per canvas
    for p, span_finals in zip(prepared, finals):
        segment_plans = []
        for plans, references, store in zip(p.plans, p.references, span_finals):
            remaining = []
            for plan in plans:
                complete = store.has_track(plan)
                windows = []
                for window in plan.windows:
                    if not complete and not references.has(window.index):
                        windows.append(window)
                    elif plan.restorer == "ltx":
                        reused[window.canvas] += window.work
                if windows:
                    remaining.append(replace(plan, windows=tuple(windows)))
            segment_plans.append(remaining)
        pending.append(replace(p, plans=tuple(segment_plans)))
    if any(_planned_windows(p) for p in pending):
        progress.begin("encode")
        if worker_ready is not None:
            worker_ready.result()
        encoder = runtime.load_encoder()
        try:
            with progress.bar("encode", progress.frames, marks=timing_marks(encoder)) as bar:
                encoded = [_planned_windows(p) > 0 or not _planned_windows(done) for p, done in zip(pending, prepared)]
                reused_frames = sum(
                    saved_frames(p.span, directory) for p, encode in zip(prepared, encoded) if not encode
                )
                bar.reuse(reused_frames, reused_frames, reused)
                # Ranges must match a standalone seed preview. Padding to another range's graph changes rounding.
                segment = isinstance(render.budget, FixedDecodeBudget)
                window_frames = encoded_frames(
                    [plan for p in pending for segment_plans in p.plans for plan in segment_plans],
                    (lambda _canvas: 0.0) if segment else graph_sharing_window_seconds(render.device, bar),
                    bar.encoder_graph_seconds(),
                )
                bar.runs_graphs(encoder_graphs(render.device, window_frames))
                encode_spans(
                    ((p.span, p.plans, p.references) for p, encode in zip(pending, encoded) if encode),
                    encoder, directory=directory, device=render.device, bar=bar, cancel=cancel,
                    projector=render.vr_projector,
                    basicvsrpp=render.routing.restore if render.routing is not None else None,
                    encoded_frames=window_frames,
                )
        finally:
            del encoder
            runtime.unload_encoder()
    else:
        if reused:
            progress.skip_saved("encode")
        else:
            progress.skip("encode")
        _settle(worker_ready)
    if render.routing is not None:
        render.routing.release()
        if render.device.type == "cuda":
            torch.cuda.empty_cache()
    return prepared


SAVED_WINDOWS_PER_CHECK = 32
"""Saved windows read and checked at once: a long track's whole set could take gigabytes."""


def _forget_unreadable_saves(
    prepared: Sequence[PreparedSpan], finals: Sequence[tuple[LatentStore, ...]], runtime: ModelRuntime,
    worker_ready: Future | None, *, progress: Progress, cancel: threading.Event,
) -> None:
    """Deletes every saved track ``runtime`` cannot decode any more (an older version's save, for one), so it is
    encoded and denoised again as if it had never been saved."""
    saved = [
        (plan, store)
        for p, stores in zip(prepared, finals) for plans, store in zip(p.plans, stores)
        for plan in ltx_plans(plans) if store.has_track(plan)
    ]
    if not saved:
        return
    if worker_ready is not None:
        worker_ready.result()
    # Fill batches across segments so short tracks do not each pay for a worker round trip.
    total = sum(len(plan.windows) for plan, _ in saved)
    windows = ((i, w.index) for i, (plan, _) in enumerate(saved) for w in plan.windows)
    unreadable = set()
    done = 0
    progress.checking_saves(done, total)
    logger.info("LTX resume: checking %d saved windows", total)
    for batch in itertools.batched(windows, SAVED_WINDOWS_PER_CHECK):
        check_cancel(cancel)
        readable = runtime.readable_saves([saved[i][1].get(index) for i, index in batch])
        unreadable.update(i for (i, _), ok in zip(batch, readable, strict=True) if not ok)
        done += len(batch)
        progress.checking_saves(done, total)
        if done == total or done % 1024 == 0:
            logger.info("LTX resume: checked %d/%d saved windows", done, total)
    for i in unreadable:
        plan, store = saved[i]
        store.forget_track(plan)
    if unreadable:
        logger.debug("LTX resume: %d of %d saved tracks are not readable here and are denoised again",
                     len(unreadable), len(saved))


def _planned_windows(prepared: PreparedSpan) -> int:
    """Every planned window, BasicVSR++ ones included."""
    return sum(len(plan.windows) for segment_plans in prepared.plans for plan in segment_plans)


def _settle(worker_ready: Future | None) -> None:
    """Waits for a worker start nothing needs any more (so the caller can close the worker);
    its error is only logged."""
    if worker_ready is not None and (error := worker_ready.exception()) is not None:
        logger.debug("LTX worker started ahead of a pass that did not need it failed: %r", error)


def _scan_spans(
    spans: Sequence[LtxSpan], render: LtxRender, directory: Path, *, progress: Progress, cancel: threading.Event,
    worker_ready: Future | None,
) -> list[PreparedSpan]:
    plans = []
    cached = [saved_plans(span, directory) for span in spans]
    if all(item is not None for item in cached):
        progress.skip_saved("scan")
        plans = [item.plans for item in cached]
    else:
        with progress.bar("scan", progress.frames) as bar:
            for span, saved in zip(spans, cached):
                check_cancel(cancel)
                if saved is not None:
                    plans.append(saved.plans)
                    bar.reuse(saved.frames, saved.frames, Counter())
                    continue
                count = 0
                timestamps = array("q") if isinstance(span.frames, SeekableFrames) else None

                def counted_frames():
                    nonlocal count
                    with closing(span.frames()) as batches:
                        for batch, pts in batches:
                            # A worker that failed to start ends the scan with its error.
                            if worker_ready is not None and worker_ready.done():
                                worker_ready.result()
                            count += len(pts)
                            if timestamps is not None:
                                timestamps.extend(pts)
                            yield batch, pts

                span_plans = scan_span(
                    counted_frames, span.segments, render.detector,
                    batch_size=render.batch_size, frame_h=render.frame_h, frame_w=render.frame_w, stereo=render.stereo,
                    large_canvas=render.large_canvas, window_hop=render.window_hop, bar=bar, cancel=cancel,
                    max_gap=render.max_gap, min_duration=render.min_duration, frame_numbers=render.frame_numbers,
                    basicvsrpp_below=render.routing.below if render.routing is not None else None,
                    scene_detection=render.scene_detection,
                )
                check_cancel(cancel)
                arrays = plans_to_arrays(span_plans)
                if timestamps is not None:
                    arrays["pts"] = np.asarray(timestamps)
                with atomic_write(plan_path(span, directory), "wb") as stream:
                    np.savez(stream, frames=np.array(count), **arrays)
                plans.append(span_plans)
        log_process_memory("app after scan")
    prepared = [
        PreparedSpan(span, tuple(span_plans), span_stores(span, directory, "reference"))
        for span, span_plans in zip(spans, plans)
    ]
    planned = [w for p in prepared for track_plans in p.plans for plan in ltx_plans(track_plans) for w in plan.windows]
    crop_pixels = sum(
        (c.crop_box[2] - c.crop_box[0]) * (c.crop_box[3] - c.crop_box[1]) for w in planned for c in w.crops
    )
    work: Counter[int] = Counter()
    for w in planned:
        work[w.canvas] += w.work
    progress.plan(speed.Work(progress.frames, render.frame_h * render.frame_w / 1e6, dict(work), crop_pixels / 1e6))
    return prepared


def denoise_spans(
    prepared: Sequence[PreparedSpan],
    finals: Sequence[tuple[LatentStore, ...]],
    transformer: LtxTransformer,
    *,
    keep_references: bool,
    progress: Progress,
    cancel: threading.Event,
) -> None:
    """Denoise every track with its segment's seed into ``finals``; ``keep_references``
    keeps the reference latents for another seed."""
    windows = sum(p.windows for p in prepared)
    with progress.bar(
        "denoise", len(transformer.conditions) * windows, unit="step", marks=timing_marks(transformer)
    ) as bar:
        reused = [
            window
            for p, stores in zip(prepared, finals)
            for plans, store in zip(p.plans, stores)
            for plan in ltx_plans(plans) if not keep_references and store.has_track(plan)
            for window in plan.windows
        ]
        reused_work: Counter[int] = Counter()
        for window in reused:
            reused_work[window.canvas] += window.work
        bar.reuse(len(reused) * len(transformer.conditions), 0, reused_work)
        for p, span_finals in zip(prepared, finals):
            for segment, segment_plans, references, store in zip(p.span.segments, p.plans, p.references, span_finals):
                pending = [
                    plan for plan in ltx_plans(segment_plans) if keep_references or not store.has_track(plan)
                ]
                for batch in track_batches(pending):
                    check_cancel(cancel)
                    windows = [window for plan in batch for window in plan.windows]
                    advance = bar.tracks(windows[0].canvas, [w.frames for w in windows], len(transformer.conditions))
                    latents = denoise_tracks(batch, transformer, references, seed=segment.seed, advance=advance)
                    for window, latent in zip(windows, latents, strict=True):
                        store.put(window.index, latent)
                    del latent, latents
                    if not keep_references:
                        for plan in batch:
                            store.commit_track(plan)
                        for window in windows:
                            references.delete(window.index)


def compose_spans(
    prepared: Sequence[PreparedSpan],
    finals: Sequence[tuple[LatentStore, ...]],
    decoder,
    render: LtxRender,
    *,
    progress: Progress,
    cancel: threading.Event,
) -> None:
    # CUDA caches blocks per stream. Reuse them across spans instead of filling the stream pool.
    cuda = render.device.type == "cuda"
    decode_stream = torch.cuda.Stream(render.device) if cuda else None
    frame_stream = torch.cuda.Stream(render.device, priority=-1) if cuda else None
    with progress.bar("compose", progress.frames, marks=timing_marks(decoder)) as bar:
        for p, span_finals in zip(prepared, finals):
            compose_span(
                p.span,
                p.plans,
                decoder,
                span_finals,
                p.references,
                decode_stream=decode_stream,
                frame_stream=frame_stream,
                frame_h=render.frame_h,
                budget=render.budget,
                device=render.device,
                bar=bar,
                cancel=cancel,
                super_res=render.super_res,
                projector=render.vr_projector,
            )


class _SpeedTestMosaics:
    """A detector that finds the same two mosaics on every frame: a small one and one big
    enough for the 768 px canvas (when the run allows it)."""

    def __call__(self, batch: torch.Tensor, target_hw: tuple[int, int]) -> Detections:
        frame_h, frame_w = target_hw
        side = min(frame_h, frame_w)
        small, big = side // 12, side * 9 // 10
        boxes = np.array([[0, 0, small, small], [frame_w - big, frame_h - big, frame_w, frame_h]], dtype=np.float32)
        masks = torch.zeros((len(boxes), frame_h // 4, frame_w // 4), dtype=torch.bool, device=batch.device)
        for mask, (x0, y0, x1, y1) in zip(masks, (boxes // 4).astype(int)):
            mask[y0:y1, x0:x1] = True
        return Detections([boxes] * len(batch), [masks] * len(batch))


class _DiscardedFrames:
    def write(self, frame: torch.Tensor, pts: int) -> None:
        pass

    def finish(self) -> None:
        pass

    def close(self) -> None:
        pass


def _first_frames(spans: Sequence[LtxSpan], count: int) -> FrameSource:
    def first() -> FrameBatches:
        left = count
        for span in spans:
            with closing(span.frames()) as batches:
                for batch, pts in batches:
                    yield batch[:left], pts[:left]
                    left -= len(pts)
                    if left <= 0:
                        return

    return first


def restore_spans(
    spans: Sequence[LtxSpan], render: LtxRender, *, work_dir: Path, resume_dir: Path, progress: Progress,
    cancel: threading.Event, runtime: ModelRuntime,
) -> None:
    """Restore every segment of ``spans`` with the models of ``runtime`` (the caller closes it)
    and write each span's frames to a writer of its own (closed once the span is written);
    plans and latents are kept in ``resume_dir`` to resume.
    Without a speed profile for this GPU and model, a speed test runs first in a temporary
    directory under ``work_dir``: the first frames across spans with two made-up mosaics,
    restored and thrown away, so the run's time left is known once its scan has planned it.
    A video under ``SPEED_TEST_MIN_FRAMES`` runs without it, and without a profile it leaves
    none: its few windows would give a profile that stops the test of a later long video
    without estimating it."""
    rates = speed.load_rates(render.speed_profile, render.speed_key)
    canvases = {512: 1.0, 768: 1.0} if render.large_canvas else {512: 1.0}
    profiled = speed.pass_estimates(rates, speed.Work(1, 1.0, canvases, 1.0)) is not None
    if not profiled and progress.frames >= SPEED_TEST_MIN_FRAMES:
        profiled = True
        logger.info("LTX speed test: missing or incomplete speed profile for this GPU and model")
        speed_test = LtxSpan(
            _first_frames(spans, SPEED_TEST_FRAMES),
            (LtxSegment(*WHOLE_VIDEO_PTS, 0),),
            _DiscardedFrames,
        )
        with scratch_folder(work_dir, ".ltx-") as temp:
            _restore_spans(
                [speed_test],
                replace(
                    render, detector=_SpeedTestMosaics(), routing=None, window_hop=WINDOW_HOP,
                    scene_detection=False, min_duration=0,
                ),
                temp,
                progress=progress.speed_test(),
                cancel=cancel,
                runtime=runtime,
            )
    resume_dir.mkdir(parents=True, exist_ok=True)
    _restore_spans(
        spans, render, resume_dir, progress=progress, cancel=cancel, runtime=runtime, learn_speed=profiled
    )


def _restore_spans(
    spans: Sequence[LtxSpan], render: LtxRender, directory: Path, *, progress: Progress, cancel: threading.Event,
    runtime: ModelRuntime, learn_speed: bool = True,
) -> None:
    with StallWatch(progress):
        _run_passes(
            spans, render, directory, progress=progress, cancel=cancel, runtime=runtime, learn_speed=learn_speed
        )


def _run_passes(
    spans: Sequence[LtxSpan], render: LtxRender, directory: Path, *, progress: Progress, cancel: threading.Event,
    runtime: ModelRuntime, learn_speed: bool,
) -> None:
    profile_key = render.speed_key
    progress.expect(speed.load_rates(render.speed_profile, profile_key))
    torch.cuda.reset_peak_memory_stats(render.device)
    blocks = None
    resuming = any(directory.glob("*.plans.npz"))
    prepared = prepare_spans(spans, render, directory, progress=progress, cancel=cancel, runtime=runtime)
    finals = final_stores(prepared, directory)
    windows = sum(p.windows for p in prepared)
    pending_tracks = any(
        not store.has_track(plan)
        for p, stores in zip(prepared, finals) for plans, store in zip(p.plans, stores) for plan in ltx_plans(plans)
    )
    if pending_tracks:
        progress.begin("denoise")
        while True:
            transformer = runtime.load_transformer()
            blocks = (transformer.blocks.resident, transformer.blocks.count)
            try:
                # after a restart this skips the tracks already saved, as a resume does
                denoise_spans(prepared, finals, transformer, keep_references=False, progress=progress, cancel=cancel)
                log_process_memory("app after denoise")
                break
            except Exception as error:
                if not isinstance(error, BrokenResultError) and not gpu_refused_allocation(error):
                    raise
                if not runtime.restart_after(error, denoising=True):
                    raise
            finally:
                del transformer
                runtime.unload_transformer()
    elif windows:
        progress.skip_saved("denoise")
    else:
        progress.skip("denoise")
    progress.begin("compose")
    decoder = runtime.load_decoder() if windows else None
    try:
        compose_spans(prepared, finals, decoder, render, progress=progress, cancel=cancel)
    except MemoryError:
        logger.error("LTX compose ran out of system memory (%s). Free RAM and resume one job at a time.", stall_memory())
        raise
    finally:
        del decoder
        runtime.unload_decoder()
        release_blas_workspaces()
    peak_vram_bytes = runtime.peak_vram_bytes()
    for line in progress.summary(profile_key, peak_vram_bytes, blocks):
        logger.info(line)
    if windows and not resuming and learn_speed:
        speed.save_rates(render.speed_profile, profile_key, progress.learned_rates())


def restore_video(
    frames: FrameSource,
    open_writer: Callable[[], FrameWriter],
    *,
    detector,
    files: LtxModelFiles,
    frame_h: int,
    frame_w: int,
    stereo: StereoLayout | None,
    batch_size: int,
    large_canvas: bool,
    window_hop: int,
    seed: int,
    device: torch.device,
    work_dir: Path,
    speed_profile: Path,
    progress: Progress,
    resume_dir: Path,
    cancel: threading.Event,
    max_gap: int,
    min_duration: int,
    super_res: LtxSuperRes | None,
    vr_projector: RegionProjector | None,
    frame_numbers: FrameNumbers,
    routing: BasicvsrppRouting | None,
    scene_detection: bool,
    speed_key: str,
    runtime: ModelRuntime,
    decode_grant: int,
) -> None:
    """Restore every mosaic of the video ``frames`` yields as one segment. ``large_canvas``
    is ``whole_video_large_canvas``'s decision; the decode tiles follow the free VRAM, at most
    ``decode_grant``, what the job's memory plan gives a window decode."""
    span = LtxSpan(frames, (LtxSegment(*WHOLE_VIDEO_PTS, seed),), open_writer)
    restore_spans(
        [span],
        LtxRender(
            detector=detector,
            files=files,
            frame_h=frame_h,
            frame_w=frame_w,
            stereo=stereo,
            batch_size=batch_size,
            large_canvas=large_canvas,
            window_hop=window_hop,
            budget=free_vram_budget(device, decode_grant),
            speed_key=speed_key,
            device=device,
            speed_profile=speed_profile,
            max_gap=max_gap,
            min_duration=min_duration,
            super_res=super_res,
            vr_projector=vr_projector,
            frame_numbers=frame_numbers,
            routing=routing,
            scene_detection=scene_detection,
        ),
        work_dir=work_dir,
        progress=progress,
        cancel=cancel,
        resume_dir=resume_dir,
        runtime=runtime,
    )
