# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The LTX side of a video job."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from jasna._frozen import is_frozen
from jasna.accelerator import AcceleratorVendor
from jasna.gpu_memory import GpuReading, read_gpu_memory
from jasna.media.encoder_options import EncoderSpec, nvenc_vram_beside_ltx
from jasna.media.frame_rate import min_duration_in_kept_frames
from jasna.progressbar import ProgressCallback
from jasna.segments import SegmentRange, job_models
from jasna.session_config import SessionConfig

if TYPE_CHECKING:
    from jasna.ltx.inference import ModelRuntime
    from jasna.ltx.model_files import LtxModelFiles
    from jasna.ltx.restore import BasicvsrppRouting, LtxRender
    from jasna.ltx.spans import LtxSpan
    from jasna.ltx.super_res import LtxSuperRes
    from jasna.media.frames import FrameWriter
    from jasna.media.splice import KeyframeIndex, SpliceSpan
    from jasna.restorer.restoration_pipeline import RestorationPipeline
    from jasna.session_factory import RestorationSession
    from jasna.vr180 import StereoLayout
    from jasna.vr_projection import RegionProjector

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LtxVideo:
    """What LTX reads of a prepared video: the job's config, GPU and models, and the video's
    detector and VR layout (``stereo`` and ``vr_projector`` are None for flat video).
    ``restoration_pipeline`` restores the small mosaics ``--ltx-auto-split`` routes to it."""

    config: SessionConfig
    device: torch.device
    detector: Callable
    files: LtxModelFiles
    stereo: StereoLayout | None
    vr_projector: RegionProjector | None
    super_res: LtxSuperRes | None
    restoration_pipeline: RestorationPipeline | None


def encoder_vram_bytes(
    vendor: AcceleratorVendor, encoder_metadata, resolved: Callable[[], tuple[EncoderSpec, dict[str, str]]]
) -> int:
    """VRAM LTX keeps for the NVENC encode of ``encoder_metadata``'s frames (smart-render
    fragments encode the source frames as they are); ``resolved`` gives that encoder's spec
    and options. AMF's is not measured."""
    if vendor is not AcceleratorVendor.NVIDIA:
        return 0
    spec, options = resolved()
    return nvenc_vram_beside_ltx(
        spec, options, width=encoder_metadata.video_width, height=encoder_metadata.video_height
    )


def ltx_segment_render(
    video: LtxVideo, metadata, fragment_encoder: Callable[[], tuple[EncoderSpec, dict[str, str]]]
) -> LtxRender:
    """How LTX restores segments: the 768 px decision and the decode tiles follow the
    GPU's size and the fragment encoder's share above DCI 4K (``fragment_encoder`` gives its
    spec and options), never the VRAM free at that moment, so a segment renders the same in
    a job and in a seed preview."""
    from jasna.ltx.tracks import track_max_gap
    from jasna.ltx.restore import LtxRender
    from jasna.ltx.spans import FrameNumbers
    from jasna.ltx.vram_budget import segment_decode_budget, segment_large_canvas
    from jasna.ltx.speed import SEGMENT_BUDGET, model_profile_key, profile_path

    config = video.config
    total_bytes = torch.cuda.get_device_properties(video.device).total_memory
    encoder_bytes = encoder_vram_bytes(AcceleratorVendor(config.encoder_vendor), metadata, fragment_encoder)
    return LtxRender(
        detector=video.detector,
        files=video.files,
        frame_h=int(metadata.video_height),
        frame_w=int(metadata.video_width),
        stereo=video.stereo,
        batch_size=config.batch_size,
        large_canvas=segment_large_canvas(config.ltx_large_canvas, total_bytes, encoder_bytes=encoder_bytes),
        window_hop=config.ltx_window_hop,
        budget=segment_decode_budget(total_bytes, encoder_bytes=encoder_bytes),
        speed_key=model_profile_key(video.device, config, SEGMENT_BUDGET),
        device=video.device,
        speed_profile=profile_path(),
        max_gap=track_max_gap(config.max_detection_gap),
        min_duration=config.min_detection_duration,
        super_res=video.super_res,
        vr_projector=video.vr_projector,
        frame_numbers=FrameNumbers.of_video(metadata),
        routing=_ltx_routing(video),
        scene_detection=video.config.scene_detection,
    )


def _ltx_routing(video: LtxVideo) -> BasicvsrppRouting | None:
    """Small mosaics to BasicVSR++ (``--ltx-auto-split``); the session loaded it for that."""
    from jasna.ltx.restore import BasicvsrppRouting

    if video.config.ltx_auto_split_percent is None:
        return None
    return BasicvsrppRouting(
        video.config.ltx_auto_split_percent / 100,
        video.restoration_pipeline.restore_crops,
        video.restoration_pipeline.restorer.close,
    )


def ltx_span(
    decoded_frames: Callable,
    metadata,
    index: KeyframeIndex,
    span: SpliceSpan,
    segments: tuple[SegmentRange, ...],
    open_writer: Callable[[], FrameWriter],
) -> LtxSpan:
    """The LTX work of one render span: decoded from its keyframe (``decoded_frames`` opens
    the input's frames), one LTX segment per effect range with that range's seed."""
    from jasna.ltx.spans import LtxSegment, LtxSpan
    from jasna.smart_render import span_decoding

    seek_ts, cut = span_decoding(span, index)
    return LtxSpan(
        decoded_frames(metadata, frame_stride=1, seek_ts=seek_ts, cut=cut),
        tuple(
            LtxSegment(start, end, segment.restoration.ltx_seed)
            for (start, end), segment in zip(span.effect_ranges, segments)
        ),
        open_writer,
    )


def ltx_estimate_seconds(video: LtxVideo, metadata, frames: int) -> float:
    """About how long LTX takes on ``frames``, before its scan has planned them."""
    from jasna.ltx.speed import SEGMENT_BUDGET, model_profile_key, profile_path, segment_estimate_seconds

    return segment_estimate_seconds(
        profile_path(),
        model_profile_key(video.device, video.config, SEGMENT_BUDGET),
        frames=frames,
        fps=metadata.mean_fps,
        megapixels=metadata.video_height * metadata.video_width / 1e6,
        window_hop=video.config.ltx_window_hop,
    )


def _ltx_progress(
    config: SessionConfig, frames: int, callback: ProgressCallback | None, *, writer_adds_frame_work: bool
):
    from jasna.ltx.progress import Progress

    report = None
    if callback is not None:
        report = lambda fraction, eta, stage: callback(fraction * 100.0, 0.0, eta, 0, 0, stage)
    return Progress(
        frames, disable=config.disable_progress, writer_adds_frame_work=writer_adds_frame_work, report=report
    )


class LtxJob:
    """The LTX models of one video job and the restorations that run on them. ``segments``
    are the job's ranges, if it restores ranges; ``video`` is set once the video is prepared."""

    def __init__(
        self,
        config: SessionConfig,
        session: RestorationSession,
        cancel: threading.Event,
        segments: tuple[SegmentRange, ...] | None,
    ) -> None:
        self._config = config
        self._session = session
        self._cancel = cancel
        self._segments = segments
        self.video: LtxVideo | None = None
        self._runtime: ModelRuntime | None = None
        self._reading_before = GpuReading(total=0, view=0)

    def open(self, *, resuming: Callable[[], bool], encoder_bytes: Callable[[], int]) -> None:
        """Open the LTX models of a job with LTX work. Their worker starts now, beside the job's
        setup and scan, when ``worker_starts_with_job`` says so (``resuming``: whether the job
        has saved LTX work); the VRAM free before that start decides a whole video's 768 px
        canvas. The idle worker the session's previous job left stands in for that start; a job
        that would not start its worker now, or whose reading the idle worker could change
        (``_idle_worker_may_stay``), stops it first and runs as without one. ``encoder_bytes``
        is the whole video's ``encoder_vram_bytes``."""
        from jasna.ltx.inference import ModelRuntime, worker_starts_with_job

        models = job_models(self._config.restoration_model_name, self._segments)
        if "ltx" not in models:
            self._session.stop_ltx_worker()
            if is_frozen():
                from jasna.protection import stop_unused_ltx_worker

                stop_unused_ltx_worker()  # one started ahead (the GUI) never idles beside other work
            return
        device = self._session.device
        self._runtime = ModelRuntime(self._session.ltx_files, device, self._cancel)
        starts_with_job = worker_starts_with_job(models, protected=self._runtime.protected, resuming=resuming())
        reading = read_gpu_memory(device)
        if self._session.ltx_worker is not None and not (
            starts_with_job and self._idle_worker_may_stay(reading, encoder_bytes)
        ):
            self._session.stop_ltx_worker()
            reading = read_gpu_memory(device)
        self._reading_before = reading
        worker = self._session.take_ltx_worker()
        if worker is not None:
            self._runtime.adopt_worker(worker)
        if starts_with_job:
            self._runtime.start_ahead()

    @property
    def reading(self) -> GpuReading:
        """The GPU reading ``open`` took before the job's LTX worker started (a whole video's 768 px
        canvas follows it)."""
        return self._reading_before

    def _idle_worker_may_stay(self, beside_it: GpuReading, encoder_bytes: Callable[[], int]) -> bool:
        """``idle_worker_may_stay`` for this job: only a whole video's 768 px decision reads
        the free VRAM, less the video encoder's share as ``whole_video_large_canvas`` takes it off."""
        from jasna.ltx.vram_budget import idle_worker_may_stay

        if self._segments or not self._config.ltx_large_canvas:
            return True
        return idle_worker_may_stay(True, beside_it, encoder_bytes=encoder_bytes())

    def close(self, *, keeps_worker: Callable[[], bool]) -> None:
        """End the job's LTX work; ``keeps_worker`` (asked only when a worker may be running)
        leaves the worker to the session's next job instead of stopping it."""
        runtime, self._runtime = self._runtime, None
        if runtime is not None:
            if keeps_worker():
                self._session.ltx_worker = runtime.leave_worker()
            else:
                runtime.close()

    def whole_video_large_canvas(self, resume_dir: Path, *, encoder_bytes: int) -> bool:
        from jasna.ltx.vram_budget import whole_video_large_canvas

        return whole_video_large_canvas(
            self._config.ltx_large_canvas, self._reading_before, resume_dir, encoder_bytes=encoder_bytes
        )

    def restore_video(
        self,
        metadata,
        frames,
        open_writer: Callable[[], FrameWriter],
        *,
        large_canvas: bool,
        frame_stride: int,
        output_frames: int,
        writer_adds_frame_work: bool,
        work_dir: Path,
        resume_dir: Path,
        progress_callback: ProgressCallback | None,
        decode_grant: int,
    ) -> None:
        """Restore the whole video: its decoded ``frames``, every ``frame_stride``-th of the
        source, into the writer ``open_writer`` gives when compose starts; a window decode takes
        at most ``decode_grant``."""
        from jasna.ltx.tracks import track_max_gap
        from jasna.ltx.inference import Cancelled
        from jasna.ltx.restore import restore_video
        from jasna.ltx.spans import FrameNumbers
        from jasna.ltx.speed import FREE_VRAM_BUDGET, model_profile_key, profile_path

        video = self.video
        config = video.config
        try:
            restore_video(
                frames,
                open_writer,
                detector=video.detector,
                files=video.files,
                frame_h=int(metadata.video_height),
                frame_w=int(metadata.video_width),
                stereo=video.stereo,
                batch_size=config.batch_size,
                large_canvas=large_canvas,
                window_hop=config.ltx_window_hop,
                seed=config.ltx_seed,
                device=video.device,
                work_dir=work_dir,
                speed_profile=profile_path(),
                resume_dir=resume_dir,
                progress=_ltx_progress(
                    config, output_frames, progress_callback, writer_adds_frame_work=writer_adds_frame_work
                ),
                cancel=self._cancel,
                max_gap=track_max_gap(config.max_detection_gap),
                min_duration=min_duration_in_kept_frames(config.min_detection_duration, frame_stride),
                super_res=video.super_res,
                vr_projector=video.vr_projector,
                frame_numbers=FrameNumbers.of_video(metadata),
                routing=_ltx_routing(video),
                scene_detection=video.config.scene_detection,
                speed_key=model_profile_key(video.device, video.config, FREE_VRAM_BUDGET),
                runtime=self._runtime,
                decode_grant=decode_grant,
            )
        except Cancelled:
            log.info("LTX restoration cancelled")

    def segment_render(self, metadata, fragment_encoder: tuple[EncoderSpec, dict[str, str]]) -> LtxRender:
        """``ltx_segment_render`` of the job's video; ``fragment_encoder`` is the resolved
        spec and options of the job's fragment encoders."""
        return ltx_segment_render(self.video, metadata, lambda: fragment_encoder)

    def estimate_seconds(self, metadata, frames: int) -> float:
        return ltx_estimate_seconds(self.video, metadata, frames)

    def restore_spans(
        self,
        render: LtxRender,
        metadata,
        index: KeyframeIndex,
        spans: list[tuple[SpliceSpan, tuple[SegmentRange, ...], Callable[[], FrameWriter]]],
        work_dir: Path,
        progress_callback: ProgressCallback | None,
        *,
        decoded_frames: Callable,
        frames: int,
        resume_dir: Path,
    ) -> None:
        """Restore the LTX render spans (``frames`` frames in all, opened by ``decoded_frames``)
        in one batched run, so every model loads once."""
        from jasna.ltx.inference import Cancelled
        from jasna.ltx.restore import restore_spans

        try:
            restore_spans(
                [
                    ltx_span(decoded_frames, metadata, index, span, segments, open_writer)
                    for span, segments, open_writer in spans
                ],
                render,
                work_dir=work_dir,
                resume_dir=resume_dir,
                progress=_ltx_progress(self._config, frames, progress_callback, writer_adds_frame_work=False),
                cancel=self._cancel,
                runtime=self._runtime,
            )
        except Cancelled:
            log.info("LTX restoration cancelled")
