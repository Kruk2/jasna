from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import psutil
import torch

from jasna import startup_timing
from jasna.accelerator import AcceleratorVendor, device_free_bytes, device_used_bytes
from jasna.job_resume import ResumeJob, checkpoint_output, resume_directory, saved_ltx_work
from jasna.media.container_utils import MOV_SUFFIXES
from jasna.media.encoder_options import nvenc_vram_beside_ltx, resolve_encoder_options
from jasna.media.encoder_settings import require_encodable_size
from jasna.media.probe import UnsupportedVideoError, VideoMetadata, restoration_metadata
from jasna.media.video_encoder import VideoEncoder, require_output_file_type
from jasna.media.y4m import (
    STDOUT_OUTPUT,
    VideoPipeClosedError,
    Y4mOutput,
    require_constant_frame_rate,
    video_stdout,
)
from jasna.media.frame_rate import FrameRateRetarget
from jasna.media.lut import CubeLut, parse_cube_file
from jasna.media.splice import H264_SMART_MAX_B_FRAMES, KeyframeIndex, SplicePlan, SpliceSpan
from jasna.offline_writer import OfflineFrameWriter
from jasna.os_utils import committable_bytes
from jasna.peak_sampler import PeakSampler
from jasna.pipeline_threads import run_restoration_pass
from jasna.progressbar import ProgressCallback, Progressbar
from jasna.restorer.secondary_restorer import AsyncSecondaryRestorer
from jasna.segments import SegmentRange, job_models, job_restoration, resolve_restorations
from jasna.session_config import RestorationModelName, SessionConfig
from jasna.session_factory import (
    build_frame_upscaler,
    changes_whole_video,
    ensure_frame_upscale_engines,
    frame_upscale_size,
    nothing_to_do,
)
from jasna.settings_tag import job_settings
from jasna.smart_render import run_smart_render, smart_render_steps, span_frames
from jasna.upscale import FrameUpscaleWriter, upscaled_metadata
from jasna.vr180 import resolve_vr_mode, stereo_detector
from jasna.vr_projection import build_vr_projector

if TYPE_CHECKING:
    from jasna.ltx.inference import ModelRuntime
    from jasna.ltx.restore import BasicvsrppRouting, LtxRender
    from jasna.ltx.spans import FrameWriter, LtxSpan
    from jasna.session_factory import RestorationSession

log = logging.getLogger(__name__)

GPU_MEMORY_SAMPLE_SECONDS = 1.0


class NoFramesWrittenError(RuntimeError):
    """The job read no frame of the input, so it wrote no output."""

    def __init__(self) -> None:
        super().__init__("No video frames could be read from the input; it may be damaged or cut short")


def _log_peak_gpu_memory(sampler: PeakSampler) -> None:
    """Diagnostics only: a failed reading is logged and never decides the job's outcome."""
    try:
        peak = sampler.stop()
    except Exception:
        log.warning("Could not read the GPU memory in use", exc_info=True)
        return
    log.info("Peak GPU memory (whole card, incl. other apps) — %.1f MiB", peak / (1024 ** 2))


def _log_memory_at_job_start(device: torch.device) -> None:
    """Diagnostics only: a figure that cannot be read is left out of the line."""
    readings = [
        ("VRAM free (whole card)", lambda: device_free_bytes(device)),
        ("RAM available", lambda: psutil.virtual_memory().available),
    ]
    if sys.platform == "win32":
        readings.append(("commit left", committable_bytes))
    figures = []
    for name, read in readings:
        try:
            figures.append(f"{read() / 2**30:.1f} GB {name}")
        except Exception:
            log.debug("Could not read the %s", name, exc_info=True)
    if figures:
        log.info("Memory at job start: %s", ", ".join(figures))


def _even_frame_ticks(metadata, frame_rate: FrameRateRetarget) -> int | None:
    """The ticks from one written frame to the next in a video whose frames all last the same
    time; None when the frames keep their own timestamps."""
    ticks = metadata.constant_frame_ticks
    return None if ticks is None else ticks * frame_rate.frame_stride


class Pipeline:
    def __init__(
        self,
        *,
        config: SessionConfig,
        session: RestorationSession,
        input_video: Path,
        output_video: Path,
        progress_callback: ProgressCallback | None,
        segments: tuple[SegmentRange, ...] | None,
        splice_plan: SplicePlan | None,
        source_metadata: VideoMetadata | None = None,
        keeps_ltx_worker: Callable[[], bool] | None = None,
    ) -> None:
        """``source_metadata``: the input's restoration metadata when the job's plan already
        probed it (interlace detection is slow); otherwise the run probes it. ``keeps_ltx_worker``:
        see ``session_factory.build_job_pipeline``."""
        self.config = config
        self._session = session
        self._keeps_ltx_worker = keeps_ltx_worker
        self._source_metadata = source_metadata
        self.resume: ResumeJob | None = None
        self.input_video = input_video
        self.output_video = output_video
        self._checkpoint_output = checkpoint_output(input_video, output_video)
        self.device = session.device
        self._encoder_vendor = AcceleratorVendor(config.encoder_vendor)
        self.detection_model = session.detection_model_for(config)
        self.restoration_pipeline = session.restoration_pipeline
        self.ltx_files = session.ltx_files
        self.ltx_super_res = session.ltx_super_res if config.secondary_restoration == "rtx-super-res" else None
        self.progress_callback = progress_callback
        self.segments = tuple(segments) if segments else None
        self.splice_plan = splice_plan
        self.vr_resolution = None
        self.stereo = None
        self.vr_projector = None
        self.job_detection_model = self.detection_model
        self._cancel_event = threading.Event()
        self._video_pipe = Y4mOutput(video_stdout(), self._cancel_event) if output_video == STDOUT_OUTPUT else None
        self._ltx_runtime: ModelRuntime | None = None
        self._free_bytes_before_ltx = 0
        self._output_encoder: VideoEncoder | None = None
        self._expected_output_frames = 0
        self.completed = False

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def cancel(self) -> None:
        """Ask the running pipeline to stop as soon as the worker threads notice."""
        self._cancel_event.set()

    def prepare(self, metadata) -> None:
        """Set up the video's VR layout; every pass over it needs it."""
        self.configure_vr(metadata)

    def configure_vr(self, metadata) -> None:
        self.vr_resolution = resolve_vr_mode(
            self.config.vr_mode,
            metadata,
            self.input_video,
            projection=self.config.vr_projection,
        )
        self.stereo = self.vr_resolution.layout(metadata)
        self.job_detection_model = stereo_detector(self.detection_model, self.stereo)
        self.vr_projector = (
            build_vr_projector(self.vr_resolution.projection, self.stereo, device=self.device)
            if self.stereo is not None
            else None
        )

    def _run_pass(
        self,
        *,
        metadata,
        encoder_ctx: VideoEncoder,
        progress: Progressbar,
        frame_rate: FrameRateRetarget,
        output_frame_count: int,
        frame_ticks: int | None,
        seek_ts: float | None = None,
        end_pts: int | None = None,
        effect_ranges: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        encode_heartbeat: list[float] = [time.monotonic()]
        frame_writer = self._frame_writer(
            OfflineFrameWriter(encoder_ctx, encode_heartbeat), metadata, frame_ticks
        )
        try:
            error = run_restoration_pass(
                self,
                metadata,
                frame_writer,
                self._cancel_event,
                seek_ts=seek_ts,
                use_async_secondary=self.restoration_pipeline is not None and isinstance(
                    self.restoration_pipeline.secondary_restorer, AsyncSecondaryRestorer
                ),
                end_pts=end_pts,
                effect_ranges=effect_ranges,
                frame_stride=frame_rate.frame_stride,
                output_frame_count=output_frame_count,
                output_fps=float(frame_rate.output_fps),
                progress=progress,
                encode_heartbeat=encode_heartbeat,
            )
            if error is None and not self._cancel_event.is_set():
                frame_writer.finish()
        finally:
            frame_writer.close()

        self._log_memory_at_end()
        if error is not None:
            error.__traceback__ = None
            raise error

    def _frame_writer(self, writer: OfflineFrameWriter, metadata, frame_ticks: int | None):
        """``writer``, behind 2x frame generation and then upscaling when the job asks for
        them; their models take GPU memory from here until the writer closes. Frame generation
        paces the source frames by ``frame_ticks`` (``_even_frame_ticks``)."""
        source_size = (int(metadata.video_width), int(metadata.video_height))
        upscale_size = frame_upscale_size(self.config, *source_size)
        if self.config.frame_generation != "none":
            from jasna.frame_generation import FrameGenerationWriter, RtxFrameGeneration

            writer = FrameGenerationWriter(
                writer, RtxFrameGeneration(self.device, *(upscale_size or source_size)), frame_ticks
            )
        if upscale_size is not None:
            upscaler = build_frame_upscaler(self.config, self.device, source_size, upscale_size)
            writer = FrameUpscaleWriter(writer, upscaler)
        return writer

    def _prepare_upscale(self, metadata) -> None:
        source_size = (int(metadata.video_width), int(metadata.video_height))
        upscale_size = frame_upscale_size(self.config, *source_size)
        if upscale_size is None:
            if self.config.upscale_model != "none":
                log.info(
                    "Not upscaling: the video is already %d px tall (target %d px)",
                    source_size[1], self.config.upscale_height,
                )
            return
        log.info(
            "Upscaling %dx%d to %dx%d with %s",
            *source_size, *upscale_size, self.config.upscale_model,
        )
        ensure_frame_upscale_engines(self.config, source_size, upscale_size, log_callback=log.info)

    def _log_memory_at_end(self) -> None:
        """Diagnostics only: a failed reading is logged and never decides the job's outcome."""
        try:
            log.info("VRAM usage at end — %.1f MiB", device_used_bytes(self.device) / (1024 ** 2))
        except Exception:
            log.warning("Could not read the GPU memory in use", exc_info=True)
        log.info("RAM usage at end — %.1f MiB", psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2))

    def _resolve_frame_rate(self, metadata) -> FrameRateRetarget:
        frame_rate = self.config.frame_rate(metadata, keeps_source_rate=bool(self.segments))
        if frame_rate.active:
            log.info(
                "Retargeting frame rate: %s fps -> %s fps (keeping every %dth frame)",
                frame_rate.source_fps,
                frame_rate.output_fps,
                frame_rate.frame_stride,
            )
            if self.config.retarget_high_fps == "auto":
                log.info("LTX restores 60 FPS video at 30 FPS; set 'Reduce 60 FPS to 30 FPS' to Never to keep 60 FPS")
        elif frame_rate.rate_mismatch:
            log.warning(
                "Frame-rate retargeting skipped: the container reports %s fps but the measured "
                "frame rate is %.3f fps; keeping the source rate",
                frame_rate.source_fps,
                metadata.average_fps,
            )
        elif self.config.retarget_high_fps == "on" and metadata.field_rate:
            log.info("Frame-rate retargeting skipped: double frame rate deinterlacing keeps every field")
        elif self.config.retarget_high_fps == "on":
            log.info(
                "Frame-rate retargeting requested, but %s fps is not a supported source rate; keeping source rate",
                frame_rate.source_fps,
            )
        return frame_rate

    def _job_settings(
        self, models: frozenset[RestorationModelName], metadata, *, ltx_large_canvas: bool | None,
        frame_rate: FrameRateRetarget,
    ) -> dict[str, object]:
        default = job_restoration(self.config.restoration_model_name, self.config.ltx_seed)
        return job_settings(
            self.config,
            models=models,
            segments=resolve_restorations(self.segments, default) if self.segments else None,
            vr=self.vr_resolution,
            ltx_weights=self.ltx_files.transformer_name if "ltx" in models else None,
            ltx_large_canvas=ltx_large_canvas,
            frame_rate=frame_rate,
            deinterlace=self.config.deinterlace_for(metadata),
        )

    def _video_encoder(self, metadata, frame_rate, settings: dict[str, object]) -> VideoEncoder:
        if self.config.fmp4 and self.output_video.suffix.lower() not in MOV_SUFFIXES:
            log.info(
                "Fragmented MP4 has no effect on %s output; it is already playable while it grows",
                self.output_video.suffix,
            )
        frame_generation = self.config.frame_generation != "none"
        self._expected_output_frames = frame_rate.output_frame_count(metadata.num_frames) * (2 if frame_generation else 1)
        self._output_encoder = VideoEncoder(
            str(self.output_video) if self._video_pipe is None else self._video_pipe,
            device=self.device,
            metadata=self._encoder_metadata(metadata),
            encoder_vendor=self._encoder_vendor,
            codec=self.config.codec,
            encoder_settings=self.config.encoder_settings,
            lut=self._lut(),
            sharpen_strength=self.config.sharpen_strength,
            output_fps=frame_rate.output_fps,
            fmp4=self.config.fmp4,
            settings=settings,
            frame_generation=frame_generation,
            # Frame generation paces the source frames itself, before it doubles them.
            frame_ticks=None if frame_generation else _even_frame_ticks(metadata, frame_rate),
        )
        return self._output_encoder

    def _check_frames_written(self) -> None:
        """A whole-video job that wrote no frame failed; one that wrote fewer frames than the
        container states read a damaged or cut-short input and keeps what it read."""
        written, expected = self._output_encoder.frames_encoded, self._expected_output_frames
        if written == 0:
            raise NoFramesWrittenError()
        # A second of slack: some containers only estimate their frame count.
        if expected - written > float(self._output_encoder.output_fps):
            log.warning(
                "%s: Wrote %d of %d frames; the input may be damaged or cut short", self.input_video, written, expected
            )

    def _lut(self) -> CubeLut | None:
        return parse_cube_file(self.config.lut_path) if self.config.lut_path else None

    def _encoder_metadata(self, metadata):
        upscale_size = frame_upscale_size(self.config, int(metadata.video_width), int(metadata.video_height))
        return metadata if upscale_size is None else upscaled_metadata(metadata, upscale_size)

    def _encoder_vram_bytes(self, metadata, *, smart_fragment: bool) -> int:
        """VRAM LTX keeps for the output's NVENC encode (smart-render fragments encode the source
        frames as they are); AMF's is not measured."""
        if self._encoder_vendor is not AcceleratorVendor.NVIDIA:
            return 0
        encoder_metadata = metadata if smart_fragment else self._encoder_metadata(metadata)
        spec, options = resolve_encoder_options(
            self._encoder_vendor, self.config.codec, encoder_metadata, self.config.encoder_settings,
            smart_fragment=smart_fragment,
            frame_generation=not smart_fragment and self.config.frame_generation != "none",
        )
        return nvenc_vram_beside_ltx(
            spec, options, width=encoder_metadata.video_width, height=encoder_metadata.video_height
        )

    def _run_full(
        self, metadata, *, effect_ranges: tuple[tuple[int, int], ...] | None = None
    ) -> None:
        frame_rate = self._resolve_frame_rate(metadata)
        output_frame_count = frame_rate.output_frame_count(metadata.num_frames)
        progress = Progressbar(
            total_frames=output_frame_count,
            video_fps=float(frame_rate.output_fps),
            disable=self.config.disable_progress,
            callback=self.progress_callback,
        )
        encoder_ctx = self._video_encoder(
            metadata,
            frame_rate,
            self._job_settings(
                job_models(self.config.restoration_model_name, self.segments),
                metadata,
                ltx_large_canvas=None,
                frame_rate=frame_rate,
            ),
        )
        finished = False
        try:
            self._run_pass(
                metadata=metadata,
                encoder_ctx=encoder_ctx,
                progress=progress,
                frame_rate=frame_rate,
                effect_ranges=effect_ranges,
                output_frame_count=output_frame_count,
                frame_ticks=_even_frame_ticks(metadata, frame_rate),
            )
            finished = not self._cancel_event.is_set()
        finally:
            progress.close(ensure_completed_bar=finished)

    def _ltx_progress(self, frames: int, callback: ProgressCallback | None, *, writer_adds_frame_work: bool):
        from jasna.ltx.progress import Progress

        report = None
        if callback is not None:
            report = lambda fraction, eta, stage: callback(fraction * 100.0, 0.0, eta, 0, 0, stage)
        return Progress(
            frames, disable=self.config.disable_progress, writer_adds_frame_work=writer_adds_frame_work, report=report
        )

    def _frame_writer_adds_work(self, metadata) -> bool:
        """Whether ``_frame_writer`` generates or upscales frames."""
        return (
            self.config.frame_generation != "none"
            or frame_upscale_size(self.config, int(metadata.video_width), int(metadata.video_height)) is not None
        )

    def _run_ltx(self, metadata) -> None:
        from jasna.ltx.tracks import track_max_gap
        from jasna.ltx.inference import Cancelled
        from jasna.ltx.restore import restore_video
        from jasna.ltx.spans import FrameNumbers
        from jasna.ltx.vram_budget import whole_video_large_canvas
        from jasna.ltx.speed import profile_path

        frame_rate = self._resolve_frame_rate(metadata)
        resume_dir = self.resume.directory / "ltx"
        large_canvas = whole_video_large_canvas(
            self.config.ltx_large_canvas, self._free_bytes_before_ltx, resume_dir,
            encoder_bytes=self._encoder_vram_bytes(metadata, smart_fragment=False),
        )
        settings = self._job_settings(
            frozenset({"ltx"}), metadata, ltx_large_canvas=large_canvas, frame_rate=frame_rate
        )
        encoder = self._video_encoder(metadata, frame_rate, settings)
        try:
            restore_video(
                self._decoded_frames(metadata, frame_stride=frame_rate.frame_stride, seek_ts=None, end_pts=None),
                # Opened when compose starts, so frame generation loads after the denoiser is
                # gone and before the free VRAM sets the first decode's budget.
                lambda: self._frame_writer(
                    OfflineFrameWriter(encoder, [time.monotonic()]), metadata, _even_frame_ticks(metadata, frame_rate)
                ),
                detector=self.job_detection_model,
                files=self.ltx_files,
                frame_h=int(metadata.video_height),
                frame_w=int(metadata.video_width),
                stereo=self.stereo,
                batch_size=self.config.batch_size,
                large_canvas=large_canvas,
                window_hop=self.config.ltx_window_hop,
                seed=self.config.ltx_seed,
                device=self.device,
                work_dir=self.config.working_dir or self.output_video.parent,
                speed_profile=profile_path(),
                resume_dir=resume_dir,
                progress=self._ltx_progress(
                    frame_rate.output_frame_count(metadata.num_frames),
                    self.progress_callback,
                    writer_adds_frame_work=self._frame_writer_adds_work(metadata),
                ),
                cancel=self._cancel_event,
                max_gap=track_max_gap(self.config.max_detection_gap),
                min_duration=self.config.min_detection_duration,
                super_res=self.ltx_super_res,
                vr_projector=self.vr_projector,
                frame_numbers=FrameNumbers.of_video(metadata),
                routing=self._ltx_routing(),
                scene_detection=self.config.scene_detection,
                runtime=self._ltx_runtime,
            )
        except Cancelled:
            log.info("LTX restoration cancelled")
        self._log_memory_at_end()

    def ltx_segment_render(self, metadata) -> "LtxRender":
        """How LTX restores segments: the 768 px decision and the decode tiles follow the
        GPU's size and the fragment encoder's share above DCI 4K, never the VRAM free at
        that moment, so a segment renders the same in a job and in a seed preview."""
        from jasna.ltx.tracks import track_max_gap
        from jasna.ltx.restore import LtxRender
        from jasna.ltx.spans import FrameNumbers
        from jasna.ltx.vram_budget import segment_decode_budget, segment_large_canvas
        from jasna.ltx.speed import profile_path

        total_bytes = torch.cuda.get_device_properties(self.device).total_memory
        encoder_bytes = self._encoder_vram_bytes(metadata, smart_fragment=True)
        return LtxRender(
            detector=self.job_detection_model,
            files=self.ltx_files,
            frame_h=int(metadata.video_height),
            frame_w=int(metadata.video_width),
            stereo=self.stereo,
            batch_size=self.config.batch_size,
            large_canvas=segment_large_canvas(
                self.config.ltx_large_canvas, total_bytes, encoder_bytes=encoder_bytes
            ),
            window_hop=self.config.ltx_window_hop,
            budget=segment_decode_budget(total_bytes, encoder_bytes=encoder_bytes),
            budget_name="segment",
            device=self.device,
            speed_profile=profile_path(),
            max_gap=track_max_gap(self.config.max_detection_gap),
            min_duration=self.config.min_detection_duration,
            super_res=self.ltx_super_res,
            vr_projector=self.vr_projector,
            frame_numbers=FrameNumbers.of_video(metadata),
            routing=self._ltx_routing(),
            scene_detection=self.config.scene_detection,
        )

    def _ltx_routing(self) -> "BasicvsrppRouting | None":
        """Small mosaics to BasicVSR++ (``--ltx-auto-split``); the session loaded it for that."""
        from jasna.ltx.restore import BasicvsrppRouting

        if self.config.ltx_auto_split_percent is None:
            return None
        return BasicvsrppRouting(self.config.ltx_auto_split_percent / 100, self.restoration_pipeline.restore_crops)

    def ltx_span(
        self,
        metadata,
        index: KeyframeIndex,
        span: SpliceSpan,
        segments: tuple[SegmentRange, ...],
        open_writer: Callable[[], "FrameWriter"],
    ) -> "LtxSpan":
        """The LTX work of one render span: decoded from its keyframe, one LTX segment per
        effect range with that range's seed."""
        from jasna.ltx.spans import LtxSegment, LtxSpan

        return LtxSpan(
            self._decoded_frames(
                metadata, frame_stride=1, seek_ts=index.seconds_for_pts(span.start_pts), end_pts=span.end_pts
            ),
            tuple(
                LtxSegment(start, end, segment.restoration.ltx_seed)
                for (start, end), segment in zip(span.effect_ranges, segments)
            ),
            open_writer,
        )

    def _decoded_frames(self, metadata, *, frame_stride: int, seek_ts: float | None, end_pts: int | None):
        from jasna.media.frames import video_frames

        return video_frames(
            self.input_video,
            metadata,
            batch_size=self.config.batch_size,
            device=self.device,
            frame_stride=frame_stride,
            decode_backend=self.config.decode_backend,
            deinterlace=self.config.deinterlace,
            seek_ts=seek_ts,
            end_pts=end_pts,
        )

    def _ltx_estimate_seconds(self, metadata, frames: int) -> float:
        """About how long LTX takes on ``frames``, before its scan has planned them."""
        from jasna.ltx.speed import profile_path, segment_estimate_seconds

        return segment_estimate_seconds(
            profile_path(),
            torch.cuda.get_device_name(self.device),
            self.ltx_files.transformer_name,
            frames=frames,
            fps=metadata.mean_fps,
            megapixels=metadata.video_height * metadata.video_width / 1e6,
            window_hop=self.config.ltx_window_hop,
        )

    def _run_ltx_spans(
        self,
        render: "LtxRender",
        metadata,
        index: KeyframeIndex,
        spans: list[tuple[SpliceSpan, tuple[SegmentRange, ...], Callable[[], OfflineFrameWriter]]],
        work_dir: Path,
        progress_callback: ProgressCallback | None,
    ) -> None:
        """Restore the LTX render spans in one batched run, so every model loads once."""
        from jasna.ltx.inference import Cancelled
        from jasna.ltx.restore import restore_spans

        frames = sum(span_frames(span, index, metadata) for span, _, _ in spans)
        try:
            restore_spans(
                [self.ltx_span(metadata, index, span, segments, open_writer) for span, segments, open_writer in spans],
                render,
                work_dir=work_dir,
                resume_dir=self.resume.directory / "ltx",
                progress=self._ltx_progress(frames, progress_callback, writer_adds_frame_work=False),
                cancel=self._cancel_event,
                runtime=self._ltx_runtime,
            )
        except Cancelled:
            log.info("LTX restoration cancelled")
        self._log_memory_at_end()

    def _run_smart(self, metadata) -> None:
        plan = self.splice_plan
        vendor = self._encoder_vendor
        steps = smart_render_steps(
            plan, metadata, job_restoration(self.config.restoration_model_name, self.config.ltx_seed),
            self.config.codec, vendor,
        )
        if steps.full_reencode_ranges is not None:
            if vendor is AcceleratorVendor.CPU:
                log.warning(
                    "%s: the CPU encoder cannot cut ranges out of the video; re-encoding all of it",
                    self.input_video,
                )
            else:
                log.warning(
                    "%s uses %d consecutive B-frames; %s H.264 smart rendering supports "
                    "at most %d, falling back to a full re-encode",
                    self.input_video,
                    plan.index.max_b_frames,
                    vendor.value,
                    H264_SMART_MAX_B_FRAMES[vendor],
                )
            self._run_full(metadata, effect_ranges=steps.full_reencode_ranges)
            return
        frame_rate = self._resolve_frame_rate(metadata)
        run_smart_render(
            plan,
            steps,
            metadata,
            config=self.config,
            device=self.device,
            input_video=self.input_video,
            output_video=self.output_video,
            lut=self._lut(),
            checkpoint=self.resume.directory,
            cancel=self._cancel_event,
            progress_callback=self.progress_callback,
            job_settings=lambda models, ltx_large_canvas: self._job_settings(
                models, metadata, ltx_large_canvas=ltx_large_canvas, frame_rate=frame_rate
            ),
            decoded_frames=self._decoded_frames,
            # A span sits between copied ones, which keep the source's timestamps.
            restore_span=partial(self._run_pass, metadata=metadata, frame_rate=frame_rate, frame_ticks=None),
            ltx_segment_render=self.ltx_segment_render,
            ltx_estimate_seconds=self._ltx_estimate_seconds,
            restore_ltx_spans=self._run_ltx_spans,
        )

    def run(self) -> None:
        """Run the job and log the whole GPU's peak used memory while it ran: unlike the models'
        own peaks it counts CUDA/HIP contexts, allocator caches, native allocations and other
        programs on that GPU, so it tells whether the settings fit on a card."""
        startup_timing.log_first_job()
        _log_memory_at_job_start(self.device)
        gpu_memory = PeakSampler(lambda: device_used_bytes(self.device), GPU_MEMORY_SAMPLE_SECONDS)
        gpu_memory.start()
        try:
            self._run_job()
        finally:
            _log_peak_gpu_memory(gpu_memory)

    def _run_job(self) -> None:
        try:
            self._open_ltx_runtime()
            self._run_restorations()
        finally:
            runtime, self._ltx_runtime = self._ltx_runtime, None
            if runtime is not None:
                if self.completed and self._keeps_ltx_worker is not None and self._keeps_ltx_worker():
                    self._session.ltx_worker = runtime.leave_worker()
                else:
                    runtime.close()

    def _open_ltx_runtime(self) -> None:
        """The LTX models of a job with LTX work. Their worker starts now, beside the job's setup
        and scan, when ``worker_starts_with_job`` says so; the VRAM free before that start
        decides a whole video's 768 px canvas. The idle worker the session's previous job left
        stands in for that start; a job that would not start its worker now, or whose reading the
        idle worker could change (``_idle_ltx_worker_may_stay``), stops it first and runs as
        without one."""
        from jasna.ltx.inference import ModelRuntime, worker_starts_with_job

        models = job_models(self.config.restoration_model_name, self.segments)
        if "ltx" not in models:
            self._session.stop_ltx_worker()
            return
        self._ltx_runtime = ModelRuntime(self.ltx_files, self.device, self._cancel_event)
        starts_with_job = worker_starts_with_job(
            models, protected=self._ltx_runtime.protected, resuming=saved_ltx_work(self.config, self._checkpoint_output)
        )
        free_bytes = device_free_bytes(self.device)
        if self._session.ltx_worker is not None and not (
            starts_with_job and self._idle_ltx_worker_may_stay(free_bytes)
        ):
            self._session.stop_ltx_worker()
            free_bytes = device_free_bytes(self.device)
        self._free_bytes_before_ltx = free_bytes
        worker = self._session.take_ltx_worker()
        if worker is not None:
            self._ltx_runtime.adopt_worker(worker)
        if starts_with_job:
            self._ltx_runtime.start_ahead()

    def _idle_ltx_worker_may_stay(self, free_beside_it: int) -> bool:
        """``idle_worker_may_stay`` for this job: only a whole video's 768 px decision reads
        the free VRAM, less the video encoder's share as ``_run_ltx`` takes it off."""
        from jasna.ltx.vram_budget import idle_worker_may_stay

        if self.segments or not self.config.ltx_large_canvas:
            return True
        encoder_bytes = self._encoder_vram_bytes(self._restoration_metadata(), smart_fragment=False)
        return idle_worker_may_stay(True, free_beside_it - encoder_bytes)

    def _restoration_metadata(self) -> VideoMetadata:
        if self._source_metadata is None:
            self._source_metadata = restoration_metadata(str(self.input_video), self.config.deinterlace)
        return self._source_metadata

    def _run_restorations(self) -> None:
        metadata = self._restoration_metadata()
        if self.config.restoration_model_name == "none" and not changes_whole_video(self.config, metadata):
            raise UnsupportedVideoError(nothing_to_do(self.config, metadata))
        self.prepare(metadata)
        output = self._encoder_metadata(metadata)
        require_encodable_size(self._encoder_vendor, self.config.codec, output.video_width, output.video_height)
        if self._video_pipe is None:
            require_output_file_type(self._encoder_vendor, self.config.codec, self.output_video)
        else:
            require_constant_frame_rate(metadata)
        self._prepare_upscale(metadata)
        if (
            self.segments or self.config.restoration_model_name == "ltx"
            or (resume_directory(self.config, self._checkpoint_output) / "render").exists()
        ):
            self.resume = ResumeJob(self.config, self.input_video, self._checkpoint_output, metadata, self.splice_plan)
            self.resume.prepare()
        if self.segments:
            self._run_smart(metadata)
        elif self.config.restoration_model_name == "ltx":
            self._run_ltx(metadata)
        elif self.config.restoration_model_name == "none":
            self._run_full(metadata, effect_ranges=())
        else:
            self._run_full(metadata)
        if self._video_pipe is not None and self._video_pipe.closed:
            raise VideoPipeClosedError("The program reading the video from stdout closed it before the end")
        if self._output_encoder is not None and not self._cancel_event.is_set():
            self._check_frames_written()
        self.completed = not self._cancel_event.is_set()
        if self.completed and self.resume is not None:
            self.resume.finish()
