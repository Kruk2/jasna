# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""GUI adapter around the shared composition root (``jasna.session_factory``).

Maps ``AppSettings`` to the core ``SessionConfig`` (the only place a
GUI-settings-to-internal-value mapping may live) and builds the heavy video
restoration session for both the background job Processor and the
segment-editor restoration preview, plus the still-image session.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Hashable, Mapping

from jasna.gui.models import AppSettings
from jasna.gui.queues import CommandWorker
from jasna.session_config import OptionProblem, SessionConfig, option_problems
from jasna.session_factory import ImageSession, RestorationSession

if TYPE_CHECKING:
    import torch

    from jasna.media.probe import VideoMetadata
    from jasna.pipeline import Pipeline
    from jasna.segments import SegmentRange


def video_session_key(settings: AppSettings) -> tuple:
    return (settings.detection_model, settings.detection_score_threshold) + restorer_session_key(settings)


def restorer_session_key(settings: AppSettings) -> tuple:
    """The settings the restoration session is built from, without the detector, which
    ``RestorationSession.detection_model_for`` swaps by itself."""
    key = (
        settings.fp16_mode,
        settings.max_clip_size,
        settings.compile_basicvsrpp,
        settings.denoise_strength,
        settings.secondary_restoration,
        settings.restoration_model,
        settings.ltx_model,
        settings.ltx_fast,
        settings.ltx_previous_models,
        settings.ltx_vae_encoder,
        settings.ltx_vae_decoder,
        settings.ltx_trial,
    )
    if settings.secondary_restoration == "tvai":
        key += (
            settings.tvai_ffmpeg_path,
            settings.tvai_model,
            settings.tvai_scale,
            settings.tvai_workers,
            settings.tvai_args,
            settings.tvai_denoise,
        )
    elif settings.secondary_restoration == "rtx-super-res":
        key += (
            settings.rtx_scale,
            settings.rtx_quality,
            settings.rtx_denoise,
            settings.rtx_deblur,
        )
    return key


def next_video_keeps_ltx_worker(settings: AppSettings, next_settings: AppSettings) -> bool:
    """Whether the LTX worker of a video that finished with ``settings`` stays running for the
    next queued video: only when that one restores with LTX in the same restoration session,
    so the worker never idles beside other work."""
    return next_settings.restoration_model == "ltx" and (
        restorer_session_key(next_settings) == restorer_session_key(settings)
    )


GUI_DEVICE = "cuda:0"

SETTINGS_LEFT_OUT = frozenset({"secondary_restoration", "denoise_strength", "tvai_denoise", "fmp4"})
"""Settings (as ``SessionConfig`` fields) a job runs without when it cannot use them, where
other mistakes stop Start. The panel hides the rows of the first three for a restoration model
that does not use them and keeps their values; Playable While Processing is one switch for a
queue of whole videos and videos with ranges."""


def job_option_problems(settings: AppSettings, *, has_ranges: bool) -> list[OptionProblem]:
    return option_problems(
        restoration_model=settings.restoration_model,
        routing=settings.ltx_auto_split,
        secondary_restoration=settings.secondary_restoration,
        denoise_strength=settings.denoise_strength,
        tvai_denoise=settings.tvai_denoise,
        upscale_model=settings.upscale_model,
        frame_generation=settings.frame_generation,
        fmp4=settings.fmp4,
        retarget_high_fps=settings.retarget_high_fps,
        has_ranges=has_ranges,
        streaming=False,
    )


def settings_left_out(settings: AppSettings) -> frozenset[str]:
    """The ``SETTINGS_LEFT_OUT`` the job's restoration model cannot use."""
    return SETTINGS_LEFT_OUT & {problem.option for problem in job_option_problems(settings, has_ranges=False)}


def video_session_config(
    settings: AppSettings,
    *,
    codec: str,
    encoder_vendor: str,
    encoder_settings: Mapping[str, object],
) -> SessionConfig:
    from jasna.engine_paths import default_restoration_model_path
    from jasna.ltx.windows import window_hop
    from jasna.mosaic.detection_registry import (
        coerce_detection_model_name,
        default_detection_batch_size,
        require_detection_model_weights,
    )

    det_name = coerce_detection_model_name(str(settings.detection_model))
    restores = settings.restoration_model != "none"
    left_out = settings_left_out(settings)
    return SessionConfig(
        device=GUI_DEVICE,
        fp16=bool(settings.fp16_mode),
        batch_size=default_detection_batch_size(GUI_DEVICE),
        detection_model_name=det_name,
        detection_model_path=require_detection_model_weights(det_name),
        detection_score_threshold=float(settings.detection_score_threshold),
        max_detection_gap=int(settings.max_detection_gap),
        min_detection_duration=int(settings.min_detection_duration),
        scene_detection=bool(settings.scene_detection),
        auto_segments=bool(settings.auto_segments) and restores,
        restoration_model_name=settings.restoration_model,
        restoration_model_path=default_restoration_model_path(settings.restoration_model) if restores else None,
        ltx_large_canvas=bool(settings.ltx_large_canvas),
        ltx_window_hop=window_hop(int(settings.ltx_overlap)),
        ltx_seed=int(settings.ltx_seed),
        ltx_fast=bool(settings.ltx_fast),
        ltx_model=settings.ltx_model,
        ltx_previous_models=bool(settings.ltx_previous_models),
        ltx_vae_encoder=settings.ltx_vae_encoder,
        ltx_vae_decoder=settings.ltx_vae_decoder,
        ltx_trial=bool(settings.ltx_trial),
        ltx_auto_split_percent=float(settings.ltx_auto_split_percent) if settings.ltx_auto_split else None,
        compile_basicvsrpp=bool(settings.compile_basicvsrpp),
        max_clip_size=int(settings.max_clip_size),
        temporal_overlap=int(settings.temporal_overlap),
        denoise_strength="none" if "denoise_strength" in left_out else settings.denoise_strength,
        secondary_restoration="none" if "secondary_restoration" in left_out else settings.secondary_restoration,
        tvai_ffmpeg_path=settings.tvai_ffmpeg_path,
        tvai_model=settings.tvai_model,
        tvai_scale=int(settings.tvai_scale),
        tvai_args=settings.tvai_args,
        tvai_workers=int(settings.tvai_workers),
        tvai_denoise=bool(settings.tvai_denoise) and "tvai_denoise" not in left_out,
        decode_backend=settings.decode_backend,
        deinterlace=settings.deinterlace,
        rtx_scale=int(settings.rtx_scale),
        rtx_quality=settings.rtx_quality.lower(),
        rtx_denoise=settings.rtx_denoise.lower(),
        rtx_deblur=settings.rtx_deblur.lower(),
        vr_mode=settings.vr_mode,
        vr_projection=settings.vr_projection,
        codec=codec,
        encoder_vendor=encoder_vendor,
        encoder_settings=dict(encoder_settings),
        split_encode=bool(settings.split_encode),
        lut_path=(settings.lut_path or "").strip() or None,
        sharpen_strength=float(settings.sharpen_strength),
        retarget_high_fps=settings.retarget_high_fps,
        frame_generation=settings.frame_generation,
        upscale_model=settings.upscale_model,
        upscale_height=int(settings.upscale_height),
        upscale_strength=float(settings.upscale_strength),
        upscale_rtx_quality=settings.upscale_rtx_quality,
        upscale_rtx_denoise=settings.upscale_rtx_denoise,
        upscale_rtx_deblur=settings.upscale_rtx_deblur,
        upscale_dlss5_preset=settings.upscale_dlss5_preset,
        upscale_dlss5_style=settings.upscale_dlss5_style,
        upscale_dlss5_intensity=float(settings.upscale_dlss5_intensity),
        fmp4=bool(settings.fmp4),
        disable_progress=True,
        working_dir=Path(settings.working_directory) if settings.working_directory else None,
    )


def build_video_session(
    settings: AppSettings,
    *,
    log: Callable[[str], None],
) -> RestorationSession:
    from jasna.session_factory import build_restoration_session

    return build_restoration_session(_unencoded_config(settings), log_callback=log)


def _unencoded_config(settings: AppSettings) -> SessionConfig:
    """The config of the restoration session and of previews, which write no video. The encoder
    is still the job's: above 4K its VRAM shapes the LTX canvas the preview shows."""
    from jasna.media.video_encoder import resolve_encoder_vendor

    encoder_vendor = resolve_encoder_vendor(settings.video_encoder, GUI_DEVICE, settings.codec)
    return video_session_config(settings, codec=settings.codec, encoder_vendor=encoder_vendor, encoder_settings={})


def build_preview_pipeline(
    settings: AppSettings,
    session: RestorationSession,
    path: Path,
    metadata: "VideoMetadata",
    *,
    segments: "tuple[SegmentRange, ...]" = (),
) -> "Pipeline":
    """A ``Pipeline`` over the video at ``path`` for a preview pass (it never writes the output)."""
    from jasna.session_factory import build_pipeline

    pipeline = build_pipeline(_unencoded_config(settings), session, path, path, segments=segments)
    pipeline.prepare(metadata)
    return pipeline


def image_session_key(settings: AppSettings) -> tuple:
    return settings.detection_model, settings.detection_score_threshold, settings.fp16_mode


def build_image_session(
    settings: AppSettings,
    *,
    log: Callable[[str], None] | None,
) -> ImageSession:
    """Load the mosaic detector and SD 1.5 inpaint restorer used for still images."""
    import torch

    from jasna.engine_paths import SD15_DIR
    from jasna.locales import t
    from jasna.mosaic.detection_registry import default_detection_batch_size, resolve_detection_model
    from jasna.restorer.sd15_download import bundle_present
    from jasna.session_factory import build_image_session as build_session

    if not bundle_present(SD15_DIR):
        raise FileNotFoundError(t("interactive_model_missing"))
    detection_model_name, detection_model_path, _ = resolve_detection_model(
        str(settings.detection_model), "", None
    )
    device = torch.device(GUI_DEVICE)
    return build_session(
        detection_model_name,
        detection_model_path,
        device=device,
        batch_size=default_detection_batch_size(device),
        fp16=settings.fp16_mode,
        score_threshold=settings.detection_score_threshold,
        log_callback=log,
    )


def release_session_memory(device: "torch.device | str") -> None:
    import gc
    import torch
    from jasna.accelerator import empty_cache, ipc_collect, synchronize

    for _ in range(3):
        gc.collect()
    if torch.cuda.is_available():
        synchronize(device)
        empty_cache(device)
        ipc_collect(device)


class SessionCache:
    """One thread's video (or still-image) session, rebuilt when ``key(settings)`` changes.

    Not thread-safe: each worker owns its cache and calls it from its own thread.
    ``on_close`` drops what still holds the old session (a pipeline, an LTX runtime)
    before it is closed and its GPU memory released.
    """

    def __init__(
        self,
        *,
        key: Callable[[AppSettings], Hashable] = video_session_key,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._key_of = key
        self._on_close = on_close
        self._key: Hashable = None
        self.session: RestorationSession | ImageSession | None = None

    def get(self, settings: AppSettings, build: Callable[[], RestorationSession | ImageSession]):
        key = self._key_of(settings)
        if self.session is None or key != self._key:
            self.close()
            self.session = build()
            self._key = key
        return self.session

    def close(self) -> None:
        session = self.session
        if session is None:
            return
        if self._on_close is not None:
            self._on_close()
        self.session = None
        self._key = None
        try:
            session.close()
        finally:
            release_session_memory(session.device)


class PreviewPipelineWorker(CommandWorker):
    """A ``CommandWorker`` that runs each command (with a ``settings`` field) over a preview
    pipeline of one video. The session is cached per ``video_session_key`` and the pipeline
    rebuilt when the command's settings change; a command superseded while they load is skipped."""

    def __init__(
        self, path: Path, metadata: "VideoMetadata", *, thread_name: str, on_stopped: Callable[[], None]
    ) -> None:
        super().__init__(thread_name)
        self.path = path
        self.metadata = metadata
        self._on_stopped = on_stopped
        self._pipeline = None
        self._pipeline_settings: AppSettings | None = None
        self._sessions = SessionCache(on_close=self._drop_pipeline)

    def _drop_pipeline(self) -> None:
        self._pipeline = None

    def _load_session(self, command) -> RestorationSession:
        raise NotImplementedError

    def _build_pipeline(self, command, session: RestorationSession) -> "Pipeline":
        return build_preview_pipeline(command.settings, session, self.path, self.metadata)

    def _run_command(self, command, pipeline: "Pipeline", session: RestorationSession) -> None:
        raise NotImplementedError

    def _report_failure(self, command, exc: Exception) -> None:
        raise NotImplementedError

    def _run(self) -> None:
        try:
            while (command := self._next_command()) is not None:
                try:
                    session = self._sessions.get(command.settings, lambda: self._load_session(command))
                    if self._pipeline is None or command.settings != self._pipeline_settings:
                        self._pipeline = self._build_pipeline(command, session)
                        self._pipeline_settings = command.settings
                    if self._superseded():
                        continue
                    self._run_command(command, self._pipeline, session)
                except Exception as exc:
                    if not self._superseded():
                        self._report_failure(command, exc)
        finally:
            self._sessions.close()
            self._on_stopped()
