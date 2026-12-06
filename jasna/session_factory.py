"""Shared composition root for the video restoration pipeline.

Builds the heavy restoration session (engine compilation, primary and
secondary restorers, and a detector cached across videos) and per-video
``Pipeline`` instances from one ``SessionConfig``. Consumed by both the CLI (``jasna.main``) and the GUI
(``jasna.gui.video_session`` / ``jasna.gui.processor``).

All heavy imports (torch, restorers, pipeline) stay inside the functions.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, get_args

from jasna.session_config import (
    RestorationModelName,
    SecondaryRestorationName,
    SessionConfig,
    UpscaleModelName,
)

if TYPE_CHECKING:
    import torch

    from jasna.accelerator import AcceleratorVendor
    from jasna.engine_compiler import EngineCompilationRequest

    from jasna.ltx.model_files import LtxModelFiles
    from jasna.ltx.super_res import LtxSuperRes
    from jasna.media.probe import VideoMetadata
    from jasna.media.splice import KeyframeIndex, SplicePlan
    from jasna.mosaic.rfdetr import RfDetrMosaicDetectionModel
    from jasna.mosaic.yolo import YoloMosaicDetectionModel
    from jasna.mosaic_scan import MosaicSamples
    from jasna.pipeline import Pipeline
    from jasna.restorer.restoration_pipeline import RestorationPipeline
    from jasna.restorer.sd15_inpaint_restorer import Sd15InpaintRestorer
    from jasna.segments import SegmentRange
    from jasna.upscale import FrameUpscaler, Size

    DetectionModel = RfDetrMosaicDetectionModel | YoloMosaicDetectionModel


logger = logging.getLogger(__name__)


@dataclass
class RestorationSession:
    device: "torch.device"
    restoration_pipeline: "RestorationPipeline | None"
    log_callback: Callable[[str], None] | None
    ltx_files: "LtxModelFiles | None" = None
    ltx_super_res: "LtxSuperRes | None" = None
    ltx_worker: "object | None" = None
    """The idle LTX worker a finished job left for the next one (``ModelRuntime.leave_worker``)."""
    _detection_key: tuple | None = None
    _detection_model: "DetectionModel | None" = None

    def detection_model_for(self, config: SessionConfig) -> "DetectionModel | None":
        """The detector for ``config``, its engine compiled when missing, reused across videos
        until its settings change; None for restoration model "none", which finds no mosaics."""
        if config.restoration_model_name == "none":
            return None
        key = (
            config.detection_model_name,
            config.detection_model_path,
            config.detection_score_threshold,
            config.batch_size,
            config.fp16,
        )
        if key != self._detection_key:
            if self._detection_model is not None:
                self._detection_model.close()
                self._detection_model, self._detection_key = None, None
            self._detection_model = build_compiled_detection_model(
                config.detection_model_name,
                config.detection_model_path,
                device=self.device,
                batch_size=config.batch_size,
                fp16=config.fp16,
                score_threshold=config.detection_score_threshold,
                log_callback=self.log_callback,
            )
            self._detection_key = key
        return self._detection_model

    def take_ltx_worker(self):
        """The idle LTX worker left for this job, if it is still running."""
        worker, self.ltx_worker = self.ltx_worker, None
        if worker is not None and not worker.running():
            logger.warning("The LTX worker kept from the previous video has stopped; starting a new one")
            worker.close()
            return None
        return worker

    def stop_ltx_worker(self) -> None:
        worker, self.ltx_worker = self.ltx_worker, None
        if worker is not None:
            worker.close()

    def close(self) -> None:
        self.stop_ltx_worker()
        if self._detection_model is not None:
            self._detection_model.close()
            self._detection_model = None
        if self.ltx_super_res is not None:
            self.ltx_super_res.close()
            self.ltx_super_res = None
        if self.restoration_pipeline is not None:
            self.restoration_pipeline.restorer.close()
            if self.restoration_pipeline.secondary_restorer is not None:
                self.restoration_pipeline.secondary_restorer.close()


def _detection_engine_request(
    device: str, detection_model_name: str, detection_model_path: Path, batch_size: int, fp16: bool
) -> "EngineCompilationRequest":
    from jasna.engine_compiler import EngineCompilationRequest

    return EngineCompilationRequest(
        device=device,
        fp16=fp16,
        detection=True,
        detection_model_name=detection_model_name,
        detection_model_path=str(detection_model_path),
        detection_batch_size=batch_size,
    )


def build_compiled_detection_model(
    detection_model_name: str,
    detection_model_path: Path,
    *,
    device: "torch.device",
    batch_size: int,
    fp16: bool,
    score_threshold: float,
    log_callback: Callable[[str], None] | None,
) -> "DetectionModel":
    """Compile the detector's TensorRT engine if it is missing, then load the detector."""
    from jasna.engine_compiler import ensure_engines_compiled
    from jasna.mosaic.detection_registry import build_detection_model

    ensure_engines_compiled(
        _detection_engine_request(str(device), detection_model_name, detection_model_path, batch_size, fp16),
        log_callback=log_callback,
    )
    return build_detection_model(
        detection_model_name,
        detection_model_path,
        batch_size=batch_size,
        device=device,
        score_threshold=score_threshold,
        fp16=fp16,
    )


@dataclass
class ImageSession:
    """The mosaic detector and SD 1.5 inpaint restorer that restore still images."""

    detector: "DetectionModel"
    restorer: "Sd15InpaintRestorer"
    device: "torch.device"
    fp16: bool

    def close(self) -> None:
        self.detector.close()
        self.restorer.close()


def build_image_session(
    detection_model_name: str,
    detection_model_path: Path,
    *,
    device: "torch.device",
    batch_size: int,
    fp16: bool,
    score_threshold: float,
    log_callback: Callable[[str], None] | None,
) -> ImageSession:
    from jasna.engine_paths import SD15_DIR
    from jasna.restorer.sd15_inpaint_restorer import Sd15InpaintRestorer

    detector = build_compiled_detection_model(
        detection_model_name,
        detection_model_path,
        device=device,
        batch_size=batch_size,
        fp16=fp16,
        score_threshold=score_threshold,
        log_callback=log_callback,
    )
    return ImageSession(detector, Sd15InpaintRestorer(SD15_DIR, device, fp16), device, fp16)


def _build_secondary_restorer(config: SessionConfig, device: "torch.device"):
    if config.secondary_restoration == "none":
        return None
    if config.secondary_restoration == "tvai":
        from jasna.restorer.tvai_secondary_restorer import TvaiSecondaryRestorer

        tvai_args = f"model={config.tvai_model}:scale={config.tvai_scale}:{config.tvai_args}"
        return TvaiSecondaryRestorer(
            ffmpeg_path=config.tvai_ffmpeg_path,
            tvai_args=tvai_args,
            tvai_denoise=bool(config.tvai_denoise),
            scale=int(config.tvai_scale),
            num_workers=int(config.tvai_workers),
        )
    if config.secondary_restoration == "unet-4x":
        from jasna.restorer.unet4x_secondary_restorer import Unet4xSecondaryRestorer

        return Unet4xSecondaryRestorer(device=device, fp16=bool(config.fp16))
    if config.secondary_restoration == "rtx-super-res":
        from jasna.restorer.rtx_superres_secondary_restorer import RtxSuperresSecondaryRestorer

        return RtxSuperresSecondaryRestorer(
            device=device,
            scale=int(config.rtx_scale),
            quality=config.rtx_quality,
            denoise=config.rtx_denoise,
            deblur=config.rtx_deblur,
        )
    raise ValueError(f"Unsupported secondary restoration: {config.secondary_restoration}")


def frame_upscale_size(config: SessionConfig, width: int, height: int) -> "Size | None":
    """The size offline exports of a ``width`` x ``height`` video are upscaled to, or ``None``."""
    from jasna.upscale import upscaled_size

    if config.upscale_model == "none":
        return None
    return upscaled_size(width, height, config.upscale_height)


NOTHING_TO_DO = (
    "Nothing to do: turn on Frame Generation, Upscale, LUT, Sharpen, Deinterlace (for interlaced video) "
    "or Reduce 60 FPS to 30 FPS"
)


def nothing_to_do(config: SessionConfig, metadata: "VideoMetadata") -> str:
    """Why a job without a restoration model that does not change the video of ``metadata`` stops."""
    if config.upscale_model != "none":
        return f"Nothing to do: the video is already {int(metadata.video_height)} px tall, so there is nothing to upscale"
    return NOTHING_TO_DO


def changes_whole_video(config: SessionConfig, metadata: "VideoMetadata") -> bool:
    """Whether the job changes the video of ``metadata`` beyond restoring mosaics: frame
    generation, an upscale, a LUT, sharpening, deinterlacing or a frame-rate retarget."""
    return (
        config.frame_generation != "none"
        or frame_upscale_size(config, int(metadata.video_width), int(metadata.video_height)) is not None
        or config.lut_path is not None
        or config.sharpen_strength > 0
        or config.deinterlace_for(metadata) != "off"
        or config.frame_rate(metadata, keeps_source_rate=False).active
    )


def ensure_frame_upscale_engines(
    config: SessionConfig,
    source_size: "Size",
    output_size: "Size",
    *,
    log_callback: Callable[[str], None] | None,
) -> None:
    """Compile the TensorRT engines a network upscaler needs for this source size (NVIDIA)."""
    from jasna.engine_compiler import ensure_engines_compiled

    request = _frame_upscale_engine_request(config, source_size, output_size)
    if request is not None:
        ensure_engines_compiled(request, log_callback=log_callback)


def _frame_upscale_engine_request(
    config: SessionConfig, source_size: "Size", output_size: "Size"
) -> "EngineCompilationRequest | None":
    from jasna.engine_compiler import EngineCompilationRequest
    from jasna.upscale.network import UPSCALE_NETWORKS, network_input_sizes

    network = UPSCALE_NETWORKS.get(config.upscale_model)
    if network is None:
        return None
    return EngineCompilationRequest(
        device=config.device,
        fp16=bool(config.fp16),
        upscale_model=config.upscale_model,
        upscale_input_sizes=list(network_input_sizes(network, source_size, output_size)),
    )


def engine_requests(
    config: SessionConfig, models: frozenset[RestorationModelName], source_size: "Size | None"
) -> tuple["EngineCompilationRequest", ...]:
    """The TensorRT engine requests of a job that runs ``models`` (``job_models``) on a video of
    ``source_size``; None (an image) needs no frame upscaler engines."""
    requests = []
    if config.restoration_model_name != "none":
        requests.append(_detection_engine_request(
            config.device, config.detection_model_name, config.detection_model_path, int(config.batch_size),
            bool(config.fp16),
        ))
    if _runs_basicvsrpp(config, models):
        requests.append(_basicvsrpp_engine_request(config, config.device))
    upscale_size = None if source_size is None else frame_upscale_size(config, *source_size)
    if upscale_size is not None:
        requests.append(_frame_upscale_engine_request(config, source_size, upscale_size))
    return tuple(request for request in requests if request is not None)


def build_frame_upscaler(
    config: SessionConfig, device: "torch.device", source_size: "Size", output_size: "Size"
) -> "FrameUpscaler":
    if config.upscale_model == "dlss5":
        from jasna.upscale.dlss5 import Dlss5FrameUpscaler, dlss5_runtime_dir

        return Dlss5FrameUpscaler(
            device,
            source_size=source_size,
            output_size=output_size,
            preset=config.upscale_dlss5_preset,
            style=config.upscale_dlss5_style,
            intensity=config.upscale_dlss5_intensity,
            strength=config.upscale_strength,
            runtime_dir=dlss5_runtime_dir(),
        )
    if config.upscale_model == "rtx-super-res":
        from jasna.upscale.rtx import RtxFrameUpscaler

        return RtxFrameUpscaler(
            device,
            source_size=source_size,
            output_size=output_size,
            quality=config.upscale_rtx_quality,
            denoise=config.upscale_rtx_denoise,
            deblur=config.upscale_rtx_deblur,
            strength=config.upscale_strength,
        )
    from jasna.upscale.network import UPSCALE_NETWORKS, NetworkFrameUpscaler

    if config.upscale_model in UPSCALE_NETWORKS:
        return NetworkFrameUpscaler(
            UPSCALE_NETWORKS[config.upscale_model],
            device,
            source_size=source_size,
            output_size=output_size,
            fp16=bool(config.fp16),
            strength=config.upscale_strength,
        )
    raise ValueError(f"Unsupported upscale model: {config.upscale_model}")


def secondary_restorations_for(vendor: "AcceleratorVendor") -> tuple[SecondaryRestorationName, ...]:
    """The secondary restorers a GPU of ``vendor`` can run."""
    from jasna.accelerator import AcceleratorVendor

    if vendor is AcceleratorVendor.NVIDIA:
        return get_args(SecondaryRestorationName)
    if vendor is AcceleratorVendor.AMD:
        return ("none", "unet-4x")
    return ("none",)


def upscale_models_for(vendor: "AcceleratorVendor", platform: str) -> tuple[UpscaleModelName, ...]:
    """The whole-video upscalers a GPU of ``vendor`` can run on ``platform``: the AI networks on
    NVIDIA and AMD, RTX Super Res only on NVIDIA, DLSS 5 only on NVIDIA under Windows."""
    from jasna.accelerator import AcceleratorVendor

    if vendor is AcceleratorVendor.NVIDIA:
        return ("none", "span", "realplksr", "rtx-super-res", *(("dlss5",) if platform == "win32" else ()))
    if vendor is AcceleratorVendor.AMD:
        return ("none", "span", "realplksr")
    return ("none",)


def secondary_restoration_unavailable_reason(vendor: "AcceleratorVendor", name: SecondaryRestorationName) -> str | None:
    """Why a GPU of ``vendor`` cannot run the secondary restorer ``name``, or None when it can."""
    from jasna.accelerator import AcceleratorVendor

    if name in secondary_restorations_for(vendor):
        return None
    if vendor is AcceleratorVendor.AMD:
        return f"Secondary restoration '{name}' is not available in the AMD build yet"
    return f"Secondary restoration '{name}' needs a GPU"


def upscale_model_unavailable_reason(device: "torch.device", name: UpscaleModelName) -> str | None:
    """Why the GPU ``device`` cannot run the whole-video upscaler ``name`` on this system, or
    None when it can."""
    from jasna.accelerator import AcceleratorVendor, vendor_for_device

    if name == "dlss5":
        from jasna.upscale.dlss5 import dlss5_runtime_dir, dlss5_unavailable_reason

        return dlss5_unavailable_reason(device, dlss5_runtime_dir())
    vendor = vendor_for_device(device)
    if name in upscale_models_for(vendor, sys.platform):
        return None
    return "Upscaling needs a GPU" if vendor is AcceleratorVendor.CPU else UPSCALE_RTX_NEEDS_NVIDIA


def capability_problems(config: SessionConfig) -> list[str]:
    """Why this PC cannot run a job with ``config``: what its options need that the GPU
    ``config.device`` or the system lacks."""
    import torch

    from jasna.accelerator import supports_frame_generation, vendor_for_device

    device = torch.device(config.device)
    reasons = (
        FRAME_GENERATION_NEEDS_RTX_40
        if config.frame_generation != "none" and not supports_frame_generation(device) else None,
        secondary_restoration_unavailable_reason(vendor_for_device(device), config.secondary_restoration),
        upscale_model_unavailable_reason(device, config.upscale_model),
    )
    return [reason for reason in reasons if reason is not None]


def require_runnable(config: SessionConfig, *, has_ranges: bool, streaming: bool) -> None:
    """The last check before a job runs. The CLI and the GUI report these mistakes in their own
    words before they start a job, so a raise here is a job that skipped them."""
    problems = [problem.message for problem in config.option_problems(has_ranges=has_ranges, streaming=streaming)]
    problems += capability_problems(config)
    if problems:
        raise ValueError(problems[0])


def build_restoration_session(
    config: SessionConfig,
    *,
    log_callback: Callable[[str], None] | None,
) -> RestorationSession:
    """Load the models of ``config``. Whether its options can run is each job's
    ``require_runnable``: a session is reused by jobs with other options."""
    import torch

    from jasna.accelerator import is_amd_device, log_amd_backend

    device = torch.device(config.device)
    if is_amd_device(device):
        log_amd_backend(device)
    session = RestorationSession(device=device, restoration_pipeline=None, log_callback=log_callback)
    provide_restoration_models(
        config, session, frozenset({config.restoration_model_name}), log_callback=log_callback
    )
    return session


def provide_restoration_models(
    config: SessionConfig,
    session: RestorationSession,
    models: frozenset[RestorationModelName],
    *,
    log_callback: Callable[[str], None] | None,
) -> None:
    """Load each of ``models`` the session does not hold yet; LTX with ``ltx_auto_split_percent``
    also needs BasicVSR++ for the small mosaics."""
    if _runs_basicvsrpp(config, models) and session.restoration_pipeline is None:
        session.restoration_pipeline = _build_basicvsrpp_pipeline(config, session.device, log_callback=log_callback)
    if "ltx" in models and session.ltx_files is None:
        session.ltx_files = _ltx_model_files(config, session.device)
    if "ltx" in models and config.secondary_restoration == "rtx-super-res" and session.ltx_super_res is None:
        from jasna.ltx.super_res import LtxSuperRes

        session.ltx_super_res = LtxSuperRes(
            device=session.device, quality=config.rtx_quality, denoise=config.rtx_denoise, deblur=config.rtx_deblur
        )


def _runs_basicvsrpp(config: SessionConfig, models: frozenset[RestorationModelName]) -> bool:
    return "basicvsrpp" in models or ("ltx" in models and config.ltx_auto_split_percent is not None)


def _basicvsrpp_engine_request(config: SessionConfig, device: str) -> "EngineCompilationRequest":
    from jasna.engine_compiler import EngineCompilationRequest

    return EngineCompilationRequest(
        device=device,
        fp16=bool(config.fp16),
        basicvsrpp=config.compile_basicvsrpp,
        basicvsrpp_model_path=str(config.model_path("basicvsrpp")),
        detection=True,
        detection_model_name=config.detection_model_name,
        detection_model_path=str(config.detection_model_path),
        detection_batch_size=int(config.batch_size),
        unet4x=(config.secondary_restoration == "unet-4x"),
    )


def _build_basicvsrpp_pipeline(
    config: SessionConfig, device: "torch.device", *, log_callback: Callable[[str], None] | None
) -> "RestorationPipeline":
    from jasna.engine_compiler import ensure_engines_compiled
    from jasna.restorer.basicvsrpp_mosaic_restorer import BasicvsrppMosaicRestorer
    from jasna.restorer.denoise import DenoiseStrength
    from jasna.restorer.restoration_pipeline import RestorationPipeline

    model_path = config.model_path("basicvsrpp")
    compile_result = ensure_engines_compiled(_basicvsrpp_engine_request(config, str(device)), log_callback=log_callback)
    return RestorationPipeline(
        restorer=BasicvsrppMosaicRestorer(
            checkpoint_path=str(model_path),
            device=device,
            max_clip_size=int(config.max_clip_size),
            use_tensorrt=compile_result.use_basicvsrpp_tensorrt,
            fp16=bool(config.fp16),
        ),
        secondary_restorer=_build_secondary_restorer(config, device),
        denoise_strength=DenoiseStrength(config.denoise_strength),
    )


def ltx_unavailable_reason(device: "torch.device | str", *, fast: bool) -> str | None:
    """Why the GPU ``device`` cannot run LTX (its ``fast`` model when asked), or None when it can."""
    from jasna.accelerator import TRITON_HIP_ARCHITECTURES, amd_gpu_architecture, is_amd_device, supports_nvfp4

    if fast and not supports_nvfp4(device):
        return "The fast LTX model needs an RTX 50-series (Blackwell) GPU"
    if is_amd_device(device) and (architecture := amd_gpu_architecture(device)) not in TRITON_HIP_ARCHITECTURES:
        return (
            f"LTX can't run on this AMD GPU ({architecture}): it needs a Radeon RX 7000 or 9000 series GPU. "
            "Use BasicVSR++ instead."
        )
    return None
FRAME_GENERATION_NEEDS_RTX_40 = "Frame generation needs an NVIDIA RTX 40-series or newer GPU"
UPSCALE_RTX_NEEDS_NVIDIA = "RTX Super Res upscaling needs an NVIDIA GPU"


def _ltx_model_files(config: SessionConfig, device: "torch.device") -> "LtxModelFiles":
    from jasna.ltx.model_files import LtxModelFiles
    from jasna.ltx.transformer import require_kernels

    if (reason := ltx_unavailable_reason(device, fast=config.ltx_fast)) is not None:
        raise ValueError(reason)
    require_kernels(device)
    if config.ltx_trial:
        from jasna.ltx.model_files import LTX_TRIAL_NOTICE

        logger.warning(LTX_TRIAL_NOTICE)
        return LtxModelFiles.placeholder(
            config.ltx_model,
            fast=config.ltx_fast,
            previous=config.ltx_previous_models,
            encoder=config.ltx_vae_encoder,
            decoder=config.ltx_vae_decoder,
        )
    return LtxModelFiles.from_dir(
        config.model_path("ltx"),
        config.ltx_model,
        fast=config.ltx_fast,
        previous=config.ltx_previous_models,
        encoder=config.ltx_vae_encoder,
        decoder=config.ltx_vae_decoder,
    )


def segment_job_config(config: SessionConfig, source_codec: str, input_video: Path) -> SessionConfig:
    """A segment job copies the parts it leaves alone, so its output keeps the source codec.
    The CQ and custom encoder settings were chosen for ``config.codec`` (``tune=uhq`` of
    av1_nvenc fails on h264_nvenc), so another codec gets only its own default CQ."""
    if source_codec == config.codec:
        return config
    from jasna.media.encoder_settings import encoder_cq_spec

    cq = encoder_cq_spec(source_codec, config.encoder_vendor).default
    logger.warning(
        "%s: the output keeps the source codec %s so the parts without changes can be copied; "
        "the CQ and custom encoder settings are for %s and are not used (%s CQ %d)",
        input_video.name,
        source_codec.upper(),
        config.codec.upper(),
        source_codec.upper(),
        cq,
    )
    return replace(config, codec=source_codec, encoder_settings={"cq": cq})


@dataclass(frozen=True)
class SpliceSource:
    """A video that can be restored in parts: its metadata, codec and keyframes."""

    metadata: "VideoMetadata"
    codec: str
    index: "KeyframeIndex"


def splice_source(config: SessionConfig, source: Path, output: Path) -> SpliceSource:
    """Raises ``SmartRenderCompatibilityError`` when ``source`` cannot be restored in parts
    into ``output``."""
    from jasna.accelerator import AcceleratorVendor
    from jasna.media.frame_rate import retarget_requested
    from jasna.media.probe import restoration_metadata
    from jasna.media.splice import (
        SmartRenderCompatibilityError,
        canonical_codec,
        probe_keyframes,
        validate_smart_render,
    )

    metadata = restoration_metadata(str(source), config.deinterlace)
    if metadata.field_rate:
        # Copied parts keep the source frame rate, so they cannot sit next to doubled ones.
        raise SmartRenderCompatibilityError("Smart rendering cannot be combined with double frame rate deinterlacing")
    codec = canonical_codec(metadata.codec_name)
    validate_smart_render(
        metadata,
        output_path=output,
        codec=codec,
        retarget_high_fps=retarget_requested(
            config.retarget_high_fps, config.restoration_model_name, keeps_source_rate=True, field_rate=False
        ),
        encoder_vendor=AcceleratorVendor(config.encoder_vendor),
    )
    return SpliceSource(metadata, codec, probe_keyframes(source, metadata))


@dataclass(frozen=True)
class SegmentJob:
    """A job that restores ranges and copies the rest: its config in the source codec, the
    plan of its ranges and the source's restoration metadata, probed once for both."""

    config: SessionConfig
    splice_plan: "SplicePlan"
    metadata: "VideoMetadata"

    @property
    def reencodes_whole_video(self) -> bool:
        """With the CPU encoder, or past the GPU encoder's B-frame cap, the ranges cannot be cut
        out, so the pipeline re-encodes the whole video with BasicVSR++ and keeps no finished parts."""
        from jasna.accelerator import AcceleratorVendor
        from jasna.media.splice import must_reencode_whole_video

        return must_reencode_whole_video(
            self.config.codec, self.splice_plan.index, AcceleratorVendor(self.config.encoder_vendor)
        )


def _require_ltx_cuts(config: SessionConfig, spliced: SpliceSource) -> None:
    """LTX restores ranges only as cut-out parts, which the CPU encoder cannot make and the GPU
    encoder cannot match past its B-frame cap."""
    from jasna.accelerator import AcceleratorVendor
    from jasna.media.splice import SmartRenderCompatibilityError, h264_b_frames_over_cap

    if config.encoder_vendor == AcceleratorVendor.CPU:
        raise SmartRenderCompatibilityError(
            "The CPU video encoder cannot cut LTX ranges out of a video; use the GPU encoder, "
            "restore the ranges with BasicVSR++, or clear them to restore the whole video with LTX"
        )
    if h264_b_frames_over_cap(spliced.codec, spliced.index, AcceleratorVendor(config.encoder_vendor)):
        raise SmartRenderCompatibilityError(
            f"This H.264 video uses {spliced.index.max_b_frames} consecutive B-frames, more than the GPU encoder "
            "can match, so LTX ranges cannot be cut out of it; restore the ranges with BasicVSR++, "
            "or clear them to restore the whole video with LTX"
        )


def plan_segment_job(
    config: SessionConfig, source: Path, spliced: SpliceSource, segments: "tuple[SegmentRange, ...]"
) -> SegmentJob:
    from jasna.media.splice import build_splice_plan
    from jasna.segments import job_models

    if "ltx" in job_models(config.restoration_model_name, segments):
        _require_ltx_cuts(config, spliced)
    plan = build_splice_plan(segments, spliced.index, duration=spliced.metadata.duration)
    if config.lut_path is not None or config.sharpen_strength > 0 or config.deinterlace_for(spliced.metadata) != "off":
        logger.info(
            "%s: a color LUT, sharpening or deinterlacing applies, so the parts without ranges are encoded again",
            source.name,
        )
        plan = plan.reencoding_copies()
    job_config = segment_job_config(config, spliced.codec, source)
    if job_config.fmp4:
        logger.warning(
            "Fragmented MP4 is not available with segment processing; the output is assembled after processing finishes"
        )
        job_config = replace(job_config, fmp4=False)
    return SegmentJob(job_config, plan, spliced.metadata)


def scan_video(
    config: SessionConfig,
    session: RestorationSession,
    input_video: Path,
    metadata: "VideoMetadata",
    *,
    on_progress: Callable[[float], None],
) -> "MosaicSamples":
    """The mosaic scan of ``--scan-output``: one sample a second, per eye for stereo VR."""
    from jasna.mosaic_scan import scan_mosaic_sizes
    from jasna.vr180 import resolve_vr_mode

    return scan_mosaic_sizes(
        session.detection_model_for(config),
        input_video,
        metadata,
        stereo=resolve_vr_mode(config.vr_mode, metadata, input_video).layout(metadata),
        batch_size=config.batch_size,
        device=session.device,
        decode_backend=config.decode_backend,
        deinterlace=config.deinterlace,
        disable_progress=config.disable_progress,
        on_progress=on_progress,
    )


def find_resume_output(
    config: SessionConfig, source: Path, output: Path, segments: "tuple[SegmentRange, ...]"
) -> Path | None:
    """The output whose saved work continues this job, so it wins over GUI file conflicts
    (idea from #415), including an earlier auto-rename. The job is derived as a run derives
    it; ranges that cannot be restored in parts raise as the run would."""
    from jasna.job_resume import ResumeJob, saved_outputs
    from jasna.media.probe import get_video_meta_data

    candidates = saved_outputs(config, output)
    if not candidates:
        return None
    metadata = get_video_meta_data(str(source))
    for saved in candidates:
        job = plan_segment_job(config, source, splice_source(config, source, saved), segments) if segments else None
        checkpoint = (
            ResumeJob(config, source, saved, metadata, None) if job is None
            else ResumeJob(job.config, source, saved, metadata, job.splice_plan)
        )
        if checkpoint.matches():
            return saved
    return None


def build_pipeline(
    config: SessionConfig,
    session: RestorationSession,
    input_video: Path,
    output_video: Path,
    *,
    progress_callback: Callable | None = None,
    segments: "tuple[SegmentRange, ...] | None" = None,
    splice_plan: "SplicePlan | None" = None,
    source_metadata: "VideoMetadata | None" = None,
    keeps_ltx_worker: Callable[[], bool] | None = None,
) -> "Pipeline":
    """A per-video ``Pipeline``; the session first loads any model the segments ask for.
    ``source_metadata`` is the restoration metadata a plan already probed; ``keeps_ltx_worker``
    as in ``build_job_pipeline`` (None: the job is not part of a queue)."""
    from jasna.pipeline import Pipeline
    from jasna.segments import job_models

    provide_restoration_models(
        config, session, job_models(config.restoration_model_name, segments), log_callback=None
    )
    return Pipeline(
        config=config,
        session=session,
        input_video=input_video,
        output_video=output_video,
        progress_callback=progress_callback,
        segments=segments,
        splice_plan=splice_plan,
        source_metadata=source_metadata,
        keeps_ltx_worker=keeps_ltx_worker,
    )


def build_job_pipeline(
    config: SessionConfig,
    session: RestorationSession,
    input_video: Path,
    output_video: Path,
    segment_job: SegmentJob | None,
    *,
    progress_callback: Callable | None,
    keeps_ltx_worker: Callable[[], bool],
    streaming: bool,
) -> "Pipeline":
    """The pipeline of a job: ``segment_job`` when it restores ranges, else the whole video.
    ``keeps_ltx_worker`` is asked once the job finished: whether the session's next job restores
    with LTX too, so this job's LTX worker stays running for it instead of starting again.
    ``streaming``: the job plays as an HLS stream instead of writing ``output_video``."""
    require_runnable(
        config if segment_job is None else segment_job.config, has_ranges=segment_job is not None, streaming=streaming
    )
    if segment_job is None:
        return build_pipeline(
            config, session, input_video, output_video,
            progress_callback=progress_callback, keeps_ltx_worker=keeps_ltx_worker,
        )
    return build_pipeline(
        segment_job.config,
        session,
        input_video,
        output_video,
        progress_callback=progress_callback,
        keeps_ltx_worker=keeps_ltx_worker,
        segments=segment_job.splice_plan.segments,
        splice_plan=segment_job.splice_plan,
        source_metadata=segment_job.metadata,
    )
