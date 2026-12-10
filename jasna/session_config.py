"""Core-owned typed settings model for pipeline composition.

Holds every parameter the shared composition root (``jasna.session_factory``)
needs. CLI (``jasna.main``) and GUI (``jasna.gui.video_session``) each map
their own settings representation into this one model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Mapping

from jasna.media.frame_rate import FrameRateRetarget, resolve_frame_rate_retarget, retarget_requested

if TYPE_CHECKING:
    from jasna.media.probe import VideoMetadata

RestorationModelName = Literal["basicvsrpp", "ltx", "none"]
""""none" restores no mosaics: the job only changes the whole video (frame generation, upscale, LUT...)."""
LtxModelName = Literal["distilled1", "distilled2", "distilled4", "distilled", "undistilled"]
LTX_DEFAULT_MODEL: LtxModelName = "distilled2"
LTX_TIME_VS_DEFAULT: dict[LtxModelName, float] = {
    "distilled1": 1 / 1.7, "distilled2": 1.0, "distilled4": 1.5, "distilled": 2.5, "undistilled": 5.0,
}
"""Restore time of each LTX model relative to ``LTX_DEFAULT_MODEL``."""


def ltx_speed_ratio(model: LtxModelName) -> str:
    """How many times faster or slower than ``LTX_DEFAULT_MODEL`` ``model`` restores, e.g. ``"1.7"``."""
    time = LTX_TIME_VS_DEFAULT[model]
    return f"{round(max(time, 1 / time), 1):g}"

LTX_DEFAULT_SEED = 20260923
LTX_AUTO_DEFAULT_PERCENT = 9
# Frames two neighbouring LTX windows share: the hop stays whole latents and leaves room for
# the crossfade after a window's unfused lead frames.
LTX_OVERLAP_CHOICES = (17, 25, 33, 41, 49)
LTX_DEFAULT_OVERLAP = 17
LTX_LARGE_CANVAS_MIN_FREE_BYTES = 9 << 30
"""VRAM a run needs free for LTX to use 768 px windows (``vram_budget.large_canvas_fits``); a
12 GB card with a desktop on it has ~9.7 GiB. With less, more transformer blocks stream from RAM
and decode tiles shrink; from ~7.5 GiB the small tiles slow decoding sharply, and a protected
run's LTX worker takes ~0.5 GiB beyond the figure read before it starts."""
SecondaryRestorationName = Literal["none", "unet-4x", "tvai", "rtx-super-res"]
LTX_SECONDARY_RESTORATIONS: tuple[SecondaryRestorationName, ...] = ("none", "rtx-super-res")
"""What LTX restoration supports; the small mosaics it routes to BasicVSR++ get none."""

TvaiScale = Literal[1, 2, 4]
RtxScale = Literal[2, 4]

DenoiseStrengthName = Literal["none", "low", "medium", "high"]
VrModeName = Literal["auto", "off", "sbs", "sbs-fisheye", "tb"]
VrProjectionName = Literal["auto", "raw", "fisheye", "gnomonic"]
RtxQualityName = Literal["low", "medium", "high", "ultra"]
RtxLevelName = Literal["none", "low", "medium", "high", "ultra"]
CodecName = Literal["hevc", "h264", "av1", "ffv1", "prores"]
DEFAULT_CODEC: CodecName = "hevc"
VideoEncoderName = Literal["gpu", "cpu"]
"""The user's encoder choice; "gpu" encodes on the CPU when the GPU cannot."""
EncoderVendorName = Literal["nvidia", "amd", "cpu"]
"""Whose encoder a job runs (``video_encoder.resolve_encoder_vendor``)."""
LtxVaeName = Literal["auto", "full", "half", "max"]
"""An LTX video encoder or decoder size; "auto" is the model's own default."""
DecodeBackendName = Literal["auto", "vali", "pyav-hw", "pyav-sw"]
DeinterlaceName = Literal["off", "fast", "double"]
"""How interlaced sources are deinterlaced while decoding ("fast" is bwdif at the source frame
rate, "double" makes a frame of each field, at twice the rate); progressive sources are never
touched."""
DEFAULT_DEINTERLACE: DeinterlaceName = "off"
FrameGenerationName = Literal["none", "2x"]
FileConflictName = Literal["auto_rename", "overwrite", "skip"]
"""What a GUI job does when its output file exists."""
SavedProgressConflictName = Literal["ask", "start_over", "skip"]
"""What a GUI job does with saved progress that no longer matches its settings."""
RetargetHighFpsName = Literal["auto", "on", "off"]
"""Whether 60/59.94 fps sources are restored at 30/29.97 fps; "auto" does it for LTX only, which
takes about twice as long per frame as BasicVSR++."""
DEFAULT_RETARGET_HIGH_FPS: RetargetHighFpsName = "auto"
UpscaleModelName = Literal["none", "rtx-super-res", "span", "realplksr", "dlss5"]
"""Whole-frame upscaling before the encoder: NVIDIA RTX Super Res, the fast SPAN network, the
slower, more detailed RealPLKSR network, or DLSS 5 (a user-supplied runtime, Windows only)."""
Dlss5PresetName = Literal["default", "j", "k", "l", "m"]
"""The DLSS Super Resolution model; L and M rebuild more fine texture than the others."""
Dlss5StyleName = Literal["default", "natural", "cinematic"]
UPSCALE_HEIGHTS = (1080, 1440, 2160)
"""The heights the GUI offers by name; any even height from ``UPSCALE_MIN_HEIGHT`` to
``UPSCALE_MAX_HEIGHT`` works."""
UPSCALE_MIN_HEIGHT = 480
# 8K: 16:9 at this height is 7680 px wide, near the 8192 px GPU HEVC/AV1 limit.
UPSCALE_MAX_HEIGHT = 4320


def is_valid_upscale_height(height: int) -> bool:
    """Even, for 4:2:0 chroma, and within ``UPSCALE_MIN_HEIGHT``..``UPSCALE_MAX_HEIGHT``."""
    return UPSCALE_MIN_HEIGHT <= height <= UPSCALE_MAX_HEIGHT and height % 2 == 0


# Option defaults shared by the CLI (``jasna.cli_parser.build_parser``) and the GUI (``AppSettings``).
DEFAULT_DETECTION_MODEL_NAME = "rfdetr-v6"
DEFAULT_MAX_CLIP_SIZE = 90
DEFAULT_TEMPORAL_OVERLAP = 8
DEFAULT_MAX_DETECTION_GAP = 2
DEFAULT_MIN_DETECTION_DURATION = 2
TVAI_DEFAULT_FFMPEG_PATH = r"C:\Program Files\Topaz Labs LLC\Topaz Video\ffmpeg.exe"
TVAI_DEFAULT_MODEL = "iris-2"
TVAI_DEFAULT_SCALE = 4
TVAI_DEFAULT_ARGS = (
    "preblur=0:noise=0:details=0:halo=0:blur=0:compression=0:estimate=8:blend=0.2:device=-2:vram=1:instances=1"
)
TVAI_DEFAULT_WORKERS = 2
RTX_DEFAULT_SCALE = 4
RTX_DEFAULT_QUALITY: RtxQualityName = "high"
RTX_DEFAULT_DENOISE: RtxLevelName = "medium"
RTX_DEFAULT_DEBLUR: RtxLevelName = "none"
DEFAULT_UPSCALE_HEIGHT = 2160
DEFAULT_UPSCALE_STRENGTH = 1.0
UPSCALE_RTX_DEFAULT_QUALITY: RtxQualityName = "high"
UPSCALE_RTX_DEFAULT_DENOISE: RtxLevelName = "none"
UPSCALE_RTX_DEFAULT_DEBLUR: RtxLevelName = "none"
UPSCALE_DLSS5_DEFAULT_PRESET: Dlss5PresetName = "m"
UPSCALE_DLSS5_DEFAULT_STYLE: Dlss5StyleName = "default"
UPSCALE_DLSS5_DEFAULT_INTENSITY = 1.0
SD15_DEFAULT_STEPS = 25
SD15_DEFAULT_STRENGTH = 0.6
SD15_DEFAULT_SEED = 0
SD15_DEFAULT_VARIANTS = 1


@dataclass(frozen=True)
class SessionConfig:
    device: str
    fp16: bool
    batch_size: int
    detection_model_name: str
    detection_model_path: Path
    detection_score_threshold: float
    max_detection_gap: int
    min_detection_duration: int
    scene_detection: bool
    auto_segments: bool
    """A video without ranges of its own is scanned frame by frame and only its scenes with
    mosaics are restored; the rest is copied."""
    restoration_model_name: RestorationModelName
    restoration_model_path: Path | None
    """None exactly for restoration model "none"."""
    ltx_large_canvas: bool
    ltx_window_hop: int
    ltx_seed: int
    ltx_fast: bool
    ltx_model: LtxModelName
    ltx_previous_models: bool
    """The 2- and 4-step models' previous release instead of the current one."""
    ltx_vae_encoder: LtxVaeName
    ltx_vae_decoder: LtxVaeName
    ltx_trial: bool
    ltx_auto_split_percent: float | None
    compile_basicvsrpp: bool
    max_clip_size: int
    temporal_overlap: int
    denoise_strength: DenoiseStrengthName
    secondary_restoration: SecondaryRestorationName
    tvai_ffmpeg_path: str
    tvai_model: str
    tvai_scale: TvaiScale
    tvai_args: str
    tvai_workers: int
    rtx_scale: RtxScale
    rtx_quality: RtxQualityName
    rtx_denoise: RtxLevelName
    rtx_deblur: RtxLevelName
    vr_mode: VrModeName
    codec: CodecName
    encoder_vendor: EncoderVendorName
    encoder_settings: Mapping[str, object]
    split_encode: bool
    """Split each frame over the card's video encoders where the encoder can (NVENC HEVC and AV1)."""
    lut_path: str | None
    retarget_high_fps: RetargetHighFpsName
    frame_generation: FrameGenerationName
    upscale_model: UpscaleModelName
    upscale_height: int
    upscale_strength: float
    upscale_rtx_quality: RtxQualityName
    upscale_rtx_denoise: RtxLevelName
    upscale_rtx_deblur: RtxLevelName
    upscale_dlss5_preset: Dlss5PresetName
    upscale_dlss5_style: Dlss5StyleName
    upscale_dlss5_intensity: float
    disable_progress: bool
    working_dir: Path | None
    vr_projection: VrProjectionName
    fmp4: bool
    sharpen_strength: float
    tvai_denoise: bool
    decode_backend: DecodeBackendName
    deinterlace: DeinterlaceName

    def model_path(self, name: RestorationModelName) -> Path:
        """``restoration_model_path`` belongs to the job's model; another model loads from its
        default path."""
        from jasna.engine_paths import default_restoration_model_path

        if name == self.restoration_model_name:
            return self.restoration_model_path
        return default_restoration_model_path(name)

    def frame_rate(self, metadata: "VideoMetadata", *, keeps_source_rate: bool) -> FrameRateRetarget:
        """The frame rate the job restores ``metadata``'s video at; ``keeps_source_rate`` for a job
        whose copied parts keep the source rate."""
        return resolve_frame_rate_retarget(
            metadata.video_fps_exact,
            enabled=retarget_requested(
                self.retarget_high_fps,
                self.restoration_model_name,
                keeps_source_rate=keeps_source_rate,
                field_rate=metadata.field_rate,
            ),
            measured_fps=metadata.average_fps,
        )

    def deinterlace_for(self, metadata: "VideoMetadata") -> DeinterlaceName:
        """The deinterlacing that runs on ``metadata``'s video: off for a progressive source."""
        return self.deinterlace if metadata.interlaced_field_order is not None else "off"

    def option_problems(self, *, has_ranges: bool, streaming: bool) -> list["OptionProblem"]:
        return option_problems(
            restoration_model=self.restoration_model_name,
            routing=self.ltx_auto_split_percent is not None,
            secondary_restoration=self.secondary_restoration,
            denoise_strength=self.denoise_strength,
            tvai_denoise=self.tvai_denoise,
            upscale_model=self.upscale_model,
            frame_generation=self.frame_generation,
            fmp4=self.fmp4,
            retarget_high_fps=self.retarget_high_fps,
            has_ranges=has_ranges,
            streaming=streaming,
        )

    def __post_init__(self) -> None:
        if (self.restoration_model_name == "none") != (self.restoration_model_path is None):
            raise ValueError("Only restoration model none has no restoration model path")
        if self.batch_size <= 0:
            raise ValueError("Batch size must be > 0")
        if self.max_clip_size <= 0:
            raise ValueError("Max clip size must be > 0")
        if self.temporal_overlap < 0:
            raise ValueError("Temporal overlap must be >= 0")
        if self.temporal_overlap > 0 and 2 * self.temporal_overlap >= self.max_clip_size:
            raise ValueError("Temporal overlap must satisfy 2 * temporal overlap < max clip size")
        if not 0 <= self.max_detection_gap < self.max_clip_size:
            raise ValueError("Max detection gap must be >= 0 and < max clip size")
        if not 0 <= self.min_detection_duration < self.max_clip_size:
            raise ValueError("Min detection duration must be >= 0 and < max clip size")
        check_detection_score_threshold(self.detection_score_threshold)
        if self.ltx_auto_split_percent is not None and not 0 < self.ltx_auto_split_percent <= 100:
            raise ValueError("LTX auto split must be a percentage above 0, up to 100")
        if not 0.0 <= self.sharpen_strength <= 1.0:
            raise ValueError("Sharpening must be in [0, 1]")
        if not is_valid_upscale_height(self.upscale_height):
            raise ValueError(
                f"Upscale height must be an even number from {UPSCALE_MIN_HEIGHT} to {UPSCALE_MAX_HEIGHT}"
            )
        if not 0.0 <= self.upscale_strength <= 1.0:
            raise ValueError("Upscale strength must be in [0, 1]")
        if not 0.0 <= self.upscale_dlss5_intensity <= 2.0:
            raise ValueError("DLSS 5 intensity must be in [0, 2]")


def check_detection_score_threshold(threshold: float) -> None:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Detection score threshold must be in [0, 1]")


@dataclass(frozen=True)
class OptionProblem:
    """A chosen option its job cannot use. ``key`` names the rule: the CLI and the GUI say it in
    their own words under that name. ``option`` is the ``SessionConfig`` field that has to change,
    ``message`` the rule in the core's words."""

    key: str
    option: str
    message: str


def option_problems(
    *,
    restoration_model: RestorationModelName,
    routing: bool,
    secondary_restoration: SecondaryRestorationName,
    denoise_strength: DenoiseStrengthName,
    tvai_denoise: bool,
    upscale_model: UpscaleModelName,
    frame_generation: FrameGenerationName,
    fmp4: bool,
    retarget_high_fps: RetargetHighFpsName,
    has_ranges: bool,
    streaming: bool,
) -> list[OptionProblem]:
    """Every option of a job that cannot be combined with its restoration model, with selected
    ranges (``has_ranges``) or with ``streaming``. ``routing``: LTX sends small mosaics to
    BasicVSR++, which denoise applies to."""
    ltx, no_model = restoration_model == "ltx", restoration_model == "none"
    secondary_fits = not no_model and (not ltx or secondary_restoration in LTX_SECONDARY_RESTORATIONS)
    upscales, generates_frames = upscale_model != "none", frame_generation != "none"
    table = (
        ("ranges_need_restoration_model", "restoration_model_name", has_ranges and no_model,
         "Ranges need a restoration model"),
        ("ranges_with_streaming", "streaming", has_ranges and streaming,
         "Ranges cannot be combined with streaming"),
        # Copied parts keep the source size and frame rate, so they cannot sit next to changed ones.
        ("ranges_with_upscale", "upscale_model", has_ranges and upscales,
         "Ranges cannot be combined with upscaling"),
        ("ranges_with_frame_generation", "frame_generation", has_ranges and generates_frames,
         "Ranges cannot be combined with frame generation"),
        ("ranges_with_fmp4", "fmp4", has_ranges and fmp4,
         "Ranges cannot be combined with fragmented MP4: the output is assembled after processing"),
        ("streaming_without_restoration_model", "restoration_model_name", streaming and no_model,
         "Streaming needs a restoration model"),
        ("streaming_with_ltx", "restoration_model_name", streaming and ltx, "LTX does not support streaming"),
        ("streaming_with_retarget", "retarget_high_fps", streaming and retarget_high_fps == "on",
         "Streaming keeps the source frame rate"),
        ("streaming_with_fmp4", "fmp4", streaming and fmp4, "Fragmented MP4 is only for exported files"),
        ("streaming_with_frame_generation", "frame_generation", streaming and generates_frames,
         "Frame generation is only for exported files"),
        ("streaming_with_upscale", "upscale_model", streaming and upscales, "Upscaling is only for exported files"),
        ("secondary_without_restoration_model", "secondary_restoration", no_model and secondary_restoration != "none",
         "Secondary restoration needs a restoration model"),
        ("ltx_secondary", "secondary_restoration", ltx and not secondary_fits,
         "LTX supports only RTX Super Res as secondary restoration"),
        ("denoise_without_restoration_model", "denoise_strength", no_model and denoise_strength != "none",
         "Denoise needs a restoration model"),
        ("ltx_denoise", "denoise_strength", ltx and denoise_strength != "none" and not routing,
         "LTX applies denoise only with LTX only for big mosaics, to the small ones"),
        ("tvai_denoise_without_tvai", "tvai_denoise",
         tvai_denoise and not (secondary_restoration == "tvai" and secondary_fits),
         "TVAI Denoise requires secondary restoration 'tvai'"),
    )
    return [OptionProblem(key, option, message) for key, option, applies, message in table if applies]
