"""Planning of a job that restores ranges of a video and copies the rest."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from jasna.session_config import SessionConfig

if TYPE_CHECKING:
    from jasna.media.probe import VideoMetadata
    from jasna.media.splice import KeyframeIndex, SplicePlan
    from jasna.segments import SegmentRange

logger = logging.getLogger(__name__)


def segment_job_config(config: SessionConfig, source_codec: str) -> SessionConfig:
    """A segment job copies the parts it leaves alone, so its output keeps the source codec.
    The CQ and custom encoder settings were chosen for ``config.codec`` (``tune=uhq`` of
    av1_nvenc fails on h264_nvenc), so another codec gets only its own default CQ."""
    if source_codec == config.codec:
        return config
    from jasna.media.encoder_settings import encoder_cq_spec

    cq = encoder_cq_spec(source_codec, config.encoder_vendor).default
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
    job_config = segment_job_config(config, spliced.codec)
    if job_config.codec != config.codec:
        logger.warning(
            "%s: the output keeps the source codec %s so the parts without changes can be copied; "
            "the CQ and custom encoder settings are for %s and are not used (%s CQ %d)",
            source.name,
            job_config.codec.upper(),
            config.codec.upper(),
            job_config.codec.upper(),
            job_config.encoder_settings["cq"],
        )
    if job_config.fmp4:
        logger.warning(
            "Fragmented MP4 is not available with segment processing; the output is assembled after processing finishes"
        )
        job_config = replace(job_config, fmp4=False)
    return SegmentJob(job_config, plan, spliced.metadata)
