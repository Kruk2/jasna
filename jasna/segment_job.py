# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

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


def changes_every_frame(config: SessionConfig, metadata: "VideoMetadata") -> bool:
    """A color LUT, sharpening or deinterlacing changes every frame of ``metadata``'s video, so a
    range job encodes the parts without ranges again instead of copying them."""
    return config.lut_path is not None or config.sharpen_strength > 0 or config.deinterlace_for(metadata) != "off"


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
    if changes_every_frame(config, spliced.metadata):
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


@dataclass(frozen=True)
class WholeVideo:
    """A job that restores only the scenes with mosaics, restored whole instead: ``reason`` says
    why its parts cannot be cut out or would gain nothing."""

    reason: str


@dataclass(frozen=True)
class NoMosaics:
    """A job that restores only the scenes with mosaics, whose scan found none."""


def restored_whole(source: Path, reason: str) -> WholeVideo:
    logger.warning("%s: restoring the whole video: %s", source.name, reason)
    return WholeVideo(reason)


def whole_video_reason(config: SessionConfig, spliced: SpliceSource) -> str | None:
    """Why restoring only the scenes with mosaics of ``spliced`` gains nothing, known before its
    scan: with the CPU encoder, or past the GPU encoder's H.264 B-frame cap, restored parts cannot
    sit between copied ones, and when every frame changes nothing is copied, so the whole video
    would be encoded again."""
    from jasna.accelerator import AcceleratorVendor
    from jasna.media.splice import h264_b_frames_over_cap

    vendor = AcceleratorVendor(config.encoder_vendor)
    if vendor is AcceleratorVendor.CPU:
        return "the CPU video encoder cannot make parts that fit between copied ones"
    if h264_b_frames_over_cap(spliced.codec, spliced.index, vendor):
        return (
            f"this H.264 video uses {spliced.index.max_b_frames} consecutive B-frames, "
            "more than the GPU encoder can match"
        )
    if changes_every_frame(config, spliced.metadata):
        return "a color LUT, sharpening or deinterlacing changes every frame, so nothing can be copied"
    return None


_SCENES_NEED_WHOLE_REENCODE = "the scenes with mosaics cannot be cut out without encoding the whole video again"


def plan_found_segments(
    config: SessionConfig, source: Path, spliced: SpliceSource, segments: "tuple[SegmentRange, ...]"
) -> SegmentJob | WholeVideo:
    """The job restoring the scenes with mosaics a scan found in ``source``, or the whole video
    when they cannot be cut out of it."""
    from jasna.media.splice import SmartRenderCompatibilityError
    from jasna.segments import format_timestamp

    try:
        job = plan_segment_job(config, source, spliced, segments)
    except SmartRenderCompatibilityError as exc:
        return restored_whole(source, _SCENES_NEED_WHOLE_REENCODE if exc.reason == "whole_video_reencode" else str(exc))
    duration = spliced.metadata.duration
    covered = sum(segment.duration for segment in segments)
    logger.info(
        "%s: restoring %d scene(s) with mosaics, %.1f s of %.1f s (%.0f%%): %s",
        source.name,
        len(segments),
        covered,
        duration,
        covered / duration * 100,
        ", ".join(f"{format_timestamp(segment.start)}-{format_timestamp(segment.end)}" for segment in segments),
    )
    return job
