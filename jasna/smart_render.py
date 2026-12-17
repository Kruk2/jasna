# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from jasna.accelerator import AcceleratorVendor, new_stream
from jasna.media.encoder_options import EncoderSpec, resolve_encoder_options, without_b_frames
from jasna.media.frames import FrameWriter, SpanCut
from jasna.media.lut import CubeLut
from jasna.media.splice import (
    KeyframeIndex,
    SplicePlan,
    SpliceSpan,
    concatenate_fragments,
    create_copy_fragment,
    fragment_format,
    must_reencode_whole_video,
    mux_final_output,
    normalize_fragment,
    require_one_model,
    resolve_smart_encoder_settings,
)
from jasna.media.video_encoder import VideoEncoder, fragment_encode_failure
from jasna.offline_writer import OfflineFrameWriter, write_decoded_frames
from jasna.os_utils import commit_file, flush_file
from jasna.progressbar import JobProgress, ProgressCallback, Progressbar
from jasna.segments import SegmentRange, SegmentRestoration, resolve_restorations
from jasna.session_config import RestorationModelName, SessionConfig
from jasna.settings_tag import settings_comment

if TYPE_CHECKING:
    from jasna.ltx_job import LtxJob

log = logging.getLogger(__name__)


def _span_seconds(span: SpliceSpan, index: KeyframeIndex) -> Fraction:
    return (span.end_pts - span.start_pts) * index.time_base


def span_decoding(span: SpliceSpan, index: KeyframeIndex) -> tuple[float, SpanCut]:
    """Where decoding ``span`` starts (seconds past the video start) and which decoded frames
    belong to it, cut in decode order at its keyframes."""
    start, end = span.start_pts, span.end_pts
    cut = SpanCut(end, start, index.late_pts_before(start), index.late_pts_before(end))
    return index.seconds_for_pts(index.decode_start_pts(start)), cut


def span_frames(span: SpliceSpan, index: KeyframeIndex, metadata) -> int:
    return round((span.end_pts - span.start_pts) * index.time_base * metadata.mean_fps)


@dataclass(frozen=True)
class SmartRenderSteps:
    """What a segment job renders: each render span's resolved ranges, which spans LTX and which
    the standard pass restores (re-encoded spans count as standard), and their frame counts.
    ``full_reencode_ranges`` is set when the H.264 source uses more B-frames than the encoder
    can match: then the whole video is encoded again, restoring only those effect ranges."""

    segments_of: dict[SpliceSpan, tuple[SegmentRange, ...]]
    ltx_spans: frozenset[SpliceSpan]
    standard_spans: frozenset[SpliceSpan]
    standard_frames: int
    ltx_frames: int
    full_reencode_ranges: tuple[tuple[int, int], ...] | None


def smart_render_steps(
    plan: SplicePlan, metadata, default: SegmentRestoration, codec: str, encoder_vendor: AcceleratorVendor
) -> SmartRenderSteps:
    segments_of = {
        span: resolve_restorations(segments, default)
        for span, segments in zip(plan.render_spans, plan.render_span_segments())
    }
    for segments in segments_of.values():
        require_one_model(segments)
    ltx_spans = frozenset(span for span, segments in segments_of.items() if segments[0].restoration.model == "ltx")
    standard_spans = frozenset(span for span in plan.spans if span.kind != "copy" and span not in ltx_spans)
    full_reencode_ranges = (
        tuple(effect_range for span in plan.render_spans for effect_range in span.effect_ranges)
        if must_reencode_whole_video(codec, plan.index, encoder_vendor)
        else None
    )
    return SmartRenderSteps(
        segments_of=segments_of,
        ltx_spans=ltx_spans,
        standard_spans=standard_spans,
        standard_frames=sum(span_frames(span, plan.index, metadata) for span in standard_spans),
        ltx_frames=sum(span_frames(span, plan.index, metadata) for span in ltx_spans),
        full_reencode_ranges=full_reencode_ranges,
    )


class _FragmentFrameWriter(OfflineFrameWriter):
    """Writes a smart-render fragment; ``finish`` publishes it once every frame is written."""

    def __init__(self, encoder: VideoEncoder, commit: Callable[[], None]) -> None:
        super().__init__(encoder, [time.monotonic()])
        self._commit = commit

    def finish(self) -> None:
        super().finish()
        self._commit()


class _FragmentDir:
    """The raw fragment of each splice span, kept in the job's checkpoint: a fragment is
    written as ``partial(i)`` and becomes ``final(i)`` only once complete and on disk, so a
    restart skips exactly the finished ones."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def final(self, span_index: int) -> Path:
        return self.directory / f"{span_index:04d}-raw.nut"

    def partial(self, span_index: int) -> Path:
        return self.directory / f"{span_index:04d}-partial.nut"

    def done(self, span_index: int) -> bool:
        return self.final(span_index).is_file()

    def commit(self, span_index: int) -> None:
        # An encoder opens its file on the first frame, so a span that decoded nothing has none.
        if not self.partial(span_index).is_file():
            raise RuntimeError(f"Smart-render span {span_index} wrote no video frames")
        flush_file(self.partial(span_index))
        commit_file(self.partial(span_index), self.final(span_index))


def _reencode_span(
    metadata,
    index: KeyframeIndex,
    span: SpliceSpan,
    writer: FrameWriter,
    progress: Progressbar,
    *,
    decoded_frames: Callable,
    cancel: threading.Event,
) -> None:
    """A span with nothing to restore, encoded again so the LUT and sharpening cover it as well."""
    seek_ts, cut = span_decoding(span, index)
    frames = decoded_frames(metadata, frame_stride=1, seek_ts=seek_ts, cut=cut)
    write_decoded_frames(frames, writer, progress, cancel)


def resolve_fragment_encoder(
    config: SessionConfig, metadata, index: KeyframeIndex
) -> tuple[dict[str, object], tuple[EncoderSpec, dict[str, str]]]:
    """The encoder settings every fragment of a segment job is cut with, matched to the source
    stream, and the spec and options they resolve to. ``config`` is the segment job's."""
    vendor = AcceleratorVendor(config.encoder_vendor)
    settings = resolve_smart_encoder_settings(
        config.codec, metadata, index, config.encoder_settings, vendor=vendor
    )
    return settings, resolve_encoder_options(
        vendor, config.codec, metadata, settings, smart_fragment=True, split_encode=config.split_encode
    )


def without_rejected_b_frames(
    options: dict[str, str], failure_of: Callable[[dict[str, str]], str | None]
) -> dict[str, str]:
    """``options``, or the same without B-frames when the encoder opens only without them: some
    GPUs cannot make the source's B-frames (#975), and a part without B-frames still splices
    between copied ones. ``failure_of(options)`` is why a short encode fails, None when it works."""
    failure = failure_of(options)
    if failure is None:
        return options
    error = f"Cannot encode the restored ranges ({failure})."
    fewer = without_b_frames(options)
    if fewer is None:
        raise RuntimeError(error)
    fallback_failure = failure_of(fewer)
    if fallback_failure is not None:
        raise RuntimeError(f"{error} Also failed without B-frames ({fallback_failure}).")
    log.warning(
        "This GPU's video encoder cannot make B-frames like the source video (%s); the restored parts are "
        "encoded without them, which looks the same and can make them a little larger",
        failure,
    )
    return fewer


def fragment_encoder_that_opens(
    device: torch.device,
    vendor: AcceleratorVendor,
    metadata,
    resolved: tuple[EncoderSpec, dict[str, str]],
) -> tuple[EncoderSpec, dict[str, str]]:
    """``resolved`` (the fragment encoder's spec and options), without B-frames when a short
    encode set up as the fragments opens only without them. Tried once at the start of a job,
    so an encoder that refuses them never stops a job hours into its LTX work."""
    spec, options = resolved
    return spec, without_rejected_b_frames(
        options, lambda tried: fragment_encode_failure(device, vendor, metadata, spec, tried)
    )


def run_smart_render(
    plan: SplicePlan,
    steps: SmartRenderSteps,
    metadata,
    *,
    config: SessionConfig,
    device: torch.device,
    input_video: Path,
    output_video: Path,
    lut: CubeLut | None,
    checkpoint: Path,
    cancel: threading.Event,
    progress_callback: ProgressCallback | None,
    job_settings: Callable[[frozenset[RestorationModelName], bool | None], dict[str, object]],
    decoded_frames: Callable,
    restore_span: Callable[..., None],
    ltx: LtxJob | None,
    log_memory_at_end: Callable[[], None],
) -> None:
    """Render a range job: copy the spans between the ranges, restore the others into
    fragments kept under ``checkpoint`` (a restart skips the finished ones), then join them
    into ``output_video``. Standard spans are restored first by ``restore_span`` (a
    restoration pass into the encoder it is given), then every LTX span in one run of
    ``ltx`` (None for a job without LTX ranges), after which ``log_memory_at_end`` is called.
    Every fragment encoder runs with one resolved spec and options (``fragment_encoder_that_opens``),
    which ``ltx`` gets for its VRAM estimate.
    ``job_settings(models, ltx_large_canvas)`` are the settings the output's tag records;
    ``decoded_frames`` opens the input's frames."""
    index = plan.index
    vendor = AcceleratorVendor(config.encoder_vendor)
    segments_of, ltx_spans, standard_spans = steps.segments_of, steps.ltx_spans, steps.standard_spans
    smart_encoder_settings, resolved_encoder = resolve_fragment_encoder(config, metadata, index)
    resolved_encoder = fragment_encoder_that_opens(device, vendor, metadata, resolved_encoder)
    smart_spec, smart_encoder_options = resolved_encoder
    ltx_render = ltx.segment_render(metadata, resolved_encoder) if ltx_spans else None
    comment = settings_comment(
        job_settings(
            frozenset(segments[0].restoration.model for segments in segments_of.values()),
            None if ltx_render is None else ltx_render.large_canvas,
        ),
        encoder=smart_spec.encoder_name,
        options=smart_encoder_options,
    )
    ltx_callback = standard_callback = progress_callback
    if progress_callback is not None and ltx_spans and steps.standard_frames:
        job_progress = JobProgress(
            progress_callback,
            {"standard": 0.0, "ltx": ltx.estimate_seconds(metadata, steps.ltx_frames)},
        )
        standard_callback, ltx_callback = job_progress.part("standard"), job_progress.part("ltx")
    progress = Progressbar(
        total_frames=max(1, steps.standard_frames),
        video_fps=metadata.mean_fps,
        disable=config.disable_progress,
        callback=standard_callback,
    )
    output_video.parent.mkdir(parents=True, exist_ok=True)
    work_root = config.working_dir or output_video.parent
    work_root.mkdir(parents=True, exist_ok=True)
    # NVENC holds several frames for lookahead. Reuse their CUDA allocator blocks across
    # sequential fragments instead of caching a separate set on every stream in the pool.
    conversion_stream = new_stream(device)

    def fragment_encoder(fragments: _FragmentDir, span_index: int, span: SpliceSpan) -> VideoEncoder:
        return VideoEncoder(
            str(fragments.partial(span_index)),
            device=device,
            metadata=metadata,
            encoder_vendor=vendor,
            codec=config.codec,
            encoder_settings=smart_encoder_settings,
            lut=lut,
            sharpen_strength=config.sharpen_strength,
            output_fps=metadata.video_fps_exact,
            pts_origin=span.start_pts,
            smart_fragment=True,
            resolved=resolved_encoder,
            conversion_stream=conversion_stream,
        )

    def fragment_writer(fragments: _FragmentDir, span_index: int, span: SpliceSpan):
        return lambda: _FragmentFrameWriter(
            fragment_encoder(fragments, span_index, span), lambda: fragments.commit(span_index)
        )

    fragments = _FragmentDir(checkpoint / "segments")
    finished = False
    try:
        fragments.directory.mkdir(parents=True, exist_ok=True)
        for span_index, span in enumerate(plan.spans):
            if cancel.is_set():
                return
            if fragments.done(span_index):
                if span in standard_spans:
                    progress.update(span_frames(span, index, metadata))
            elif span.kind == "copy":
                create_copy_fragment(input_video, span, index, fragments.partial(span_index), codec=config.codec)
                fragments.commit(span_index)
            elif span.kind == "reencode":
                _reencode_span(
                    metadata, index, span, fragment_writer(fragments, span_index, span)(), progress,
                    decoded_frames=decoded_frames, cancel=cancel,
                )
            elif span not in ltx_spans:
                seek_ts, cut = span_decoding(span, index)
                restore_span(
                    encoder_ctx=fragment_encoder(fragments, span_index, span),
                    progress=progress,
                    seek_ts=seek_ts,
                    cut=cut,
                    effect_ranges=span.effect_ranges,
                    output_frame_count=max(1, span_frames(span, index, metadata)),
                )
                if not cancel.is_set():
                    fragments.commit(span_index)
        pending_ltx = [
            (span, segments_of[span], fragment_writer(fragments, span_index, span))
            for span_index, span in enumerate(plan.spans)
            if span in ltx_spans and not fragments.done(span_index)
        ]
        if pending_ltx:
            ltx.restore_spans(
                ltx_render, metadata, index, pending_ltx, work_root, ltx_callback,
                decoded_frames=decoded_frames,
                frames=sum(span_frames(span, index, metadata) for span, _, _ in pending_ltx),
                resume_dir=checkpoint / "ltx",
            )
            log_memory_at_end()
        if cancel.is_set():
            return
        _assemble(fragments, plan, comment, codec=config.codec, input_video=input_video, output_video=output_video)
        finished = True
    finally:
        progress.close(ensure_completed_bar=finished)


def _assemble(
    fragments: _FragmentDir, plan: SplicePlan, comment: str, *, codec: str, input_video: Path, output_video: Path
) -> None:
    _, suffix = fragment_format(codec)
    normalized = []
    for span_index, span in enumerate(plan.spans):
        path = fragments.directory / f"{span_index:04d}{suffix}"
        normalize_fragment(fragments.final(span_index), path, codec=codec)
        normalized.append((path, _span_seconds(span, plan.index)))
    assembled = fragments.directory / f"assembled{suffix}"
    concatenate_fragments(
        normalized, manifest=fragments.directory / "fragments.ffconcat", destination=assembled, codec=codec
    )
    mux_final_output(assembled, input_video, output_video, codec=codec, comment=comment)
