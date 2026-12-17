# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""A seed preview restores a range exactly as a segment job does.

Needs an NVIDIA GPU, the LTX model in model_weights/ltx-restore and a video with a
mosaic: set JASNA_LTX_TEST_VIDEO to its path and JASNA_LTX_TEST_RANGES to two ranges in
seconds, e.g. "9-11,21-24" (the first is previewed; the job restores both).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest
import torch

from jasna.engine_paths import default_restoration_model_path
from jasna.ltx.model_files import missing_downloads
from jasna.session_config import LTX_DEFAULT_MODEL

VIDEO = os.environ.get("JASNA_LTX_TEST_VIDEO", "")

pytestmark = pytest.mark.skipif(
    not VIDEO
    or not torch.cuda.is_available()
    or bool(missing_downloads(default_restoration_model_path("ltx"), LTX_DEFAULT_MODEL, fast=False)),
    reason="needs JASNA_LTX_TEST_VIDEO, an NVIDIA GPU and the LTX model",
)


class _Capture:
    def __init__(self, effect_range: tuple[int, int]) -> None:
        self.start, self.end = effect_range
        self.frames: dict[int, torch.Tensor] = {}

    def write(self, frame: torch.Tensor, pts: int) -> None:
        if self.start <= int(pts) < self.end:
            self.frames[int(pts)] = frame.cpu()

    def finish(self) -> None:
        pass

    def close(self) -> None:
        pass


def _ranges() -> list[tuple[float, float]]:
    spec = os.environ.get("JASNA_LTX_TEST_RANGES", "9-11,21-24")
    return [tuple(float(value) for value in part.split("-")) for part in spec.split(",")]


@pytest.mark.parametrize("profiled", [False, True])
def test_seed_preview_restores_a_range_exactly_like_a_segment_job(tmp_path, monkeypatch, profiled) -> None:
    from jasna.gui.ltx_seed_preview import SeedRenderer
    from jasna.gui.models import AppSettings
    from jasna.gui.video_session import build_video_session, video_session_config
    from jasna.job_resume import ResumeJob
    from jasna.accelerator import AcceleratorVendor
    from jasna.ltx_job import LtxJob, ltx_segment_render
    from jasna.ltx import speed
    from jasna.media.encoder_options import resolve_encoder_options
    from jasna.media.probe import get_video_meta_data
    from jasna.media.splice import build_splice_plan, probe_keyframes
    from jasna.segments import SegmentRange, SegmentRestoration
    from jasna.session_factory import build_pipeline
    from jasna.smart_render import span_frames

    video = Path(VIDEO)
    (first_start, first_end), (second_start, second_end) = _ranges()
    previewed = SegmentRange(first_start, first_end, SegmentRestoration("ltx", 1234))
    other = SegmentRange(second_start, second_end, SegmentRestoration("ltx", 99))
    settings = AppSettings()
    profile = tmp_path / "profile.json"
    monkeypatch.setattr(speed, "profile_path", lambda: profile)
    if profiled:
        rates = {f"{stage}/{unit}": 0.25 for stage in speed.TIMED_PASSES for unit in ("fixed", "window512", "window768")}
        rates.update({"encode/frame": 0.001, "compose/crop": 0.001})
        speed.save_rates(profile, speed.model_profile_key(torch.device("cuda"), settings, speed.SEGMENT_BUDGET), rates)
    metadata = get_video_meta_data(str(video))
    index = probe_keyframes(video, metadata)

    renderer = SeedRenderer(video, metadata, index, tmp_path)
    try:
        preview = renderer.render(
            previewed,
            1234,
            settings,
            writer_for=lambda _directory, effect, _stereo: _Capture(effect),
            report=lambda *_args: None,
            cancel=threading.Event(),
        )
    finally:
        renderer.close()

    session = build_video_session(settings, log=lambda _msg: None)
    try:
        config = video_session_config(settings, codec="hevc", encoder_vendor="nvidia", encoder_settings={})
        pipeline = build_pipeline(config, session, video, tmp_path / "out.mkv", segments=(previewed, other))
        pipeline.configure_vr(metadata)
        plan = build_splice_plan((previewed, other), index, duration=metadata.duration)
        pipeline.resume = ResumeJob(config, video, tmp_path / "out.mkv", metadata, plan)
        pipeline.resume.prepare()
        ltx = LtxJob(config, session, threading.Event(), (previewed, other))
        ltx.open(resuming=lambda: False, encoder_bytes=lambda: 0)
        captures = []

        def opener(span):
            capture = _Capture(span.effect_ranges[0])
            captures.append(capture)
            return lambda: capture

        ltx.restore_spans(
            ltx_segment_render(
                pipeline.ltx_video(),
                metadata,
                lambda: resolve_encoder_options(AcceleratorVendor.NVIDIA, "hevc", metadata, {}, smart_fragment=True),
            ),
            metadata,
            index,
            [(span, segments, opener(span)) for span, segments in zip(plan.render_spans, plan.render_span_segments())],
            tmp_path,
            None,
            decoded_frames=pipeline.decoded_frames,
            frames=sum(span_frames(span, index, metadata) for span in plan.render_spans),
            resume_dir=pipeline.resume.directory / "ltx",
        )
    finally:
        ltx.close(keeps_worker=lambda: False)
        session.close()

    job = captures[0]
    assert preview.frames and preview.frames.keys() == job.frames.keys()
    differing = [pts for pts in job.frames if not torch.equal(job.frames[pts], preview.frames[pts])]
    assert not differing, f"{len(differing)} of {len(job.frames)} frames differ"


def test_trying_more_seeds_keeps_the_gpu_memory_in_use_flat(tmp_path) -> None:
    from jasna.gui.ltx_seed_preview import SeedRenderer
    from jasna.gui.models import AppSettings
    from jasna.media.probe import get_video_meta_data
    from jasna.media.splice import probe_keyframes
    from jasna.segments import SegmentRange, SegmentRestoration

    video = Path(VIDEO)
    start, end = _ranges()[0]
    segment = SegmentRange(start, end, SegmentRestoration("ltx", 1))
    metadata = get_video_meta_data(str(video))
    renderer = SeedRenderer(video, metadata, probe_keyframes(video, metadata), tmp_path)
    in_use = []
    try:
        for seed in (1, 2, 3):
            renderer.render(
                segment,
                seed,
                AppSettings(),
                writer_for=lambda _directory, effect, _stereo: _Capture(effect),
                report=lambda *_args: None,
                cancel=threading.Event(),
            )
            torch.cuda.synchronize()
            in_use.append(torch.cuda.memory_allocated())
    finally:
        renderer.close()

    assert in_use[1] == in_use[2]
