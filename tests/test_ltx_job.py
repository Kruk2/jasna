# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from factories import (
    FakeLtxWorker, FixedDetectorSession, gpu_reading, install_ltx_worker, make_pipeline, session_config,
    video_metadata,
)
from jasna.accelerator import AcceleratorVendor
from jasna.ltx.model_files import LtxModelFiles
from jasna.ltx.spans import LtxSegment
from jasna.ltx_job import _ltx_progress, ltx_segment_render, ltx_span
from jasna.media.encoder_options import nvenc_vram_bytes, resolve_encoder_options
from jasna.media.splice import KeyframeIndex, SpliceSpan
from jasna.pipeline import Pipeline
from jasna.progressbar import StageProgress
from jasna.segments import SegmentRange, SegmentRestoration

TRIAL_FILES = LtxModelFiles.placeholder("distilled2", fast=False)


pytestmark = pytest.mark.usefixtures("cpu_gpu_memory")


def test_ltx_progress_reaches_the_progress_callback_with_its_stage():
    cb = MagicMock()
    config = session_config(disable_progress=True)
    with _ltx_progress(config, 10, cb, writer_adds_frame_work=False).bar("scan", 10) as bar:
        bar.update(10)
    assert cb.call_args[0] == (pytest.approx(2.0), 0.0, 0.0, 0, 0, StageProgress("scan", 1, 4, 1.0, 0.0))


def test_ltx_span_gives_each_effect_range_its_segment_seed() -> None:
    index = KeyframeIndex(pts=(0, 2000), time_base=Fraction(1, 1000), start_pts=0, end_pts=6000)
    span = SpliceSpan("render", 2000, 6000, ((2500, 3000), (4000, 5000)))
    segments = (
        SegmentRange(2.5, 3.0, SegmentRestoration("ltx", 7)),
        SegmentRange(4.0, 5.0, SegmentRestoration("ltx", 9)),
    )

    ltx = ltx_span(make_pipeline().decoded_frames, video_metadata(), index, span, segments, MagicMock())

    assert ltx.segments == (LtxSegment(2500, 3000, 7), LtxSegment(4000, 5000, 9))


def _hevc_fragment_encoder(metadata):
    """Gives the spec and options of a range job's NVENC HEVC fragment encoder."""
    return lambda: resolve_encoder_options(AcceleratorVendor.NVIDIA, "hevc", metadata, {}, smart_fragment=True)


def test_an_8k_segment_decode_leaves_room_for_the_fragment_encoder(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(total_memory=24 << 30))

    def large_window_budget(metadata) -> int:
        pipeline = make_pipeline(restoration_model_name="ltx", ltx_files=TRIAL_FILES, vr_mode="off", codec="hevc")
        pipeline.configure_vr(metadata)
        return ltx_segment_render(pipeline.ltx_video(), metadata, _hevc_fragment_encoder(metadata)).budget(768)

    source_8k = video_metadata(video_width=8192, video_height=4096)
    spec, options = _hevc_fragment_encoder(source_8k)()
    fragment_encoder = nvenc_vram_bytes(spec, options, width=8192, height=4096)

    budget_4k = large_window_budget(video_metadata(video_width=3840, video_height=2160))
    assert large_window_budget(source_8k) + fragment_encoder <= budget_4k


@pytest.mark.parametrize(
    ("width", "height", "large"), [(3840, 2160, True), (8192, 4096, False)],
    ids=["4K source", "8K source, whose fragment encode shares the card"],
)
@pytest.mark.parametrize("free_gib", [1, 24])
def test_a_12_gb_card_restores_segments_at_768_px_whatever_vram_is_free(monkeypatch, width, height, large, free_gib) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(total_memory=12282 << 20))
    monkeypatch.setattr("jasna.ltx_job.read_gpu_memory", lambda _device: gpu_reading(free_gib << 30))
    metadata = video_metadata(video_width=width, video_height=height)
    pipeline = make_pipeline(
        restoration_model_name="ltx", ltx_files=TRIAL_FILES, vr_mode="off", codec="hevc", ltx_large_canvas=True
    )
    pipeline.configure_vr(metadata)

    assert ltx_segment_render(pipeline.ltx_video(), metadata, _hevc_fragment_encoder(metadata)).large_canvas is large


class _LtxQueue:
    """Whole-video LTX jobs of one session on protected model files, with the restoration itself left out: each
    job's worker is a ``FakeLtxWorker`` and ``free_bytes`` is the free VRAM every job reads."""

    def __init__(self, monkeypatch, tmp_path, free_bytes: int = 24 << 30):
        self.workers: list[FakeLtxWorker] = []
        self._tmp_path = tmp_path
        self.session = FixedDetectorSession(
            device=torch.device("cpu"), restoration_pipeline=None, log_callback=None,
            ltx_files=LtxModelFiles(*(tmp_path / name for name in ("transformer.enc", "vae.enc", "decoder.enc"))),
            detector=MagicMock(),
        )

        def start_worker(config, cancel):
            self.workers.append(FakeLtxWorker(config, cancel))
            return self.workers[-1]

        install_ltx_worker(monkeypatch, start_worker)
        monkeypatch.setattr("jasna.ltx_job.read_gpu_memory", lambda _device: gpu_reading(free_bytes))

    def run(
        self, name: str, *, keeps_ltx_worker: bool, restore=lambda: None, segments=None, metadata=None, **config
    ) -> Pipeline:
        source = self._tmp_path / f"{name}.mp4"
        source.write_bytes(b"video")
        pipeline = Pipeline(
            config=session_config(restoration_model_name="ltx", disable_progress=True, vr_mode="off", **config),
            session=self.session,
            input_video=source,
            output_video=self._tmp_path / f"{name}_out.mkv",
            progress_callback=None,
            segments=segments,
            splice_plan=None,
            keeps_ltx_worker=lambda: keeps_ltx_worker,
        )
        encoder = MagicMock(frames_encoded=24, output_fps=Fraction(24))
        with (
            patch("jasna.pipeline.restoration_metadata", return_value=metadata or video_metadata(is_10bit=True)),
            patch("jasna.pipeline.VideoEncoder", return_value=encoder),
            patch("jasna.ltx.restore.restore_video", side_effect=lambda *_args, **_kwargs: restore()),
            patch.object(Pipeline, "_run_smart"),
        ):
            pipeline.run()
        return pipeline


def test_a_finished_ltx_job_leaves_its_worker_to_the_next_ltx_job_of_the_session(monkeypatch, tmp_path):
    queue = _LtxQueue(monkeypatch, tmp_path)

    queue.run("a", keeps_ltx_worker=True)

    (worker,) = queue.workers
    assert queue.session.ltx_worker is worker and (worker.jobs_ended, worker.stopped) == (1, False)
    queue.run("b", keeps_ltx_worker=False)
    assert queue.workers == [worker], "the next job started a worker of its own"
    assert worker.requests.count("load_encoder") == 2, "the next job did not load its models in the kept worker"
    assert worker.stopped and queue.session.ltx_worker is None


def test_an_ltx_job_that_fails_stops_its_worker_even_when_another_job_follows(monkeypatch, tmp_path):
    queue = _LtxQueue(monkeypatch, tmp_path)

    def fail():
        raise RuntimeError("LTX needs more free GPU memory.")

    with pytest.raises(RuntimeError, match="more free GPU memory"):
        queue.run("a", keeps_ltx_worker=True, restore=fail)

    assert [worker.stopped for worker in queue.workers] == [True] and queue.session.ltx_worker is None


def test_the_idle_worker_stops_before_a_free_vram_reading_that_could_cost_the_768_px_canvas(monkeypatch, tmp_path):
    from jasna.memory_costs import LTX_LARGE_CANVAS_MIN_FREE

    queue = _LtxQueue(monkeypatch, tmp_path, free_bytes=LTX_LARGE_CANVAS_MIN_FREE.bytes - 1)
    queue.run("a", keeps_ltx_worker=True)
    (kept,) = queue.workers

    queue.run("b", keeps_ltx_worker=False, ltx_large_canvas=True)

    assert kept.stopped and len(queue.workers) == 2, "the job read its free VRAM beside the idle worker"


def test_the_idle_worker_stops_when_the_video_encoder_s_share_could_cost_the_768_px_canvas(monkeypatch, tmp_path):
    from jasna.memory_costs import LTX_LARGE_CANVAS_MIN_FREE

    queue = _LtxQueue(monkeypatch, tmp_path, free_bytes=LTX_LARGE_CANVAS_MIN_FREE.bytes)
    queue.run("a", keeps_ltx_worker=True, ltx_large_canvas=True)
    (kept,) = queue.workers

    queue.run(
        "b", keeps_ltx_worker=False, ltx_large_canvas=True,
        metadata=video_metadata(video_width=8192, video_height=4096),
    )

    assert kept.stopped and len(queue.workers) == 2, "the job read its free VRAM beside the idle worker"


def test_a_segment_job_keeps_the_idle_worker_as_its_768_px_canvas_reads_no_free_vram(monkeypatch, tmp_path):
    from jasna.memory_costs import LTX_LARGE_CANVAS_MIN_FREE

    queue = _LtxQueue(monkeypatch, tmp_path, free_bytes=LTX_LARGE_CANVAS_MIN_FREE.bytes - 1)
    queue.run("a", keeps_ltx_worker=True, ltx_large_canvas=False)
    (kept,) = queue.workers

    queue.run(
        "b", keeps_ltx_worker=False, ltx_large_canvas=True,
        segments=(SegmentRange(0.0, 0.5, SegmentRestoration("ltx", 7)),),
    )

    assert queue.workers == [kept], "the segment job restarted the worker"


def test_a_job_that_resumes_saved_ltx_work_stops_the_idle_worker_as_it_starts_none_with_the_job(monkeypatch, tmp_path):
    queue = _LtxQueue(monkeypatch, tmp_path)
    queue.run("a", keeps_ltx_worker=True)
    (kept,) = queue.workers
    monkeypatch.setattr("jasna.pipeline.saved_ltx_work", lambda config, output: True)

    queue.run("b", keeps_ltx_worker=False)

    assert kept.stopped and queue.workers == [kept], "a resumed job loads no model before its passes ask for one"


def test_a_job_without_ltx_stops_the_worker_a_release_build_started_ahead(monkeypatch):
    import sys
    import threading

    from jasna import ltx_job

    stopped = []
    monkeypatch.setattr(ltx_job, "is_frozen", lambda: True)
    monkeypatch.setitem(
        sys.modules, "jasna.protection", SimpleNamespace(stop_unused_ltx_worker=lambda: stopped.append("ahead"))
    )
    session = SimpleNamespace(stop_ltx_worker=lambda: stopped.append("idle"))
    config = session_config(restoration_model_name="basicvsrpp")
    ltx_job.LtxJob(config, session, threading.Event(), None).open(resuming=lambda: False, encoder_bytes=lambda: 0)
    assert stopped == ["idle", "ahead"]
