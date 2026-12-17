# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The GUI queue restoring only the scenes with mosaics of each video."""

from dataclasses import replace

import pytest

from conftest import requires_gpu
from factories import BrightnessDetector, FixedDetectorSession, gui_processor, job_queue, write_scene_source
from jasna.gui.job_history import load_history
from jasna.gui.models import AppSettings, JobItem, JobStatus
from jasna.gui.processor import ProgressUpdate
from jasna.gui.saved_queue import job_from_dict
from jasna.locales import t
from jasna.segments import SegmentRange

SETTINGS = AppSettings(auto_segments=True, detection_score_threshold=0.5, vr_mode="off", deinterlace="off")


@pytest.fixture
def scanning_session(fake_job_pipelines, monkeypatch):
    """Video jobs scan with a ``BrightnessDetector`` (white is a mosaic) on the GPU; returns it."""
    import torch

    detector = BrightnessDetector()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    monkeypatch.setattr(
        "jasna.gui.processor.build_video_session",
        lambda *_a, **_k: FixedDetectorSession(device=device, restoration_pipeline=None, log_callback=None, detector=detector),
    )
    return detector


def _run(tmp_path, job, settings=SETTINGS, **callbacks):
    processor = gui_processor(**callbacks)
    processor.start(job_queue([job]), settings, str(tmp_path / "out"), "{original}_restored.mp4", presets={})
    processor.join(30)
    assert not processor.is_running()


def _times(segments) -> list[tuple[float, float]]:
    return [(segment.start, segment.end) for segment in segments]


@requires_gpu
def test_the_scenes_a_scan_finds_are_kept_on_the_job_and_restored(
    tmp_path, scanning_session, fake_job_pipelines, monkeypatch
):
    from jasna.gui import processor

    plans = []
    find = processor.find_mosaic_segments

    def scan(*args, **kwargs):
        plans.append(find(*args, **kwargs))
        return plans[-1]

    monkeypatch.setattr(processor, "find_mosaic_segments", scan)
    job = JobItem(path=write_scene_source(tmp_path / "clip.mp4", [("black", 2), ("white", 2), ("black", 2)]))
    found: list[tuple[JobItem, tuple]] = []
    updates: list[ProgressUpdate] = []

    _run(tmp_path, job, on_segments_found=lambda *args: found.append(args), on_progress=updates.append)

    assert job.status is JobStatus.COMPLETED
    assert _times(job.segments) == [pytest.approx((2.0, 4.0))]
    assert found == [(job, job.segments)]
    assert fake_job_pipelines.built[0].segment_job is plans[0]
    assert plans[0].splice_plan.segments == job.segments
    assert [job_from_dict(entry.job).segments for entry in load_history()] == [job.segments]  # Queue again
    scan = [update.stage for update in updates if update.stage is not None]
    assert {stage.name for stage in scan} == {"find_segments"} and scan[-1].fraction == 1.0


@requires_gpu
def test_a_video_without_mosaics_is_skipped_without_an_output(tmp_path, scanning_session, fake_job_pipelines):
    job = JobItem(path=write_scene_source(tmp_path / "clip.mp4", [("black", 3)]))
    updates: list[ProgressUpdate] = []

    _run(tmp_path, job, on_progress=updates.append)

    assert job.status is JobStatus.SKIPPED
    assert updates[-1].message == t("job_no_mosaics")
    assert fake_job_pipelines.built == []
    assert not (tmp_path / "out" / "clip_restored.mp4").exists()
    assert [entry.status for entry in load_history()] == [JobStatus.SKIPPED]


def test_hand_set_ranges_are_restored_without_a_scan(tmp_path, scanning_session, fake_job_pipelines):
    ranges = (SegmentRange(1.0, 2.0),)
    job = JobItem(path=write_scene_source(tmp_path / "clip.mp4", [("white", 3)]), segments=ranges)

    _run(tmp_path, job)

    assert job.status is JobStatus.COMPLETED
    assert scanning_session.batch_sizes == []
    assert job.segments == fake_job_pipelines.built[0].segment_job.splice_plan.segments == ranges


def test_a_video_that_would_be_encoded_again_whole_is_restored_whole_without_a_scan(
    tmp_path, scanning_session, fake_job_pipelines
):
    job = JobItem(path=write_scene_source(tmp_path / "clip.mp4", [("black", 1), ("white", 1)]))
    updates: list[ProgressUpdate] = []

    _run(tmp_path, job, settings=replace(SETTINGS, video_encoder="cpu"), on_progress=updates.append)

    assert job.status is JobStatus.COMPLETED
    assert scanning_session.batch_sizes == []
    assert job.segments == () and fake_job_pipelines.built[0].segment_job is None
    assert [update.resumable for update in updates if update.resumable is not None] == [True, False]


def _fail_restoring(_pipeline) -> None:
    raise RuntimeError("the encoder went away")


@requires_gpu
def test_the_row_and_the_saved_queue_keep_the_ranges_a_scan_found_for_a_retry(
    jasna_app, scanning_session, fake_job_pipelines, tmp_path, monkeypatch
):
    from jasna.gui import engine_preflight
    from jasna.gui.engine_preflight import EnginePreflightResult
    from jasna.gui.saved_queue import load_queue

    monkeypatch.setattr(engine_preflight, "run_engine_preflight", lambda _settings, _jobs: EnginePreflightResult(requirements=()))
    fake_job_pipelines.restore = _fail_restoring  # a failed job stays in the saved queue to be retried
    jasna_app._settings_panel._apply(SETTINGS)
    path = write_scene_source(tmp_path / "clip.mp4", [("black", 2), ("white", 2), ("black", 2)])
    jasna_app._queue_panel.add_jobs([JobItem(path=path, duration_seconds=6.0)])

    jasna_app._on_start()
    jasna_app._processor.join(30)
    jasna_app._main_thread._run_pending()

    assert jasna_app._queue_panel.job_queue[0].status is JobStatus.ERROR
    row = jasna_app._queue_panel._job_widgets[0]
    summary = t("segments_summary_percent", count=1, seconds=2.0, percent=2.0 / 6.0 * 100)
    assert row._segment_summary_text == summary  # the label itself is shortened to the unshown window's width
    assert [_times(job.segments) for job in load_queue()] == [[pytest.approx((2.0, 4.0))]]
