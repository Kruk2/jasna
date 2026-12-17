# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from jasna.gui.models import AppSettings, JobItem, JobStatus
from jasna.gui.processor import ProgressUpdate
from jasna.gui.saved_queue import (
    claim_saved_queue,
    get_queue_path,
    job_from_dict,
    job_to_dict,
    load_queue,
    save_queue,
)
from jasna.segments import SegmentRange, SegmentRestoration


def _video(path: Path) -> Path:
    path.write_bytes(b"")
    return path


def _job_options(job: JobItem) -> tuple:
    return (
        job.path,
        job.duration_seconds,
        job.segments,
        job.detection_model,
        job.detection_score_threshold,
        job.vr_projection,
        job.preset,
        job.unfinished_output,
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {
            "duration_seconds": 90.5,
            "segments": (
                SegmentRange(1, 2),
                SegmentRange(3, 4.5, SegmentRestoration("ltx", 7)),
                SegmentRange(5, 6, SegmentRestoration("basicvsrpp", None)),
            ),
            "detection_model": "rfdetr-v5",
            "detection_score_threshold": 0.5,
            "vr_projection": "fisheye",
            "preset": "Night",
            "unfinished_output": Path("out") / "a_restored (1).mp4",
        },
    ],
    ids=["plain", "edited"],
)
def test_job_keeps_its_options_through_the_saved_queue(options) -> None:
    job = JobItem(path=Path("videos") / "a.mp4", status=JobStatus.ERROR, progress=0.4, **options)

    restored = job_from_dict(json.loads(json.dumps(job_to_dict(job))))

    assert _job_options(restored) == _job_options(job)
    assert (restored.status, restored.progress) == (JobStatus.PENDING, 0.0)


def test_queue_saved_before_per_video_presets_follows_the_settings_panel(user_config_dir, tmp_path) -> None:
    saved = job_to_dict(JobItem(path=_video(tmp_path / "a.mp4")))
    del saved["preset"]
    get_queue_path().parent.mkdir(parents=True)
    get_queue_path().write_text(json.dumps({"format": 1, "jobs": [saved]}))

    assert [(job.path, job.preset) for job in load_queue()] == [(tmp_path / "a.mp4", None)]


def test_saved_queue_keeps_unfinished_items_in_order_as_pending(user_config_dir, tmp_path) -> None:
    save_queue([JobItem(path=_video(tmp_path / f"{status.value}.mp4"), status=status) for status in JobStatus])

    restored = load_queue()

    assert [job.path.name for job in restored] == ["pending.mp4", "processing.mp4", "error.mp4"]
    assert {job.status for job in restored} == {JobStatus.PENDING}


def test_restored_queue_leaves_out_files_that_are_gone(user_config_dir, tmp_path) -> None:
    kept = _video(tmp_path / "kept.mp4")
    save_queue([JobItem(path=tmp_path / "gone.mp4"), JobItem(path=kept)])

    assert [job.path for job in load_queue()] == [kept]


def test_no_saved_queue_restores_nothing(user_config_dir) -> None:
    assert load_queue() == []


def _with_job(**changes) -> dict:
    job = job_to_dict(JobItem(path=Path("a.mp4"), segments=(SegmentRange(1, 2, SegmentRestoration("ltx", 3)),)))
    return {"format": 1, "jobs": [{**job, **changes}]}


def _with_segment(**changes) -> dict:
    data = _with_job()
    data["jobs"][0]["segments"][0].update(changes)
    return data


@pytest.mark.parametrize(
    "content",
    [
        b"{not json",
        b"\xff\xfe",
        json.dumps([]).encode(),
        json.dumps({"format": 2, "jobs": []}).encode(),
        json.dumps({"format": 1, "jobs": [{"path": "a.mp4"}]}).encode(),
        json.dumps(_with_job(path=None)).encode(),
        json.dumps(_with_job(detection_score_threshold="high")).encode(),
        json.dumps(_with_job(preset=3)).encode(),
        json.dumps(_with_segment(end=0.5)).encode(),
        json.dumps(_with_segment(restoration={"model": "other", "ltx_seed": None})).encode(),
        json.dumps(_with_segment(restoration={"model": "ltx", "ltx_seed": None})).encode(),
    ],
    ids=[
        "not-json", "not-utf8", "not-an-object", "other-format", "missing-keys", "no-path",
        "bad-threshold", "bad-preset", "empty-range", "unknown-model", "ltx-without-seed",
    ],
)
def test_unreadable_saved_queue_restores_nothing(user_config_dir, tmp_path, content) -> None:
    (tmp_path / "a.mp4").write_bytes(b"")
    get_queue_path().parent.mkdir(parents=True)
    get_queue_path().write_bytes(content)

    assert load_queue() == []


def test_queue_comes_back_in_a_new_window(make_jasna_app, tmp_path) -> None:
    first = make_jasna_app()
    first._preset_manager.create_preset("Night", AppSettings(restoration_model="none"))
    first._offer_presets()
    videos = [_video(tmp_path / name) for name in ("b.mp4", "a.mp4", "c.mp4")]
    segments = (SegmentRange(1, 2, SegmentRestoration("ltx", 3)),)
    first._queue_panel.add_jobs([
        JobItem(path=videos[0], segments=segments, detection_score_threshold=0.6, preset="Night"),
        JobItem(path=videos[1]),
        JobItem(path=videos[2]),
    ])
    first._on_close()
    videos[2].unlink()

    second = make_jasna_app()

    restored = [
        (job.path, job.segments, job.detection_score_threshold, job.preset) for job in second._queue_panel.get_jobs()
    ]
    assert restored == [(videos[0], segments, 0.6, "Night"), (videos[1], (), None, None)]
    assert second._queue_panel._job_widgets[0]._preset_menu.get() == "Night"


def test_restored_video_whose_preset_is_gone_follows_the_settings_panel(make_jasna_app, tmp_path) -> None:
    save_queue([JobItem(path=_video(tmp_path / "a.mp4"), preset="Gone")])

    app = make_jasna_app()

    assert [job.preset for job in app._queue_panel.get_jobs()] == [None]
    assert [job.preset for job in load_queue()] == [None]


@pytest.mark.parametrize("ending", [JobStatus.COMPLETED, JobStatus.SKIPPED])
def test_finished_job_leaves_the_saved_queue_while_the_queue_runs(jasna_app, tmp_path, ending) -> None:
    videos = [_video(tmp_path / name) for name in ("a.mp4", "b.mp4")]
    jasna_app._queue_panel.add_jobs(JobItem(path=video) for video in videos)
    finished = jasna_app._queue_panel.get_jobs()[0]

    jasna_app._handle_progress(ProgressUpdate(job_id=finished.id, status=ending))

    assert [job.path for job in load_queue()] == videos[1:]


def test_only_one_running_window_owns_the_saved_queue(user_config_dir) -> None:
    owner = claim_saved_queue()
    assert owner is not None
    assert claim_saved_queue() is None

    os.close(owner)

    next_owner = claim_saved_queue()
    assert next_owner is not None
    os.close(next_owner)


def test_window_opened_while_another_owns_the_saved_queue_starts_empty_and_leaves_it_alone(
    make_jasna_app, tmp_path
) -> None:
    videos = [_video(tmp_path / name) for name in ("a.mp4", "b.mp4")]
    save_queue([JobItem(path=videos[0])])
    other_window = claim_saved_queue()

    app = make_jasna_app()
    started_with = app._queue_panel.get_jobs()
    app._queue_panel.add_jobs([JobItem(path=videos[1])])
    app._on_close()
    os.close(other_window)

    assert started_with == []
    assert [job.path for job in load_queue()] == [videos[0]]
