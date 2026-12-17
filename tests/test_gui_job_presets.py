# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox

import pytest

from factories import gui_processor, job_queue, pick
from jasna.accelerator import AcceleratorVendor
from jasna.gui import engine_preflight, preset_bar
from jasna.gui.engine_preflight import EnginePreflightResult
from jasna.gui.gpu_support import GpuSupport, fit_to_gpu
from jasna.gui.job_list_item import shorten_to_width
from jasna.locales import t
from jasna.gui.models import AppSettings, JobItem, JobStatus, PresetManager, job_settings
from jasna.gui.queue_panel import QueuePanel
from jasna.gui.saved_queue import load_queue
from jasna.gui.start_flow import jobs_by_preset
from jasna.gui.validation import output_errors, validate_gui_start
from jasna.gui.video_session import restorer_session_key
from jasna.segments import SegmentRange

PANEL = AppSettings(codec="h264")
NIGHT = AppSettings(restoration_model="none")


@pytest.mark.parametrize(
    ("preset", "expected"),
    [(None, (None, PANEL)), ("Night", ("Night", NIGHT)), ("Gone", (None, PANEL))],
    ids=["current-settings", "pinned", "preset-gone"],
)
def test_job_runs_with_the_settings_panel_or_its_pinned_preset(preset, expected) -> None:
    assert job_settings(PANEL, preset, {"Night": NIGHT}.get) == expected


def test_start_checks_group_videos_by_the_settings_they_run_with() -> None:
    jobs = [
        JobItem(Path("a.mp4")),
        JobItem(Path("b.mp4"), preset="Night"),
        JobItem(Path("c.mp4"), preset="Gone"),
        JobItem(Path("d.mp4"), preset="Night"),
    ]

    assert jobs_by_preset(PANEL, jobs, {"Night": NIGHT}.get) == [
        (None, PANEL, [jobs[0], jobs[2]]),
        ("Night", NIGHT, [jobs[1], jobs[3]]),
    ]


def test_queue_uses_each_jobs_output_pattern_before_checking_for_conflicts(tmp_path, fake_job_pipelines):
    output = tmp_path / "out"
    output.mkdir()
    (output / "a_良好.mp4").touch()
    jobs = [
        JobItem(tmp_path / "a.mkv", preset="Night"),
        JobItem(tmp_path / "b.mkv"),
        JobItem(tmp_path / "c.mkv", preset="Default"),
    ]
    for job in jobs:
        job.path.touch()
    presets = {"Night": AppSettings(output_pattern="{original}_良好.mp4"), "Default": AppSettings()}
    processor = gui_processor()
    processor.start(
        job_queue(jobs), AppSettings(output_pattern="{original}_preview.mkv"),
        str(output), "{original}_queue.mp4", presets=presets,
    )
    processor.join()
    assert [job.status for job in jobs] == [JobStatus.COMPLETED] * 3
    assert [job.output_path for job in jobs] == [
        output / "a_良好 (1).mp4", output / "b_preview.mkv", output / "c_queue.mp4",
    ]


@pytest.mark.parametrize("pattern", ["../elsewhere/{original}.mp4", r"C:\out\{original}.mp4"])
def test_preset_filename_cannot_redirect_the_output_folder(pattern):
    errors = validate_gui_start(AppSettings(output_pattern=pattern), [], ltx_available=True)
    assert t("error_preset_output_pattern") in errors


@pytest.mark.parametrize("pattern", ["../elsewhere/{original}.mp4", r"C:\out\{original}.mp4"])
def test_queue_filename_cannot_redirect_the_output_folder(pattern):
    assert output_errors([], "", pattern) == [t("error_queue_output_pattern")]


FIXED_NAME = AppSettings(output_pattern="restored.mp4", file_conflict="overwrite")


@pytest.mark.parametrize(
    ("names", "panel", "presets", "shared_output"),
    [
        (["a.mkv"], FIXED_NAME, [None], None),
        (["a.mkv", "b.mkv"], FIXED_NAME, [None, None], "restored.mp4"),
        (["a.mkv", "b.mkv"], replace(FIXED_NAME, file_conflict="auto_rename"), [None, None], None),
        (["a.mkv", "b.mkv"], replace(FIXED_NAME, file_conflict="skip"), [None, None], None),
        (["a.mkv", "a.mp4"], AppSettings(file_conflict="overwrite"), [None, None], "a_restored.mp4"),
        (["a.mkv", "b.mkv"], AppSettings(file_conflict="overwrite"), [None, None], None),
        (["a.mkv", "b.mkv"], replace(FIXED_NAME, file_conflict="auto_rename"), [None, "Fixed"], "restored.mp4"),
    ],
    ids=[
        "one-video-fixed-name", "two-videos-fixed-name", "auto-rename", "skip", "same-name-other-extension",
        "different-names", "one-of-them-overwrites",
    ],
)
def test_start_refuses_videos_that_would_overwrite_each_others_output(tmp_path, names, panel, presets, shared_output):
    jobs = [JobItem(tmp_path / name, preset=preset) for name, preset in zip(names, presets)]
    runs = jobs_by_preset(panel, jobs, {"Fixed": FIXED_NAME}.get)

    errors = output_errors(runs, str(tmp_path / "out"), "{original}_restored.mp4")

    expected = [t("error_same_output", files=", ".join(names), output=shared_output)] if shared_output else []
    assert errors == expected


def test_start_reports_videos_that_would_overwrite_each_other_and_does_not_run(
    jasna_app, fake_job_pipelines, tmp_path, monkeypatch
):
    errors: list[str] = []
    monkeypatch.setattr(messagebox, "showerror", lambda _title, message, **_kwargs: errors.append(message))
    jasna_app._preset_manager.create_preset("Fixed", FIXED_NAME)
    jasna_app._offer_presets()
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).write_bytes(b"")
    jasna_app._queue_panel.add_jobs(JobItem(path=tmp_path / name, preset="Fixed") for name in ("a.mp4", "b.mp4"))

    jasna_app._on_start()

    assert len(errors) == 1 and t("error_same_output", files="a.mp4, b.mp4", output="restored.mp4") in errors[0]
    assert not jasna_app._processor.is_running()
    assert [job.status for job in jasna_app._queue_panel.get_jobs()] == [JobStatus.PENDING] * 2


def test_conflict_mark_follows_the_saved_pattern_for_pinned_rows_and_the_panel_for_others(jasna_app, tmp_path):
    panel = jasna_app._queue_panel
    settings = jasna_app._settings_panel
    bar = settings._preset_bar
    jasna_app._preset_manager.create_preset("Night", AppSettings(output_pattern="{original}_night.mp4"))
    jasna_app._offer_presets()
    source = tmp_path / "clip.mp4"
    source.touch()
    (tmp_path / "clip_night.mp4").touch()
    job = JobItem(source)
    panel.add_jobs([job])
    assert not job.has_conflict
    bar.load("Night")
    assert job.has_conflict
    bar.load("Default")
    assert not job.has_conflict
    pick(panel._job_widgets[0]._preset_menu, "Night")
    assert job.has_conflict
    panel._set_pending_presets("Default")
    assert not job.has_conflict
    panel._set_pending_presets("Night")
    bar.load("Night")
    settings._encoding_section._widgets["output_pattern"].delete(0, "end")
    assert job.has_conflict
    bar._on_save()
    assert not job.has_conflict
    bar._on_reset()
    assert PresetManager().get_preset("Night").output_pattern == ""


@pytest.mark.parametrize(
    ("changes", "same_session"),
    [
        ({"detection_model": "lada-yolo-v2", "detection_score_threshold": 0.6}, True),
        ({"restoration_model": "none"}, False),
        ({"max_clip_size": 60}, False),
        ({"output_pattern": "{original}_night.mp4"}, True),
    ],
)
def test_processor_keeps_its_restoration_session_only_while_the_restorer_settings_match(
    changes, same_session
) -> None:
    assert (restorer_session_key(replace(AppSettings(), **changes)) == restorer_session_key(AppSettings())) is same_session


def _queue(tk_root, *paths: str) -> QueuePanel:
    panel = QueuePanel(tk_root)
    panel.pack(fill="both", expand=True)
    panel.set_presets({"Default": "", "Night": ""}, "")
    panel.add_jobs(JobItem(path=Path(path)) for path in paths)
    tk_root.update()
    return panel


def test_row_menu_pins_a_waiting_video_and_shows_plain_text_once_it_runs(tk_root) -> None:
    panel = _queue(tk_root, "/tmp/a.mp4")
    changes: list[None] = []
    panel.set_on_jobs_changed(lambda: changes.append(None))
    job, row = panel.get_jobs()[0], panel._job_widgets[0]
    assert row._preset_menu.get() == t("queue_preset_current")

    pick(row._preset_menu, "Night")
    assert (job.preset, len(changes)) == ("Night", 1)

    panel.update_job_status(job.id, JobStatus.PROCESSING)
    tk_root.update()
    assert not row._preset_menu.winfo_ismapped()
    assert (row._preset_label.winfo_ismapped(), row._preset_label.cget("text")) == (True, "Night")

    panel.update_job_status(job.id, JobStatus.COMPLETED)
    panel._requeue_job(job)
    tk_root.update()
    requeued = panel._job_widgets[-1]
    assert (job.preset, requeued._preset_menu.winfo_ismapped(), requeued._preset_menu.get()) == ("Night", True, "Night")


def test_the_row_context_menu_preset_shows_on_the_row(tk_root) -> None:
    panel = _queue(tk_root, "/tmp/a.mp4")
    row = panel._job_widgets[0]

    row._on_preset_picked("Night")

    assert (panel.get_jobs()[0].preset, row._preset_menu.get()) == ("Night", "Night")


def test_preset_for_all_pending_leaves_running_and_finished_videos_alone(tk_root) -> None:
    panel = _queue(tk_root, "/tmp/a.mp4", "/tmp/b.mp4", "/tmp/c.mp4", "/tmp/d.mp4")
    running, waiting, finished, last = panel.get_jobs()
    panel.update_job_status(running.id, JobStatus.PROCESSING)
    panel.update_job_status(finished.id, JobStatus.COMPLETED)

    panel._job_widgets[3]._on_preset_for_all_pending("Night")

    assert [job.preset for job in panel.get_jobs()] == [None, "Night", None, "Night"]
    assert panel._job_widgets[1]._preset_menu.get() == "Night"


def test_a_video_queued_with_a_deleted_preset_uses_the_current_settings(tk_root) -> None:
    panel = _queue(tk_root)

    panel.add_jobs([JobItem(Path("/tmp/a.mp4"), preset="Gone"), JobItem(Path("/tmp/b.mp4"), preset="Night")])

    assert [job.preset for job in panel.get_jobs()] == [None, "Night"]
    assert panel._job_widgets[0]._preset_menu.get() == t("queue_preset_current")


def test_deleting_a_preset_moves_its_videos_back_to_the_current_settings(jasna_app, tmp_path, monkeypatch) -> None:
    video = tmp_path / "a.mp4"
    video.write_bytes(b"")
    bar = jasna_app._settings_panel._preset_bar
    monkeypatch.setattr(preset_bar, "PresetDialog", lambda _parent, create, _taken: create("Night"))
    monkeypatch.setattr(preset_bar, "ConfirmDialog", lambda _parent, _title, _text, delete: delete())
    bar._on_create()
    jasna_app._queue_panel.add_jobs([JobItem(path=video)])
    row = jasna_app._queue_panel._job_widgets[0]
    pick(row._preset_menu, "Night")
    assert [job.preset for job in load_queue()] == ["Night"]

    bar._on_delete()

    assert [job.preset for job in jasna_app._queue_panel.get_jobs()] == [None]
    assert [job.preset for job in load_queue()] == [None]
    assert jasna_app._queue_panel._job_widgets[0]._preset_menu.cget("values") == [t("queue_preset_current"), "Default"]


def test_a_preset_picked_while_the_queue_runs_must_pass_the_start_checks(
    jasna_app, fake_job_pipelines, tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(engine_preflight, "run_engine_preflight", lambda _settings, _jobs: EnginePreflightResult(requirements=()))
    errors: list[str] = []
    monkeypatch.setattr(messagebox, "showerror", lambda _title, message, **_kwargs: errors.append(message))
    jasna_app._preset_manager.create_preset("Broken", AppSettings(post_export_action="command", post_export_command=""))
    jasna_app._preset_manager.create_preset("Night", NIGHT)
    jasna_app._offer_presets()
    started, release = threading.Event(), threading.Event()

    def restore(_pipeline):
        started.set()
        release.wait(5)

    fake_job_pipelines.restore = restore
    for name in ("a.mp4", "b.mp4"):
        (tmp_path / name).write_bytes(b"")
    jasna_app._queue_panel.add_jobs(JobItem(path=tmp_path / name) for name in ("a.mp4", "b.mp4"))
    jasna_app._on_start()
    assert started.wait(5)
    waiting, row = jasna_app._queue_panel.get_jobs()[1], jasna_app._queue_panel._job_widgets[1]

    try:
        pick(row._preset_menu, "Broken")
        assert (waiting.preset, row._preset_menu.get()) == (None, t("queue_preset_current"))
        assert errors == [t("error_post_export_command_required")]
        pick(row._preset_menu, "Night")
        assert waiting.preset == "Night"
    finally:
        release.set()
        jasna_app._processor.join()


SAVED_FOR_ANOTHER_GPU = AppSettings(
    ltx_fast=True, decode_backend="vali", upscale_model="rtx-super-res", secondary_restoration="tvai", frame_generation="2x"
)


@pytest.mark.parametrize(
    ("gpu", "changes"),
    [
        (GpuSupport(AcceleratorVendor.NVIDIA, blackwell=True, frame_generation=True), {}),
        (
            GpuSupport(AcceleratorVendor.NVIDIA, blackwell=False, frame_generation=False),
            {"ltx_fast": False, "frame_generation": "none"},
        ),
        (
            GpuSupport(AcceleratorVendor.AMD, blackwell=False, frame_generation=False),
            {
                "ltx_fast": False, "decode_backend": "auto", "upscale_model": "none",
                "secondary_restoration": "none", "frame_generation": "none",
            },
        ),
    ],
    ids=["blackwell", "older-nvidia", "amd"],
)
def test_saved_preset_drops_what_this_gpu_cannot_use(gpu, changes) -> None:
    assert fit_to_gpu(SAVED_FOR_ANOTHER_GPU, gpu) == replace(SAVED_FOR_ANOTHER_GPU, **changes)


def test_pinned_preset_is_fitted_to_this_gpu_like_the_settings_panel(jasna_app, monkeypatch) -> None:
    monkeypatch.setattr("sys.platform", "linux")
    monkeypatch.setattr("platform.release", lambda: "6.8.0-generic")
    jasna_app._preset_manager.create_preset("Night", replace(NIGHT, upscale_model="dlss5"))

    assert jasna_app._presets_for_this_gpu()["Night"] == NIGHT
    jasna_app._settings_panel._apply(replace(NIGHT, upscale_model="dlss5"))
    assert jasna_app._settings_panel.get_settings().upscale_model == "none"


@pytest.mark.parametrize(
    ("width", "shortened"),
    [(100, "2 ranges • 1.6s"), (10, "2 ra…"), (2, "…")],
)
def test_range_summary_is_cut_with_an_ellipsis_to_fit(width, shortened) -> None:
    assert shorten_to_width("2 ranges • 1.6s", width, lambda text: len(text) * 2) == shortened


def test_long_range_summary_is_shortened_so_the_preset_menu_fits(tk_root) -> None:
    tk_root.geometry("420x400")
    panel = _queue(tk_root)
    panel.add_jobs([
        JobItem(path=Path("/tmp/a.mp4"), duration_seconds=3600.0, segments=tuple(
            SegmentRange(start, start + 7.5) for start in range(0, 600, 10)
        )),
    ])
    tk_root.update()
    row = panel._job_widgets[0]

    assert row._segment_summary.cget("text").endswith("…")
    assert row._preset_menu.winfo_width() == row._preset_menu.winfo_reqwidth()
