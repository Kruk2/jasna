from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import customtkinter as ctk
import pytest

from factories import gui_processor, job_queue
from jasna.gui import job_history
from jasna.gui.components import ConfirmDialog
from jasna.gui.history_dialog import HistoryDialog
from jasna.gui.job_history import (
    HistoryEntry,
    add_to_history,
    entry_from_job,
    format_period,
    get_history_path,
    load_history,
)
from jasna.gui.locales import t
from jasna.gui.models import AppSettings, JobItem, JobStatus
from jasna.gui.processor import ProgressUpdate
from jasna.gui.saved_queue import job_to_dict
from jasna.segments import SegmentRange, SegmentRestoration


def _video(path: Path) -> Path:
    path.write_bytes(b"")
    return path


def _started_job(path: Path, **options) -> JobItem:
    job = JobItem(path=path, **options)
    job.begin_processing(datetime(2026, 12, 2, 1, 14).timestamp())
    return job


def _widgets(widget, kind) -> list:
    found = [widget] if isinstance(widget, kind) else []
    for child in widget.winfo_children():
        found += _widgets(child, kind)
    return found


def _entry(tmp_path: Path, name: str, **fields) -> HistoryEntry:
    values = dict(
        input=tmp_path / name,
        output=tmp_path / f"restored_{name}",
        status=JobStatus.COMPLETED,
        started_at=datetime(2026, 12, 2, 1, 14).timestamp(),
        ended_at=datetime(2026, 12, 2, 3, 52).timestamp(),
        active_seconds=2 * 3600 + 31 * 60,
        preset=None,
        error="",
        log=None,
        job=job_to_dict(JobItem(path=tmp_path / name)),
    )
    return HistoryEntry(**(values | fields))


def test_entry_keeps_its_fields_through_the_history_file(user_config_dir, tmp_path) -> None:
    job = _started_job(
        tmp_path / "a.mp4",
        segments=(SegmentRange(1, 2, SegmentRestoration("ltx", 7)),),
        preset="Night",
    )
    job.output_path = tmp_path / "a_restored.mp4"
    entry = entry_from_job(job, JobStatus.COMPLETED, "", ended_at=job.started_at + 60, active_seconds=42.5)

    add_to_history(entry)

    assert load_history() == [entry]


def test_history_keeps_the_newest_entries(user_config_dir, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(job_history, "HISTORY_LIMIT", 3)
    entries = [_entry(tmp_path, f"{index}.mp4") for index in range(4)]

    for entry in entries:
        add_to_history(entry)

    assert load_history() == entries[:0:-1]


def test_unreadable_history_reads_as_empty_with_a_warning(user_config_dir, caplog) -> None:
    path = get_history_path()
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        assert load_history() == []
    assert "Could not read the job history" in caplog.text


def test_a_bad_entry_is_dropped_and_the_others_kept(user_config_dir, tmp_path, caplog) -> None:
    kept = _entry(tmp_path, "a.mp4")
    add_to_history(kept)
    data = json.loads(get_history_path().read_text(encoding="utf-8"))
    data["entries"].append({"input": "b.mp4"})
    get_history_path().write_text(json.dumps(data), encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        assert load_history() == [kept]
    assert "Dropped an unreadable job history entry" in caplog.text


@pytest.mark.parametrize("content", ["{not json", '{"format": 99, "entries": []}'], ids=["broken", "newer-format"])
def test_an_unreadable_history_is_moved_aside_before_the_next_job_is_saved(user_config_dir, tmp_path, content) -> None:
    path = get_history_path()
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    entry = _entry(tmp_path, "a.mp4")

    add_to_history(entry)

    assert load_history() == [entry]
    assert path.with_name("history.json.bad").read_text(encoding="utf-8") == content


def test_a_history_folder_that_cannot_be_made_is_only_logged(user_config_dir, tmp_path, caplog) -> None:
    user_config_dir.parent.mkdir(parents=True)
    user_config_dir.write_bytes(b"")

    with caplog.at_level(logging.WARNING):
        add_to_history(_entry(tmp_path, "a.mp4"))

    assert "Could not save the job history" in caplog.text


def test_failed_job_keeps_the_first_error_line_and_its_log_only_when_written(tmp_path) -> None:
    job = _started_job(tmp_path / "a.mp4")
    job.unfinished_output = tmp_path / "a_restored.mp4"
    message = "x" * 300 + "\nTraceback (most recent call last):"

    without_log = entry_from_job(job, JobStatus.ERROR, message, ended_at=job.started_at, active_seconds=0.0)
    (tmp_path / "a_restored.log").write_text("log", encoding="utf-8")
    with_log = entry_from_job(job, JobStatus.ERROR, message, ended_at=job.started_at, active_seconds=0.0)

    assert (without_log.output, without_log.error, without_log.log) == (job.unfinished_output, "x" * 200, None)
    assert with_log.log == tmp_path / "a_restored.log"


def test_period_names_the_end_day_only_when_it_changes() -> None:
    start = datetime(2026, 12, 2, 23, 14).timestamp()

    assert format_period(start, datetime(2026, 12, 2, 23, 52).timestamp()) == "2026-12-02 23:14 → 23:52"
    assert format_period(start, datetime(2026, 12, 3, 1, 5).timestamp()) == "2026-12-02 23:14 → 2026-12-03 01:05"


def test_a_failed_job_reaches_the_history_with_its_first_error_line(tmp_path, fake_job_pipelines) -> None:
    def fail(_pipeline):
        raise RuntimeError("CUDA out of memory\nmore")

    fake_job_pipelines.restore = fail
    job = JobItem(path=_video(tmp_path / "a.mp4"))
    processor = gui_processor()

    processor.start(job_queue([job]), AppSettings(), str(tmp_path), "{original}_restored.mp4", presets={})
    processor.join()

    [entry] = load_history()
    assert (entry.input, entry.status, entry.error, entry.preset) == (job.path, JobStatus.ERROR, "CUDA out of memory", None)
    assert (entry.started_at, entry.active_seconds) == (job.started_at, job.elapsed_seconds)


def test_a_history_that_cannot_be_saved_still_completes_the_job(
    tmp_path, user_config_dir, fake_job_pipelines, caplog
) -> None:
    user_config_dir.parent.mkdir(parents=True)
    user_config_dir.write_bytes(b"")
    job = JobItem(path=_video(tmp_path / "a.mp4"))
    updates: list[ProgressUpdate] = []
    processor = gui_processor(on_progress=updates.append)

    with caplog.at_level(logging.WARNING):
        processor.start(job_queue([job]), AppSettings(), str(tmp_path), "{original}_restored.mp4", presets={})
        processor.join()

    assert (job.status, updates[-1].status) == (JobStatus.COMPLETED, JobStatus.COMPLETED)
    assert "Could not save the job history" in caplog.text


def test_queue_again_adds_a_finished_job_back_once_it_left_the_queue(jasna_app, tmp_path) -> None:
    job = _started_job(_video(tmp_path / "a.mp4"), segments=(SegmentRange(1, 2),))
    add_to_history(entry_from_job(job, JobStatus.ERROR, "", ended_at=job.started_at + 60, active_seconds=60.0))
    original = job_to_dict(job)
    jasna_app._queue_panel.add_jobs([job])

    jasna_app._show_history()
    [dialog] = [w for w in jasna_app.winfo_children() if isinstance(w, HistoryDialog)]
    [queue_again] = [b for b in _widgets(dialog, ctk.CTkButton) if b.cget("text") == t("history_queue_again")]
    queue_again.invoke()
    assert jasna_app._queue_panel.get_jobs() == [job]
    assert (queue_again.cget("text"), queue_again.cget("state")) == (t("history_queue_again"), "normal")

    jasna_app._queue_panel._on_clear_queue()
    queue_again.invoke()

    assert queue_again.cget("text") == t("history_queued")
    [queued] = jasna_app._queue_panel.get_jobs()
    assert queued.status is JobStatus.PENDING
    assert job_to_dict(queued) == original


def test_dialog_rows_show_the_job_and_offer_a_log_only_when_it_exists(tk_root, tmp_path) -> None:
    log = tmp_path / "restored_a.log"
    log.write_text("log", encoding="utf-8")
    entries = [
        _entry(tmp_path, "a.mp4", log=log, preset="Night"),
        _entry(tmp_path, "b.mp4", status=JobStatus.ERROR, error="CUDA out of memory", log=tmp_path / "gone.log"),
    ]

    dialog = HistoryDialog(tk_root, entries, on_queue_again=lambda entry: True, on_clear=lambda: None)

    labels = [label.cget("text") for label in _widgets(dialog, ctk.CTkLabel)]
    buttons = [button.cget("text") for button in _widgets(dialog, ctk.CTkButton)]
    assert "b.mp4 → restored_b.mp4" in labels
    assert "CUDA out of memory" in labels
    assert t(
        "history_details", period="2026-12-02 01:14 → 03:52", active="2h 31m", preset=t("queue_preset_current")
    ) in labels
    assert buttons.count(t("history_open_log")) == 1


def test_dialog_shows_long_histories_in_steps(tk_root, tmp_path) -> None:
    dialog = HistoryDialog(
        tk_root, [_entry(tmp_path, f"{index}.mp4") for index in range(51)], lambda entry: True, lambda: None
    )

    def button_texts():
        return [button.cget("text") for button in _widgets(dialog, ctk.CTkButton) if button.winfo_manager()]

    assert button_texts().count(t("history_open_folder")) == 50
    [show_more] = [b for b in _widgets(dialog, ctk.CTkButton) if b.cget("text") == t("history_show_more")]
    show_more.invoke()
    assert button_texts().count(t("history_open_folder")) == 51
    assert t("history_show_more") not in button_texts()


def test_dialog_keeps_its_grab_after_clearing(tk_root, tmp_path) -> None:
    cleared = []
    dialog = HistoryDialog(tk_root, [_entry(tmp_path, "a.mp4")], lambda entry: True, lambda: cleared.append(True))

    [clear] = [b for b in _widgets(dialog, ctk.CTkButton) if b.cget("text") == t("btn_clear_history")]
    clear.invoke()
    [confirm] = [w for w in dialog.winfo_children() if isinstance(w, ConfirmDialog)]
    [delete] = [b for b in _widgets(confirm, ctk.CTkButton) if b.cget("text") == t("btn_delete_confirm")]
    delete.invoke()

    assert cleared == [True]
    assert dialog.grab_current() is dialog
    assert t("history_empty") in [label.cget("text") for label in _widgets(dialog, ctk.CTkLabel)]
