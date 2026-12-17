# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import queue
import subprocess

import pytest

from jasna.gui.segment_preview import (
    PreviewFrame,
    PreviewFullFrame,
    PreviewKeyframes,
    PreviewLoaded,
    SegmentPreviewWorker,
)
from jasna.os_utils import resolve_executable, subprocess_no_window_kwargs


def _make_preview_source(path) -> None:
    subprocess.run(
        [
            resolve_executable("ffmpeg"),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=12:duration=1",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
        **subprocess_no_window_kwargs(),
    )


def _make_variable_rate_preview_source(path) -> None:
    subprocess.run(
        [
            resolve_executable("ffmpeg"),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=10:duration=1",
            "-vf",
            r"setpts=if(lt(N\,5)\,N/(10*TB)\,(N+5)/(10*TB))",
            "-fps_mode",
            "vfr",
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
        **subprocess_no_window_kwargs(),
    )


def _next_event(worker, event_type):
    while True:
        event = worker.events.get(timeout=5)
        if isinstance(event, event_type):
            return event


def test_preview_worker_loads_seeks_and_decodes_sequentially(tmp_path) -> None:
    source = tmp_path / "preview.mp4"
    _make_preview_source(source)
    worker = SegmentPreviewWorker(source, max_size=(80, 80))
    worker.start()

    try:
        loaded = _next_event(worker, PreviewLoaded)
        assert loaded.metadata.duration == 1

        worker.seek(0.5)
        sought = _next_event(worker, PreviewFrame)
        assert sought.seconds == 0.5
        assert sought.image.width <= 80
        assert sought.image.height <= 80

        worker.next_frame()
        following = _next_event(worker, PreviewFrame)
        assert following.seconds > sought.seconds
    finally:
        worker.close()


def test_preview_worker_seeks_to_a_keyframe_of_an_mpeg_ts_source(tmp_path) -> None:
    source = tmp_path / "preview.ts"
    subprocess.run(
        [
            resolve_executable("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=12:duration=3",
            "-c:v", "libx264", "-g", "12", "-keyint_min", "12", "-bf", "3", "-x264-params", "scenecut=0",
            str(source),
        ],
        check=True,
        **subprocess_no_window_kwargs(),
    )
    worker = SegmentPreviewWorker(source, max_size=(80, 80))
    worker.start()

    try:
        _next_event(worker, PreviewLoaded)
        worker.seek(1.0)
        assert _next_event(worker, PreviewFrame).seconds == 1.0
        worker.previous_frame(1.0)
        assert _next_event(worker, PreviewFrame).seconds == pytest.approx(1.0 - 1 / 12)
    finally:
        worker.close()


def test_preview_worker_coalesces_pending_seeks() -> None:
    worker = SegmentPreviewWorker("unused.mp4")

    first_generation = worker.seek(1)
    second_generation = worker.seek(2)

    command = worker._commands.get_nowait()
    assert command.seconds == 2
    assert command.generation == second_generation
    assert second_generation == first_generation + 1
    with pytest.raises(queue.Empty):
        worker._commands.get_nowait()
    worker.close()


def test_preview_worker_finds_exact_previous_vfr_frame(tmp_path) -> None:
    source = tmp_path / "variable-rate-preview.mp4"
    _make_variable_rate_preview_source(source)
    worker = SegmentPreviewWorker(source, max_size=(80, 80))
    worker.start()

    try:
        _next_event(worker, PreviewLoaded)
        worker.seek(1.0)
        current = _next_event(worker, PreviewFrame)
        assert current.seconds == pytest.approx(1.0)

        worker.previous_frame(current.seconds)
        previous = _next_event(worker, PreviewFrame)

        assert previous.seconds == pytest.approx(0.4)
    finally:
        worker.close()


def test_grab_full_returns_native_resolution_of_shown_frame(tmp_path) -> None:
    source = tmp_path / "preview.mp4"
    _make_preview_source(source)
    worker = SegmentPreviewWorker(source, max_size=(80, 80))

    worker.start()

    try:
        _next_event(worker, PreviewLoaded)
        worker.seek(0.5)
        shown = _next_event(worker, PreviewFrame)
        assert shown.image.width <= 80

        worker.grab_full()
        full = _next_event(worker, PreviewFullFrame)
        assert (full.image.width, full.image.height) == (160, 90)
        assert full.seconds == shown.seconds
    finally:
        worker.close()


def test_grab_full_asked_before_a_seek_is_answered_with_the_sought_frame(tmp_path) -> None:
    source = tmp_path / "preview.mp4"
    _make_preview_source(source)
    worker = SegmentPreviewWorker(source, max_size=(80, 80))
    worker.start()

    try:
        _next_event(worker, PreviewLoaded)
        worker.grab_full()
        worker.seek(0.5)

        full = _next_event(worker, PreviewFullFrame)
        assert (full.image.width, full.image.height) == (160, 90)
        assert full.seconds == 0.5
    finally:
        worker.close()


@pytest.mark.parametrize(("vr_mode", "size"), [("sbs", (70, 80)), ("tb", (80, 22))])
def test_preview_worker_shows_the_left_eye_of_explicit_vr(tmp_path, vr_mode, size) -> None:
    source = tmp_path / "vr-preview.mp4"
    _make_preview_source(source)
    worker = SegmentPreviewWorker(
        source,
        max_size=(80, 80),
        vr_mode=vr_mode,
    )
    worker.start()

    try:
        _next_event(worker, PreviewLoaded)
        worker.seek(0.0)
        frame = _next_event(worker, PreviewFrame)

        assert frame.image.size == size
    finally:
        worker.close()


def test_preview_worker_reports_keyframe_probe_failure(tmp_path) -> None:
    source = tmp_path / "preview.mp4"
    _make_preview_source(source)
    worker = SegmentPreviewWorker(source, max_size=(80, 80))
    worker.start()

    try:
        keyframes = _next_event(worker, PreviewKeyframes)
        assert keyframes.index is None
        assert keyframes.error == "No random-access video keyframes were found"
    finally:
        worker.close()
