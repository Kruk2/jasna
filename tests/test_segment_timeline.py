from __future__ import annotations

from types import SimpleNamespace

import pytest

from jasna.gui.segment_timeline import SegmentTimeline, segment_fill, timeline_seconds_to_x, timeline_x_to_seconds
from jasna.gui.theme import Colors
from jasna.segments import SegmentRange, SegmentRestoration


def test_timeline_coordinate_mapping_round_trips() -> None:
    x = timeline_seconds_to_x(
        35,
        view_start=10,
        view_end=60,
        width=520,
        padding=10,
    )

    assert x == pytest.approx(260)
    assert timeline_x_to_seconds(
        x,
        view_start=10,
        view_end=60,
        width=520,
        padding=10,
    ) == pytest.approx(35)


def test_timeline_x_mapping_clamps_to_visible_range() -> None:
    assert timeline_x_to_seconds(
        -100,
        view_start=20,
        view_end=40,
        width=300,
    ) == 20
    assert timeline_x_to_seconds(
        1000,
        view_start=20,
        view_end=40,
        width=300,
    ) == 40


def _timeline(tk_root) -> SegmentTimeline:
    timeline = SegmentTimeline(
        tk_root,
        duration=10.0,
        fps=30.0,
        on_seek=lambda _seconds: None,
        on_create=lambda _start, _end: None,
        on_select=lambda _index: None,
        on_adjust=lambda _index, _start, _end: None,
    )
    timeline.pack(fill="x")
    tk_root.update()
    timeline.set_data(segments=(SegmentRange(1, 2), SegmentRange(4, 6)), selected_index=0, playhead=0.0)
    return timeline


def _playhead_x(timeline: SegmentTimeline) -> float:
    canvas = timeline._canvas
    (line,) = (item for item in canvas.find_all() if canvas.type(item) == "line")
    return canvas.coords(line)[0]


def test_moving_the_playhead_keeps_the_rest_of_the_timeline_drawn(tk_root) -> None:
    timeline = _timeline(tk_root)
    canvas = timeline._canvas
    lines = {item for item in canvas.find_all() if canvas.type(item) in ("line", "polygon")}
    background = set(canvas.find_all()) - lines

    timeline.set_playhead(5.0)

    assert background <= set(canvas.find_all())
    assert _playhead_x(timeline) == pytest.approx(
        timeline_seconds_to_x(5.0, view_start=0.0, view_end=10.0, width=canvas.winfo_width())
    )


def test_playhead_outside_the_zoomed_view_scrolls_the_view_to_it(tk_root) -> None:
    timeline = _timeline(tk_root)
    timeline.zoom_in()
    timeline.zoom_in()

    timeline.set_playhead(9.0)

    width = timeline._canvas.winfo_width()
    assert 0 < _playhead_x(timeline) < width


def test_ranges_are_coloured_by_their_model() -> None:
    assert segment_fill(SegmentRange(0, 1, SegmentRestoration("ltx", 3))) == Colors.MODEL_LTX
    assert segment_fill(SegmentRange(0, 1, SegmentRestoration("basicvsrpp", None))) == Colors.PRIMARY
    assert segment_fill(SegmentRange(0, 1)) == Colors.PRIMARY


def _event_at(timeline: SegmentTimeline, seconds: float, *, y: int = 44) -> SimpleNamespace:
    x = timeline_seconds_to_x(
        seconds,
        view_start=timeline._view_start,
        view_end=timeline._view_end,
        width=timeline._canvas.winfo_width(),
    )
    return SimpleNamespace(x=x, y=y)


def _interactive_timeline(tk_root):
    seeks: list[float] = []
    created: list[tuple[float, float]] = []
    selected: list[int] = []
    adjusted: list[tuple[int, float, float]] = []
    timeline = SegmentTimeline(
        tk_root,
        duration=10.0,
        fps=30.0,
        on_seek=seeks.append,
        on_create=lambda start, end: created.append((start, end)),
        on_select=selected.append,
        on_adjust=lambda index, start, end: adjusted.append((index, start, end)),
    )
    timeline.pack(fill="x")
    tk_root.update()
    timeline.set_data(segments=(SegmentRange(1, 2), SegmentRange(4, 6)), selected_index=0, playhead=0.0)
    return timeline, seeks, created, selected, adjusted


def test_drag_select_defaults_off_and_dragging_scrubs_without_creating_range(tk_root) -> None:
    timeline, seeks, created, _selected, _adjusted = _interactive_timeline(tk_root)

    assert not timeline.drag_select
    assert timeline._canvas.cget("cursor") == "hand2"

    timeline._on_press(_event_at(timeline, 2.5))
    timeline._on_motion(_event_at(timeline, 3.0))
    timeline._on_motion(_event_at(timeline, 3.5))
    timeline._on_release(_event_at(timeline, 3.5))

    assert created == []
    assert seeks == pytest.approx([2.5, 3.0, 3.5], abs=1 / 30)


def test_dragging_from_existing_segment_also_scrubs_when_drag_select_is_off(tk_root) -> None:
    timeline, seeks, created, selected, _adjusted = _interactive_timeline(tk_root)

    timeline._on_press(_event_at(timeline, 5.0))
    timeline._on_motion(_event_at(timeline, 7.0))
    timeline._on_release(_event_at(timeline, 7.0))

    assert selected == [1]
    assert created == []
    assert seeks[0] == pytest.approx(5.0, abs=1 / 30)
    assert seeks[-1] == pytest.approx(7.0, abs=1 / 30)


def test_dragging_creates_range_when_drag_select_is_enabled(tk_root) -> None:
    timeline, _seeks, created, _selected, _adjusted = _interactive_timeline(tk_root)

    timeline.set_drag_select(True)
    assert timeline.drag_select
    assert timeline._canvas.cget("cursor") == "crosshair"

    timeline._on_press(_event_at(timeline, 2.5))
    timeline._on_motion(_event_at(timeline, 3.5))
    timeline._on_release(_event_at(timeline, 3.5))

    assert len(created) == 1
    assert created[0] == pytest.approx((2.5, 3.5), abs=1 / 30)


def test_handles_still_adjust_selected_segment_when_drag_select_is_off(tk_root) -> None:
    timeline, _seeks, created, _selected, adjusted = _interactive_timeline(tk_root)

    timeline._on_press(_event_at(timeline, 2.0))
    timeline._on_motion(_event_at(timeline, 2.5))
    timeline._on_release(_event_at(timeline, 2.5))

    assert created == []
    assert len(adjusted) == 1
    assert adjusted[0][0] == 0
    assert adjusted[0][1:] == pytest.approx((1.0, 2.5), abs=1 / 30)
