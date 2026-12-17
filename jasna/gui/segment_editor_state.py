# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from dataclasses import dataclass, replace

from jasna.media.splice import KeyframeIndex, SmartRenderCompatibilityError, build_splice_plan
from jasna.segments import SegmentRange, SegmentRestoration, normalize_segments, resolve_restorations


@dataclass(frozen=True)
class SegmentEditResult:
    """Result of adding or replacing a range in the editor."""

    segment: SegmentRange
    merged_count: int = 0


class RangeOutOfBoundsError(ValueError):
    """A range starts or ends after the end of the video."""


def snap_to_frame(seconds: float, *, duration: float, fps: float) -> float:
    """Clamp a timestamp to the video and snap it to the nearest frame."""
    value = min(duration, max(0.0, float(seconds)))
    return min(duration, max(0.0, round(value * fps) / fps))


def _overlap_count(segment: SegmentRange, others) -> int:
    return sum(existing.start <= segment.end and segment.start <= existing.end for existing in others)


@dataclass(frozen=True)
class _Snapshot:
    segments: tuple[SegmentRange, ...]
    selected_index: int | None


class SegmentEditorState:
    """UI-independent state and history for the segment editor. Every range carries its
    own restoration; new ranges get ``default_restoration``."""

    def __init__(
        self,
        *,
        duration: float,
        fps: float,
        segments: tuple[SegmentRange, ...],
        default_restoration: SegmentRestoration,
    ) -> None:
        duration = float(duration)
        fps = float(fps)
        if duration <= 0:
            raise ValueError("video duration must be greater than zero")
        if fps <= 0:
            raise ValueError("video frame rate must be greater than zero")

        normalized = normalize_segments(resolve_restorations(segments, default_restoration), duration=duration)
        self.default_restoration = default_restoration
        self.duration = duration
        self.fps = fps
        self.segments = normalized
        self.selected_index: int | None = 0 if normalized else None
        self.mark_in: float | None = None
        self.mark_out: float | None = None
        self._undo: list[_Snapshot] = []
        self._redo: list[_Snapshot] = []
        self._initial = self._snapshot()

    @property
    def selected_segment(self) -> SegmentRange | None:
        if self.selected_index is None:
            return None
        if not 0 <= self.selected_index < len(self.segments):
            return None
        return self.segments[self.selected_index]

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def dirty(self) -> bool:
        return self.segments != self._initial.segments

    @property
    def selected_duration(self) -> float:
        return sum(segment.duration for segment in self.segments)

    @property
    def ltx_duration(self) -> float:
        return sum(segment.duration for segment in self.segments if segment.restoration.model == "ltx")

    def snap(self, seconds: float) -> float:
        """Clamp a timestamp to the video and snap it to the nearest frame."""
        return snap_to_frame(seconds, duration=self.duration, fps=self.fps)

    def new_range_at(self, seconds: float) -> tuple[float, float]:
        """Bounds of a new range at ``seconds``: one second long (at least a frame), the last
        second of the video when ``seconds`` is at its end."""
        start = self.snap(seconds)
        end = self.snap(min(self.duration, start + max(1.0, 1 / self.fps)))
        if end <= start:
            return self.snap(max(0.0, self.duration - 1.0)), self.duration
        return start, end

    def select(self, index: int | None) -> None:
        if index is None:
            self.selected_index = None
            return
        if not 0 <= int(index) < len(self.segments):
            raise IndexError("segment index out of range")
        self.selected_index = int(index)

    def set_mark_in(self, seconds: float) -> float:
        self.mark_in = self.snap(seconds)
        return self.mark_in

    def set_mark_out(self, seconds: float) -> float:
        self.mark_out = self.snap(seconds)
        return self.mark_out

    def clear_marks(self) -> None:
        self.mark_in = None
        self.mark_out = None

    def add(self, start: float, end: float) -> SegmentEditResult:
        start, end = self._validated_bounds(start, end)
        segment = SegmentRange(start, end, self.default_restoration)
        overlaps = _overlap_count(segment, self.segments)
        self._record_change()
        self.segments = normalize_segments((*self.segments, segment), duration=self.duration)
        self.selected_index = self._index_containing(segment)
        self.clear_marks()
        return SegmentEditResult(segment, max(0, overlaps))

    def replace_selected(self, start: float, end: float) -> SegmentEditResult:
        if self.selected_index is None:
            return self.add(start, end)
        start, end = self._validated_bounds(start, end)
        original_index = self.selected_index
        replacement = replace(self.segments[original_index], start=start, end=end)
        remaining = [
            segment for index, segment in enumerate(self.segments)
            if index != original_index
        ]
        overlaps = _overlap_count(replacement, remaining)
        self._record_change()
        self.segments = normalize_segments((*remaining, replacement), duration=self.duration)
        self.selected_index = self._index_containing(replacement)
        self.clear_marks()
        return SegmentEditResult(replacement, max(0, overlaps))

    def add_many(self, ranges: tuple[SegmentRange, ...]) -> int:
        """Add several ranges as one undoable step; returns how many were new. A range
        without its own restoration gets the default one."""

        fresh = [
            replace(candidate, restoration=candidate.restoration or self.default_restoration)
            for candidate in self.uncovered(ranges)
        ]
        if not fresh:
            return 0
        self._record_change()
        self.segments = normalize_segments(
            (*self.segments, *fresh), duration=self.duration
        )
        self.selected_index = None
        self.clear_marks()
        return len(fresh)

    def uncovered(self, ranges: tuple[SegmentRange, ...]) -> tuple[SegmentRange, ...]:
        """The ``ranges`` no single range of the editor already covers."""
        return tuple(
            candidate
            for candidate in ranges
            if not any(existing.start <= candidate.start and existing.end >= candidate.end for existing in self.segments)
        )

    def keep_detected_ranges(self, scanned: SegmentRange, ranges: tuple[SegmentRange, ...]) -> int:
        """Narrow the scanned selection in one edit, keeping its model and seed."""
        index = self.selected_index
        if index is None or self.selected_segment != scanned or not ranges:
            return 0
        if any(part.start < scanned.start or part.end > scanned.end for part in ranges):
            raise ValueError("detected ranges must stay inside the scanned range")
        kept = tuple(replace(part, restoration=scanned.restoration) for part in ranges)
        if kept == (scanned,):
            return 0
        self._record_change()
        self.segments = self.segments[:index] + kept + self.segments[index + 1:]
        self.clear_marks()
        return len(kept)

    def set_selected_restoration(self, restoration: SegmentRestoration) -> bool:
        """Give the selected range ``restoration``; returns whether anything changed."""
        selected = self.selected_segment
        if selected is None or selected.restoration == restoration:
            return False
        changed = replace(selected, restoration=restoration)
        self._record_change()
        others = tuple(segment for index, segment in enumerate(self.segments) if index != self.selected_index)
        self.segments = normalize_segments((*others, changed), duration=self.duration)
        self.selected_index = self._index_containing(changed)
        return True

    def set_all_restoration(self, restoration: SegmentRestoration) -> bool:
        """Give every range ``restoration``; returns whether anything changed."""
        if all(segment.restoration == restoration for segment in self.segments):
            return False
        selected = self.selected_segment
        self._record_change()
        self.segments = normalize_segments(
            tuple(replace(segment, restoration=restoration) for segment in self.segments),
            duration=self.duration,
        )
        self.selected_index = None if selected is None else self._index_containing(selected)
        return True

    def segment_at(self, seconds: float) -> SegmentRange | None:
        """The range holding ``seconds``, if any."""
        for segment in self.segments:
            if segment.start <= seconds < segment.end:
                return segment
        return None

    def restoration_at(self, seconds: float) -> SegmentRestoration:
        """The restoration of the range holding ``seconds``, else the default."""
        segment = self.segment_at(seconds)
        return self.default_restoration if segment is None else segment.restoration

    def delete_selected(self) -> bool:
        if self.selected_index is None:
            return False
        self._record_change()
        index = self.selected_index
        self.segments = tuple(
            segment for i, segment in enumerate(self.segments) if i != index
        )
        if self.segments:
            self.selected_index = min(index, len(self.segments) - 1)
        else:
            self.selected_index = None
        return True

    def clear(self) -> bool:
        if not self.segments:
            return False
        self._record_change()
        self.segments = ()
        self.selected_index = None
        self.clear_marks()
        return True

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        self._restore(self._undo.pop())
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self._restore(self._redo.pop())
        return True

    def _validated_bounds(self, start: float, end: float) -> tuple[float, float]:
        if start > self.duration or end > self.duration + 1e-6:
            raise RangeOutOfBoundsError("segment must end within the video")
        snapped_start = self.snap(start)
        snapped_end = self.snap(end)
        if snapped_end <= snapped_start:
            raise ValueError("segment end must be greater than start")
        return snapped_start, snapped_end

    def _index_containing(self, segment: SegmentRange) -> int:
        for index, candidate in enumerate(self.segments):
            if candidate.start <= segment.start and candidate.end >= segment.end:
                return index
        raise RuntimeError("normalized segment was not retained")

    def _snapshot(self) -> _Snapshot:
        return _Snapshot(self.segments, self.selected_index)

    def _record_change(self) -> None:
        self._undo.append(self._snapshot())
        self._redo.clear()

    def _restore(self, snapshot: _Snapshot) -> None:
        self.segments = snapshot.segments
        self.selected_index = snapshot.selected_index
        self.clear_marks()


_SMART_RENDER_ERROR_KEYS = {
    "range_too_short": "segments_smart_render_range_too_short",
    "before_first_keyframe": "segments_smart_render_before_first_keyframe",
    "whole_video_reencode": "segments_smart_render_whole_video",
    "mixed_models": "segments_mixed_models_too_close",
}


def smart_render_error_key(
    segments: tuple[SegmentRange, ...],
    keyframe_index: KeyframeIndex,
    duration: float,
) -> str | None:
    """Locale key explaining why ``segments`` cannot be smart-rendered, or None when they can."""
    try:
        build_splice_plan(segments, keyframe_index, duration=duration)
    except SmartRenderCompatibilityError as exc:
        return _SMART_RENDER_ERROR_KEYS.get(exc.reason, "segments_smart_render_unavailable")
    return None
