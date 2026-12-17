# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Mosaic tracks for LTX restoration: detections grouped per frame, linked into cut-safe tracks,
continuations folded into their track, and the handover between tracks.

A group covering the last outlines of two or more established tracks that show up apart
again within half a window (one detection spanning neighbouring mosaics, or a piece of
one mosaic glued to its neighbour) is cut between them by nearest outline
(``share_groups``) instead of widening one track and ending or swapping the other.

A continuation stays its own track when folding it would cost its camera
``SEPARATE_GAIN`` sharpness for at least a window (``worth_separating``). At a split or
merge the continuing camera covers both moving outlines while the other fades in or out.
Other lasting size changes can restart the camera with a one-way handover."""

from __future__ import annotations

import bisect
import functools
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from jasna.ltx.camera import (
    WINDOW_FRAMES,
    Box,
    feather_pixels,
    track_camera,
    track_crop_boxes,
)
from jasna.tracking.clip_tracker import compute_iou_matrix, iou_groups, shorter_than_min_duration

Polygon = np.ndarray


GROUP_IOU = 0.05


LINK_IOU = 0.1


MAX_GAP = 3


CONTINUATION_COVER = 0.5


SEPARATE_GAIN = 1.3


LEAD_IN_FRAMES = 25


BLEND_FRAMES = 16


SPLIT_FADE_FRAMES = 12


SHARE_COVER = 0.3


SHARE_OWN = 0.1


SHARE_MIN_FRAMES = 16


SHARE_HORIZON = WINDOW_FRAMES // 2


OUTLINE_SCALE = 4


SCRAP_SHARE = 0.01


@dataclass(frozen=True)
class Region:
    """One detected mosaic: model box and the traced outline of its dilated mask, ``(N, 2)``
    int32 points (float64 once mapped onto a gap frame)."""

    box: Box
    polygon: Polygon


@dataclass(frozen=True)
class RegionGroup:
    box: Box
    polygons: tuple[Polygon, ...]

    @functools.cached_property
    def extent(self) -> Box:
        """Bounds of the polygon points."""
        return outline_bounds(self.polygons)

    @functools.cached_property
    def largest_area(self) -> float:
        """Area of the largest polygon, at most the area of the outline."""
        import cv2  # the LTX worker imports this module and must not load OpenCV
        return max(abs(cv2.contourArea(np.asarray(polygon, dtype=np.float32))) for polygon in self.polygons)


@dataclass
class Track:
    track_id: int
    frames: dict[int, RegionGroup] = field(default_factory=dict)  # in ascending frame order
    fade_in: int = 0
    fade_out: int = 0
    coverage: dict[int, RegionGroup] = field(default_factory=dict)

    @property
    def first(self) -> int:
        return next(iter(self.frames))

    @property
    def last(self) -> int:
        return next(reversed(self.frames))


def _union_box(boxes: Sequence[Box]) -> Box:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _first_cut_after(sorted_cuts: Sequence[int], frame_idx: int, default: int) -> int:
    position = bisect.bisect_right(sorted_cuts, frame_idx)
    return sorted_cuts[position] if position < len(sorted_cuts) else default


def _cut_between(sorted_cuts: Sequence[int], last: int, frame_idx: int) -> bool:
    """Whether a scene cut separates frame ``last`` from the later ``frame_idx``."""
    return _first_cut_after(sorted_cuts, last, frame_idx + 1) <= frame_idx


def _last_cut_at_or_before(sorted_cuts: Sequence[int], frame_idx: int) -> int:
    position = bisect.bisect_right(sorted_cuts, frame_idx)
    return sorted_cuts[position - 1] if position > 0 else 0


def group_regions(regions: Sequence[Region]) -> list[RegionGroup]:
    """Regions joined by chains of boxes that overlap by IoU >= ``GROUP_IOU``."""
    if not regions:
        return []
    boxes = np.asarray([r.box for r in regions], dtype=np.float64)
    return [
        RegionGroup(
            box=_union_box([regions[i].box for i in members]),
            polygons=tuple(regions[i].polygon for i in members),
        )
        for members in iou_groups(boxes, GROUP_IOU, inclusive=True)
    ]


def track_max_gap(max_detection_gap: int) -> int:
    """Max missing frames an LTX track bridges: ``max(MAX_GAP, --max-detection-gap)``
    (the default of 2 is for BasicVSR++, below LTX's 3-frame minimum)."""
    return max(MAX_GAP, max_detection_gap)


class OutlineRaster:
    """Outlines rasterized ``OUTLINE_SCALE`` times coarser on one grid covering ``extents``."""

    def __init__(self, extents: Sequence[Box]) -> None:
        self.x0 = math.floor(min(extent[0] for extent in extents))
        self.y0 = math.floor(min(extent[1] for extent in extents))
        self.x1 = math.ceil(max(extent[2] for extent in extents)) + 1
        self.y1 = math.ceil(max(extent[3] for extent in extents)) + 1
        self.shape = ((self.y1 - self.y0) // OUTLINE_SCALE + 2, (self.x1 - self.x0) // OUTLINE_SCALE + 2)

    def touches(self, box: Box) -> bool:
        return box[0] < self.x1 and box[2] > self.x0 and box[1] < self.y1 and box[3] > self.y0

    def mask(self, polygons: Sequence[Polygon]) -> np.ndarray:
        """uint8 cells inside any of ``polygons`` (one fill each, so overlaps stay filled)."""
        import cv2
        mask = np.zeros(self.shape, dtype=np.uint8)
        origin = np.array((self.x0, self.y0), dtype=np.float64)
        for polygon in polygons:
            cell_polygon = ((np.asarray(polygon, dtype=np.float64) - origin) / OUTLINE_SCALE).round().astype(np.int32)
            cv2.fillPoly(mask, [cell_polygon], 1)
        return mask

    def pixels(self, grid: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """``grid`` values over the pixels ``x0..x1``, ``y0..y1`` (half-open) inside the raster,
        each pixel taking its nearest cell as ``mask`` rounds polygon points."""
        half = OUTLINE_SCALE // 2
        top, left = (y0 - self.y0 + half) // OUTLINE_SCALE, (x0 - self.x0 + half) // OUTLINE_SCALE
        bottom, right = (y1 - 1 - self.y0 + half) // OUTLINE_SCALE + 1, (x1 - 1 - self.x0 + half) // OUTLINE_SCALE + 1
        block = grid[top:bottom, left:right].repeat(OUTLINE_SCALE, axis=0).repeat(OUTLINE_SCALE, axis=1)
        row = y0 - self.y0 - top * OUTLINE_SCALE + half
        col = x0 - self.x0 - left * OUTLINE_SCALE + half
        return block[row : row + y1 - y0, col : col + x1 - x0].copy()


def covered_share(mask: np.ndarray, outline: np.ndarray) -> float:
    """Share of the cells of ``outline`` inside ``mask``."""
    area = np.count_nonzero(outline)
    return np.count_nonzero(mask & outline) / area if area else 0.0


def _seen_apart(raster: OutlineRaster, outlines: Sequence[np.ndarray], ahead: Sequence[Sequence[RegionGroup]]) -> list[bool]:
    """Per outline: whether a frame of ``ahead`` covers it (``SHARE_COVER``) with groups that
    cover none of the other outlines."""
    apart = [False] * len(outlines)
    for groups in ahead:
        holds = [
            [covered_share(mask, outline) >= SHARE_COVER for outline in outlines]
            for mask in (raster.mask(group.polygons) for group in groups if raster.touches(group.extent))
        ]
        for k in range(len(outlines)):
            holders = [held for held in holds if held[k]]
            if holders and not any(held[j] for held in holders for j in range(len(outlines)) if j != k):
                apart[k] = True
        if all(apart):
            break
    return apart


def _cut(group: RegionGroup, raster: OutlineRaster, outlines: Sequence[np.ndarray]) -> list[RegionGroup | None]:
    """The group's outlines cut so each pixel goes to the nearest of ``outlines`` (signed
    distance on the coarse grid); a cut piece under ``SCRAP_SHARE`` of its outline stays with
    that outline's largest part. One part per outline, None when it gets no pixel."""
    import cv2
    nearest_cell = np.argmin(
        [cv2.distanceTransform(1 - outline, cv2.DIST_L2, 3) - cv2.distanceTransform(outline, cv2.DIST_L2, 3) for outline in outlines],
        axis=0,
    ).astype(np.uint8)
    outside = len(outlines)
    pieces: list[list[Polygon]] = [[] for _ in outlines]
    for polygon in group.polygons:
        owners = np.unique(nearest_cell[raster.mask((polygon,)) > 0])
        if len(owners) == 1:
            pieces[owners[0]].append(polygon)
            continue
        left, top, right, bottom = outline_bounds((polygon,))
        x0, y0, x1, y1 = math.floor(left), math.floor(top), math.ceil(right) + 1, math.ceil(bottom) + 1
        inside = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(inside, [np.asarray(polygon, dtype=np.float64).round().astype(np.int32) - (x0, y0)], 1)
        nearest = raster.pixels(nearest_cell, x0, y0, x1, y1)
        nearest[inside == 0] = outside
        counts = np.bincount(nearest.ravel(), minlength=outside + 1)[:outside]
        largest = int(counts.argmax())
        for k in np.flatnonzero(counts):
            if k == largest:
                continue
            _, labels, stats, _ = cv2.connectedComponentsWithStats((nearest == k).view(np.uint8), connectivity=8)
            scrap = stats[:, cv2.CC_STAT_AREA] < SCRAP_SHARE * counts.sum()
            scrap[0] = False
            nearest[scrap[labels]] = largest
        if np.count_nonzero(nearest == largest) == counts.sum():
            pieces[largest].append(polygon)
            continue
        for k in range(outside):
            contours, _ = cv2.findContours((nearest == k).view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            pieces[k].extend(contour[:, 0, :] + np.array((x0, y0), dtype=np.int32) for contour in contours if len(contour) >= 3)
    return [RegionGroup(_model_box(found, group.box), tuple(found)) if found else None for found in pieces]


def _model_box(polygons: Sequence[Polygon], box: Box) -> Box:
    """A cut part's box: its outline bounds clipped to the detection's model box, since the
    outlines are dilated (``EXPAND_PIXELS``) and other frames link on model boxes."""
    left, top, right, bottom = outline_bounds(polygons)
    clipped = max(left, box[0]), max(top, box[1]), min(right, box[2]), min(bottom, box[3])
    return clipped if clipped[0] < clipped[2] and clipped[1] < clipped[3] else (left, top, right, bottom)


def _may_share(group: RegionGroup, last: RegionGroup) -> bool:
    """Whether the outline bounds overlap enough for ``_share``'s outline tests to pass."""
    overlap = _intersection(group.extent, last.extent)
    return overlap >= SHARE_COVER * last.largest_area and overlap >= SHARE_OWN * group.largest_area


def _share(
    group: RegionGroup, tracks: Sequence[Track], ahead: Sequence[Sequence[RegionGroup]]
) -> tuple[list[tuple[Track, RegionGroup]], RegionGroup | None] | None:
    """``share_groups`` for one group and the tracks near it, None when it is not shared."""
    raster = OutlineRaster([group.extent, *(track.frames[track.last].extent for track in tracks)])
    group_mask = raster.mask(group.polygons)
    owners = []
    for track in tracks:
        outline = raster.mask(track.frames[track.last].polygons)
        if covered_share(group_mask, outline) >= SHARE_COVER and covered_share(outline, group_mask) >= SHARE_OWN:
            owners.append((track, outline))
    outlines = [outline for _, outline in owners]
    if len(owners) < 2 or any(covered_share(a, b) >= CONTINUATION_COVER for a, b in itertools.permutations(outlines, 2)):
        return None
    apart = _seen_apart(raster, outlines, ahead)
    if not any(apart):
        return None
    parts = _cut(group, raster, outlines)
    given = [(track, part) for (track, _), part, alone in zip(owners, parts, apart) if alone and part is not None]
    rest = [polygon for part, alone in zip(parts, apart) if not alone and part is not None for polygon in part.polygons]
    return given, RegionGroup(_model_box(rest, group.box), tuple(rest)) if rest else None


def share_groups(
    groups: Sequence[RegionGroup], tracks: Sequence[Track], ahead: Sequence[Sequence[RegionGroup]]
) -> tuple[list[tuple[Track, RegionGroup]], list[RegionGroup]]:
    """Cut each group shared by tracks seen on at least ``SHARE_MIN_FRAMES`` frames: it covers
    ``SHARE_COVER`` of their last outlines, each of those covers ``SHARE_OWN`` of it, and no two
    overlap by ``CONTINUATION_COVER`` (one mosaic). A track seen apart again within ``ahead``
    takes its part (``_cut``); the parts of the others stay one group. Returns the parts given
    to tracks and the groups left to link."""
    established = [track for track in tracks if len(track.frames) >= SHARE_MIN_FRAMES]
    given: list[tuple[Track, RegionGroup]] = []
    remaining: list[RegionGroup] = []
    for group in groups:
        near = [
            track
            for track in established
            if all(track is not taken for taken, _ in given) and _may_share(group, track.frames[track.last])
        ]
        shared = _share(group, near, ahead) if len(near) >= 2 else None
        if shared is None:
            remaining.append(group)
            continue
        parts, rest = shared
        given.extend(parts)
        if rest is not None:
            remaining.append(rest)
    return given, remaining


def build_tracks(
    groups_per_frame: Sequence[Sequence[RegionGroup]], cuts: set[int], max_gap: int
) -> list[Track]:
    """Greedy best-IoU linking; a track tolerates ``max_gap`` missing frames and never
    crosses a scene cut (``cuts`` holds first-frame-after-cut indices). A group shared by
    tracks is first cut between them (``share_groups``, looking ``SHARE_HORIZON`` frames ahead)."""
    sorted_cuts = sorted(cuts)
    tracks: list[Track] = []
    active: list[Track] = []
    for frame_idx, groups in enumerate(groups_per_frame):
        active = [
            track
            for track in active
            if frame_idx - track.last - 1 <= max_gap and not _cut_between(sorted_cuts, track.last, frame_idx)
        ]
        ahead_stop = min(_first_cut_after(sorted_cuts, frame_idx, len(groups_per_frame)), frame_idx + 1 + SHARE_HORIZON)
        given, groups = share_groups(groups, active, groups_per_frame[frame_idx + 1 : ahead_stop])
        for track, part in given:
            track.frames[frame_idx] = part
        linkable = [track for track in active if frame_idx not in track.frames]
        candidates: list[tuple[float, int, int]] = []
        if linkable and groups:
            iou = compute_iou_matrix(
                np.asarray([track.frames[track.last].box for track in linkable], dtype=np.float64),
                np.asarray([group.box for group in groups], dtype=np.float64),
            )
            candidates = [
                (float(iou[ti, gi]), ti, gi)
                for ti in range(len(linkable))
                for gi in range(len(groups))
                if iou[ti, gi] >= LINK_IOU
            ]
            # At equal overlap keep the older track through a merge.
            candidates.sort(key=lambda pair: pair[0], reverse=True)
        used_tracks: set[int] = set()
        used_groups: set[int] = set()
        for _, ti, gi in candidates:
            if ti in used_tracks or gi in used_groups:
                continue
            linkable[ti].frames[frame_idx] = groups[gi]
            used_tracks.add(ti)
            used_groups.add(gi)
        for gi, group in enumerate(groups):
            if gi not in used_groups:
                track = Track(track_id=len(tracks), frames={frame_idx: group})
                tracks.append(track)
                active.append(track)
    return tracks


def _intersection(a: Box, b: Box) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, width) * max(0.0, height)


def box_cover(outer: Box, inner: Box) -> float:
    """Intersection of two boxes over the area of ``inner``."""
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return _intersection(outer, inner) / area if area > 0 else 0.0


def _joined(a: RegionGroup, b: RegionGroup) -> RegionGroup:
    return RegionGroup(_union_box([a.box, b.box]), a.polygons + b.polygons)


def _fold(into: dict[int, RegionGroup], frames: dict[int, RegionGroup]) -> dict[int, RegionGroup]:
    out = dict(into)
    for idx, group in frames.items():
        other = out.get(idx)
        out[idx] = group if other is None else _joined(other, group)
    return dict(sorted(out.items()))


def camera_sides(frames: dict[int, RegionGroup], frame_w: int, frame_h: int) -> np.ndarray:
    """The track camera's crop side on every frame of a gap-free track."""
    boxes = [support_box(group, frame_w, frame_h) for group in frames.values()]
    camera = track_camera(boxes, frame_w=frame_w, frame_h=frame_h, feather=feather_pixels(frame_h))
    return np.asarray([crop.side for crop in camera])


def _gains(whole: dict[int, RegionGroup], part: dict[int, RegionGroup], frame_w: int, frame_h: int) -> bool:
    """Whether ``part`` alone gets a ``SEPARATE_GAIN`` sharper camera than inside ``whole``
    on at least a window of its frames."""
    first = next(iter(whole))
    sides = camera_sides(whole, frame_w, frame_h)[[idx - first for idx in part]]
    return int((sides / camera_sides(part, frame_w, frame_h) >= SEPARATE_GAIN).sum()) >= WINDOW_FRAMES


def worth_separating(parent: dict[int, RegionGroup], child: dict[int, RegionGroup], frame_w: int, frame_h: int) -> bool:
    """Whether the child's own camera beats the folded track's (``_gains``), judged on the
    parent's frames within a window of the child."""
    first, last = next(iter(child)), next(reversed(child))
    near = {idx: parent[idx] for idx in range(first - WINDOW_FRAMES, last + WINDOW_FRAMES + 1) if idx in parent}
    return _gains(filled_frames(Track(-1, _fold(near, child))), child, frame_w, frame_h)


def _size_runs(frames: dict[int, RegionGroup], frame_w: int, frame_h: int) -> list[tuple[int, int]]:
    """Half-open frame ranges of a gap-free track split at ``SEPARATE_GAIN`` jumps of its
    crop size, keeping only runs of at least a window (neighbours of similar median size
    with at most ``LEAD_IN_FRAMES`` between count as one: a cut there would cost more
    than it gains); the frames between two runs join the one whose median size is closer."""
    boxes = track_crop_boxes([support_box(group, frame_w, frame_h) for group in frames.values()], frame_w, frame_h)
    sizes = np.log(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]))
    bounds = [0, *(np.flatnonzero(np.abs(np.diff(sizes)) >= np.log(SEPARATE_GAIN)) + 1), len(sizes)]
    lasting: list[tuple[int, int]] = []
    for a, b in zip(bounds, bounds[1:]):
        if b - a < WINDOW_FRAMES:
            continue
        if (
            lasting
            and a - lasting[-1][1] <= LEAD_IN_FRAMES
            and abs(np.median(sizes[a:b]) - np.median(sizes[slice(*lasting[-1])])) < np.log(SEPARATE_GAIN)
        ):
            lasting[-1] = (lasting[-1][0], int(b))
        else:
            lasting.append((int(a), int(b)))
    first = next(iter(frames))
    if len(lasting) < 2:
        return [(first, first + len(sizes))]
    runs = [[0, lasting[0][1]]]
    for (prev_a, prev_b), (a, b) in zip(lasting, lasting[1:]):
        if prev_b < a:
            between = np.median(sizes[prev_b:a])
            if abs(between - np.median(sizes[prev_a:prev_b])) <= abs(between - np.median(sizes[a:b])):
                runs[-1][1] = a
            else:
                a = prev_b
        runs.append([a, b])
    runs[-1][1] = len(sizes)
    return [(first + a, first + b) for a, b in runs]


def _separate_parts(whole: RegionGroup, kept: RegionGroup, piece: RegionGroup) -> bool:
    """Both outlines belonged to the same mosaic and now occupy distinct areas."""
    if box_cover(whole.box, piece.box) < CONTINUATION_COVER:
        return False
    grid = OutlineRaster([whole.extent, kept.extent, piece.extent])
    joined, remaining, branch = (grid.mask(g.polygons) for g in (whole, kept, piece))
    return (
        covered_share(joined, branch) >= CONTINUATION_COVER
        and covered_share(joined, remaining) >= CONTINUATION_COVER
        and covered_share(remaining, branch) < CONTINUATION_COVER
    )


def _fade_pieces(tracks: Sequence[Track]) -> None:
    """Keep the other piece under the continuing camera while it fades. Its added
    coverage is for rendering only and must not affect other track matches."""
    by_frame = _tracks_by_frame(tracks)
    for piece in tracks:
        shared = set()
        for edge, step in ((piece.first, 1), (piece.last, -1)):
            whole = edge - step
            for base in by_frame.get(whole, ()):
                if edge not in base.frames or not _separate_parts(
                    base.frames[whole], base.frames[edge], piece.frames[edge]
                ):
                    continue
                length = min(SPLIT_FADE_FRAMES, min(base.last, piece.last) - max(base.first, piece.first) + 1)
                if step == 1:
                    piece.fade_in = length
                else:
                    piece.fade_out = length
                for idx in range(edge, edge + step * length, step):
                    if (base.track_id, idx) not in shared:
                        current = base.coverage.get(idx, base.frames[idx])
                        base.coverage[idx] = _joined(current, piece.frames[idx])
                        shared.add((base.track_id, idx))
                break


def restart_cameras(tracks: Sequence[Track], *, frame_w: int, frame_h: int) -> list[Track]:
    """Cut a track between two lasting size runs (``_size_runs``) when either run alone
    gets a sharper camera (``_gains``, judged on the two runs); the later part hands over
    from the earlier one like a separated continuation."""
    tracks = [Track(track.track_id, filled_frames(track)) for track in tracks]
    _fade_pieces(tracks)
    out = []
    for track in tracks:
        frames = track.frames
        runs = _size_runs(frames, frame_w, frame_h)
        starts = [track.first]
        for (left_a, left_b), (right_a, right_b) in zip(runs, runs[1:]):
            if right_a in track.coverage or right_a - 1 in track.coverage:
                continue
            left = {idx: frames[idx] for idx in range(left_a, left_b)}
            right = {idx: frames[idx] for idx in range(right_a, right_b)}
            if _gains(left | right, left, frame_w, frame_h) or _gains(left | right, right, frame_w, frame_h):
                starts.append(right_a)
        if len(starts) == 1:
            out.append(track)
            continue
        for start, stop in itertools.pairwise([*starts, track.last + 1]):
            part = {idx: frames[idx] for idx in range(start, stop)}
            out.append(Track(
                track.track_id, part,
                fade_in=track.fade_in if start == track.first else 0,
                fade_out=track.fade_out if stop == track.last + 1 else 0,
                coverage={idx: group for idx, group in track.coverage.items() if idx in part},
            ))
    return out


def merge_continuations(
    tracks: Sequence[Track], cuts: set[int], *, frame_w: int, frame_h: int, max_gap: int, min_duration: int
) -> list[Track]:
    """Fold brief fragments and recovered links into the covering track. Keep distinct
    pieces long enough to fade and to pass ``min_duration``, and continuations that
    benefit from a sharper camera."""
    sorted_cuts = sorted(cuts)
    merged: list[Track] = []
    continuable: list[Track] = []
    for track in sorted(tracks, key=lambda item: (item.first, item.track_id)):
        head_idx = track.first
        head = track.frames[head_idx]
        continuable = [candidate for candidate in continuable if head_idx - candidate.last - 1 <= max_gap]
        parent, best = None, CONTINUATION_COVER
        for candidate in continuable:
            last = next((idx for idx in range(head_idx - 1, head_idx - 2 - max_gap, -1) if idx in candidate.frames), None)
            if last is None or _cut_between(sorted_cuts, last, head_idx):
                continue
            cover = box_cover(candidate.frames[last].box, head.box)
            if cover >= best:
                parent, best = candidate, cover
        frames = filled_frames(track)
        split = (
            parent is not None
            and len(frames) >= SPLIT_FADE_FRAMES
            and not shorter_than_min_duration(len(frames), min_duration)
            and head_idx - 1 in parent.frames
            and head_idx in parent.frames
            and _separate_parts(parent.frames[head_idx - 1], parent.frames[head_idx], head)
        )
        if parent is None or split or worth_separating(parent.frames, frames, frame_w, frame_h):
            merged.append(Track(track_id=track.track_id, frames=frames))
            continuable.append(merged[-1])
            continue
        parent.frames = _fold(parent.frames, frames)
    return merged


def _tracks_by_frame(tracks: Sequence[Track]) -> dict[int, list[Track]]:
    by_frame: dict[int, list[Track]] = {}
    for track in tracks:
        for frame_idx in track.frames:
            by_frame.setdefault(frame_idx, []).append(track)
    return by_frame


def _covered_at(tracks_by_frame: dict[int, list[Track]], track: Track, box: Box, frame_idx: int) -> Track | None:
    """Another track whose box at ``frame_idx`` holds ``box`` >= ``CONTINUATION_COVER``."""
    for other in tracks_by_frame.get(frame_idx, ()):
        if other is not track and box_cover(other.frames[frame_idx].box, box) >= CONTINUATION_COVER:
            return other
    return None


def rejoin_across_cover(tracks: Sequence[Track], cuts: set[int]) -> list[Track]:
    """Fold a track into an earlier one that ended <= ``LEAD_IN_FRAMES`` before it on the
    same spot (cover >= ``CONTINUATION_COVER``, no cut) while other tracks covered that
    spot on every frame between: one mosaic briefly detected as part of a bigger one,
    which would otherwise hand over twice."""
    sorted_cuts = sorted(cuts)
    ordered = sorted(tracks, key=lambda item: (item.first, item.track_id))
    ordered_by_frame = _tracks_by_frame(ordered)
    kept: list[Track] = []
    recent: list[Track] = []
    for track in ordered:
        head = track.frames[track.first].box
        recent = [other for other in recent if track.first - other.last <= LEAD_IN_FRAMES + 1]
        earlier = next(
            (
                other
                for other in recent
                if 1 < track.first - other.last
                and not _cut_between(sorted_cuts, other.last, track.first)
                and box_cover(other.frames[other.last].box, head) >= CONTINUATION_COVER
                and all(
                    _covered_at(ordered_by_frame, other, other.frames[other.last].box, idx) is not None
                    for idx in range(other.last + 1, track.first)
                )
            ),
            None,
        )
        if earlier is None:
            kept.append(Track(track_id=track.track_id, frames=dict(track.frames)))
            recent.append(kept[-1])
        else:
            earlier.frames = filled_frames(Track(earlier.track_id, _fold(earlier.frames, track.frames)))
    return kept


def handover_leads(
    tracks: Sequence[Track], cuts: set[int], frame_count: int, max_gap: int
) -> list[tuple[int, int]]:
    """Per track the frames it renders before its first and after its last detection:
    a lead-in when it starts inside another track (a separated continuation), a lead-out
    when another track covers it right after it ends. Leads stop at cuts and at the
    covering track's ends."""
    sorted_cuts = sorted(cuts)
    by_frame = _tracks_by_frame(tracks)
    leads = []
    for track in tracks:
        first, last = track.first, track.last
        lead_in = lead_out = 0
        for idx in range(first - 1, max(first - 2 - max_gap, -1), -1):
            if track.fade_in or idx + 1 in cuts:
                break
            parent = _covered_at(by_frame, track, track.frames[first].box, idx)
            if parent is not None:
                since_cut = _last_cut_at_or_before(sorted_cuts, first)
                lead_in = min(LEAD_IN_FRAMES, first - max(parent.first, since_cut))
                break
        for idx in range(last + 1, min(last + 2 + max_gap, frame_count)):
            if track.fade_out or idx in cuts:
                break
            heir = _covered_at(by_frame, track, track.frames[last].box, idx)
            if heir is not None:
                # When a replacement already fades in over us, fading back out would
                # give us the same pixels back on its first full frame.
                if heir.first == last + 1 and box_cover(
                    track.frames[last].box, heir.frames[heir.first].box
                ) >= CONTINUATION_COVER:
                    break
                next_cut = _first_cut_after(sorted_cuts, last, frame_count)
                lead_out = min(BLEND_FRAMES, heir.last - last, next_cut - 1 - last)
                break
        leads.append((lead_in, lead_out))
    return leads


def _affine_polygons(polygons: Sequence[Polygon], source: Box, target: Box) -> tuple[Polygon, ...]:
    scale_x = (target[2] - target[0]) / max(source[2] - source[0], 1e-6)
    scale_y = (target[3] - target[1]) / max(source[3] - source[1], 1e-6)
    scale = np.array((scale_x, scale_y))
    return tuple(np.array(target[:2]) + (polygon - np.array(source[:2])) * scale for polygon in polygons)


def filled_frames(track: Track) -> dict[int, RegionGroup]:
    """Every frame of the track span; a detection gap gets the box interpolated between
    its neighbours and the nearer one's polygons mapped onto the interpolated polygon
    bounds (model boxes may reach past the frame, the polygons never do)."""
    anchors = sorted(track.frames)
    out = {}
    for frame_idx in range(anchors[0], anchors[-1] + 1):
        group = track.frames.get(frame_idx)
        if group is not None:
            out[frame_idx] = group
            continue
        position = bisect.bisect_left(anchors, frame_idx)
        left, right = track.frames[anchors[position - 1]], track.frames[anchors[position]]
        alpha = (frame_idx - anchors[position - 1]) / (anchors[position] - anchors[position - 1])
        box = tuple(a + (b - a) * alpha for a, b in zip(left.box, right.box))
        extent = tuple(a + (b - a) * alpha for a, b in zip(left.extent, right.extent))
        near = left if alpha <= 0.5 else right
        out[frame_idx] = RegionGroup(box, _affine_polygons(near.polygons, near.extent, extent))
    return out


def support_box(group: RegionGroup, frame_w: int, frame_h: int) -> Box:
    """The group's polygon bounds clamped to the frame, at least a pixel wide."""
    x1, y1, x2, y2 = group.extent
    return (
        max(0.0, min(x1, frame_w - 1.0)),
        max(0.0, min(y1, frame_h - 1.0)),
        min(float(frame_w), max(x2, x1 + 1.0)),
        min(float(frame_h), max(y2, y1 + 1.0)),
    )


def outline_bounds(polygons: Sequence[Polygon]) -> Box:
    """Bounds of the polygon points."""
    if not polygons:
        raise ValueError("a tracked frame carries no polygon")
    points = np.concatenate(polygons)
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    return float(x1), float(y1), float(x2), float(y2)
