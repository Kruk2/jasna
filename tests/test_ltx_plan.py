# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import hashlib

import cv2
import numpy as np
import pytest
import torch

from jasna.crop_buffer import extract_crop, prepare_crops_for_restoration
from jasna.ltx.camera import PLAN_CANVAS, ZOOM_PER_WINDOW, CropFrame, feather_pixels, letterbox, track_camera, zoom_crop_sides
from jasna.ltx.compose import Candidate, composite_frame, crop_to_canvas
from jasna.ltx.plan import BASICVSRPP_CANVAS, LARGE_CANVAS, TrackPlan, handover_presence, plan_summary, plan_video, plan_window_lines, track_restorer
from jasna.ltx.tracks import BLEND_FRAMES, LEAD_IN_FRAMES, MAX_GAP, Region, RegionGroup, Track, build_tracks, filled_frames, group_regions, handover_leads, merge_continuations, rejoin_across_cover, restart_cameras, track_max_gap
from jasna.ltx.windows import (
    WINDOW_HOP, Window, crossfade_weights, shared_latents, window_frames, window_hop, window_starts,
)
from jasna.ltx import regions as ltx_regions
from jasna.ltx.regions import regions_per_frame
from jasna.mosaic.detections import Detections
from jasna.vr180 import StereoLayout


def _square(x: float, y: float, side: float) -> Region:
    box = (x, y, x + side, y + side)
    return Region(box=box, polygon=np.array([[x, y], [x + side, y], [x + side, y + side], [x, y + side]], dtype=np.int32))


def _group(x: float, y: float, side: float) -> RegionGroup:
    region = _square(x, y, side)
    return RegionGroup(region.box, (region.polygon,))


def test_group_regions_merges_touching_boxes_only():
    groups = group_regions([_square(0, 0, 100), _square(90, 0, 100), _square(500, 500, 50)])
    assert sorted(len(g.polygons) for g in groups) == [1, 2]
    merged = next(g for g in groups if len(g.polygons) == 2)
    assert merged.box == (0, 0, 190, 100)


def test_build_tracks_links_across_short_gaps_but_not_cuts():
    frames = [[_group(100, 100, 80)] for _ in range(10)]
    frames[3] = []
    frames[4] = []
    assert len(build_tracks(frames, cuts=set(), max_gap=MAX_GAP)) == 1
    assert len(build_tracks(frames, cuts={6}, max_gap=MAX_GAP)) == 2
    frames[5] = frames[6] = frames[7] = []
    frames[3] = frames[4] = []
    assert len(build_tracks(frames, cuts=set(), max_gap=MAX_GAP)) == 2


def test_track_max_gap_only_widens_what_ltx_always_bridges():
    assert [track_max_gap(n) for n in (0, 2, MAX_GAP, 9)] == [MAX_GAP, MAX_GAP, MAX_GAP, 9]


def test_a_wider_max_gap_keeps_a_longer_dropout_in_one_filled_track():
    regions = [[_square(300, 300, 120)] for _ in range(200)]
    regions[100:106] = [[] for _ in range(6)]

    def spans(cuts, max_gap):
        plans = plan_video(regions, cuts, frame_w=1920, frame_h=1080, stereo=None, large_canvas=False, window_hop=WINDOW_HOP, max_gap=max_gap, min_duration=0, basicvsrpp_below=None)
        return [(p.start, p.stop) for p in plans], plans

    assert spans(set(), MAX_GAP)[0] == [(0, 100), (106, 200)]
    bridged, (plan,) = spans(set(), 6)
    assert bridged == [(0, 200)]
    assert all(len(polygons) == 1 for polygons in plan.polygons[100:106])
    assert spans({103}, 6)[0] == [(0, 100), (106, 200)]


def test_merge_continuations_reaches_back_max_gap_frames():
    parent = Track(0, {i: _group(100, 100, 200) for i in range(10)})
    child = Track(1, {i: _group(150, 150, 60) for i in range(15, 25)})
    assert len(merge_continuations([parent, child], cuts=set(), frame_w=1920, frame_h=1080, max_gap=MAX_GAP, min_duration=0)) == 2
    assert len(merge_continuations([parent, child], cuts=set(), frame_w=1920, frame_h=1080, max_gap=5, min_duration=0)) == 1


def test_handover_leads_look_max_gap_frames_past_a_track():
    track = Track(0, {i: _group(150, 150, 100) for i in range(100, 200)})
    heir = Track(1, {i: _group(100, 100, 800) for i in range(205, 300)})
    assert handover_leads([track, heir], set(), 300, MAX_GAP)[0] == (0, 0)
    assert handover_leads([track, heir], set(), 300, 6)[0] == (0, BLEND_FRAMES)


def test_replacement_across_a_gap_keeps_the_outgoing_coverage():
    before = Track(0, {i: _group(100, 100, 200) for i in range(100)})
    after = Track(1, {i: _group(100, 100, 220) for i in range(103, 200)})
    assert handover_leads([before, after], set(), 200, MAX_GAP) == [(0, BLEND_FRAMES), (LEAD_IN_FRAMES, 0)]


def test_merge_continuations_folds_a_split_mosaic():
    parent = Track(0, {i: _group(100, 100, 200) for i in range(10)})
    child = Track(1, {i: _group(150, 150, 60) for i in range(5, 15)})
    elsewhere = Track(2, {i: _group(900, 900, 60) for i in range(5, 15)})
    merged = merge_continuations([parent, child, elsewhere], cuts=set(), frame_w=1920, frame_h=1080, max_gap=MAX_GAP, min_duration=0)
    assert [t.track_id for t in merged] == [0, 2]
    assert merged[0].first == 0 and merged[0].last == 14
    assert len(merged[0].frames[6].polygons) == 2
    assert len(merge_continuations([parent, child], cuts={5}, frame_w=1920, frame_h=1080, max_gap=MAX_GAP, min_duration=0)) == 2


def test_merge_continuations_keeps_the_gap_fill_of_both_tracks():
    parent = Track(0, {i: _group(100, 100, 200) for i in range(10) if i != 7})
    child = Track(1, {i: _group(150, 150, 60) for i in range(5, 15) if i != 8})
    merged = merge_continuations([parent, child], cuts=set(), frame_w=1920, frame_h=1080, max_gap=MAX_GAP, min_duration=0)
    assert len(merged) == 1
    assert [len(merged[0].frames[i].polygons) for i in (6, 7, 8, 9)] == [2, 2, 2, 2]
    assert merged[0].frames[7].box == (100, 100, 300, 300)


def _split_video() -> list[list[Region]]:
    """A 900 px mosaic that splits at frame 100 into a piece leaving by frame 129 and a
    100 px piece staying until frame 499."""
    frames = [[_square(100, 90, 900)] for _ in range(100)]
    frames += [[_square(100, 500, 400), _square(700, 150, 100)] for _ in range(30)]
    return frames + [[_square(700, 150, 100)] for _ in range(370)]


def test_a_lasting_split_gets_its_own_camera_with_a_handover():
    plans = plan_video(_split_video(), set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=False, window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None)
    assert [(p.start, p.stop) for p in plans] == [(0, 130), (100, 500)]
    piece = plans[1]
    assert len(piece.presence) == len(piece.polygons) == piece.stop - piece.start
    assert 0 < piece.presence[0] < piece.presence[1] < 1
    assert piece.presence[-1] == 1
    window = piece.windows[1]
    assert window.crops[200 - window.start].side <= PLAN_CANVAS


def _rectangle(x1: int, y1: int, x2: int, y2: int) -> Region:
    return Region((x1, y1, x2, y2), np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32))


def _outline(*points: tuple[int, int]) -> Region:
    polygon = np.array(points, dtype=np.int32)
    (x1, y1), (x2, y2) = polygon.min(axis=0), polygon.max(axis=0)
    return Region((float(x1), float(y1), float(x2), float(y2)), polygon)


def _plan(frames: list[list[Region]]):
    return plan_video(frames, set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=False, window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None)


def _widest_crop(plan) -> int:
    return max(crop.side for window in plan.windows for crop in window.crops)


def _mask(polygons) -> np.ndarray:
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    for polygon in polygons:
        cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 1)
    return mask.astype(bool)


_LEFT, _RIGHT, _BOTH = _rectangle(200, 300, 400, 500), _rectangle(420, 300, 620, 500), _rectangle(200, 300, 620, 500)


def test_a_detection_briefly_spanning_two_mosaics_keeps_both_cameras():
    apart = [[_LEFT, _RIGHT] for _ in range(300)]
    spanned = apart[:150] + [[_BOTH] for _ in range(20)] + [[_LEFT, _RIGHT, _BOTH] for _ in range(5)] + apart[175:]
    plans = _plan(spanned)
    assert [(p.start, p.stop) for p in plans] == [(0, 300), (0, 300)]
    assert all(set(p.presence) == {1.0} for p in plans)
    gap = _RIGHT.box[0] - _LEFT.box[2]  # each mosaic takes its half of the gap, plus the border on it
    for plan, alone in zip(plans, _plan(apart), strict=True):
        assert _widest_crop(plan) <= _widest_crop(alone) + gap
    for frame in (150, 160, 172):
        left, right = (_mask(p.polygons[frame]) for p in plans)
        assert not (left & right).any()
        assert np.array_equal(left | right, _mask([_BOTH.polygon]))


def test_tiny_mosaics_keep_their_tracks_through_a_spanning_detection():
    """Real outlines are dilated around the model box; a cut part's box must not keep that margin."""

    def dilated(x1, y1, x2, y2, margin=20):
        outline = [[x1 - margin, y1 - margin], [x2 + margin, y1 - margin], [x2 + margin, y2 + margin], [x1 - margin, y2 + margin]]
        return Region((x1, y1, x2, y2), np.array(outline, dtype=np.int32))

    left, right, both = dilated(300, 300, 310, 310), dilated(360, 300, 370, 310), dilated(300, 300, 370, 310)
    frames = [[left, right] for _ in range(150)] + [[both] for _ in range(20)] + [[left, right] for _ in range(130)]
    tracks = build_tracks([group_regions(regions) for regions in frames], set(), MAX_GAP)
    assert [(t.first, t.last) for t in tracks] == [(0, 299), (0, 299)]


def test_a_mosaic_breaking_up_beside_another_keeps_both_tracks():
    """For a few frames a piece of the big mosaic comes glued to its neighbour, then one detection covers both."""
    mosaic, neighbour = _rectangle(560, 580, 1780, 1080), _rectangle(1490, 250, 1920, 700)
    piece, rest = _rectangle(600, 625, 1170, 915), _rectangle(1220, 580, 1780, 1080)
    glued = _outline((1220, 580), (1490, 580), (1490, 250), (1920, 250), (1920, 700), (1780, 700), (1780, 1080), (1220, 1080))
    both = _outline((560, 580), (1490, 580), (1490, 250), (1920, 250), (1920, 700), (1780, 700), (1780, 1080), (560, 1080))
    apart = [[mosaic, neighbour] for _ in range(300)]
    plans = _plan(apart[:150] + [[piece, rest, neighbour]] + [[piece, glued] for _ in range(6)] + [[both]] + apart[158:])
    assert [(p.start, p.stop) for p in plans] == [(0, 300), (0, 300)]
    assert all(set(p.presence) == {1.0} for p in plans)
    for plan, alone in zip(plans, _plan(apart), strict=True):
        assert _widest_crop(plan) <= 1.02 * _widest_crop(alone)


@pytest.mark.parametrize("merge", [False, True])
def test_split_and_merge_keep_one_camera_and_fade_the_moving_piece_once(merge):
    whole = _rectangle(200, 230, 1720, 850)
    right = _rectangle(940, 230, 1720, 850)
    apart = [[_rectangle(200 - min(i, 12) * 5, 230, 930, 850), right] for i in range(400)]
    frames = [[whole]] * 200 + apart
    plans = _plan(frames[::-1] if merge else frames)
    base, piece = sorted(plans, key=lambda p: p.stop - p.start, reverse=True)
    assert (base.start, base.stop) == (0, 600)
    assert set(base.presence) == {1.0}
    assert (piece.start, piece.stop) == ((0, 400) if merge else (200, 600))
    assert _widest_crop(piece) < _widest_crop(base)

    source = torch.zeros((3, 1080, 1920), dtype=torch.uint8)
    colours = {p.track_id: torch.zeros((3, 512, 512), dtype=torch.uint8) for p in plans}
    colours[base.track_id][0] = 255
    colours[piece.track_id][1] = 255
    levels = []
    for i in (-1, 0, 5, 11, 12):
        frame = 399 - i if merge else 200 + i
        candidates = [
            Candidate(colours[p.track_id], w.crops[frame - w.start], float(weights[frame - w.start]),
                      p.track_id, p.polygons[frame - p.start], p.presence[frame - p.start])
            for p in plans for w, weights in zip(p.windows, crossfade_weights(p.windows))
            if w.start <= frame < w.stop
        ]
        out = composite_frame(source, candidates, feather=feather_pixels(1080), projector=None)
        red, green, _ = out[:, 520, 500].tolist()
        assert red + green >= 63
        levels.append(green)
        if i == 5:
            assert _mask(base.polygons[frame])[520, 176]
    assert all(a < b for a, b in zip(levels, levels[1:]))


def test_distinct_piece_can_split_and_merge_inside_one_window():
    frames = [[_BOTH]] * 90 + [[_LEFT, _RIGHT]] * 40 + [[_BOTH]] * 90
    base, piece = _plan(frames)
    assert (base.start, base.stop) == (0, 220)
    assert (piece.start, piece.stop) == (90, 130)
    assert 0 < piece.presence[0] < piece.presence[1] < piece.presence[19] == 1
    assert 0 < piece.presence[-1] < piece.presence[-2] < piece.presence[20] == 1
    assert len(base.polygons[90]) == len(base.polygons[129]) == 2
    assert len(base.polygons[110]) == 1


def test_brief_split_stays_covered_even_when_both_fades_overlap():
    def split(length):
        return _plan([[_BOTH]] * 90 + [[_LEFT, _RIGHT]] * length + [[_BOTH]] * 90)

    (folded,) = split(11)
    assert all(len(polygons) == 2 for polygons in folded.polygons[90:101])
    base, piece = split(12)
    assert all(len(polygons) == 2 for polygons in base.polygons[90:102])
    assert piece.presence == pytest.approx([k / 13 for k in (1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1)])


def test_split_shorter_than_the_min_duration_stays_covered():
    frames = [[_BOTH]] * 90 + [[_LEFT, _RIGHT]] * 13 + [[_BOTH]] * 90
    plans = plan_video(frames, set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=False, window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=20, basicvsrpp_below=None)
    right_centre = (400, 520)
    for frame in range(90, 103):
        assert any(
            p.start <= frame < p.stop and p.presence[frame - p.start] == 1 and _mask(p.polygons[frame - p.start])[right_centre]
            for p in plans
        ), frame


def test_camera_replacement_never_fades_back_to_the_previous_track():
    before = _rectangle(400, 200, 920, 600)
    after = _rectangle(200, 200, 1100, 600)
    old, new = _plan([[before]] * 400 + [[after]] * 400)
    assert old.stop == 400
    assert new.start < old.stop and 0 < new.presence[399 - new.start] < 1
    assert new.presence[400 - new.start] == 1


def test_a_mosaic_seen_for_a_few_frames_gets_no_part_of_a_spanning_detection():
    frames = [[_LEFT] for _ in range(100)] + [[_LEFT, _RIGHT] for _ in range(5)] + [[_BOTH] for _ in range(10)] + [[_LEFT, _RIGHT] for _ in range(185)]
    outlines = [_mask(p.polygons[110 - p.start]) for p in _plan(frames) if p.start <= 110 < p.stop]
    assert any(np.array_equal(outline, _mask([_BOTH.polygon])) for outline in outlines)


def test_a_small_detection_inside_a_mosaic_keeps_its_own_outline():
    """The mosaic around the small detection is missed now and then; its neighbour overlaps it."""
    mosaic, neighbour, inner = _rectangle(700, 140, 860, 300), _rectangle(820, 200, 940, 320), _rectangle(775, 195, 801, 221)
    plans = _plan([[neighbour, inner] if t % 40 in (10, 11) else [mosaic, neighbour, inner] for t in range(300)])
    widths = [max(np.ptp(np.concatenate(polygons)[:, 0]) for polygons in p.polygons) for p in plans]
    assert min(widths) == 26


def test_handover_leads_stop_at_cuts_and_hand_back_to_a_covering_track():
    parent = Track(0, {i: _group(100, 100, 800) for i in range(300)})
    child = Track(1, {i: _group(150, 150, 100) for i in range(100, 200)})
    assert handover_leads([parent, child], set(), 300, MAX_GAP) == [(0, 0), (LEAD_IN_FRAMES, BLEND_FRAMES)]
    assert handover_leads([parent, child], {90}, 300, MAX_GAP)[1] == (10, BLEND_FRAMES)
    assert handover_leads([parent, child], {200}, 300, MAX_GAP)[1] == (LEAD_IN_FRAMES, 0)
    assert handover_leads([parent, child], {202}, 300, MAX_GAP)[1] == (LEAD_IN_FRAMES, 2)


def test_handover_presence_ramps_in_and_out():
    track = Track(0, {i: _group(100, 100, 200) for i in range(5)})
    presence = handover_presence(track, LEAD_IN_FRAMES, BLEND_FRAMES)
    ramp_in = presence[LEAD_IN_FRAMES - BLEND_FRAMES : LEAD_IN_FRAMES]
    ramp_out = presence[LEAD_IN_FRAMES + 5 :]
    assert len(presence) == LEAD_IN_FRAMES + 5 + BLEND_FRAMES
    assert presence[LEAD_IN_FRAMES : LEAD_IN_FRAMES + 5] == (1.0,) * 5
    assert ramp_in == pytest.approx(tuple(1.0 - v for v in ramp_out))
    assert handover_presence(track, 0, 0) == (1.0,) * 5


def test_rejoin_across_cover_bridges_a_brief_join_only_while_covered():
    joined = Track(0, {i: _group(100, 100, 800) for i in range(300)})
    before = Track(1, {i: _group(150, 150, 200) for i in range(100)})
    after = Track(2, {i: _group(150, 150, 200) for i in range(104, 300)})
    rejoined = rejoin_across_cover([joined, before, after], set())
    assert [(t.first, t.last) for t in rejoined] == [(0, 299), (0, 299)]
    assert len(rejoined[1].frames) == 300
    short = Track(0, {i: _group(100, 100, 800) for i in range(102)})
    assert len(rejoin_across_cover([short, before, after], set())) == 3
    assert len(rejoin_across_cover([joined, before, after], {102})) == 3


def test_restart_cameras_cut_at_a_lasting_size_change_only():
    shrinking = Track(0, {i: _group(100, 100, 800 if i < 200 else 100) for i in range(600)})
    assert [(t.first, t.last) for t in restart_cameras([shrinking], frame_w=1920, frame_h=1080)] == [(0, 199), (200, 599)]
    spiking = Track(0, {i: _group(100, 100, 800 if 300 <= i < 303 else 100) for i in range(600)})
    assert len(restart_cameras([spiking], frame_w=1920, frame_h=1080)) == 1


def test_min_duration_drops_short_tracks_but_not_a_short_size_run_of_a_long_one():
    regions = [[_square(100, 100, 800 if t < 200 else 400)] for t in range(600)]
    regions[400] = [*regions[400], _square(1500, 700, 100)]

    def spans(min_duration):
        plans = plan_video(regions, set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=False, window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=min_duration, basicvsrpp_below=None)
        return [(p.start, p.stop) for p in plans]

    assert (400, 401) in spans(0)
    assert spans(2) == [span for span in spans(0) if span != (400, 401)]
    assert spans(300) == [(0, 200), (200 - LEAD_IN_FRAMES, 600)]


def test_filled_frames_interpolate_gaps():
    track = Track(0, {0: _group(0, 0, 100), 4: _group(40, 0, 100)})
    frames = filled_frames(track)
    assert list(frames) == [0, 1, 2, 3, 4]
    xs = [group.polygons[0][0][0] for group in frames.values()]
    assert xs == pytest.approx([0, 10, 20, 30, 40])


@pytest.mark.parametrize(("hop", "frames", "starts"), [
    (WINDOW_HOP, 1, [0]),
    (WINDOW_HOP, 121, [0]),
    (WINDOW_HOP, 122, [0, 88]),
    (WINDOW_HOP, 385, [0, 88, 176, 264]),
    (WINDOW_HOP, 386, [0, 88, 176, 264, 352]),
    (window_hop(17), 121, [0]),
    (window_hop(17), 122, [0, 104]),
    (window_hop(17), 600, [0, 104, 208, 312, 416, 520]),
])
def test_window_starts_cover_the_frames_with_hop(hop, frames, starts):
    assert window_starts(frames, hop) == starts


@pytest.mark.parametrize(
    ("real_frames", "frames"),
    [(1, 9), (9, 9), (10, 17), (17, 17), (18, 25), (34, 41), (65, 65), (66, 73), (113, 113), (114, 121), (121, 121)],
)
def test_a_window_runs_at_the_shortest_length_holding_its_frames(real_frames, frames):
    assert window_frames(real_frames) == frames


def test_an_ltx_window_is_as_short_as_its_frames_allow_and_a_basicvsrpp_one_stays_full():
    regions = [
        ([_square(1000, 300, 400)] if t < 20 else []) + [_square(100, 600, 300)] + ([_square(100, 100, 80)] if t < 20 else [])
        for t in range(300)
    ]
    plans = plan_video(
        regions, set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=False, window_hop=WINDOW_HOP,
        max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=0.12,
    )
    assert [(p.restorer, [(w.real_frames, w.frames) for w in p.windows]) for p in plans] == [
        ("ltx", [(20, 25)]),
        ("ltx", [(121, 121), (121, 121), (121, 121), (36, 41)]),
        ("basicvsrpp", [(20, 121)]),
    ]


def test_window_hop_from_the_overlap_frames():
    assert (window_hop(33), window_hop(17)) == (88, 104)


@pytest.mark.parametrize(("hop", "left", "right", "ramp"), [
    (WINDOW_HOP, range(12, 16), range(1, 5), (0.2, 0.4, 0.6, 0.8)),
    (window_hop(17), range(14, 16), range(1, 3), (1 / 3, 2 / 3)),
])
def test_hop_shares_latents_with_the_next_window(hop, left, right, ramp):
    shared = shared_latents(hop)
    assert (shared.left, shared.right) == (left, right)
    assert shared.ramp == pytest.approx(ramp)


@pytest.mark.parametrize("hop", [WINDOW_HOP, window_hop(17)])
def test_shared_latents_encode_the_same_frames(hop):
    def first_pixel(latent: int) -> int:
        return 0 if latent == 0 else 8 * latent - 7

    shared = shared_latents(hop)
    for left, right in zip(shared.left, shared.right, strict=True):
        assert first_pixel(left) == hop + first_pixel(right)


def test_plan_windows_follow_the_hop():
    regions = [[_square(300, 300, 120)] for _ in range(300)]
    (plan,) = plan_video(regions, set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=False, window_hop=window_hop(17), max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None)
    assert [w.start for w in plan.windows] == [0, 104, 208]
    assert plan.window_hop == window_hop(17)


def test_crossfade_weights_partition_unity():
    plans = plan_video([[_square(300 + t, 300, 120)] for t in range(300)], set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=True, window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None)
    windows = plans[0].windows
    total = np.zeros(300)
    for window, weight in zip(windows, crossfade_weights(windows)):
        total[window.start : window.stop] += weight
    assert np.allclose(total, 1.0)


@pytest.mark.parametrize("hop", [WINDOW_HOP, window_hop(17)])
def test_crossfade_hides_a_later_windows_unfused_lead_frames(hop):
    """A later window's free latent 0 sits in front of fused latents, and the decoder
    garbles the colour of that latent and the next one (#580): its first 9 frames get no weight."""
    plans = plan_video([[_square(300, 300, 120)] for _ in range(400)], set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=False, window_hop=hop, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None)
    windows = plans[0].windows
    weights = crossfade_weights(windows)
    overlap = windows[0].stop - windows[1].start
    for weight in weights[1:]:
        assert set(weight[:9]) == {0.0}
        assert weight[9] > 0.0
        assert np.all(np.diff(weight[:overlap]) >= 0.0) and weight[overlap - 1] == 1.0


def test_zoom_sides_cover_raw_and_respect_rate():
    raw = np.array([200] * 100 + [800] * 100 + [200] * 200)
    sides = zoom_crop_sides(raw)
    assert (sides >= raw).all()
    span = sides[120:] / sides[:-120]
    assert max(span.max(), (1 / span).max()) <= ZOOM_PER_WINDOW * (1 + 1 / raw.min())


def test_track_camera_contains_support_and_letterboxes():
    boxes = [(100.0 + 3 * t, 200.0, 400.0 + 3 * t, 500.0) for t in range(150)]
    camera = track_camera(boxes, frame_w=1920, frame_h=1080, feather=30)
    for crop, box in zip(camera, boxes):
        x1, y1, x2, y2 = crop.crop_box
        assert x1 <= box[0] and y1 <= box[1] and x2 >= box[2] and y2 >= box[3]
        assert crop.canvas == PLAN_CANVAS


def test_a_small_mosaic_gets_a_crop_of_its_box_and_border_only():
    """The canvas enlarges the crop: it is not widened toward the canvas size with more of the frame."""
    camera = track_camera([(900.0, 500.0, 1000.0, 600.0)] * 150, frame_w=1920, frame_h=1080, feather=0)
    (crop_box,) = {crop.crop_box for crop in camera}
    x1, y1, x2, y2 = crop_box
    assert (x1 + x2, y1 + y2) == (1900, 1100)
    assert x2 - x1 < 2 * 100


def test_a_big_mosaic_keeps_the_crop_widened_toward_the_canvas_size():
    camera = track_camera([(700.0, 300.0, 1100.0, 700.0)] * 150, frame_w=1920, frame_h=1080, feather=0)
    assert {crop.crop_box for crop in camera} == {(660, 260, 1140, 740)}


def test_a_track_is_cropped_one_way_on_all_its_frames():
    """Mostly small, so its few bigger frames keep the wide border instead of switching to a big mosaic's crop."""
    bigger = (720.0, 320.0, 1080.0, 680.0)
    mixed = track_camera([(750.0, 350.0, 1050.0, 650.0)] * 150 + [bigger] * 50, frame_w=1920, frame_h=1080, feather=0)
    alone = track_camera([bigger] * 50, frame_w=1920, frame_h=1080, feather=0)
    assert mixed[-1].side > alone[-1].side


def _dilated_mosaic(x: float, y: float, width: float, height: float) -> Region:
    """A model box with the outline of its mask dilated by 20 px, as ``regions_per_frame`` traces it."""
    x1, y1, x2, y2 = x - 20, y - 20, x + width + 20, y + height + 20
    return Region(box=(x, y, x + width, y + height), polygon=np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32))


def test_a_routed_track_feeds_basicvsrpp_the_crops_of_its_own_pipeline():
    frame = torch.randint(0, 256, (3, 1080, 1920), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    boxes = [(600.0 + 2 * t, 560.0 + t % 7, 800.0 + 2 * t, 806.0 + t % 7) for t in range(90)]
    (plan,) = plan_video(
        [[_dilated_mosaic(x1, y1, x2 - x1, y2 - y1)] for x1, y1, x2, y2 in boxes], set(), frame_w=1920, frame_h=1080,
        stereo=None, large_canvas=False, window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=0.25,
    )
    (window,) = plan.windows
    routed = torch.stack([crop_to_canvas(frame, crop, None) for crop in window.crops[: window.real_frames]]).float()

    raw = [extract_crop(frame, np.asarray(box), 1080, 1920) for box in boxes]
    plain = torch.stack(prepare_crops_for_restoration(raw, torch.device("cpu"), torch.float32)[0])

    assert plan.restorer == "basicvsrpp"
    assert (routed - plain.round()).abs().max() <= 1


@pytest.mark.parametrize(
    ("sides", "below", "expected"),
    [
        ((100, 120), 0.12, "basicvsrpp"),
        ((100, 130), 0.12, "ltx"),
        ((129, 50), 0.12, "basicvsrpp"),
        ((100, 120), None, "ltx"),
        ((100, 120), 0.09, "ltx"),
    ],
)
def test_a_track_goes_to_basicvsrpp_while_its_largest_mosaic_side_stays_under_the_share(sides, below, expected):
    boxes = [(10.0, 20.0, 10.0 + side, 20.0 + side / 2) for side in sides]
    assert track_restorer(boxes, frame_h=1080, basicvsrpp_below=below) == expected


@pytest.mark.parametrize(("frame_h", "side", "expected"), [(2160, 96, "basicvsrpp"), (2160, 150, "ltx"), (720, 60, "basicvsrpp"), (720, 70, "ltx")])
def test_a_video_taller_than_1080p_routes_by_the_1080p_size(frame_h, side, expected):
    assert track_restorer([(0.0, 0.0, float(side), 10.0)], frame_h=frame_h, basicvsrpp_below=0.09) == expected


def test_routing_gives_small_tracks_basicvsrpp_on_its_canvas_and_big_ones_ltx():
    regions = [[_square(100, 100, 80), _square(1000, 300, 400)] for _ in range(150)]
    plans = plan_video(
        regions, set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=False, window_hop=WINDOW_HOP,
        max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=0.12,
    )
    routed = {plan.restorer: {w.canvas for w in plan.windows} for plan in plans}
    assert routed == {"basicvsrpp": {BASICVSRPP_CANVAS}, "ltx": {PLAN_CANVAS}}


def test_track_camera_eases_around_a_brief_box_spike():
    boxes = [(833.0, 235.0, 1059.0, 731.0)] * 95 + [(833.0, 295.0, 1059.0, 761.0)] * 10 + [(833.0, 235.0, 1059.0, 731.0)] * 95
    boxes[100] = (833.0, 295.0, 1059.0, 784.0)
    camera = track_camera(boxes, frame_w=1920, frame_h=1080, feather=30)
    tops = np.array([crop.crop_box[1] for crop in camera])
    assert np.abs(np.diff(tops, 2)).max() <= 2
    for crop, box in zip(camera, boxes):
        x1, y1, x2, y2 = crop.crop_box
        assert x1 <= box[0] and y1 <= box[1] and x2 >= box[2] and y2 >= box[3]


def test_track_camera_moves_steadily_while_the_mosaic_leaves_the_frame():
    """The box edges advance in 20 px steps, as a coarse detection mask gives them on 4K."""
    box_lefts = [1000.0 + 20 * (frame * 3 // 4) for frame in range(180)]
    boxes = [(left, 600.0, min(left + 900.0, 3840.0), 1600.0) for left in box_lefts]
    camera = track_camera(boxes, frame_w=3840, frame_h=2160, feather=60)
    lefts_before_the_border = np.array([crop.crop_box[0] for crop in camera if crop.crop_box[2] < 3840])
    assert np.abs(np.diff(lefts_before_the_border, 2)).max() <= 2
    for crop, box in zip(camera, boxes):
        x1, y1, x2, y2 = crop.crop_box
        assert x1 <= box[0] and y1 <= box[1] and x2 >= box[2] and y2 >= box[3]


def test_large_crops_use_the_large_canvas():
    plans = plan_video([[_square(200, 100, 700)] for _ in range(50)], set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=True, window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None)
    assert plans[0].windows[0].canvas == LARGE_CANVAS
    capped = plan_video([[_square(200, 100, 700)] for _ in range(50)], set(), frame_w=1920, frame_h=1080, stereo=None, large_canvas=False, window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None)
    assert capped[0].windows[0].canvas == PLAN_CANVAS
    assert letterbox((0, 0, 900, 900), LARGE_CANVAS).resize_hw == (LARGE_CANVAS, LARGE_CANVAS)


def test_traced_polygons_are_compact_int32_points():
    mask = torch.zeros(1, 16, 16, dtype=torch.bool)
    mask[0, 4:10, 5:12] = True
    ((region,),) = regions_per_frame(Detections([np.array([[20.7, 16.2, 50.0, 41.9]])], [mask]), 64, 64)
    assert region.box == (20.0, 16.0, 50.0, 41.0)
    assert isinstance(region.polygon, np.ndarray)
    assert region.polygon.dtype == np.int32 and region.polygon.ndim == 2 and region.polygon.shape[1] == 2
    assert RegionGroup(region.box, (region.polygon,)).extent == (0.0, 0.0, 63.0, 59.0)


def _random_detections(seed: int, frames: int, mask_hw: tuple[int, int]) -> Detections:
    """Blobs of many sizes per frame, from specks to most of the frame, some touching an edge;
    a frame may have none."""
    rng = np.random.default_rng(seed)
    boxes, masks = [], []
    for _ in range(frames):
        count = int(rng.integers(0, 5))
        frame_masks = torch.zeros((count, *mask_hw), dtype=torch.bool)
        for mask in frame_masks:
            h, w = (int(rng.integers(1, side)) for side in mask_hw)
            y, x = int(rng.integers(0, mask_hw[0] - h + 1)), int(rng.integers(0, mask_hw[1] - w + 1))
            mask[y : y + h, x : x + w] = torch.from_numpy(rng.random((h, w)) < 0.8)
        boxes.append(rng.uniform(0, 500, (count, 4)).astype(np.float32))
        masks.append(frame_masks)
    return Detections(boxes, masks)


def _same_regions(a: list[list[Region]], b: list[list[Region]]) -> bool:
    return [[(r.box, r.polygon.tolist()) for r in frame] for frame in a] == [
        [(r.box, r.polygon.tolist()) for r in frame] for frame in b
    ]


@pytest.mark.parametrize("seed", range(3))
def test_a_batch_traces_each_detection_as_alone(seed, monkeypatch):
    detections = _random_detections(seed, frames=6, mask_hw=(36, 64))
    batched = regions_per_frame(detections, 270, 480)
    alone = [
        [region for box, mask in zip(boxes, masks) for region in regions_per_frame(Detections([box[None]], [mask[None]]), 270, 480)[0]]
        for boxes, masks in zip(detections.boxes_xyxy, detections.masks)
    ]
    monkeypatch.setattr(ltx_regions, "UPSAMPLE_BYTES", 3 * 4 * 270 * 480)
    monkeypatch.setattr(ltx_regions, "DILATE_PIXELS", 200 * 200)
    in_small_calls = regions_per_frame(detections, 270, 480)
    assert sum(map(len, batched)) > 6
    assert _same_regions(batched, alone) and _same_regions(in_small_calls, alone)


def test_frames_without_masks_trace_no_regions():
    empty = torch.zeros((0, 36, 64), dtype=torch.bool)
    assert regions_per_frame(Detections([np.zeros((0, 4))] * 2, [empty, empty]), 270, 480) == [[], []]


def test_gap_polygons_map_the_nearer_polygon_onto_the_interpolated_bounds_in_float64():
    polygon = np.array([[0, 0], [100, 20], [40, 100]], dtype=np.int32)
    later = np.array([[20, 20], [80, 30], [50, 80]], dtype=np.int32)
    track = Track(0, {0: RegionGroup((0.0, 0.0, 1.0, 1.0), (polygon,)), 2: RegionGroup((0.0, 0.0, 1.0, 1.0), (later,))})
    (mapped,) = filled_frames(track)[1].polygons
    assert mapped.dtype == np.float64
    assert mapped.tolist() == [[10.0, 10.0], [90.0, 26.0], [42.0, 90.0]]


def _random_video(seed: int, frames: int) -> tuple[list[list[Region]], set[int]]:
    """Drifting mosaics of a few sizes with dropped detections, size jumps, nested
    continuations and random scene cuts."""
    rng = np.random.default_rng(seed)
    regions: list[list[Region]] = [[] for _ in range(frames)]
    for _ in range(frames // 60):
        start = int(rng.integers(0, frames - 10))
        length = int(rng.integers(5, 400))
        x, y = rng.uniform(0, 1500), rng.uniform(0, 800)
        side = float(rng.choice([40.0, 120.0, 400.0]))
        child = rng.random() < 0.4
        for f in range(start, min(frames, start + length)):
            if rng.random() < 0.08:
                continue
            x = min(max(x + rng.normal(0, 3), 0.0), 1400.0)
            y = min(max(y + rng.normal(0, 3), 0.0), 600.0)
            if rng.random() < 0.01:
                side = float(min(max(side * rng.choice([0.5, 2.0]), 40.0), 400.0))
            regions[f].append(_square(round(x), round(y), side))
            if child and f > start + 30:
                regions[f].append(_square(round(x + side / 3), round(y + side / 3), side / 6))
    cuts = {int(c) for c in rng.choice(np.arange(1, frames), size=frames // 400, replace=False)}
    return regions, cuts


def _plan_digest(plans) -> str:
    digest = hashlib.sha256()
    for plan in plans:
        digest.update(repr((plan.track_id, plan.start, plan.window_hop, np.round(plan.presence, 6).tolist())).encode())
        for polygons in plan.polygons:
            for polygon in polygons:
                digest.update(np.round(np.asarray(polygon, dtype=np.float64), 3).tobytes())
        for w in plan.windows:
            crops = [(*crop.crop_box, crop.canvas) for crop in w.crops]
            digest.update(repr((w.index, w.track_id, w.start, w.real_frames, crops)).encode())
    return digest.hexdigest()


def test_plan_video_output_matches_the_recorded_plan():
    regions, cuts = _random_video(0, 4000)
    plans = plan_video(regions, cuts, frame_w=1920, frame_h=1080, stereo=None, large_canvas=True, window_hop=window_hop(17), max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None)
    assert _plan_digest(plans) == "a5f14430e5977b3fb3697e059206a240b6763047a36ce3e025fa4527fd02c0f2"


def test_gap_fill_keeps_outlines_inside_the_frame_when_boxes_leave_it():
    outline = np.array([[0, 0], [60, 0], [60, 10], [0, 10]], dtype=np.int32)
    tall = Region(box=(0.0, -800.0, 100.0, 100.0), polygon=outline)
    hugging = Region(box=(0.0, -5.0, 100.0, 100.0), polygon=outline)
    regions = [[tall], [], [], []] + [[hugging] for _ in range(200)]
    (plan,) = plan_video(regions, set(), frame_w=1280, frame_h=720, stereo=None, large_canvas=False, window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None)
    points = np.concatenate([polygon for polygons in plan.polygons for polygon in polygons])
    assert points.min() >= 0


def _eye_square(stereo: StereoLayout, eye: int, x: float, y: float, side: float) -> Region:
    """A square at (x, y) in eye ``eye`` (0 left, 1 right)."""
    dx, dy = stereo.right_offset
    return _square(x + eye * dx, y + eye * dy, side)


@pytest.mark.parametrize("kind", ["sbs", "tb"])
def test_stereo_mosaics_too_far_apart_for_one_subject_are_planned_per_eye(kind):
    eye = 1000
    stereo = StereoLayout(kind, eye * (2 if kind == "sbs" else 1), eye * (2 if kind == "tb" else 1))
    axis = 0 if kind == "sbs" else 1
    regions = [
        [_eye_square(stereo, 0, *np.roll((eye - 160 + t % 3, 300), axis), 150), _eye_square(stereo, 1, *np.roll((5 + t % 3, 300), axis), 150)]
        for t in range(250)
    ]
    settings = dict(frame_w=stereo.frame_w, frame_h=stereo.frame_h, large_canvas=False, window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None)

    flat = plan_video(regions, set(), stereo=None, **settings)
    plans = plan_video(regions, set(), stereo=stereo, **settings)

    assert any(c.crop_box[axis] < eye < c.crop_box[axis + 2] for p in flat for w in p.windows for c in w.crops)
    assert [p.track_id for p in plans] == [0, 1]
    windows = [w for p in plans for w in p.windows]
    assert [w.index for w in windows] == list(range(len(windows)))
    for plan, (low, high) in zip(plans, ((0, eye), (eye, 2 * eye))):
        assert all(low <= c.crop_box[axis] and c.crop_box[axis + 2] <= high for w in plan.windows for c in w.crops)
        points = np.concatenate([polygon for polygons in plan.polygons for polygon in polygons])
        assert low <= points[:, axis].min() and points[:, axis].max() <= high


def test_stereo_right_eye_detections_the_twin_missed_get_no_second_track():
    eye, disparity = 1000, -40
    stereo = StereoLayout("sbs", 2 * eye, eye)
    regions = [
        [
            _eye_square(stereo, 0, 300, 400, 150),
            _eye_square(stereo, 1, 300 + disparity + 45, 445, 60) if 100 <= t < 160 else _eye_square(stereo, 1, 300 + disparity, 400, 150),
        ]
        for t in range(250)
    ]
    plans = plan_video(
        regions, set(), frame_w=stereo.frame_w, frame_h=stereo.frame_h, stereo=stereo, large_canvas=False,
        window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None,
    )
    assert [p.track_id for p in plans] == [0, 1]


def test_stereo_right_eye_mosaic_in_a_twins_notch_keeps_its_own_track():
    eye, disparity = 1000, -40
    stereo = StereoLayout("sbs", 2 * eye, eye)
    ell = np.array([[0, 0], [300, 0], [300, 60], [60, 60], [60, 300], [0, 300]], dtype=np.int32)

    def shape(x: float, y: float) -> Region:
        polygon = ell + np.array((x, y), dtype=np.int32)
        return Region(box=(x, y, x + 300.0, y + 300.0), polygon=polygon)

    regions = [
        [shape(200, 300), shape(eye + 200 + disparity, 300), _square(eye + 200 + disparity + 150, 450, 100)]
        for _ in range(250)
    ]
    plans = plan_video(
        regions, set(), frame_w=stereo.frame_w, frame_h=stereo.frame_h, stereo=stereo, large_canvas=False,
        window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None,
    )
    assert len(plans) == 3


def test_stereo_twin_paints_the_right_eye_mosaic_its_shift_misses():
    eye = 1000
    stereo = StereoLayout("sbs", 2 * eye, eye)
    wider = _rectangle(eye + 260, 400, eye + 440, 550)  # the right eye sees the mosaic wider than a shift of the left
    regions = [[_eye_square(stereo, 0, 300, 400, 150), wider] for _ in range(250)]
    left, twin = plan_video(
        regions, set(), frame_w=stereo.frame_w, frame_h=stereo.frame_h, stereo=stereo, large_canvas=False,
        window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None,
    )
    assert all(not (_mask((wider.polygon,)) & ~_mask(frame)).any() for frame in twin.polygons)


def test_a_short_tracks_twin_keeps_its_short_window_on_the_large_canvas():
    eye = 1000
    stereo = StereoLayout("sbs", 2 * eye, eye)
    regions = [
        [_eye_square(stereo, 0, 100, 100, 700), _eye_square(stereo, 1, 60, 100, 700)] if t < 40 else []
        for t in range(250)
    ]
    plans = plan_video(
        regions, set(), frame_w=stereo.frame_w, frame_h=stereo.frame_h, stereo=stereo, large_canvas=True,
        window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None,
    )
    assert [[(w.canvas, w.real_frames, w.frames) for w in p.windows] for p in plans] == [[(LARGE_CANVAS, 40, 41)]] * 2


def test_a_twin_takes_its_left_tracks_restorer_and_a_right_only_track_gets_its_own():
    eye = 1000
    stereo = StereoLayout("sbs", 2 * eye, eye)
    regions = [
        [_eye_square(stereo, 0, 300, 400, 150), _eye_square(stereo, 1, 260, 400, 150), _eye_square(stereo, 1, 600, 650, 250)]
        for _ in range(250)
    ]
    left, twin, right_only = plan_video(
        regions, set(), frame_w=stereo.frame_w, frame_h=stereo.frame_h, stereo=stereo, large_canvas=False,
        window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=0.2,
    )
    assert (left.restorer, twin.restorer, right_only.restorer) == ("basicvsrpp", "basicvsrpp", "ltx")
    assert {w.canvas for w in twin.windows} == {BASICVSRPP_CANVAS}


def test_stereo_right_eye_detection_merging_two_twins_gets_no_track():
    eye = 1000
    stereo = StereoLayout("sbs", 2 * eye, eye)
    regions = [
        [_eye_square(stereo, 0, 200, 400, 150), _eye_square(stereo, 0, 400, 400, 150)]
        + ([_rectangle(eye + 160, 400, eye + 510, 550)] if 100 <= t < 160 else [_eye_square(stereo, 1, 160, 400, 150), _eye_square(stereo, 1, 360, 400, 150)])
        for t in range(250)
    ]
    plans = plan_video(
        regions, set(), frame_w=stereo.frame_w, frame_h=stereo.frame_h, stereo=stereo, large_canvas=False,
        window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None,
    )
    assert len(plans) == 4


@pytest.mark.parametrize("kind", ["sbs", "tb"])
def test_stereo_right_eye_restores_each_left_track_as_a_twin(kind):
    eye, disparity = 1000, -40
    stereo = StereoLayout(kind, eye * (2 if kind == "sbs" else 1), eye * (2 if kind == "tb" else 1))
    regions = [
        [
            _eye_square(stereo, 0, 300 + t // 10, 400, 150),
            _eye_square(stereo, 1, 300 + disparity + t // 10, 400, 150),
            _eye_square(stereo, 1, 700, 700, 150),
        ]
        for t in range(250)
    ]
    left, twin, right_only = plan_video(
        regions, set(), frame_w=stereo.frame_w, frame_h=stereo.frame_h, stereo=stereo, large_canvas=False,
        window_hop=WINDOW_HOP, max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None,
    )

    windows = [w for plan in (left, twin, right_only) for w in plan.windows]
    assert [w.index for w in windows] == list(range(len(windows)))
    dx, dy = stereo.right_offset
    for left_window, twin_window in zip(left.windows, twin.windows):
        for left_crop, twin_crop in zip(left_window.crops, twin_window.crops):
            x1, y1, x2, y2 = left_crop.crop_box
            assert twin_crop.crop_box == (x1 + dx + disparity, y1 + dy, x2 + dx + disparity, y2 + dy)


def _track_plan(
    track_id: int, canvas: int, windows: list[tuple[int, int, int]], restorer: str = "ltx"
) -> TrackPlan:
    crop = CropFrame((0, 0, 10, 10), (canvas, canvas), (0, 0, 0, 0))
    return TrackPlan(
        track_id, windows[0][1], (), (),
        tuple(Window(index, track_id, start, frames, (crop,) * frames) for index, start, frames in windows),
        WINDOW_HOP,
        restorer,
    )


_TWO_TRACKS = [_track_plan(4, 512, [(0, 0, 121), (1, 104, 121)]), _track_plan(9, 768, [(2, 30, 50)])]


def test_plan_summary_counts_the_tracks_of_each_restorer_and_the_windows_of_each_canvas():
    plans = [*_TWO_TRACKS, _track_plan(11, 256, [(3, 40, 60)], "basicvsrpp")]
    assert plan_summary(300, 1, plans) == (
        "LTX plan: 300 frames, 1 scene cuts, 3 tracks (2 LTX, 1 BasicVSR++), 4 windows: 1 at 256, 2 at 512, 1 at 768"
    )
    assert plan_summary(50, 0, []) == "LTX plan: 50 frames, 0 scene cuts, 0 tracks (0 LTX, 0 BasicVSR++), 0 windows"


def test_plan_summary_counts_short_windows_by_length():
    crop = CropFrame((0, 0, 10, 10), (512, 512), (0, 0, 0, 0))
    short = [TrackPlan(t, 0, (), (), (Window(t, t, 0, 5, (crop,) * 5, frames),), WINDOW_HOP, "ltx") for t, frames in enumerate((9, 17, 9))]
    assert plan_summary(300, 0, [*_TWO_TRACKS, *short]).endswith(
        "6 windows: 5 at 512, 1 at 768; short windows: 2 of 9 frames, 1 of 17 frames"
    )


def test_plan_window_lines_give_each_window_in_frames_of_the_whole_input():
    segment_starting_at_frame_1000 = range(1000, 1300)
    assert plan_window_lines(_TWO_TRACKS, {150}, segment_starting_at_frame_1000) == [
        "LTX window 1/3: frames 1000-1120 (track 1, canvas 512, overlap with next 17)",
        "LTX window 2/3: frames 1104-1224 (track 1, canvas 512)",
        "LTX window 3/3: frames 1030-1079 (track 2, canvas 768)",
        "LTX scene cuts: 1150",
    ]
    assert plan_window_lines([], set(), range(0)) == []
