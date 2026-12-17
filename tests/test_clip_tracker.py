# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import numpy as np
import pytest
import torch

from jasna.tracking.clip_tracker import ClipTracker


def _det(
    *,
    box: tuple[float, float, float, float] = (0.0, 0.0, 10.0, 10.0),
    mask_hw: tuple[int, int] = (4, 4),
) -> tuple[np.ndarray, torch.Tensor]:
    bboxes = np.array([box], dtype=np.float32)
    masks = torch.zeros((1, mask_hw[0], mask_hw[1]), dtype=torch.bool)
    masks[0, 0, 0] = True
    return bboxes, masks


def _no_det(*, mask_hw: tuple[int, int] = (4, 4)) -> tuple[np.ndarray, torch.Tensor]:
    bboxes = np.zeros((0, 4), dtype=np.float32)
    masks = torch.zeros((0, mask_hw[0], mask_hw[1]), dtype=torch.bool)
    return bboxes, masks


# single track: accumulate frames, flush returns clip
def test_single_track_accumulates_frames_and_flush() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.0)

    for frame_idx in range(4):
        bboxes, masks = _det()
        ended, active = tracker.update(frame_idx, bboxes, masks)
        assert ended == []
        assert active == {0}

    assert set(tracker.active_clips.keys()) == {0}
    assert tracker.active_clips[0].start_frame == 0
    assert tracker.active_clips[0].end_frame == 3
    assert tracker.active_clips[0].frame_count == 4

    ended = tracker.flush()
    assert len(ended) == 1
    assert ended[0].split_due_to_max_size is False
    assert ended[0].clip.track_id == 0
    assert ended[0].clip.frame_count == 4


# end track when there are no detections
def test_clip_ends_when_no_detections() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.0)

    for frame_idx in range(3):
        bboxes, masks = _det()
        ended, active = tracker.update(frame_idx, bboxes, masks)
        assert ended == []
        assert active == {0}

    bboxes, masks = _no_det()
    ended, active = tracker.update(3, bboxes, masks)
    assert active == set()
    assert len(ended) == 1
    assert ended[0].split_due_to_max_size is False
    assert ended[0].clip.start_frame == 0
    assert ended[0].clip.end_frame == 2
    assert ended[0].clip.frame_count == 3


# split by max size: first clip ends, next frame starts a new track
def test_split_due_to_max_clip_size_starts_new_track_next_frame() -> None:
    tracker = ClipTracker(max_clip_size=3, temporal_overlap=0, iou_threshold=0.0)

    for frame_idx in range(2):
        bboxes, masks = _det()
        ended, _ = tracker.update(frame_idx, bboxes, masks)
        assert ended == []

    bboxes, masks = _det()
    ended, active = tracker.update(2, bboxes, masks)
    assert len(ended) == 1
    assert ended[0].split_due_to_max_size is True
    assert ended[0].clip.track_id == 0
    assert ended[0].clip.frame_count == 3
    assert ended[0].clip.end_frame == 2
    # The split frame stays pending on its track so it is still blended.
    assert active == {0}

    bboxes, masks = _det()
    ended, active = tracker.update(3, bboxes, masks)
    assert ended == []
    assert active == {1}
    assert set(tracker.active_clips.keys()) == {1}


# temporal overlap: continuation clips are shorter so (overlap + normal) == max_clip_size
def test_temporal_overlap_split_creates_overlapping_continuation_clip() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=2, iou_threshold=0.0)

    for frame_idx in range(9):
        bboxes, masks = _det()
        ended, _ = tracker.update(frame_idx, bboxes, masks)
        assert ended == []

    bboxes, masks = _det()
    ended, active = tracker.update(9, bboxes, masks)
    assert len(ended) == 1
    assert ended[0].split_due_to_max_size is True
    assert ended[0].clip.track_id == 0
    assert ended[0].clip.frame_count == 10
    assert ended[0].continuation_track_id is not None

    child_id = int(ended[0].continuation_track_id)
    assert active == {child_id}
    assert child_id in tracker.active_clips
    child = tracker.active_clips[child_id]
    assert child.is_continuation is True
    assert child.start_frame == 6  # last 2*overlap=4 frames: 6,7,8,9
    assert child.end_frame == 9
    assert child.frame_count == 4

    bboxes, masks = _det()
    ended, active = tracker.update(10, bboxes, masks)
    assert ended == []
    assert active == {child_id}
    assert tracker.active_clips[child_id].frame_count == 5


# overlapping detections within a frame are merged into one track
def test_merge_overlapping_boxes_results_in_single_track() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.3)

    bboxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
    masks = torch.zeros((2, 4, 4), dtype=torch.bool)
    masks[0, 0, 0] = True
    masks[1, 1, 1] = True

    ended, active = tracker.update(0, bboxes, masks)
    assert ended == []
    assert len(active) == 1
    assert len(tracker.active_clips) == 1


# matching loop breaks when IoU below threshold: old track ends, new track starts
def test_low_iou_breaks_matching_loop_and_ends_previous_track() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.9)

    bboxes, masks = _det(box=(0.0, 0.0, 10.0, 10.0))
    ended, active = tracker.update(0, bboxes, masks)
    assert ended == []
    assert active == {0}

    bboxes, masks = _det(box=(100.0, 100.0, 110.0, 110.0))
    ended, active = tracker.update(1, bboxes, masks)
    assert len(ended) == 1
    assert ended[0].split_due_to_max_size is False
    assert ended[0].clip.track_id == 0
    assert ended[0].clip.frame_count == 1
    assert active == {1}


# one track matches, the other doesn't: unmatched active track is ended
def test_unmatched_track_is_ended_when_other_track_matches() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.3)

    bboxes = np.array([[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 110.0, 110.0]], dtype=np.float32)
    masks = torch.zeros((2, 4, 4), dtype=torch.bool)
    masks[0, 0, 0] = True
    masks[1, 1, 1] = True

    ended, active = tracker.update(0, bboxes, masks)
    assert ended == []
    assert active == {0, 1}

    bboxes, masks = _det(box=(0.0, 0.0, 10.0, 10.0))
    ended, active = tracker.update(1, bboxes, masks)
    assert len(ended) == 1
    assert ended[0].split_due_to_max_size is False
    assert ended[0].clip.track_id == 1
    assert active == {0}


@pytest.mark.parametrize("reverse", [False, True])
def test_a_mosaic_split_in_place_keeps_its_crop_and_both_moving_masks(reverse):
    tracker = ClipTracker(max_clip_size=60)
    whole = (200, 230, 1720, 850)
    tracker.update(0, *_det(box=whole))
    for frame in range(1, 21):
        x = 920 - 10 * frame
        boxes = np.array([[200, 230, x, 850], [x + 20, 230, 1720, 850]], dtype=np.float32)
        masks = torch.zeros(2, 4, 4, dtype=torch.bool)
        masks[0, frame % 4, 0] = masks[1, frame % 4, 3] = True
        order = [1, 0] if reverse else [0, 1]
        ended, active = tracker.update(frame, boxes[order], masks[order])
        assert not ended and active == {0}
        clip = tracker.active_clips[0]
        np.testing.assert_array_equal(clip.bboxes[-1], whole)
        assert torch.equal(clip.masks[-1], masks.any(dim=0))
    tracker.update(21, *_det(box=whole))
    assert [end.clip.frame_count for end in tracker.flush()] == [22]


@pytest.mark.parametrize("pieces", [
    [(0, 0, 62, 80), (138, 0, 200, 80)],
    [(0, 0, 180, 80), (190, 0, 240, 80)],
    [(0, 0, 200, 80), (70, 10, 100, 50)],
], ids=["wide gap", "new neighbour", "nested detection"])
def test_detections_that_do_not_split_the_previous_area_stay_separate(pieces):
    tracker = ClipTracker(max_clip_size=60)
    tracker.update(0, *_det(box=(0, 0, 200, 80)))
    masks = torch.ones(2, 4, 4, dtype=torch.bool)
    _, active = tracker.update(1, np.array(pieces, dtype=np.float32), masks)
    assert len(active) == 2


@pytest.mark.parametrize("boundary", ["gap", "cut", "other track"])
def test_a_split_needs_one_unambiguous_track_on_the_previous_frame(boundary):
    tracker = ClipTracker(max_clip_size=60, max_detection_gap=2)
    whole = [(0, 0, 200, 80)]
    if boundary == "other track":
        whole.append((190, 0, 240, 80))
    tracker.update(0, np.array(whole, dtype=np.float32), torch.ones(len(whole), 4, 4, dtype=torch.bool))
    if boundary == "gap":
        tracker.update(1, *_no_det())
    elif boundary == "cut":
        tracker.flush()
    pieces = np.array([(0, 0, 100, 80), (110, 0, 200, 80)], dtype=np.float32)
    tracker.update(2 if boundary == "gap" else 1, pieces, torch.ones(2, 4, 4, dtype=torch.bool))
    boxes = [clip.bboxes[-1] for clip in tracker.active_clips.values() if not clip.coast_count]
    np.testing.assert_array_equal(sorted(boxes, key=lambda box: box[0]), pieces)


def test_one_mosaic_splits_into_two_detections_continues_best_and_starts_new_track() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.3)

    bboxes, masks = _det(box=(0.0, 0.0, 10.0, 10.0))
    ended, active = tracker.update(0, bboxes, masks)
    assert ended == []
    assert active == {0}

    bboxes = np.array(
        [
            [0.0, 0.0, 10.0, 10.0],  # best continuation for track 0
            [20.0, 0.0, 30.0, 10.0],  # new mosaic
        ],
        dtype=np.float32,
    )
    masks = torch.zeros((2, 4, 4), dtype=torch.bool)
    masks[0, 0, 0] = True
    masks[1, 1, 1] = True

    ended, active = tracker.update(1, bboxes, masks)
    assert ended == []
    assert active == {0, 1}
    assert tracker.active_clips[0].start_frame == 0
    assert tracker.active_clips[0].end_frame == 1
    assert tracker.active_clips[1].start_frame == 1


def test_two_mosaics_merge_into_one_detection_continues_best_and_ends_other_track() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.3)

    bboxes = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 0.0, 30.0, 10.0]], dtype=np.float32)
    masks = torch.zeros((2, 4, 4), dtype=torch.bool)
    masks[0, 0, 0] = True
    masks[1, 1, 1] = True

    ended, active = tracker.update(0, bboxes, masks)
    assert ended == []
    assert active == {0, 1}

    # Single detection overlaps only track 1 (acts like "merged region" / blob).
    bboxes, masks = _det(box=(18.0, 0.0, 30.0, 10.0))
    ended, active = tracker.update(1, bboxes, masks)

    assert active == {1}
    assert len(ended) == 1
    assert ended[0].split_due_to_max_size is False
    assert ended[0].clip.track_id == 0
    assert ended[0].clip.frame_count == 1


def test_two_mosaics_blend_and_detector_outputs_two_overlapping_boxes_continues_one_track() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.3)

    bboxes = np.array([[0.0, 0.0, 10.0, 10.0], [40.0, 0.0, 50.0, 10.0]], dtype=np.float32)
    masks = torch.zeros((2, 4, 4), dtype=torch.bool)
    masks[0, 0, 0] = True
    masks[1, 1, 1] = True

    ended, active = tracker.update(0, bboxes, masks)
    assert ended == []
    assert active == {0, 1}

    # Two detections overlap each other -> merged into one detection before matching.
    bboxes = np.array([[0.0, 0.0, 12.0, 10.0], [2.0, 0.0, 14.0, 10.0]], dtype=np.float32)
    masks = torch.zeros((2, 4, 4), dtype=torch.bool)
    masks[0, 0, 0] = True
    masks[1, 1, 1] = True

    ended, active = tracker.update(1, bboxes, masks)
    assert active == {0}
    assert len(ended) == 1
    assert ended[0].split_due_to_max_size is False
    assert ended[0].clip.track_id == 1
    assert ended[0].clip.frame_count == 1


# invalid overlap settings raise
@pytest.mark.parametrize(
    ("max_clip_size", "temporal_overlap"),
    [
        (5, 5),
        (5, 6),
        (5, 3),  # 2*overlap >= max_clip_size
        (1, 1),
        (5, -1),
    ],
)
def test_invalid_temporal_overlap_raises(max_clip_size: int, temporal_overlap: int) -> None:
    with pytest.raises(ValueError):
        ClipTracker(max_clip_size=max_clip_size, temporal_overlap=temporal_overlap)


def test_tracked_clip_frame_indices() -> None:
    from jasna.tracking.clip_tracker import TrackedClip
    bbox = np.array([0, 0, 10, 10], dtype=np.float32)
    mask = torch.zeros((4, 4), dtype=torch.bool)
    clip = TrackedClip(track_id=0, start_frame=5, mask_resolution=(4, 4),
                       bboxes=[bbox, bbox, bbox], masks=[mask, mask, mask])
    assert clip.frame_indices() == [5, 6, 7]


def test_compute_iou_matrix_empty_boxes() -> None:
    from jasna.tracking.clip_tracker import compute_iou_matrix
    empty = np.zeros((0, 4), dtype=np.float32)
    boxes = np.array([[0, 0, 10, 10]], dtype=np.float32)
    assert compute_iou_matrix(empty, boxes).shape == (0, 1)
    assert compute_iou_matrix(boxes, empty).shape == (1, 0)


@pytest.mark.parametrize(("inclusive", "expected"), [(True, [[0, 2, 3], [1]]), (False, [[0, 2], [1], [3]])])
def test_iou_groups_chain_overlaps_in_index_order(inclusive, expected) -> None:
    from jasna.tracking.clip_tracker import iou_groups

    boxes = np.array(
        [[0, 0, 10, 10], [100, 100, 110, 110], [1, 1, 11, 11], [0, 0, 10, 20]], dtype=np.float32
    )
    assert iou_groups(boxes, 0.5, inclusive=inclusive) == expected


def test_merge_overlapping_boxes_empty() -> None:
    from jasna.tracking.clip_tracker import merge_overlapping_boxes
    empty_boxes = np.zeros((0, 4), dtype=np.float32)
    empty_masks = torch.zeros((0, 4, 4), dtype=torch.bool)
    out_b, out_m = merge_overlapping_boxes(empty_boxes, empty_masks, iou_threshold=0.5)
    assert out_b.shape == (0, 4)
    assert out_m.shape == (0, 4, 4)


def test_negative_max_detection_gap_raises() -> None:
    with pytest.raises(ValueError):
        ClipTracker(max_clip_size=5, max_detection_gap=-1)


def test_gap_bridged_when_within_max_gap() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.0, max_detection_gap=2)

    for frame_idx in range(3):
        bboxes, masks = _det()
        ended, active = tracker.update(frame_idx, bboxes, masks)
        assert ended == []
        assert active == {0}

    bboxes, masks = _no_det()
    ended, active = tracker.update(3, bboxes, masks)
    assert ended == []
    assert active == {0}
    assert tracker.active_clips[0].coast_count == 1

    bboxes, masks = _det()
    ended, active = tracker.update(4, bboxes, masks)
    assert ended == []
    assert active == {0}

    clip = tracker.active_clips[0]
    assert clip.frame_count == 5
    assert clip.coast_count == 0
    np.testing.assert_array_equal(clip.bboxes[3], clip.bboxes[2])

    ended = tracker.flush()
    assert len(ended) == 1
    assert ended[0].clip.frame_count == 5
    assert ended[0].trimmed_frame_indices == ()


def test_gap_exceeding_max_gap_ends_trimmed() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.0, max_detection_gap=2)

    for frame_idx in range(3):
        bboxes, masks = _det()
        tracker.update(frame_idx, bboxes, masks)

    for frame_idx in (3, 4):
        bboxes, masks = _no_det()
        ended, active = tracker.update(frame_idx, bboxes, masks)
        assert ended == []
        assert active == {0}

    bboxes, masks = _no_det()
    ended, active = tracker.update(5, bboxes, masks)
    assert active == set()
    assert len(ended) == 1
    assert ended[0].split_due_to_max_size is False
    assert ended[0].clip.frame_count == 3
    assert ended[0].clip.end_frame == 2
    assert ended[0].trimmed_frame_indices == (3, 4)
    assert len(ended[0].clip.masks) == 3


def test_gap_bridge_requires_iou_match() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.0, max_detection_gap=1)

    for frame_idx in range(3):
        bboxes, masks = _det(box=(0.0, 0.0, 10.0, 10.0))
        tracker.update(frame_idx, bboxes, masks)

    bboxes, masks = _no_det()
    ended, active = tracker.update(3, bboxes, masks)
    assert ended == []
    assert active == {0}

    bboxes, masks = _det(box=(100.0, 100.0, 110.0, 110.0))
    ended, active = tracker.update(4, bboxes, masks)
    assert len(ended) == 1
    assert ended[0].clip.track_id == 0
    assert ended[0].clip.frame_count == 3
    assert ended[0].trimmed_frame_indices == (3,)
    assert active == {1}
    assert tracker.active_clips[1].start_frame == 4


def test_legit_fast_blink_stays_two_clips() -> None:
    tracker = ClipTracker(max_clip_size=20, temporal_overlap=0, iou_threshold=0.0, max_detection_gap=2)

    for frame_idx in range(3):
        bboxes, masks = _det()
        tracker.update(frame_idx, bboxes, masks)

    all_ended = []
    for frame_idx in range(3, 8):
        bboxes, masks = _no_det()
        ended, _ = tracker.update(frame_idx, bboxes, masks)
        all_ended.extend(ended)

    assert len(all_ended) == 1
    assert all_ended[0].clip.frame_count == 3
    assert all_ended[0].trimmed_frame_indices == (3, 4)

    for frame_idx in range(8, 12):
        bboxes, masks = _det()
        ended, active = tracker.update(frame_idx, bboxes, masks)
        assert ended == []

    ended = tracker.flush()
    assert len(ended) == 1
    assert ended[0].clip.start_frame == 8
    assert ended[0].clip.frame_count == 4


def test_flush_during_coast_trims_tail() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=0, iou_threshold=0.0, max_detection_gap=2)

    for frame_idx in range(3):
        bboxes, masks = _det()
        tracker.update(frame_idx, bboxes, masks)

    bboxes, masks = _no_det()
    tracker.update(3, bboxes, masks)

    ended = tracker.flush()
    assert len(ended) == 1
    assert ended[0].clip.frame_count == 3
    assert ended[0].trimmed_frame_indices == (3,)
    assert tracker.active_clips == {}


def test_no_coast_into_split_boundary() -> None:
    tracker = ClipTracker(max_clip_size=4, temporal_overlap=0, iou_threshold=0.0, max_detection_gap=3)

    for frame_idx in range(3):
        bboxes, masks = _det()
        tracker.update(frame_idx, bboxes, masks)

    bboxes, masks = _no_det()
    ended, active = tracker.update(3, bboxes, masks)
    assert active == set()
    assert len(ended) == 1
    assert ended[0].clip.frame_count == 3
    assert ended[0].trimmed_frame_indices == ()


def test_gap_bridged_then_split_with_overlap() -> None:
    tracker = ClipTracker(max_clip_size=10, temporal_overlap=2, iou_threshold=0.0, max_detection_gap=2)

    for frame_idx in range(5):
        bboxes, masks = _det()
        tracker.update(frame_idx, bboxes, masks)

    bboxes, masks = _no_det()
    ended, active = tracker.update(5, bboxes, masks)
    assert ended == []
    assert active == {0}

    all_ended = []
    for frame_idx in range(6, 10):
        bboxes, masks = _det()
        ended, active = tracker.update(frame_idx, bboxes, masks)
        all_ended.extend(ended)

    assert len(all_ended) == 1
    assert all_ended[0].split_due_to_max_size is True
    assert all_ended[0].clip.frame_count == 10
    assert all_ended[0].trimmed_frame_indices == ()
    child_id = int(all_ended[0].continuation_track_id)
    child = tracker.active_clips[child_id]
    assert child.is_continuation is True
    assert child.start_frame == 6
    assert child.frame_count == 4

