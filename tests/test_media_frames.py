# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import pytest

from jasna.media.frames import SpanCut, frames_in_span


@pytest.mark.parametrize(
    ("batches", "cut", "kept"),
    [
        ([[60, 61, 62], [63, 64, 65]], SpanCut(64), [[60, 61, 62], [63]]),
        ([[60, 61], [64, 65]], SpanCut(64), [[60, 61]]),
        # #951: frames decoded before the end keyframe 41 but stamped after it stay in the span
        ([[38, 50], [41, 70, 60]], SpanCut(41, late_at_end=(50,)), [[38, 50]]),
        ([[38, 50, 52], [41, 70]], SpanCut(41, late_at_end=(50, 52)), [[38, 50, 52]]),
        # A start keyframe 41 with late frames is decoded from the keyframe before: every frame before it goes
        ([[30, 50], [38, 41, 70], [60]], SpanCut(100, 41, late_at_start=(50,)), [[41, 70], [60]]),
        ([[30, 41, 38], [41, 70]], SpanCut(100, 41, late_at_start=(41,)), [[41, 70]]),  # its late frame shares its stamp
        ([[41, 70], [50, 60]], SpanCut(100, 41), [[41, 70], [50, 60]]),
    ],
)
def test_span_frames_follow_decode_order_at_keyframes_stamped_too_early(
    batches: list[list[int]], cut: SpanCut, kept: list[list[int]]
) -> None:
    frames = frames_in_span(((list(pts), pts) for pts in batches), cut)
    assert [pts for _, pts in frames] == kept


def test_span_frames_without_a_cut_are_every_frame() -> None:
    batches = [([1, 2], [1, 2]), ([3], [3])]
    assert list(frames_in_span(iter(batches), None)) == batches
