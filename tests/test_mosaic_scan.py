# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import json
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest

from conftest import requires_gpu
from factories import BrightnessDetector, run_cli, video_metadata, write_scene_source, write_slow_then_fast_source

from jasna.gui.models import AppSettings
from jasna.gui.mosaic_scan import MosaicScanResult, MosaicScanWorker, ScanCompleted, ScanProgress, _ScanTensorCollector
from jasna.mosaic_scan import (
    MosaicRegions,
    MosaicSamples,
    mosaic_boxes,
    mosaic_regions,
    scan_report,
    scan_sample_stride,
    segments_from_scores,
)
from jasna.gui.segment_editor_state import SegmentEditorState
from jasna.segments import SegmentRange, SegmentRestoration

STANDARD = SegmentRestoration("basicvsrpp", None)


def test_stride_follows_fps():
    assert scan_sample_stride(29.97, seconds=1.0) == 30
    assert scan_sample_stride(60.0, seconds=0.5) == 30
    assert scan_sample_stride(30.0, seconds=0.0) == 1
    assert scan_sample_stride(1.0, seconds=1.0) == 1
    assert scan_sample_stride(0.1, seconds=1.0) == 1


def test_consecutive_hits_merge_into_one_range():
    times = (0.0, 1.0, 2.0, 3.0, 4.0)
    scores = (0.0, 0.8, 0.9, 0.7, 0.0)
    segments = segments_from_scores(
        times, scores, threshold=0.5, stride=1.0, duration=10.0
    )
    assert segments == (SegmentRange(0.5, 4.5),)


def test_isolated_hits_stay_separate():
    times = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    scores = (0.9, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0)
    segments = segments_from_scores(
        times, scores, threshold=0.5, stride=1.0, duration=10.0, pad=0.25
    )
    assert segments == (SegmentRange(0.0, 1.25), SegmentRange(2.75, 4.25))


def test_threshold_filters_hits():
    times = (0.0, 1.0)
    scores = (0.3, 0.6)
    assert segments_from_scores(times, scores, threshold=0.7, stride=1.0, duration=5.0) == ()
    low = segments_from_scores(times, scores, threshold=0.2, stride=1.0, duration=5.0)
    assert low == (SegmentRange(0.0, 2.5),)


@pytest.mark.parametrize(
    ("hits", "bridged_frames", "min_frames", "duration", "expected"),
    [
        pytest.param((), 2, 2, 10.0, (), id="no hits"),
        pytest.param((50,), 2, 2, 10.0, (), id="a hit shorter than the minimum"),
        pytest.param((50, 51), 2, 3, 10.0, (), id="a run shorter than the minimum"),
        pytest.param((50,), 2, 1, 10.0, ((5.0, 5.1),), id="minimum 1 keeps a single hit"),
        pytest.param((50,), 2, 0, 10.0, ((5.0, 5.1),), id="minimum 0 keeps a single hit"),
        pytest.param((10, 14), 2, 5, 10.0, ((1.0, 1.5),), id="a run counts from its first to its last hit"),
        pytest.param((10, 11, 19, 20), 2, 2, 10.0, ((1.0, 2.1),), id="hits less than a second apart join"),
        pytest.param((10, 11, 24, 25), 2, 2, 10.0, ((1.0, 1.2), (2.4, 2.6)), id="hits over a second apart split"),
        pytest.param((10, 11, 24, 25), 12, 2, 10.0, ((1.0, 2.6),), id="a longer detection gap joins wider"),
        pytest.param((0, 1, 98, 99), 2, 2, 9.95, ((0.0, 0.2), (9.8, 9.95)), id="clamped to the video"),
        pytest.param(tuple(range(100)), 2, 2, 10.0, ((0.0, 10.0),), id="hits everywhere"),
    ],
)
def test_mosaic_segments_cover_every_scene_a_full_job_restores(hits, bridged_frames, min_frames, duration, expected):
    from jasna.mosaic_scan import mosaic_segments

    times = tuple(frame / 10 for frame in range(100))
    scores = tuple(0.9 if frame in hits else 0.2 for frame in range(100))

    segments = mosaic_segments(
        times, scores, threshold=0.5, duration=duration, bridged_frames=bridged_frames, min_frames=min_frames
    )

    assert [(segment.start, segment.end) for segment in segments] == [pytest.approx(span) for span in expected]
    assert all(segment.restoration is None for segment in segments)


def test_mosaic_segments_count_a_score_at_the_threshold_as_a_hit():
    from jasna.mosaic_scan import mosaic_segments

    segments = mosaic_segments((0.0, 0.5), (0.5, 0.49), threshold=0.5, duration=1.0, bridged_frames=2, min_frames=1)

    assert segments == (SegmentRange(0.0, 0.5),)


def test_ranges_clamped_to_video():
    segments = segments_from_scores(
        (0.0, 9.0), (0.9, 0.9), threshold=0.5, stride=1.0, duration=9.8
    )
    assert segments[0].start == 0.0
    assert segments[-1].end == pytest.approx(9.8)


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError):
        segments_from_scores((0.0,), (0.5, 0.6), threshold=0.5, stride=1.0, duration=5.0)


def test_mask_lookup_only_returns_exact_sample():
    result = MosaicScanResult(
        times=(0.0, 1.0, 2.0),
        scores=(0.1, 0.9, 0.2),
        masks=["m0", "m1", "m2"],
        stride=1.0,
        completed_until=2.0,
    )
    assert result.sample_at(1.01, tolerance=0.02) == (1.0, 0.9, "m1")
    assert result.sample_at(1.2, tolerance=0.02) is None
    assert result.sample_at(5.0, tolerance=0.02) is None


def test_scan_collector_recycles_gpu_chunk_when_free_memory_reaches_reserve(monkeypatch, memory_records):
    import torch

    from factories import gpu_reading
    from jasna import gpu_memory
    from jasna.gui import mosaic_scan
    from jasna.memory_costs import SCAN_VRAM_RESERVE

    free = [SCAN_VRAM_RESERVE.bytes + 1_000, SCAN_VRAM_RESERVE.bytes]
    monkeypatch.setattr(
        gpu_memory, "read_gpu_memory", lambda device: gpu_reading(free.pop(0) if len(free) > 1 else free[0])
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(mosaic_scan, "SCAN_SPILL_CHUNK_BYTES", 8)
    spills = []
    collector = _ScanTensorCollector(
        capacity=10,
        mask_hw=(2, 2),
        batch_size=2,
        device="cpu",
        on_spill=lambda: spills.append(True),
    )
    collector.add(
        [0.1, 0.2, 0.3, 0.4],
        torch.arange(16, dtype=torch.uint8).reshape(4, 2, 2),
    )
    scores, masks = collector.finish()

    assert spills == [True]
    assert scores == pytest.approx((0.1, 0.2, 0.3, 0.4))
    assert torch.equal(masks, torch.arange(16, dtype=torch.uint8).reshape(4, 2, 2))
    assert [record.outcome for record in memory_records("scan masks")] == ["gpu", "host"]


@pytest.mark.parametrize("free", [10**12, 0], ids=["gpu", "host"])
def test_scan_collector_keeps_samples_beyond_its_estimated_capacity(monkeypatch, free):
    import torch

    from factories import gpu_reading
    from jasna import gpu_memory

    monkeypatch.setattr(gpu_memory, "read_gpu_memory", lambda device: gpu_reading(free))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    collector = _ScanTensorCollector(capacity=3, mask_hw=(2, 2), batch_size=2, device="cpu", on_spill=lambda: None)
    masks = torch.arange(28, dtype=torch.uint8).reshape(7, 2, 2)
    for start in range(0, 7, 2):
        collector.add([index / 10 for index in range(start, min(start + 2, 7))], masks[start:start + 2])

    scores, kept = collector.finish()

    assert scores == pytest.approx([index / 10 for index in range(7)])
    assert torch.equal(kept, masks)


def test_add_many_is_single_undo_step():
    state = SegmentEditorState(duration=100.0, fps=25.0, segments=(), default_restoration=STANDARD)
    added = state.add_many((SegmentRange(1.0, 2.0), SegmentRange(5.0, 7.0)))
    assert added == 2
    assert len(state.segments) == 2
    assert state.undo()
    assert state.segments == ()


def test_add_many_skips_already_covered_ranges():
    state = SegmentEditorState(duration=100.0, fps=25.0, segments=(), default_restoration=STANDARD)
    state.add(0.0, 10.0)
    assert state.add_many((SegmentRange(2.0, 3.0),)) == 0
    added = state.add_many((SegmentRange(2.0, 3.0), SegmentRange(20.0, 21.0)))
    assert added == 1
    assert state.segments == (SegmentRange(0.0, 10.0, STANDARD), SegmentRange(20.0, 21.0, STANDARD))


def test_scan_decoder_count_parallel_only_for_4k_on_nvidia():
    from jasna.mosaic_scan import scan_decoder_count

    assert scan_decoder_count(3840, 2160, 120.0, amd=False) == 2
    assert scan_decoder_count(8192, 4096, 15.0, amd=False) == 2
    assert scan_decoder_count(1920, 1080, 120.0, amd=False) == 1
    assert scan_decoder_count(3840, 2160, 5.0, amd=False) == 1
    assert scan_decoder_count(3840, 2160, 120.0, amd=True) == 1


def test_segment_sample_indices_ownership():
    from jasna.mosaic_scan import segment_sample_indices

    times = [9.8, 9.9, 10.0, 10.1]
    assert segment_sample_indices(times, 0.0, 10.0, is_last=False) == [0, 1]
    assert segment_sample_indices(times, 10.0, 20.0, is_last=True) == [2, 3]
    assert segment_sample_indices([5.0], 10.0, 20.0, is_last=True) == []


def test_mosaic_size_is_the_longest_side_of_the_biggest_mosaic_in_frame_heights():
    masks = np.zeros((3, 90, 160), dtype=np.uint8)
    masks[1, 10:19, 10:15] = 1
    masks[1, 50:56, 100:150] = 1
    masks[2, 0:45, 0:2] = 1
    regions = list(mosaic_regions(masks, frame_width=1920, frame_height=1080, stereo=None))
    assert regions[0] == MosaicRegions(0.0, ())
    assert regions[1].size == pytest.approx(50 / 160 * 16 / 9)
    assert [box.left for box in regions[1].boxes] == [100 / 160, 10 / 160]
    assert regions[2].size == pytest.approx(0.5)


def test_top_bottom_vr_mosaic_size_counts_in_eye_heights():
    from jasna.vr180 import StereoLayout

    masks = np.zeros((1, 100, 50), dtype=np.uint8)
    masks[0, 60:85, 10:20] = 1
    (regions,) = mosaic_regions(masks, frame_width=1920, frame_height=3840, stereo=StereoLayout("tb", 1920, 3840))
    assert regions.size == pytest.approx(0.5)
    assert regions.boxes[0].top == 0.6


LTX = SegmentRestoration("ltx", 7)


def test_add_many_keeps_a_scanned_range_model():
    state = SegmentEditorState(duration=10.0, fps=30.0, segments=(), default_restoration=STANDARD)
    state.add_many((SegmentRange(1.0, 2.0, LTX), SegmentRange(3.0, 4.0)))
    assert [segment.restoration for segment in state.segments] == [LTX, STANDARD]


def test_mosaic_boxes_give_each_mosaic_its_box_and_size():
    mask = np.zeros((90, 160), dtype=np.uint8)
    mask[9:18, 16:24] = 1
    mask[45:90, 80:84] = 1
    boxes = sorted(mosaic_boxes(mask, aspect=16 / 9), key=lambda box: box.left)
    assert [(box.left, box.top) for box in boxes] == [(0.1, 0.1), (0.5, 0.5)]
    assert boxes[0].size == pytest.approx(9 / 90)
    assert boxes[1].size == pytest.approx(0.5)


class _BatchReader:
    """An open ``VideoReader`` stand-in that yields the given ``(frames, pts)`` batches."""

    def __init__(self, batches, *, batch_size: int, start_pts: int, time_base: Fraction):
        self._batches = batches
        self.batch_size = batch_size
        self.start_pts = start_pts
        self.metadata = video_metadata(time_base=time_base)

    def frames(self, *, seek_ts=None):
        return iter(self._batches)


def test_scan_batches_time_each_frame_and_drop_the_padding():
    import torch

    from jasna.mosaic_scan import SCAN_MASK_HW, scan_batches

    frames = torch.arange(5, dtype=torch.uint8).view(5, 1, 1, 1).expand(5, 3, 2, 2)
    reader = _BatchReader(
        [(frames[:3], [1100, 2100, 3100]), (frames[3:], [4100, 5100])],
        batch_size=4,
        start_pts=100,
        time_base=Fraction(1, 1000),
    )
    detector = BrightnessDetector()

    scanned = [
        (times, [round(score * 255) for score in scores], masks.shape)
        for times, scores, masks in scan_batches(detector, reader)
    ]

    assert detector.batch_sizes == [4, 4]
    assert scanned == [
        ([1.0, 2.0, 3.0], [0, 1, 2], (3, *SCAN_MASK_HW)),
        ([4.0, 5.0], [3, 4], (2, *SCAN_MASK_HW)),
    ]


def test_scan_report_keeps_every_sample_and_merges_hits_into_ranges():
    masks = np.zeros((7, 90, 160), dtype=np.uint8)
    masks[1, 1:12, -1:] = 1
    masks[2, :27, :10] = 1
    masks[5, -18:, :5] = 1
    samples = MosaicSamples(
        times=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        scores=(0.1, 0.9, 0.8, 0.2, 0.1, 0.95, 0.1),
        regions=tuple(mosaic_regions(masks, frame_width=1920, frame_height=1080, stereo=None)),
        stride=1.0,
    )
    metadata = video_metadata(fps=30, num_frames=300, video_width=1920, video_height=1080)

    report = scan_report(
        samples, metadata, version="1.2.3", input_path="in.mp4", detection_model="rfdetr-v6", threshold=0.5
    )

    assert {key: value for key, value in report.items() if key not in ("samples", "ranges")} == {
        "jasna": "1.2.3",
        "input": "in.mp4",
        "duration": 10.0,
        "fps": 30.0,
        "width": 1920,
        "height": 1080,
        "detection_model": "rfdetr-v6",
        "detection_score_threshold": 0.5,
        "interval": 1.0,
    }
    assert report["samples"][1] == {
        "t": 1.0, "score": 0.9, "size": 0.122, "boxes": [[0.99375, 0.01111, 0.00625, 0.12222]],
    }
    assert len(report["samples"]) == 7
    assert report["ranges"] == [
        {"start": 0.5, "end": 3.5, "max_size": 0.3},
        {"start": 4.5, "end": 6.5, "max_size": 0.2},
    ]


def test_scene_scan_consumes_scores_before_the_detector_reuses_its_buffer(monkeypatch, tmp_path):
    import torch

    from jasna import mosaic_scan

    class ReusingDetector(BrightnessDetector):
        def __init__(self):
            super().__init__()
            self.output = torch.empty(2)

        def scan_scores_masks(self, frames, *, mask_hw):
            scores, masks = super().scan_scores_masks(frames, mask_hw=mask_hw)
            return self.output.copy_(scores), masks

    def batches(*args, **kwargs):
        yield 0, torch.zeros((2, 3, 2, 2), dtype=torch.uint8), [0.0, 0.1]
        yield 0, torch.full((1, 3, 2, 2), 255, dtype=torch.uint8), [0.2]

    monkeypatch.setattr(mosaic_scan, "split_sampled_batches", batches)
    times, scores = mosaic_scan.scan_frame_scores(
        ReusingDetector(), tmp_path / "scenes.mp4", video_metadata(fps=10, num_frames=3),
        stereo=None, batch_size=2, device=torch.device("cpu"), decode_backend="auto",
        deinterlace="off", disable_progress=True, on_progress=lambda *_: None,
    )
    assert times == (0.0, 0.1, 0.2)
    assert scores == (0.0, 0.0, 1.0)


@requires_gpu
@pytest.mark.parametrize("options,interval,frames,hits", [
    ([], 1.0, [0, 8, 16], []),
    (["--scan-interval", "0.25"], 0.25, range(0, 20, 2), [0.5]),
    (["--scan-interval", "0.3"], 0.25, range(0, 20, 2), [0.5]),
    (["--scan-interval", "0"], 0.125, range(20), [0.5]),
    (["--scan-interval", "2"], 2.0, [0, 16], []),
])
def test_cli_scan_interval_can_catch_a_single_bright_frame(tmp_path, options, interval, frames, hits):
    source = write_scene_source(
        tmp_path / "flash.mp4", [("black", 0.5), ("white", 0.125), ("black", 1.875)], fps=8,
    )
    weights = tmp_path / "det.onnx"
    weights.touch()
    output = tmp_path / "scan.json"
    with patch("jasna.mosaic.detection_registry.build_detection_model", return_value=BrightnessDetector()):
        run_cli([
            "--input", str(source), "--scan-output", str(output), "--detection-model-path", str(weights), *options,
        ])

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["interval"] == interval
    assert [row["t"] for row in report["samples"]] == [frame / 8 for frame in frames]
    assert [row["t"] for row in report["samples"] if row["score"] > 0.5] == hits


@requires_gpu
def test_an_every_frame_scan_scores_each_frame_in_time_order(tmp_path):
    import torch

    from jasna.media.probe import get_video_meta_data
    from jasna.mosaic_scan import scan_frame_scores

    source = write_scene_source(tmp_path / "scenes.mp4", [("black", 2), ("white", 2), ("black", 2)])
    progress = []
    detector = BrightnessDetector()

    times, scores = scan_frame_scores(
        detector,
        source,
        get_video_meta_data(str(source)),
        stereo=None,
        batch_size=8,
        device=torch.device("cuda:0"),
        decode_backend="auto",
        deinterlace="off",
        disable_progress=True,
        on_progress=lambda fraction, _seconds_left: progress.append(fraction),
    )

    assert times == pytest.approx([frame / 10 for frame in range(60)])
    assert detector.masks_created == 0
    assert [frame for frame, score in enumerate(scores) if score >= 0.5] == list(range(20, 40))
    assert progress[-1] == 1.0


@requires_gpu
@pytest.mark.parametrize("fps,stride,expected", [
    (10, 0, range(17, 43)), (10, 0.5, range(17, 43, 5)), (30, 0, range(46, 124)),
])
def test_range_scan_keeps_video_times_and_only_scores_the_selection(tmp_path, fps, stride, expected):
    from jasna.media.probe import get_video_meta_data

    scenes = [("black", 2), ("white", 2), ("black", 2)]
    source = write_scene_source(tmp_path / "scenes.mp4", scenes, fps=fps)
    worker = MosaicScanWorker(
        source, get_video_meta_data(str(source)), AppSettings(), stride_seconds=stride,
        scan_range=SegmentRange(expected.start / fps, expected.stop / fps),
    )
    worker._scan(BrightnessDetector())
    events = []
    while not worker.events.empty():
        events.append(worker.events.get_nowait())
    finished = events[-1]
    assert isinstance(finished, ScanCompleted) and not finished.stopped
    assert finished.result.times == pytest.approx([frame / fps for frame in expected])
    assert [score > 0.5 for score in finished.result.scores] == [2 <= frame / fps < 4 for frame in expected]
    assert [event.fraction for event in events if isinstance(event, ScanProgress)][-1] == 1


@requires_gpu
def test_range_scan_of_a_variable_frame_rate_video_covers_every_frame_in_the_range(tmp_path):
    from jasna.media.probe import get_video_meta_data

    source = write_slow_then_fast_source(tmp_path / "slow_then_fast.mp4")
    worker = MosaicScanWorker(
        source, get_video_meta_data(str(source)), AppSettings(), stride_seconds=0, scan_range=SegmentRange(19.0, 22.0),
    )
    worker._scan(BrightnessDetector())
    events = []
    while not worker.events.empty():
        events.append(worker.events.get_nowait())

    finished = events[-1]
    assert isinstance(finished, ScanCompleted) and not finished.stopped
    slow, fast = [19 + frame / 10 for frame in range(10)], [20 + frame / 60 for frame in range(120)]
    assert finished.result.times == pytest.approx(slow + fast)
    assert [score > 0.5 for score in finished.result.scores] == [False] * 10 + [True] * 120


@requires_gpu
@pytest.mark.parametrize("scan_range,expected", [(None, range(60)), (SegmentRange(1.7, 4.3), range(17, 43))])
def test_split_decoders_read_each_frame_once_in_their_own_part(tmp_path, scan_range, expected):
    import threading

    import torch

    from jasna.media.probe import get_video_meta_data
    from jasna.mosaic_scan import split_sampled_batches

    source = write_scene_source(tmp_path / "scenes.mp4", [("gray", 6)])

    batches = list(split_sampled_batches(
        source,
        get_video_meta_data(str(source)),
        decoders=2,
        batch_size=4,
        device=torch.device("cuda:0"),
        frame_stride=1,
        decode_backend="auto",
        deinterlace="off",
        stop=threading.Event(),
        scan_range=scan_range,
    ))

    times = [[t for part, _batch, part_times in batches if part == index for t in part_times] for index in (0, 1)]
    assert times[0] + times[1] == pytest.approx([frame / 10 for frame in expected])
    assert max(times[0]) < 3.0 <= min(times[1])
    assert all(len(batch) == len(part_times) for _part, batch, part_times in batches)
