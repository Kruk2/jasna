# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for pipeline_threads.py shared thread functions and related frame writers."""
from __future__ import annotations

import threading
from queue import Queue
from unittest.mock import MagicMock, patch

import pytest
import torch

from factories import RecordingWriter, make_pipeline, pass_context, scripted_detections, video_metadata
from jasna.blend_buffer import BlendBuffer
from jasna.frame_queue import FrameQueue
from jasna.media.frames import SpanCut
from jasna.offline_writer import OfflineFrameWriter
from jasna.pipeline_items import FrameMeta, SENTINEL
from jasna.pipeline_threads import (
    blend_encode_loop,
    decode_detect_loop,
    effect_runs,
    primary_restore_loop,
    secondary_restore_loop,
)
from jasna.streaming_pipeline import _StreamingFrameWriter, _run_streaming_pass, _streaming_loop, run_streaming


def _reader(batches) -> MagicMock:
    """A VideoReader whose ``frames`` yields ``batches`` (a list or a generator function)."""
    reader = MagicMock()
    reader.__enter__.return_value = reader
    reader.frames.side_effect = batches if callable(batches) else lambda seek_ts=None: iter(batches)
    return reader


def _register_frames(**kwargs):
    """Detection that finds nothing: every frame goes straight to blend-encode."""
    start = kwargs["start_frame_idx"]
    for offset, pts in enumerate(kwargs["pts_list"]):
        kwargs["blend_buffer"].register_frame(start + offset, set())
        kwargs["metadata_queue"].put(FrameMeta(frame_idx=start + offset, pts=int(pts)))
    return start + len(kwargs["pts_list"])


def _decode(reader, *, process=_register_frames, effect_ranges=None, **context):
    """Run ``decode_detect_loop`` over ``reader``; returns the frame metadata, error holder and detection mock."""
    ctx = pass_context(metadata=video_metadata(num_frames=100), **context)
    pipeline = make_pipeline(
        max_clip_size=60, temporal_overlap=8, max_detection_gap=0, min_detection_duration=0, scene_detection=False
    )
    with (
        patch("jasna.pipeline_threads.VideoReader", return_value=reader),
        patch("jasna.pipeline_threads.torch.cuda.set_device"),
        patch("jasna.pipeline_threads.process_frame_batch", side_effect=process) as detect,
        patch("jasna.pipeline_threads.finalize_processing"),
    ):
        decode_detect_loop(
            ctx,
            pipeline,
            effect_ranges=effect_ranges,
            output_frame_count=None,
            output_fps=None,
            progress=None,
        )
    metas = []
    while (item := ctx.metadata_queue.get_nowait()) is not SENTINEL:
        metas.append(item)
    return metas, ctx.error_holder, detect


@pytest.mark.parametrize(
    ("pts_list", "effect_ranges", "runs"),
    [
        ([], ((0, 9),), []),
        ([5, 6, 7], None, [(0, 3, True)]),
        ([5, 6, 7], ((10, 20),), [(0, 3, False)]),
        ([60, 61, 62, 63], ((61, 63),), [(0, 1, False), (1, 3, True), (3, 4, False)]),
        ([0, 1, 2, 3, 4], ((0, 1), (3, 4)), [(0, 1, True), (1, 3, False), (3, 4, True), (4, 5, False)]),
        ([0, 1, 2, 3], ((0, 2), (2, 4)), [(0, 4, True)]),
    ],
    ids=["empty", "no-ranges", "outside", "middle", "two-ranges", "adjacent-ranges"],
)
def test_effect_runs_split_a_batch_at_effect_range_edges(pts_list, effect_ranges, runs):
    assert effect_runs(pts_list, effect_ranges) == runs


def test_segment_pass_trims_at_end_and_detects_only_exact_effect_frames():
    frames = torch.zeros((6, 3, 8, 8), dtype=torch.uint8)

    metas, _, detect = _decode(
        _reader([(frames, [60, 61, 62, 63, 64, 65])]),
        batch_size=6,
        seek_ts=2.5,
        cut=SpanCut(64),
        effect_ranges=((61, 63),),
    )

    assert [call.kwargs["pts_list"] for call in detect.call_args_list] == [[61, 62]]
    assert [meta.pts for meta in metas] == [60, 61, 62, 63]
    assert [meta.apply_effect for meta in metas] == [False, True, True, False]


@pytest.mark.parametrize(
    ("frame_stride", "restored_clips"), [(1, 0), (2, 1)], ids=["every-frame", "60-fps-reduced-to-30"]
)
def test_min_detection_duration_counts_source_frames(frame_stride, restored_clips):
    """A mosaic in one decoded frame lasted one source frame, or two when only every second frame is decoded."""
    ctx = pass_context(metadata=video_metadata(num_frames=3), frame_stride=frame_stride, batch_size=1)
    pipeline = make_pipeline(
        detection_model=scripted_detections([True, False, False]),
        max_clip_size=10, temporal_overlap=0, max_detection_gap=0, min_detection_duration=2, scene_detection=False,
    )
    frame = torch.zeros((1, 3, 8, 8), dtype=torch.uint8)
    with (
        patch("jasna.pipeline_threads.VideoReader", return_value=_reader([(frame, [pts]) for pts in range(3)])),
        patch("jasna.pipeline_threads.torch.cuda.set_device"),
    ):
        decode_detect_loop(
            ctx, pipeline, effect_ranges=None, output_frame_count=None, output_fps=None, progress=None
        )

    assert ctx.error_holder == []
    clips = []
    while (item := ctx.clip_queue.get(timeout=0)) is not SENTINEL:
        clips.append(item)
    assert len(clips) == restored_clips


def test_decode_starts_frame_numbering_at_the_seek_position():
    _, _, detect = _decode(_reader([(torch.zeros((2, 3, 8, 8), dtype=torch.uint8), [0, 1])]), seek_ts=2.0)

    assert detect.call_args.kwargs["start_frame_idx"] == 48


def test_decode_stops_reading_once_cancelled():
    cancel = threading.Event()
    batches_read = []

    def batches(seek_ts=None):
        for index in range(10):
            batches_read.append(index)
            if index == 1:
                cancel.set()
            yield torch.zeros((2, 3, 8, 8), dtype=torch.uint8), [2 * index, 2 * index + 1]

    _, errors, _ = _decode(_reader(batches), stop_event=cancel)

    assert not errors
    assert batches_read == [0, 1]


def test_decode_stops_on_an_error_from_another_thread():
    batches_read = []

    def batches(seek_ts=None):
        for index in range(5):
            batches_read.append(index)
            yield torch.zeros((2, 3, 8, 8), dtype=torch.uint8), [2 * index, 2 * index + 1]

    failure = RuntimeError("boom")
    _, errors, _ = _decode(_reader(batches), error_holder=[failure])

    assert errors == [failure]
    assert batches_read == [0]


def test_primary_loop_exits_on_cancel_and_releases_the_secondary_thread():
    cancel = threading.Event()
    cancel.set()
    secondary_queue = FrameQueue(max_frames=999)
    errors = []

    with patch("jasna.pipeline_threads.torch.cuda.set_device"):
        primary_restore_loop(pass_context(secondary_queue=secondary_queue, error_holder=errors, stop_event=cancel))

    assert not errors
    assert secondary_queue.get() is SENTINEL


def test_secondary_loop_exits_on_cancel_and_releases_the_encode_thread():
    cancel = threading.Event()
    cancel.set()
    encode_queue = FrameQueue(max_frames=999)
    errors = []

    with patch("jasna.pipeline_threads.torch.cuda.set_device"):
        secondary_restore_loop(pass_context(encode_queue=encode_queue, error_holder=errors, stop_event=cancel))

    assert not errors
    assert encode_queue.get() is SENTINEL


def _blend_encode(*, pending_tracks=None, encode_items=(), error_holder=None, cancel_event=None, on_decode=None):
    """Run ``blend_encode_loop`` over one frame that waits on ``pending_tracks``; returns what it wrote.

    ``on_decode`` runs when the loop reads the source frame."""
    blend_buffer = BlendBuffer(vr_projector=None)
    if pending_tracks is not None:
        blend_buffer.register_frame(0, pending_tracks)
    encode_queue = FrameQueue(max_frames=999)
    for item in encode_items:
        encode_queue.put(item)
    metadata_queue = Queue(maxsize=999)
    metadata_queue.put(FrameMeta(frame_idx=0, pts=0))
    metadata_queue.put(SENTINEL)
    writer = RecordingWriter()
    error_holder = [] if error_holder is None else error_holder

    def batches(seek_ts=None):
        if on_decode is not None:
            on_decode()
        yield torch.zeros((1, 3, 8, 8), dtype=torch.uint8), [0]

    with (
        patch("jasna.pipeline_threads.VideoReader", return_value=_reader(batches)),
        patch("jasna.pipeline_threads.torch.cuda.set_device"),
    ):
        blend_encode_loop(
            pass_context(
                batch_size=1,
                blend_buffer=blend_buffer,
                encode_queue=encode_queue,
                metadata_queue=metadata_queue,
                error_holder=error_holder,
                stop_event=cancel_event or threading.Event(),
            ),
            writer,
            MagicMock(),
        )
    return writer.written, error_holder


def test_a_pass_cut_at_a_keyframe_stamped_too_early_writes_each_frame_with_its_own_pts():
    # #951: the start keyframe 41 is decoded from the GOP before, so both readers of the pass drop
    # the frames before it, also its late frame stamped 50.
    def batches(seek_ts=None):
        for pts in ([30, 50], [38, 41, 70], [60]):
            yield torch.tensor(pts, dtype=torch.uint8).view(-1, 1, 1, 1).expand(-1, 3, 2, 2).clone(), pts

    ctx = pass_context(seek_ts=1.0, cut=SpanCut(100, 41, late_at_start=(50,)), metadata=video_metadata(num_frames=100))
    writer = RecordingWriter()
    with (
        patch("jasna.pipeline_threads.VideoReader", return_value=_reader(batches)),
        patch("jasna.pipeline_threads.torch.cuda.set_device"),
        patch("jasna.pipeline_threads.finalize_processing"),
    ):
        decode_detect_loop(
            ctx, make_pipeline(), effect_ranges=(), output_frame_count=None, output_fps=None, progress=None
        )
        blend_encode_loop(ctx, writer, MagicMock())

    assert [(int(frame[0, 0, 0]), pts) for frame, pts in writer.written] == [(41, 41), (70, 70), (60, 60)]


def test_blend_encode_writes_nothing_once_cancelled():
    cancel = threading.Event()
    cancel.set()

    written, errors = _blend_encode(cancel_event=cancel)

    assert written == [] and errors == []


def test_blend_encode_stops_waiting_for_a_restored_frame_when_another_thread_failed():
    failure = RuntimeError("downstream boom")

    written, errors = _blend_encode(pending_tracks={99}, error_holder=[failure])

    assert written == []
    assert errors == [failure]


def test_blend_encode_fails_the_pass_when_secondary_ends_without_a_frames_restoration():
    written, errors = _blend_encode(pending_tracks={99}, encode_items=[SENTINEL])

    assert written == []
    assert [str(error) for error in errors] == ["frame 0 was never restored"]


def test_blend_encode_does_not_write_a_frame_whose_restoration_a_cancel_interrupted():
    cancel = threading.Event()

    written, errors = _blend_encode(pending_tracks={99}, cancel_event=cancel, on_decode=cancel.set)

    assert written == [] and errors == []


@pytest.mark.parametrize(("finished", "completes", "aborts"), [(True, 1, 0), (False, 0, 1)])
def test_offline_frame_writer_completes_the_output_only_when_finished(finished, completes, aborts):
    encoder = MagicMock()
    heartbeat = [0.0]
    writer = OfflineFrameWriter(encoder, heartbeat)
    writer.close()
    assert encoder.__enter__.call_count == 0 and encoder.abort.call_count == 0

    writer.write(torch.zeros(3, 8, 8), pts=10)
    writer.write(torch.zeros(3, 8, 8), pts=20)
    if finished:
        writer.finish()
    writer.close()
    writer.close()

    assert [call.args[1] for call in encoder.encode.call_args_list] == [10, 20]
    assert (encoder.__enter__.call_count, encoder.__exit__.call_count, encoder.abort.call_count) == (1, completes, aborts)
    assert heartbeat[0] > 0


@pytest.mark.parametrize(("frames_written", "segment"), [(1, 3), (9, 3), (10, 4), (25, 5), (100, 13)])
def test_streaming_frame_writer_reports_the_segment_being_produced(monkeypatch, frames_written, segment):
    monkeypatch.setattr("jasna.streaming_pipeline.time.monotonic", lambda: 50.0)
    encoder = MagicMock(frames_per_segment=10)
    server = MagicMock()
    stop = threading.Event()

    _StreamingFrameWriter(encoder, server, start_segment=3).after_write(frames_written, stop)

    server.update_production.assert_called_once_with(segment)
    server.wait_for_demand.assert_called_once_with(segment, 3, stop)


def test_streaming_frame_writer_raises_an_encoder_failure_before_reporting_progress():
    encoder = MagicMock(frames_per_segment=120)
    encoder.raise_if_failed.side_effect = RuntimeError("writer failed")
    server = MagicMock()

    with pytest.raises(RuntimeError, match="writer failed"):
        _StreamingFrameWriter(encoder, server, start_segment=5).after_write(1, threading.Event())

    server.update_production.assert_not_called()


def _streaming_pipeline(metadata):
    pipeline = make_pipeline(vr_mode="off", batch_size=2, max_detection_gap=0, min_detection_duration=0)
    pipeline.configure_vr(metadata)
    return pipeline


def _streaming_server() -> MagicMock:
    server = MagicMock()
    server.video_change = threading.Event()
    server.consume_seek_for_pass.return_value = None
    return server


def test_streaming_pass_worker_failure_stops_a_writer_waiting_for_player_demand():
    demand_entered = threading.Event()
    demand_stopped = []
    failure = RuntimeError("decode failed")
    cancel = threading.Event()
    server = _streaming_server()

    def wait_for_demand(segment, max_ahead, stop_event):
        demand_entered.set()
        demand_stopped.append(stop_event.wait(timeout=2))

    def fail_decode(ctx, *args, **kwargs):
        ctx.metadata_queue.put(FrameMeta(0, 0, apply_effect=False))
        assert demand_entered.wait(timeout=2)
        ctx.error_holder.append(failure)

    def wait_for_stop(ctx):
        assert ctx.stop_event.wait(timeout=3)

    server.wait_for_demand.side_effect = wait_for_demand
    metadata = video_metadata(num_frames=1)
    with (
        patch("jasna.pipeline_threads.VideoReader", return_value=_reader([(torch.zeros(1, 3, 8, 8), [0])])),
        patch("jasna.pipeline_threads.torch.cuda.set_device"),
        patch("jasna.pipeline_threads.decode_detect_loop", side_effect=fail_decode),
        patch("jasna.pipeline_threads.primary_restore_loop", side_effect=wait_for_stop),
        patch("jasna.pipeline_threads.secondary_restore_loop", side_effect=wait_for_stop),
        patch("jasna.pipeline_threads.VramOffloader"),
        pytest.raises(RuntimeError, match="decode failed") as caught,
    ):
        _run_streaming_pass(
            pipeline=_streaming_pipeline(metadata),
            metadata=metadata,
            hls_server=server,
            streaming_encoder=MagicMock(frames_per_segment=1),
            start_segment=0,
            start_time=0.0,
            cancel_event=cancel,
        )

    assert demand_stopped == [True]
    assert caught.value is failure
    assert not cancel.is_set()


def test_streaming_pass_raises_a_worker_failure_even_when_a_seek_arrived_with_it():
    failed = threading.Event()
    failure = RuntimeError("decode failed")
    server = _streaming_server()

    def fail_decode(ctx, *args, **kwargs):
        ctx.error_holder.append(failure)
        failed.set()

    def seek_once_decode_failed(start_segment):
        assert failed.wait(timeout=5)
        return 10

    def wait_for_stop(ctx):
        assert ctx.stop_event.wait(timeout=5)

    server.consume_seek_for_pass.side_effect = seek_once_decode_failed
    metadata = video_metadata(num_frames=1)
    with (
        patch("jasna.pipeline_threads.VideoReader", return_value=_reader([(torch.zeros(1, 3, 8, 8), [0])])),
        patch("jasna.pipeline_threads.torch.cuda.set_device"),
        patch("jasna.pipeline_threads.decode_detect_loop", side_effect=fail_decode),
        patch("jasna.pipeline_threads.primary_restore_loop", side_effect=wait_for_stop),
        patch("jasna.pipeline_threads.secondary_restore_loop", side_effect=wait_for_stop),
        patch("jasna.pipeline_threads.VramOffloader"),
        pytest.raises(RuntimeError, match="decode failed") as caught,
    ):
        _run_streaming_pass(
            pipeline=_streaming_pipeline(metadata),
            metadata=metadata,
            hls_server=server,
            streaming_encoder=MagicMock(frames_per_segment=1),
            start_segment=0,
            start_time=0.0,
            cancel_event=threading.Event(),
        )

    assert caught.value is failure


@pytest.mark.parametrize("seek", [None, 10], ids=["completes", "seeks"])
def test_streaming_pass_returns_the_segment_the_player_seeked_to(seek):
    stall = threading.Event()

    def batches(seek_ts=None):
        yield torch.zeros((2, 3, 8, 8), dtype=torch.uint8), [0, 1]
        if seek is not None:
            stall.wait(timeout=5.0)

    metadata = video_metadata(num_frames=2 if seek is None else 200)
    encoder = MagicMock(frames_per_segment=120)
    server = _streaming_server()
    server.consume_seek_for_pass.side_effect = lambda start_segment: (stall.set(), seek)[1]
    with (
        patch("jasna.pipeline_threads.VideoReader", return_value=_reader(batches)),
        patch("jasna.pipeline_threads.torch.cuda.set_device"),
        patch("jasna.pipeline_threads.process_frame_batch", side_effect=_register_frames),
        patch("jasna.pipeline_threads.finalize_processing"),
        patch("jasna.pipeline_threads.VramOffloader"),
    ):
        result = _run_streaming_pass(
            pipeline=_streaming_pipeline(metadata),
            metadata=metadata,
            hls_server=server,
            streaming_encoder=encoder,
            start_segment=0,
            start_time=0.0,
            cancel_event=threading.Event(),
        )

    assert result == seek
    if seek is None:
        assert [call.args[1] for call in encoder.write_frame.call_args_list] == [0, 1]


def test_run_streaming_uses_the_given_server_without_starting_or_stopping_it():
    pipeline = make_pipeline(vr_mode="off")
    server = MagicMock(segments_dir="segments", segment_duration=2.0)

    with (
        patch("jasna.streaming_pipeline.restoration_metadata", return_value=video_metadata()),
        patch("jasna.streaming_pipeline.StreamingEncoder") as encoder_cls,
        patch("jasna.streaming_pipeline._streaming_loop"),
    ):
        run_streaming(pipeline, server)

    encoder_cls.return_value.stop.assert_called_once()
    server.start.assert_not_called()
    server.stop.assert_not_called()


def _streaming_loop_with(passes, *, initial_start_segment=0, consume_seek=lambda: None):
    """Run ``_streaming_loop`` where each pass returns the next value of ``passes`` and the
    video changes after the last; returns the server and encoder mocks."""
    server = MagicMock(initial_start_segment=initial_start_segment)
    server.video_change = threading.Event()
    server.segment_start_time.return_value = 0.0
    server.consume_seek.side_effect = consume_seek
    encoder = MagicMock()
    results = iter(passes)
    start_segments = []

    def run_pass(**kwargs):
        start_segments.append(kwargs["start_segment"])
        result = next(results, None)
        if len(start_segments) == len(passes):
            server.video_change.set()
        return result

    with patch("jasna.streaming_pipeline._run_streaming_pass", side_effect=run_pass):
        _streaming_loop(pipeline=MagicMock(), metadata=MagicMock(), hls_server=server, streaming_encoder=encoder)
    return server, encoder, start_segments


def test_streaming_loop_starts_at_the_requested_segment():
    _, encoder, start_segments = _streaming_loop_with([None], initial_start_segment=10)

    assert start_segments == [10]
    encoder.start.assert_called_once_with(start_number=10)


@pytest.mark.parametrize("target", [5, 0])
def test_streaming_loop_restarts_the_encoder_at_a_seek_target(target):
    _, encoder, start_segments = _streaming_loop_with([target, None])

    assert start_segments == [0, target]
    encoder.start.assert_called_once_with(start_number=0)
    encoder.flush_and_restart.assert_called_once_with(start_number=target)


def test_streaming_loop_finishes_the_stream_and_restarts_on_a_later_seek():
    seeks = iter([None, 3])
    server, encoder, start_segments = _streaming_loop_with([None, None], consume_seek=lambda: next(seeks, None))

    assert start_segments == [0, 3]
    server.mark_finished.assert_called_once()
    encoder.stop.assert_called_once()


def test_streaming_loop_finishes_the_stream_when_the_video_changes_after_completion():
    server = MagicMock(initial_start_segment=0)
    server.video_change = threading.Event()
    server.consume_seek.side_effect = lambda: server.video_change.set()

    with patch("jasna.streaming_pipeline._run_streaming_pass", return_value=None):
        _streaming_loop(pipeline=MagicMock(), metadata=MagicMock(), hls_server=server, streaming_encoder=MagicMock())

    server.mark_finished.assert_called_once()


def test_ctrl_c_stops_every_worker_before_the_pass_returns(monkeypatch):
    import jasna.pipeline_threads as threads_module

    stopped: list[str] = []

    def worker(name):
        def run(ctx, *args, **kwargs):
            ctx.stop_event.wait()
            stopped.append(name)

        return run

    for name in ("decode_detect_loop", "primary_restore_loop", "secondary_restore_loop", "blend_encode_loop"):
        monkeypatch.setattr(threads_module, name, worker(name))
    monkeypatch.setattr(threads_module, "VramOffloader", MagicMock())
    pipeline = MagicMock(device=torch.device("cpu"), vr_projector=None)
    pipeline.config.max_clip_size = 4
    pipeline.restoration_pipeline.secondary_num_workers = 1

    def interrupt():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        threads_module.run_restoration_pass(
            pipeline, MagicMock(), MagicMock(), threading.Event(), seek_ts=None, use_async_secondary=False, poll=interrupt
        )

    assert sorted(stopped) == ["blend_encode_loop", "decode_detect_loop", "primary_restore_loop", "secondary_restore_loop"]
