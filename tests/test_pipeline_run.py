import logging
import re
import sys
import threading
import weakref
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import psutil
import pytest
import torch
from av.video.reformatter import Colorspace as AvColorspace

from factories import (
    FakeFrameGeneration, FakeLtxWorker, FixedDetectorSession, install_ltx_worker, make_pipeline, pass_context,
    primary_result, session_config, video_metadata,
)
from jasna import pipeline as pipeline_module
from jasna import pipeline_threads
from jasna.crop_buffer import RawCrop
from jasna.media.encoder_settings import AMF_MIN_SIZE
from jasna.media.probe import UnsupportedVideoError
from jasna.pipeline import NoFramesWrittenError, Pipeline
from jasna.pipeline_items import ClipRestoreItem, FrameMeta, SENTINEL
from jasna.pipeline_threads import earliest_blocking_seqs, run_async_secondary, starvation_action
from jasna.restorer.restoration_pipeline import RestorationPipeline
from jasna.session_factory import NOTHING_TO_DO, RestorationSession
from jasna.tracking.clip_tracker import TrackedClip


@pytest.fixture(autouse=True)
def _mock_gpu_monitoring(cpu_gpu_memory):
    """Exercise the real thread flow on CPU without GPU memory monitoring."""
    with patch("jasna.pipeline_threads.VramOffloader", autospec=True):
        yield


def _fake_metadata():
    return video_metadata(is_10bit=True)


class _WhitePrimary:
    """Primary restorer that turns every crop white."""

    device = torch.device("cpu")
    input_dtype = torch.float32

    def __init__(self, error: Exception | None = None):
        self.error = error

    def raw_process(self, crops):
        if self.error:
            raise self.error
        return torch.ones((len(crops), 3, 256, 256))


class _FailingSecondary:
    name = "failing"
    prefers_cpu_input = False
    num_workers = 1

    def restore(self, frames_256, *, keep_start, keep_end):
        raise RuntimeError("secondary boom")


class _BufferingAsyncRestorer:
    """Async secondary restorer that, like TVAI, returns a clip only once it is flushed.

    It answers a flush only for the clips it names. ``on_pop`` runs after each forwarded batch;
    ``pop_error`` is raised once a flushed clip is ready.
    """

    name = "buffering"
    prefers_cpu_input = True
    num_workers = 2

    def __init__(
        self, *, push_error: Exception | None = None, pop_error: Exception | None = None, on_pop=lambda restorer: None
    ):
        self.push_error = push_error
        self.pop_error = pop_error
        self.on_pop = on_pop
        self.frames: dict[int, int] = {}
        self.ready: list[int] = []
        self.returned: list[int] = []
        self.flushes: list[set[int]] = []

    def push_clip(self, frames_256, *, keep_start, keep_end):
        if self.push_error:
            raise self.push_error
        seq = len(self.frames)
        self.frames[seq] = keep_end - keep_start
        return seq

    def pop_completed(self):
        if self.pop_error and self.ready:
            raise self.pop_error
        completed = [(seq, torch.full((self.frames[seq], 3, 256, 256), 255, dtype=torch.uint8)) for seq in self.ready]
        self.returned += self.ready
        self.ready = []
        if completed:
            self.on_pop(self)
        return completed

    @property
    def has_pending(self) -> bool:
        return len(self.returned) + len(self.ready) < len(self.frames)

    def flush_pending(self, target_seqs=None) -> bool:
        if target_seqs is None:
            return False
        self.flushes.append(target_seqs)
        self.ready += sorted(target_seqs)
        return True

    def flush_all(self) -> None:
        self.ready += [seq for seq in self.frames if seq not in self.returned and seq not in self.ready]

    def close(self) -> None:
        pass


class _ClipDroppingAsyncRestorer(_BufferingAsyncRestorer):
    """Async secondary restorer that never returns the clips it was given."""

    def flush_all(self) -> None:
        pass


def _pipeline(*, primary=None, secondary=None, **overrides) -> Pipeline:
    return make_pipeline(
        restoration_pipeline=RestorationPipeline(primary or _WhitePrimary(), secondary_restorer=secondary),
        batch_size=2,
        disable_progress=True,
        **overrides,
    )


def _reader(frames=None, error: Exception | None = None) -> MagicMock:
    reader = MagicMock()
    reader.__enter__.return_value = reader
    if error:
        reader.frames.side_effect = error
    else:
        reader.frames.return_value = iter([] if frames is None else [(frames, list(range(len(frames))))])
    return reader


def _detect_one_clip(**kwargs):
    """Detection that finds one mosaic covering the box (1, 1, 5, 5) on both frames."""
    clip = TrackedClip(
        track_id=42,
        start_frame=0,
        mask_resolution=(8, 8),
        bboxes=[np.array([1, 1, 5, 5], dtype=np.float32)] * 2,
        masks=[torch.ones((8, 8), dtype=torch.bool)] * 2,
    )
    for frame_idx in range(2):
        kwargs["blend_buffer"].register_frame(frame_idx, {42})
        kwargs["metadata_queue"].put(FrameMeta(frame_idx=frame_idx, pts=frame_idx))
    raw_crops = [
        RawCrop(crop=frame[:, 1:5, 1:5].clone(), enlarged_bbox=(1, 1, 5, 5), crop_shape=(4, 4))
        for frame in kwargs["frames"]
    ]
    kwargs["clip_queue"].put(
        ClipRestoreItem(clip=clip, raw_crops=raw_crops, frame_shape=(8, 8), keep_start=0, keep_end=2, crossfade_weights=None)
    )
    return 2


def _run(pipeline, *, metadata=None, frames=None, decode_error=None, encode=None):
    """Run ``pipeline`` over ``frames`` with detection faked and ``encode`` as the encoder's side effect; returns the
    readers' and encoder's mocks."""
    source = _reader(frames, decode_error)
    blend = _reader(frames)
    reader_cls = MagicMock(side_effect=[source, blend])
    encoder = MagicMock(frames_encoded=0, output_fps=Fraction(24))

    def encode_frame(frame, pts):
        encoder.frames_encoded += 1
        if encode is not None:
            encode(frame, pts)

    encoder.encode.side_effect = encode_frame
    with ExitStack() as stack:
        stack.enter_context(patch("jasna.pipeline.restoration_metadata", return_value=metadata or _fake_metadata()))
        stack.enter_context(patch("jasna.pipeline_threads.VideoReader", reader_cls))
        encoder_cls = stack.enter_context(patch("jasna.pipeline.VideoEncoder", return_value=encoder))
        stack.enter_context(patch("jasna.pipeline_threads.process_frame_batch", side_effect=_detect_one_clip))
        stack.enter_context(patch("jasna.pipeline_threads.finalize_processing"))
        stack.enter_context(patch("jasna.pipeline_threads.torch.cuda.set_device"))
        pipeline.run()
    return reader_cls, encoder_cls, encoder


@pytest.mark.parametrize("secondary", [None, _BufferingAsyncRestorer()], ids=["sync", "async"])
def test_run_blends_restored_mosaic_into_the_encoded_frames(secondary):
    progress = MagicMock()
    pipeline = _pipeline(secondary=secondary, progress_callback=progress)

    _, _, encoder = _run(pipeline, frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8))

    encoded = [call.args for call in encoder.encode.call_args_list]
    assert [pts for _, pts in encoded] == [0, 1]
    for frame, _ in encoded:
        assert frame[:, 1:5, 1:5].min() > 0
        assert frame[:, 0].max() == 0 and frame[:, :, 0].max() == 0
    assert pipeline.completed
    assert progress.call_args.args[0] == 100.0


def test_a_run_that_reads_no_frame_fails():
    pipeline = _pipeline()

    with pytest.raises(NoFramesWrittenError):
        _run(pipeline)

    assert not pipeline.completed


@pytest.mark.parametrize(("stated_frames", "warned"), [(2, False), (26, False), (27, True)])
def test_a_run_warns_when_it_wrote_over_a_second_less_than_the_container_states(caplog, stated_frames, warned):
    pipeline = _pipeline()

    _run(pipeline, metadata=video_metadata(fps=24, num_frames=stated_frames), frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8))

    assert pipeline.completed
    assert (f"Wrote 2 of {stated_frames} frames" in caplog.text) is warned


GiB = 2**30


@pytest.fixture
def memory_readings(monkeypatch):
    """10.2 GB VRAM free, 21.3 GB RAM available and 40.1 GB commit left."""
    monkeypatch.setattr("jasna.pipeline.device_free_bytes", lambda _device: int(10.2 * GiB))
    available_ram = psutil.virtual_memory()._replace(available=int(21.3 * GiB))
    monkeypatch.setattr("jasna.pipeline.psutil.virtual_memory", lambda: available_ram)
    monkeypatch.setattr("jasna.pipeline.committable_bytes", lambda: int(40.1 * GiB))


def test_a_job_logs_the_memory_free_at_its_start_once(memory_readings, monkeypatch, caplog):
    monkeypatch.setattr(sys, "platform", "linux")

    with caplog.at_level(logging.INFO, logger="jasna.pipeline"):
        _run(_pipeline(), frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8))

    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("Memory at job start")] == [
        "Memory at job start: 10.2 GB VRAM free (whole card), 21.3 GB RAM available"
    ]


def _unreadable() -> int:
    raise OSError("unreadable")


@pytest.mark.parametrize(
    ("unreadable", "line"),
    [
        (None, "Memory at job start: 10.2 GB VRAM free (whole card), 21.3 GB RAM available, 40.1 GB commit left"),
        ("jasna.pipeline.committable_bytes", "Memory at job start: 10.2 GB VRAM free (whole card), 21.3 GB RAM available"),
    ],
    ids=["all-figures", "commit-unreadable"],
)
def test_windows_adds_the_commit_left_and_leaves_out_an_unreadable_figure(
    memory_readings, monkeypatch, caplog, unreadable, line
):
    monkeypatch.setattr(sys, "platform", "win32")
    if unreadable:
        monkeypatch.setattr(unreadable, _unreadable)

    with caplog.at_level(logging.INFO, logger="jasna.pipeline"):
        pipeline_module._log_memory_at_job_start(torch.device("cpu"))

    assert [r.getMessage() for r in caplog.records if r.levelno == logging.INFO] == [line]


@pytest.mark.parametrize(
    ("pipeline_kwargs", "decode_error", "message"),
    [
        ({}, RuntimeError("decode boom"), "decode boom"),
        ({"primary": _WhitePrimary(RuntimeError("primary boom"))}, None, "primary boom"),
        ({"secondary": _FailingSecondary()}, None, "secondary boom"),
        ({"secondary": _BufferingAsyncRestorer(push_error=RuntimeError("push boom"))}, None, "push boom"),
        ({"secondary": _BufferingAsyncRestorer(pop_error=RuntimeError("pop boom"))}, None, "pop boom"),
        ({"secondary": _ClipDroppingAsyncRestorer()}, None, "returned no result for 1 clip"),
    ],
    ids=["decode", "primary", "secondary", "async-secondary-push", "async-secondary-pop", "async-secondary-lost-clip"],
)
def test_run_raises_a_worker_thread_error(pipeline_kwargs, decode_error, message):
    with pytest.raises(RuntimeError, match=message):
        _run(_pipeline(**pipeline_kwargs), frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8), decode_error=decode_error)


def test_run_fails_promptly_when_blend_encode_dies_while_secondary_is_blocked():
    p = make_pipeline(batch_size=2, disable_progress=True)

    frames_t = torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8)
    r1 = _reader(frames_t)
    r2 = MagicMock()
    r2.__enter__.return_value = r2
    blend_reader_failed = threading.Event()

    def _failing_frames(seek_ts):
        blend_reader_failed.set()
        raise RuntimeError("AMF decode failed")

    r2.frames.side_effect = _failing_frames
    reader_cls = MagicMock(side_effect=[r1, r2])

    clip_frames = 40
    clip = TrackedClip(
        track_id=1, start_frame=0, mask_resolution=(2, 2),
        bboxes=[np.array([1, 1, 5, 5], dtype=np.float32)] * 2,
        masks=[torch.zeros((2, 2), dtype=torch.bool)] * 2,
    )

    def fake_process_batch(**kwargs):
        kwargs["metadata_queue"].put(FrameMeta(frame_idx=0, pts=0))
        for _ in range(2):
            kwargs["clip_queue"].put(
                ClipRestoreItem(clip=clip, raw_crops=[], frame_shape=(8, 8), keep_start=0, keep_end=clip_frames, crossfade_weights=None),
                frame_count=clip_frames,
            )
        return 2

    def _primary_after_blend_failed(*args):
        assert blend_reader_failed.wait(timeout=5)
        return MagicMock(keep_start=0, keep_end=clip_frames)

    p.restoration_pipeline.prepare_and_run_primary.side_effect = _primary_after_blend_failed
    p.restoration_pipeline.build_secondary_result.return_value = MagicMock(keep_end=clip_frames, frame_count=clip_frames)

    raised: list[BaseException] = []

    def _run_pipeline():
        try:
            p.run()
        except BaseException as exc:
            raised.append(exc)

    with (
        patch("jasna.pipeline.restoration_metadata", return_value=_fake_metadata()),
        patch("jasna.pipeline_threads.VideoReader", reader_cls),
        patch("jasna.pipeline.VideoEncoder"),
        patch("jasna.pipeline_threads.process_frame_batch", side_effect=fake_process_batch),
        patch("jasna.pipeline_threads.finalize_processing"),
        patch("jasna.pipeline_threads.torch.cuda.set_device"),
    ):
        runner = threading.Thread(target=_run_pipeline, daemon=True)
        runner.start()
        runner.join(timeout=10)

    assert not runner.is_alive(), "restoration pass hung after a thread error"
    assert len(raised) == 1 and "AMF decode failed" in str(raised[0])


@pytest.mark.parametrize(("stop", "bar_total"), [(None, 2), ("cancel", 10), ("ctrl_c", 10)])
def test_the_progress_bar_fills_only_when_the_run_finishes(stop, bar_total):
    from jasna.progressbar import Progressbar

    pipeline = make_pipeline(
        restoration_pipeline=RestorationPipeline(_WhitePrimary(), secondary_restorer=None), batch_size=2,
    )
    bars = []

    def recorded_bar(**kwargs):
        bars.append(Progressbar(**kwargs))
        return bars[-1]

    def stop_on_first_frame(*_args):
        if stop == "cancel":
            pipeline.cancel()
        elif stop == "ctrl_c":
            raise KeyboardInterrupt

    with patch("jasna.pipeline.Progressbar", side_effect=recorded_bar), ExitStack() as stack:
        if stop == "ctrl_c":
            stack.enter_context(pytest.raises(KeyboardInterrupt))
        _run(pipeline, metadata=video_metadata(num_frames=10), frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8),
             encode=stop_on_first_frame)

    assert (bars[0].tqdm.n, bars[0].tqdm.total) == (2, bar_total)


def test_retarget_high_fps_halves_the_rate_for_readers_encoder_and_progress():
    metadata = video_metadata(fps=60, num_frames=5)

    with patch("jasna.pipeline.Progressbar") as progress_cls:
        reader_cls, encoder_cls, _ = _run(
            _pipeline(retarget_high_fps="on"), metadata=metadata, frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8)
        )

    assert [call.kwargs["frame_stride"] for call in reader_cls.call_args_list] == [2, 2]
    assert encoder_cls.call_args.kwargs["output_fps"] == Fraction(30, 1)
    assert progress_cls.call_args.kwargs["total_frames"] == 3
    assert progress_cls.call_args.kwargs["video_fps"] == 30.0


def test_double_rate_deinterlacing_keeps_every_field_when_60_fps_is_retargeted():
    from jasna.media.probe import field_rate_metadata

    fields = field_rate_metadata(video_metadata(fps=30, num_frames=5, interlaced_field_order="tff"))

    reader_cls, encoder_cls, _ = _run(
        _pipeline(retarget_high_fps="on", deinterlace="double"), metadata=fields, frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8)
    )

    assert [call.kwargs["frame_stride"] for call in reader_cls.call_args_list] == [1, 1]
    assert encoder_cls.call_args.kwargs["output_fps"] == Fraction(60, 1)


@pytest.mark.parametrize(("field_order", "recorded"), [(None, "off"), ("tff", "fast")], ids=["progressive", "interlaced"])
def test_the_settings_tag_records_the_deinterlacing_that_ran(field_order, recorded):
    metadata = video_metadata(interlaced_field_order=field_order)

    _, encoder_cls, _ = _run(_pipeline(deinterlace="fast"), metadata=metadata, frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8))

    assert encoder_cls.call_args.kwargs["settings"]["output"]["deinterlace"] == recorded


def test_frame_generation_doubles_the_frames_and_rate_before_the_encoder():
    generator = FakeFrameGeneration(lambda previous, current: previous)
    with patch("jasna.frame_generation.RtxFrameGeneration", return_value=generator):
        _, encoder_cls, encoder = _run(_pipeline(frame_generation="2x"), frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8))

    assert encoder_cls.call_args.kwargs["frame_generation"] is True
    assert [call.args[1] for call in encoder.encode.call_args_list] == [0, 1, 2, 3]
    assert generator.calls == 1 and generator.closed


def _session_without_models() -> RestorationSession:
    return RestorationSession(device=torch.device("cpu"), restoration_pipeline=None, log_callback=None)


def _pipeline_without_restoration_model(*, source_metadata=None, session=None, **overrides) -> Pipeline:
    return Pipeline(
        config=session_config(
            restoration_model_name="none", restoration_model_path=None, batch_size=2, disable_progress=True, **overrides
        ),
        session=session or _session_without_models(),
        input_video=Path("in.mp4"),
        output_video=Path("out.mkv"),
        progress_callback=None,
        segments=None,
        splice_plan=None,
        source_metadata=source_metadata,
    )


def test_a_job_without_a_restoration_model_generates_frames_and_restores_no_mosaic():
    generator = FakeFrameGeneration(lambda previous, current: previous)
    pipeline = _pipeline_without_restoration_model(frame_generation="2x")
    with patch("jasna.frame_generation.RtxFrameGeneration", return_value=generator):
        _, _, encoder = _run(pipeline, frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8))

    encoded = [call.args for call in encoder.encode.call_args_list]
    assert [pts for _, pts in encoded] == [0, 1, 2, 3]
    assert all(frame.max() == 0 for frame, _ in encoded), "a mosaic was restored"
    assert pipeline.detection_model is None
    assert pipeline.completed


def test_a_job_without_ltx_work_stops_the_ltx_worker_the_previous_job_left():
    session, worker = _session_without_models(), FakeLtxWorker()
    session.ltx_worker = worker
    generator = FakeFrameGeneration(lambda previous, current: previous)
    pipeline = _pipeline_without_restoration_model(frame_generation="2x", session=session)

    with patch("jasna.frame_generation.RtxFrameGeneration", return_value=generator):
        _run(pipeline, frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8))

    assert pipeline.completed and worker.stopped and session.ltx_worker is None


class _LtxQueue:
    """Whole-video LTX jobs of one session on protected model files, with the restoration itself left out: each
    job's worker is a ``FakeLtxWorker`` and ``free_bytes`` is the free VRAM every job reads."""

    def __init__(self, monkeypatch, tmp_path, free_bytes: int = 24 << 30):
        from jasna.ltx.model_files import LtxModelFiles

        self.workers: list[FakeLtxWorker] = []
        self._tmp_path = tmp_path
        self.session = FixedDetectorSession(
            device=torch.device("cpu"), restoration_pipeline=None, log_callback=None,
            ltx_files=LtxModelFiles(*(tmp_path / name for name in ("transformer.enc", "vae.enc", "decoder.enc"))),
            detector=MagicMock(),
        )

        def start_worker(config, cancel):
            self.workers.append(FakeLtxWorker(config, cancel))
            return self.workers[-1]

        install_ltx_worker(monkeypatch, start_worker)
        monkeypatch.setattr("jasna.pipeline.device_free_bytes", lambda _device: free_bytes)

    def run(
        self, name: str, *, keeps_ltx_worker: bool, restore=lambda: None, segments=None, metadata=None, **config
    ) -> Pipeline:
        source = self._tmp_path / f"{name}.mp4"
        source.write_bytes(b"video")
        pipeline = Pipeline(
            config=session_config(restoration_model_name="ltx", disable_progress=True, vr_mode="off", **config),
            session=self.session,
            input_video=source,
            output_video=self._tmp_path / f"{name}_out.mkv",
            progress_callback=None,
            segments=segments,
            splice_plan=None,
            keeps_ltx_worker=lambda: keeps_ltx_worker,
        )
        encoder = MagicMock(frames_encoded=24, output_fps=Fraction(24))
        with (
            patch("jasna.pipeline.restoration_metadata", return_value=metadata or _fake_metadata()),
            patch("jasna.pipeline.VideoEncoder", return_value=encoder),
            patch("jasna.ltx.restore.restore_video", side_effect=lambda *_args, **_kwargs: restore()),
            patch.object(Pipeline, "_run_smart"),
        ):
            pipeline.run()
        return pipeline


def test_a_finished_ltx_job_leaves_its_worker_to_the_next_ltx_job_of_the_session(monkeypatch, tmp_path):
    queue = _LtxQueue(monkeypatch, tmp_path)

    queue.run("a", keeps_ltx_worker=True)

    (worker,) = queue.workers
    assert queue.session.ltx_worker is worker and (worker.jobs_ended, worker.stopped) == (1, False)
    queue.run("b", keeps_ltx_worker=False)
    assert queue.workers == [worker], "the next job started a worker of its own"
    assert worker.requests.count("load_encoder") == 2, "the next job did not load its models in the kept worker"
    assert worker.stopped and queue.session.ltx_worker is None


def test_an_ltx_job_that_fails_stops_its_worker_even_when_another_job_follows(monkeypatch, tmp_path):
    queue = _LtxQueue(monkeypatch, tmp_path)

    def fail():
        raise RuntimeError("LTX needs more free GPU memory.")

    with pytest.raises(RuntimeError, match="more free GPU memory"):
        queue.run("a", keeps_ltx_worker=True, restore=fail)

    assert [worker.stopped for worker in queue.workers] == [True] and queue.session.ltx_worker is None


def test_the_idle_worker_stops_before_a_free_vram_reading_that_could_cost_the_768_px_canvas(monkeypatch, tmp_path):
    from jasna.session_config import LTX_LARGE_CANVAS_MIN_FREE_BYTES

    queue = _LtxQueue(monkeypatch, tmp_path, free_bytes=LTX_LARGE_CANVAS_MIN_FREE_BYTES - 1)
    queue.run("a", keeps_ltx_worker=True)
    (kept,) = queue.workers

    queue.run("b", keeps_ltx_worker=False, ltx_large_canvas=True)

    assert kept.stopped and len(queue.workers) == 2, "the job read its free VRAM beside the idle worker"


def test_the_idle_worker_stops_when_the_video_encoder_s_share_could_cost_the_768_px_canvas(monkeypatch, tmp_path):
    from jasna.session_config import LTX_LARGE_CANVAS_MIN_FREE_BYTES

    queue = _LtxQueue(monkeypatch, tmp_path, free_bytes=LTX_LARGE_CANVAS_MIN_FREE_BYTES)
    queue.run("a", keeps_ltx_worker=True, ltx_large_canvas=True)
    (kept,) = queue.workers

    queue.run(
        "b", keeps_ltx_worker=False, ltx_large_canvas=True,
        metadata=video_metadata(video_width=8192, video_height=4096),
    )

    assert kept.stopped and len(queue.workers) == 2, "the job read its free VRAM beside the idle worker"


def test_a_segment_job_keeps_the_idle_worker_as_its_768_px_canvas_reads_no_free_vram(monkeypatch, tmp_path):
    from jasna.session_config import LTX_LARGE_CANVAS_MIN_FREE_BYTES
    from jasna.segments import SegmentRange, SegmentRestoration

    queue = _LtxQueue(monkeypatch, tmp_path, free_bytes=LTX_LARGE_CANVAS_MIN_FREE_BYTES - 1)
    queue.run("a", keeps_ltx_worker=True, ltx_large_canvas=False)
    (kept,) = queue.workers

    queue.run(
        "b", keeps_ltx_worker=False, ltx_large_canvas=True,
        segments=(SegmentRange(0.0, 0.5, SegmentRestoration("ltx", 7)),),
    )

    assert queue.workers == [kept], "the segment job restarted the worker"


def test_a_job_that_resumes_saved_ltx_work_stops_the_idle_worker_as_it_starts_none_with_the_job(monkeypatch, tmp_path):
    queue = _LtxQueue(monkeypatch, tmp_path)
    queue.run("a", keeps_ltx_worker=True)
    (kept,) = queue.workers
    monkeypatch.setattr("jasna.pipeline.saved_ltx_work", lambda config, output: True)

    queue.run("b", keeps_ltx_worker=False)

    assert kept.stopped and queue.workers == [kept], "a resumed job loads no model before its passes ask for one"


def test_a_job_without_a_restoration_model_and_nothing_to_change_is_refused():
    with pytest.raises(UnsupportedVideoError, match=re.escape(NOTHING_TO_DO)):
        _run(_pipeline_without_restoration_model(deinterlace="off"))


def test_a_job_without_a_restoration_model_that_would_upscale_to_a_smaller_height_says_so():
    pipeline = _pipeline_without_restoration_model(deinterlace="off", upscale_model="span", upscale_height=720)

    with pytest.raises(UnsupportedVideoError) as refused:
        _run(pipeline, metadata=video_metadata(video_width=1920, video_height=1080))

    assert str(refused.value) == "Nothing to do: the video is already 1080 px tall, so there is nothing to upscale"


def test_a_job_runs_on_the_metadata_its_plan_probed_without_probing_again():
    planned = video_metadata(interlaced_field_order="tff")
    pipeline = _pipeline_without_restoration_model(deinterlace="fast", source_metadata=planned)

    _run(pipeline, metadata=video_metadata(), frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8))

    assert pipeline.completed


def test_ltx_loads_frame_generation_only_when_compose_opens_the_writer(tmp_path):
    from jasna.frame_generation import FrameGenerationWriter

    pipeline = _pipeline(frame_generation="2x", restoration_model_name="ltx", ltx_files=MagicMock(transformer_name="t"))
    pipeline.resume = MagicMock(directory=tmp_path)
    pipeline.configure_vr(_fake_metadata())
    with (
        patch("jasna.ltx.vram_budget.whole_video_large_canvas", return_value=False),
        patch("jasna.ltx.spans.video_frames"),
        patch("jasna.ltx.restore.restore_video") as restore_video,
        patch("jasna.pipeline.VideoEncoder"),
        patch("jasna.frame_generation.RtxFrameGeneration") as generation_cls,
    ):
        pipeline._run_ltx(_fake_metadata())
        generation_cls.assert_not_called()
        writer = restore_video.call_args.args[1]()

    assert isinstance(writer, FrameGenerationWriter)
    generation_cls.assert_called_once_with(torch.device("cpu"), 8, 8)


@pytest.mark.parametrize(
    ("color_space", "supported"),
    [
        (AvColorspace.ITU709, True),
        (AvColorspace.ITU601, True),
        (AvColorspace.BT2020, True),
        (AvColorspace.SMPTE240M, False),
    ],
)
def test_validate_metadata_accepts_only_supported_color_spaces(color_space, supported):
    metadata = _fake_metadata()
    metadata.color_space = color_space
    if supported:
        make_pipeline().validate_metadata(metadata)
    else:
        with pytest.raises(UnsupportedVideoError, match="Only BT.709, BT.601, and BT.2020"):
            make_pipeline().validate_metadata(metadata)


def test_run_rejects_a_video_too_small_for_the_amd_encoder_before_processing():
    meta = _fake_metadata()
    meta.video_width, meta.video_height = AMF_MIN_SIZE["hevc"][0] - 2, 240

    with (
        patch("jasna.pipeline.restoration_metadata", return_value=meta),
        pytest.raises(UnsupportedVideoError, match="AMD video encoder"),
    ):
        _pipeline(encoder_vendor="amd").run()


def test_a_failing_gpu_memory_reading_neither_fails_the_job_nor_hides_its_error(caplog):
    meta = _fake_metadata()
    meta.video_width, meta.video_height = AMF_MIN_SIZE["hevc"][0] - 2, 240

    def unreadable(_device):
        raise RuntimeError("NVML: Unknown Error")

    with (
        patch("jasna.pipeline.device_used_bytes", unreadable),
        patch("jasna.pipeline.restoration_metadata", return_value=meta),
        pytest.raises(UnsupportedVideoError, match="AMD video encoder"),
    ):
        _pipeline(encoder_vendor="amd").run()
    assert "NVML: Unknown Error" in caplog.text


def test_a_job_logs_the_whole_cards_vram_in_use_at_its_end(monkeypatch, caplog):
    monkeypatch.setattr("jasna.pipeline.device_used_bytes", lambda _device: 20 * GiB)

    with caplog.at_level(logging.INFO, logger="jasna.pipeline"):
        _run(_pipeline(), frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8))

    assert "VRAM usage at end — 20480.0 MiB" in caplog.messages


def test_a_failing_gpu_memory_reading_at_the_end_does_not_fail_a_finished_job(monkeypatch, caplog):
    def unreadable(_device):
        raise RuntimeError("NVML: Unknown Error")

    monkeypatch.setattr("jasna.pipeline.device_used_bytes", unreadable)
    pipeline = _pipeline()

    _run(pipeline, frames=torch.zeros((2, 3, 8, 8), dtype=torch.uint8))

    assert pipeline.completed
    assert "NVML: Unknown Error" in caplog.text


def test_the_idle_primary_thread_lets_go_of_the_last_clips_crops():
    ctx = pass_context(restoration_pipeline=RestorationPipeline(_WhitePrimary(), secondary_restorer=None))
    crop = torch.zeros((3, 4, 4), dtype=torch.uint8)
    crop_alive = weakref.ref(crop)
    clip = TrackedClip(
        track_id=42,
        start_frame=0,
        mask_resolution=(8, 8),
        bboxes=[np.array([1, 1, 5, 5], dtype=np.float32)],
        masks=[torch.ones((8, 8), dtype=torch.bool)],
    )
    raw_crops = [RawCrop(crop=crop, enlarged_bbox=(1, 1, 5, 5), crop_shape=(4, 4))]
    ctx.clip_queue.put(
        ClipRestoreItem(clip=clip, raw_crops=raw_crops, frame_shape=(8, 8), keep_start=0, keep_end=1, crossfade_weights=None)
    )
    del crop, clip, raw_crops

    with patch("jasna.pipeline_threads.torch.cuda.set_device"):
        primary = threading.Thread(target=pipeline_threads.primary_restore_loop, args=(ctx,), daemon=True)
        primary.start()
        ctx.secondary_queue.get(timeout=5)
        idle_again = ctx.primary_idle_event.wait(timeout=5)
        crop_kept_while_idle = crop_alive() is not None
        ctx.clip_queue.put(SENTINEL)
        primary.join(timeout=5)

    assert idle_again and ctx.error_holder == []
    assert not crop_kept_while_idle


def _run_async_secondary(restorer, results, *, primary_idle: bool):
    ctx = pass_context(restoration_pipeline=RestorationPipeline(_WhitePrimary(), secondary_restorer=restorer))
    for result in results:
        ctx.secondary_queue.put(result)
    if not primary_idle:
        ctx.secondary_queue.put(SENTINEL)
    if primary_idle:
        ctx.primary_idle_event.set()
        restorer.on_pop = lambda r: ctx.secondary_queue.put(SENTINEL) if len(r.returned) == len(results) else None
    stats = run_async_secondary(ctx)
    forwarded = []
    while ctx.encode_queue.qsize():
        forwarded.append(ctx.encode_queue.get())
    return stats, forwarded


def test_async_secondary_forwards_every_clip_in_order_once_flushed_at_the_end(monkeypatch):
    monkeypatch.setattr(pipeline_threads, "_ASYNC_POLL_TIMEOUT", 0.001)
    restorer = _BufferingAsyncRestorer()
    results = [primary_result(track_id=1, frames=1), primary_result(track_id=2, frames=170), primary_result(track_id=3, frames=80)]

    stats, forwarded = _run_async_secondary(restorer, results, primary_idle=False)

    assert [(sr.track_id, len(sr.restored_frames)) for sr in forwarded] == [(1, 1), (2, 170), (3, 80)]
    assert restorer.flushes == []
    assert (stats.clips_pushed, stats.clips_popped, stats.starvation_flushes) == (3, 3, 0)


def test_async_secondary_flushes_the_earliest_blocking_clip_when_starved(monkeypatch):
    monkeypatch.setattr(pipeline_threads, "_ASYNC_POLL_TIMEOUT", 0.001)
    monkeypatch.setattr(pipeline_threads, "_FLUSH_DELAY", 0.0)
    restorer = _BufferingAsyncRestorer()
    results = [primary_result(track_id=0, start_frame=0, frames=180), primary_result(track_id=1, start_frame=180, frames=180)]

    stats, forwarded = _run_async_secondary(restorer, results, primary_idle=True)

    assert restorer.flushes == [{0}, {1}]
    assert [sr.track_id for sr in forwarded] == [0, 1]


def test_async_secondary_forwards_a_clip_that_completes_before_its_push_returns(monkeypatch):
    monkeypatch.setattr(pipeline_threads, "_ASYNC_POLL_TIMEOUT", 0.001)
    popped = threading.Event()
    popped_before_push_returned = []

    class _CompleteDuringPush(_BufferingAsyncRestorer):
        """Like TVAI with an empty keep range: the clip is complete before ``push_clip`` returns."""

        def push_clip(self, frames_256, *, keep_start, keep_end):
            seq = super().push_clip(frames_256, keep_start=keep_start, keep_end=keep_end)
            self.ready.append(seq)
            popped_before_push_returned.append(popped.wait(timeout=5))
            return seq

    restorer = _CompleteDuringPush(on_pop=lambda _restorer: popped.set())

    _, forwarded = _run_async_secondary(restorer, [primary_result(track_id=7, keep_end=0)], primary_idle=False)

    assert popped_before_push_returned == [True]
    assert [(sr.track_id, sr.restored_frames) for sr in forwarded] == [(7, [])]


def test_async_secondary_stops_after_a_cancel_mid_pass_without_flushing(monkeypatch):
    monkeypatch.setattr(pipeline_threads, "_ASYNC_POLL_TIMEOUT", 0.001)
    stop = threading.Event()

    class _CancelOnFirstPush(_BufferingAsyncRestorer):
        def push_clip(self, frames_256, *, keep_start, keep_end):
            seq = super().push_clip(frames_256, keep_start=keep_start, keep_end=keep_end)
            stop.set()
            return seq

    restorer = _CancelOnFirstPush()
    ctx = pass_context(
        restoration_pipeline=RestorationPipeline(_WhitePrimary(), secondary_restorer=restorer), stop_event=stop
    )
    ctx.secondary_queue.put(primary_result(track_id=1))
    ctx.secondary_queue.put(primary_result(track_id=2))

    with patch("jasna.pipeline_threads.torch.cuda.set_device"):
        pipeline_threads.async_secondary_restore_loop(ctx)

    assert ctx.error_holder == []
    assert list(restorer.frames) == [0]
    assert restorer.ready == [] and restorer.returned == []
    assert ctx.secondary_queue.qsize() == 1
    assert ctx.encode_queue.get_nowait() is SENTINEL
    assert ctx.encode_queue.qsize() == 0


@pytest.mark.parametrize(
    ("starved", "flushed", "since_push", "since_flush", "action"),
    [
        (False, False, 99.0, 99.0, None),
        (True, False, 1.0, 99.0, None),
        (True, False, 3.0, 99.0, "flush"),
        (True, True, 99.0, 1.0, None),
        (True, True, 99.0, 6.0, "retry"),
    ],
    ids=["clips-incoming", "short-gap", "starved", "already-flushed", "flush-stuck"],
)
def test_starvation_action(starved, flushed, since_push, since_flush, action):
    assert starvation_action(
        starved=starved, flushed_since_last_push=flushed, since_push=since_push, since_flush=since_flush
    ) == action


@pytest.mark.parametrize(
    ("clips", "expected"),
    [
        ({}, None),
        ({0: dict(start_frame=100, frames=180)}, {0}),
        ({0: dict(start_frame=100, frames=180), 1: dict(start_frame=100, frames=180)}, {0, 1}),
        ({0: dict(start_frame=0, frames=180), 1: dict(start_frame=200, frames=180)}, {0}),
        ({0: dict(start_frame=0, frames=180), 1: dict(start_frame=50, frames=180)}, {0}),
        ({0: dict(start_frame=0, frames=180, keep_start=20), 1: dict(start_frame=10, frames=180)}, {1}),
    ],
    ids=["empty", "single", "same-start", "disjoint", "overlapping", "keep-start-shifts"],
)
def test_earliest_blocking_seqs(clips, expected):
    assert earliest_blocking_seqs({seq: primary_result(**clip) for seq, clip in clips.items()}) == expected
