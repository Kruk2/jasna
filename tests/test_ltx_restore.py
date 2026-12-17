import json
import tempfile
import threading
import weakref
from collections.abc import Collection
from concurrent.futures import Executor, Future, ThreadPoolExecutor, wait as futures_wait
from contextlib import nullcontext
from pathlib import Path
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from conftest import requires_gpu
from factories import (
    LTX_TEST_VAES as VAES, AnsweredReply, FakeLtxTransformer as _Transformer, FakeSavingLtxWorker,
    MarkedFrameDetector as _Detector, NullProgressBar, answered_at_once, gpu_reading, track_plan, video_metadata,
)
from jasna.gpu_memory import MIB, GpuReading
from jasna.ltx import compose_pass, encode_pass, inference, restore, resume_files, speed, vram_budget
from jasna.ltx import progress as ltx_progress
from jasna.ltx import spans as ltx_spans
from jasna.ltx.camera import WINDOW_FRAMES, CropFrame
from jasna.ltx.model_files import LtxModelFiles
from jasna.ltx.plan import plan_video
from jasna.ltx.tracks import MAX_GAP
from jasna.ltx.windows import WINDOW_HOP, Window, latent_frames, window_hop
from jasna.memory_costs import ENCODE_GPU_RESERVE, GIB, GPU_WINDOWS_MIN_FREE
from jasna.os_utils import atomic_write
from jasna.tensor_utils import half_dtype

FILES = LtxModelFiles(Path("t"), Path("v"), Path("d"))
TEN_PTS_PER_FRAME = ltx_spans.FrameNumbers(start_pts=0, time_base=Fraction(1, 300), fps=30.0)
REAL_BAR = ltx_progress.Progress.bar




def _video(frames: int, mosaic: Collection[int], pts_step: int = 10) -> list[tuple[torch.Tensor, int]]:
    out = []
    for i in range(frames):
        frame = torch.zeros(3, 64, 64, dtype=torch.uint8)
        frame[1, 0, 0] = i
        frame[0, 0, 0] = 1 if i in mosaic else 0
        out.append((frame, i * pts_step))
    return out


def _source(video, first: int = 0, batch: int = 4):
    def frames():
        for start in range(first, len(video), batch):
            chunk = video[start : start + batch]
            yield torch.stack([frame for frame, _ in chunk]), [pts for _, pts in chunk]

    return frames


def _progress(frames: int, report=None, *, writer_adds_frame_work: bool = False) -> ltx_progress.Progress:
    return ltx_progress.Progress(frames, disable=True, writer_adds_frame_work=writer_adds_frame_work, report=report)


class _Writer:
    def __init__(self):
        self.frames: list[tuple[int, int]] = []
        self.closed = False

    def write(self, frame, pts):
        self.frames.append((pts, int(frame[2, 0, 0])))

    def finish(self):
        self.finished = True

    def close(self):
        self.closed = True


def _render(tmp_path):
    return restore.LtxRender(
        detector=_Detector(),
        files=FILES,
        frame_h=64,
        frame_w=64,
        stereo=None,
        batch_size=4,
        large_canvas=False,
        window_hop=WINDOW_HOP,
        budget=vram_budget.segment_decode_budget(12 << 30, encoder_bytes=0),
        speed_key=speed.profile_key("Test GPU", "t", VAES, "segment"),
        device=torch.device("cpu"),
        speed_profile=tmp_path / "speed.json",
        max_gap=MAX_GAP, min_duration=0, super_res=None, vr_projector=None, frame_numbers=TEN_PTS_PER_FRAME, routing=None,
        scene_detection=True,
    )


def _new_dir(tmp_path):
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _runtime(files=FILES):
    return inference.ModelRuntime(files, torch.device("cpu"), threading.Event())


def _restore_video(
    tmp_path, frames, open_writer, *, seed: int, progress: ltx_progress.Progress, routing=None
) -> None:
    restore.restore_video(
        frames, open_writer, detector=_Detector(), files=FILES, frame_h=64, frame_w=64, stereo=None, batch_size=4,
        large_canvas=False, window_hop=WINDOW_HOP, seed=seed, device=torch.device("cpu"),
        work_dir=tmp_path, resume_dir=_new_dir(tmp_path), speed_profile=tmp_path / "speed.json", progress=progress,
        cancel=threading.Event(), max_gap=MAX_GAP, min_duration=0, super_res=None, vr_projector=None, routing=routing,
        frame_numbers=TEN_PTS_PER_FRAME, scene_detection=True,
        speed_key=speed.profile_key("Test GPU", "t", VAES, "free VRAM"), runtime=_runtime(), decode_grant=1 << 50,
    )


def _run_spans(tmp_path, spans):
    restore.restore_spans(
        spans,
        _render(tmp_path),
        work_dir=tmp_path, resume_dir=_new_dir(tmp_path),
        progress=_progress(0),
        cancel=threading.Event(), runtime=_runtime(),
    )


def test_segment_batches_count_batches_from_each_segment_start():
    video = _video(12, range(0))
    segment = ltx_spans.LtxSegment(20, 90, seed=0)
    out = [
        (owner, [int(f[1, 0, 0]) for f in frames], pts)
        for owner, frames, pts in ltx_spans.segment_batches(_source(video)(), [segment], 4)
    ]
    assert out == [
        (None, [0, 1], [0, 10]),
        (0, [2, 3, 4, 5], [20, 30, 40, 50]),
        (0, [6, 7, 8], [60, 70, 80]),
        (None, [9, 10, 11], [90, 100, 110]),
    ]


@pytest.mark.parametrize("reader_batch", [1, 2, 4])
def test_detection_batches_stay_the_same_when_the_reader_shrinks(reader_batch):
    video = _video(10, range(0))
    expected = _source(video, batch=4)()
    whole = ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, seed=0)
    out = list(ltx_spans.segment_batches(_source(video, batch=reader_batch)(), [whole], 4))
    assert [owner for owner, _, _ in out] == [0, 0, 0]
    for (_, frames, pts), (batch, batch_pts) in zip(out, expected, strict=True):
        assert torch.equal(frames, batch) and pts == batch_pts


def test_detection_takes_the_reader_batches_when_joining_them_is_refused(monkeypatch):
    video = _video(10, range(0))
    reader = list(_source(video, batch=2)())

    def refused(tensors, *args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(torch, "cat", refused)
    whole = ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, seed=0)
    out = list(ltx_spans.segment_batches(iter(reader), [whole], 4))

    assert [(owner, pts) for owner, _, pts in out] == [(0, pts) for _, pts in reader]
    for (_, frames, _), (batch, _) in zip(out, reader, strict=True):
        assert torch.equal(frames, batch)


def test_segment_slices_keep_smaller_reader_batches_without_copying():
    video = _video(7, range(0))
    batches = list(_source(video[:4])()) + list(_source(video, first=4, batch=2)())
    segment = ltx_spans.LtxSegment(20, 70, seed=0)
    out = list(ltx_spans.segment_slices(iter(batches), [segment]))
    assert [(owner, pts) for owner, _, pts in out] == [
        (None, [0, 10]), (0, [20, 30]), (0, [40, 50]), (0, [60]),
    ]
    assert [frame.data_ptr() for _, chunk, _ in out for frame in chunk] == [
        frame.data_ptr() for batch, _ in batches for frame in batch
    ]


def test_a_segment_plans_the_same_wherever_decoding_starts(ltx_model_fakes):
    video = _video(30, range(3, 28))
    segment = ltx_spans.LtxSegment(50, 150, seed=0)
    results = []
    for first in (0, 3):
        detector = _Detector()
        plans = restore.scan_span(
            _source(video, first),
            [segment],
            detector,
            batch_size=4,
            frame_h=64,
            frame_w=64,
            stereo=None,
            large_canvas=False,
            window_hop=WINDOW_HOP,
            bar=NullProgressBar(),
            cancel=threading.Event(),
            max_gap=MAX_GAP, min_duration=0, frame_numbers=TEN_PTS_PER_FRAME, basicvsrpp_below=None, scene_detection=True,
        )
        results.append((plans, detector.batches))
    assert results[0] == results[1]
    (plans,), batches = results[0]
    assert batches == [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14]]
    assert [w.index for plan in plans for w in plan.windows] == [0]
    assert plans[0].start == 0 and len(plans[0].polygons) == 10


def test_frame_numbers_count_from_the_video_start():
    video = video_metadata(fps=30, start_pts=1000, time_base=Fraction(1, 15360))
    assert ltx_spans.FrameNumbers.of_video(video).frame_number(1000 + 10 * 15360) == 300


def test_scan_span_logs_the_plan_in_frames_of_the_whole_input(ltx_model_fakes, caplog):
    video = _video(30, range(3, 28))
    with caplog.at_level("DEBUG", logger=restore.logger.name):
        restore.scan_span(
            _source(video, 3), [ltx_spans.LtxSegment(50, 150, seed=0)], _Detector(), batch_size=4, frame_h=64, frame_w=64,
            stereo=None, large_canvas=False, window_hop=WINDOW_HOP, bar=NullProgressBar(), cancel=threading.Event(),
            max_gap=MAX_GAP, min_duration=0, frame_numbers=TEN_PTS_PER_FRAME, basicvsrpp_below=None, scene_detection=True,
        )
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ("INFO", "LTX plan: 10 frames, 0 scene cuts, 1 tracks (1 LTX, 0 BasicVSR++), 1 windows: 1 at 512; short windows: 1 of 17 frames"),
        ("DEBUG", "LTX window 1/1: frames 5-14 (track 1, canvas 512)"),
    ]


def test_scan_span_bridges_detection_gaps_up_to_max_gap(ltx_model_fakes):
    video = _video(30, set(range(10)) | set(range(15, 30)))
    whole = ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, seed=0)

    def spans(max_gap):
        (plans,) = restore.scan_span(
            _source(video), [whole], _Detector(), batch_size=4, frame_h=64, frame_w=64, stereo=None, large_canvas=False,
            window_hop=WINDOW_HOP, bar=NullProgressBar(), cancel=threading.Event(), max_gap=max_gap, min_duration=0,
            frame_numbers=TEN_PTS_PER_FRAME, basicvsrpp_below=None, scene_detection=True,
        )
        return [(plan.start, plan.stop) for plan in plans]

    assert spans(MAX_GAP) == [(0, 10), (15, 30)]
    assert spans(5) == [(0, 30)]


@pytest.mark.parametrize("scene_detection, tracks", [(True, [(0, 10), (10, 20)]), (False, [(0, 20)])])
def test_scan_span_ends_tracks_at_scene_cuts_only_when_asked(ltx_model_fakes, scene_detection, tracks):
    video = _video(20, range(20))
    for frame, _ in video[10:]:
        frame[2] = 200
    (plans,) = restore.scan_span(
        _source(video), [ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, seed=0)], _Detector(), batch_size=4, frame_h=64,
        frame_w=64, stereo=None, large_canvas=False, window_hop=WINDOW_HOP, bar=NullProgressBar(), cancel=threading.Event(),
        max_gap=MAX_GAP, min_duration=0, frame_numbers=TEN_PTS_PER_FRAME, basicvsrpp_below=None,
        scene_detection=scene_detection,
    )
    assert [(plan.start, plan.stop) for plan in plans] == tracks


def test_restore_spans_seeds_segments_and_leaves_other_frames_untouched(ltx_model_fakes, tmp_path):
    budgets, bars = ltx_model_fakes
    video = _video(30, range(3, 28))
    writer = _Writer()
    segments = (ltx_spans.LtxSegment(50, 150, seed=100), ltx_spans.LtxSegment(200, 260, seed=7))
    _run_spans(tmp_path, [ltx_spans.LtxSpan(_source(video), segments, lambda: writer)])

    assert _Transformer.seeds == [[100], [7]]
    assert budgets == [vram_budget.segment_decode_budget(12 << 30, encoder_bytes=0)(512)] * 2
    assert bars[2].total == bars[2].n == 16
    inside = {pts for pts in range(50, 150, 10)} | {pts for pts in range(200, 260, 10)}
    assert [pts for pts, _ in writer.frames] == list(range(0, 300, 10))
    for pts, marker in writer.frames:
        assert marker == (1 if pts in inside else 0)
    assert writer.closed


def test_restore_spans_opens_each_span_writer_when_it_is_composed(ltx_model_fakes, tmp_path):
    video = _video(30, range(3, 28))
    opened = []

    def opener(name):
        def open_writer():
            opened.append(name)
            return _Writer()

        return open_writer

    spans = [
        ltx_spans.LtxSpan(_source(video[:15]), (ltx_spans.LtxSegment(50, 150, seed=1),), opener("a")),
        ltx_spans.LtxSpan(_source(video, 15), (ltx_spans.LtxSegment(200, 260, seed=1),), opener("b")),
    ]
    _run_spans(tmp_path, spans)
    assert opened == ["a", "b"]
    assert _Transformer.seeds == [[1], [1]]


def test_restore_video_decodes_with_the_free_vram(ltx_model_fakes, tmp_path):
    budgets, bars = ltx_model_fakes
    video = _video(12, range(2, 10))
    writer = _Writer()
    _restore_video(tmp_path, _source(video), lambda: writer, seed=5, progress=_progress(12))
    assert budgets == [(3 << 30) + (123 << 20)]
    assert _Transformer.seeds == [[5]]
    assert bars[2].total == bars[2].n == 8
    assert len(writer.frames) == 12


def test_every_window_of_a_job_denoises_and_decodes_with_the_job_seed(ltx_model_fakes, tmp_path, monkeypatch):
    decode_seeds = []

    def decode(decoder, latent, free_bytes, generator, limit_cache):
        decode_seeds.append(generator.initial_seed())
        return torch.zeros(1, 3, WINDOW_FRAMES, 2, 2)

    monkeypatch.setattr(inference, "decode_latent", decode)
    video = _video(250, range(250))
    _restore_video(tmp_path, _source(video), _Writer, seed=5, progress=_progress(250))
    assert _Transformer.seeds == [[5, 5, 5]]
    assert decode_seeds == [5, 5, 5]


@pytest.mark.parametrize(("below", "restored", "denoised"), [(0.5, [[5, 3, 256, 256]], []), (0.4, [], [[0]])])
def test_a_routed_track_is_restored_by_basicvsrpp_instead_of_denoised(ltx_model_fakes, tmp_path, below, restored, denoised):
    """The 30 px mosaic is 47% of the 64 px frame: routed below 50%, not below 40%."""
    shapes = []
    released_before_denoise = []

    def basicvsrpp(crops):
        shapes.append(list(crops.shape))
        return torch.full(crops.shape, 9, dtype=torch.uint8)

    writer = _Writer()
    _restore_video(
        tmp_path, _source(_video(10, range(2, 7))), lambda: writer, seed=0, progress=_progress(10),
        routing=restore.BasicvsrppRouting(below, basicvsrpp, lambda: released_before_denoise.append(not _Transformer.seeds)),
    )
    assert (shapes, _Transformer.seeds) == (restored, denoised)
    assert released_before_denoise == [True]
    assert [candidates for _, candidates in writer.frames] == [0, 0, 1, 1, 1, 1, 1, 0, 0, 0]


def test_decode_window_converts_a_float32_decode(monkeypatch):
    decoded = torch.tensor([-1.0, 0.0, 1.0]).view(1, 1, 3, 1, 1).expand(1, 3, 3, 1, 1).contiguous()
    monkeypatch.setattr(inference, "decode_latent", lambda decoder, latent, free_bytes, generator, limit_cache: decoded.clone())
    frames = compose_pass._decode_window(None, torch.zeros(1, 128, 1, 1, 1), 0, 512, lambda canvas: 1, torch.device("cpu"))
    assert frames.dtype == torch.uint8 and frames.shape == (3, 3, 1, 1)
    assert frames[:, 0, 0, 0].tolist() == [0, 128, 255]


def _window_latents(directory: Path, count: int) -> resume_files.LatentStore:
    """Latents of ``count`` windows, each a scalar holding its window index."""
    store = resume_files.LatentStore(directory, "final")
    for index in range(count):
        store.put(index, torch.tensor(float(index)))
    return store


def _composer(tmp_path, monkeypatch, decode, composite, starts=(0, 3)):
    crop = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))
    plan = track_plan(Window(index, 0, start, 13, (crop,) * 13) for index, start in enumerate(starts))
    monkeypatch.setattr(compose_pass, "_decode_window", decode)
    monkeypatch.setattr(compose_pass, "composite_frame", composite)
    decodes = ThreadPoolExecutor(max_workers=1)
    composer = compose_pass._SegmentComposer(
        [plan], None, _window_latents(tmp_path, len(starts)), resume_files.LatentStore(tmp_path, "reference"), seed=0, feather=1, budget=lambda canvas: 0,
        device=torch.device("cpu"), bar=NullProgressBar(), decodes=decodes, receives=decodes, latent_reads=decodes, stream=None,
        super_res=None, projector=None,
    )
    return composer, decodes


@pytest.mark.parametrize(
    ("starts", "expected"),
    [((0, 3), [0] * 3 + [1] * 13), ((0, 3, 6), [0] * 3 + [1] * 3 + [2] * 13)],
    ids=["the next window", "two windows ahead"],
)
def test_composer_decodes_windows_ahead_while_earlier_frames_are_composited(tmp_path, monkeypatch, starts, expected):
    last_started = threading.Event()
    started_before_frame_2 = []

    def decode(decoder, latent, seed, canvas, budget, device):
        if int(latent) == len(starts) - 1:
            last_started.set()
        return torch.full((13, 3, 4, 4), int(latent), dtype=torch.uint8)

    def composite(source, candidates, *, feather, projector):
        if int(source[0, 0, 0]) == 2:
            started_before_frame_2.append(last_started.wait(timeout=5))
        return torch.stack([c.canvas for c in candidates]).max(0).values

    composer, decodes = _composer(tmp_path, monkeypatch, decode, composite, starts)
    try:
        out = [int(composer.frame(torch.full((3, 4, 4), i, dtype=torch.uint8))[0, 0, 0]) for i in range(len(expected))]
    finally:
        decodes.shutdown()
    assert started_before_frame_2 == [True]
    assert out == expected


def test_composer_decodes_nothing_before_its_first_frame(tmp_path, monkeypatch):
    decoded = []

    def decode(decoder, latent, seed, canvas, budget, device):
        decoded.append(latent)
        return torch.full((13, 3, 4, 4), int(latent), dtype=torch.uint8)

    composer, decodes = _composer(tmp_path, monkeypatch, decode, lambda source, candidates, *, feather: source)
    decodes.shutdown()
    assert decoded == []


def test_composer_raises_a_failed_window_decode(tmp_path, monkeypatch):
    def decode(decoder, latent, seed, canvas, budget, device):
        raise RuntimeError("decode failed")

    composer, decodes = _composer(tmp_path, monkeypatch, decode, lambda source, candidates, *, feather: source)
    try:
        with pytest.raises(RuntimeError, match="decode failed"):
            composer.frame(torch.zeros(3, 4, 4, dtype=torch.uint8))
    finally:
        decodes.shutdown()


class _WorkerDecodes:
    """The worker behind a ``WorkerDecoder``: a decode runs there from its request until its result
    header is read, and its frames (filled with its window index, the latent's value) are read after that."""

    def __init__(self, windows: int):
        self._windows = windows
        self._sent = [threading.Event() for _ in range(windows)]
        self.running: int | None = None
        self.answered = 0
        self.budgets: list[int] = []
        self.readings_while_decoding = 0
        self.next_sent_before_frames_read: list[bool] = []

    def free_bytes(self, canvas):
        self.readings_while_decoding += self.running is not None
        return 30 << 30

    def send(self, op, params, tensors):
        index = int(tensors[0])
        self.running = index
        self.budgets.append(params["free_bytes"])
        self._sent[index].set()
        worker = self

        class Reply:
            def answered(self):
                worker.running = None
                worker.answered += 1

            def tensors(self):
                if index + 1 < worker._windows:
                    worker.next_sent_before_frames_read.append(worker._sent[index + 1].wait(timeout=5))
                return [torch.full((13, 3, 4, 4), index, dtype=torch.uint8)]

        return Reply()


def _composed_in_worker(tmp_path, monkeypatch, worker: _WorkerDecodes, budget) -> list[int]:
    """The first pixel of each of 19 frames composited from three windows starting at 0, 3 and 6 that ``worker``
    decodes, the brightest window winning."""
    crop = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))
    windows = tuple(Window(index, 0, start, 13, (crop,) * 13) for index, start in enumerate((0, 3, 6)))
    monkeypatch.setattr(
        compose_pass, "composite_frame", lambda source, candidates, *, feather, projector: torch.stack(
            [c.canvas for c in candidates]).max(0).values
    )
    decodes, receives, latent_reads = (ThreadPoolExecutor(max_workers=1) for _ in range(3))
    composer = compose_pass._SegmentComposer(
        [track_plan(windows)], inference.WorkerDecoder(worker), _window_latents(tmp_path, len(windows)),
        resume_files.LatentStore(tmp_path, "reference"), seed=0, feather=1, budget=budget, device=torch.device("cpu"),
        bar=NullProgressBar(), decodes=decodes, receives=receives, latent_reads=latent_reads, stream=None,
        super_res=None, projector=None,
    )
    try:
        return [int(composer.frame(torch.zeros((3, 4, 4), dtype=torch.uint8))[0, 0, 0]) for _ in range(19)]
    finally:
        for executor in (decodes, receives, latent_reads):
            executor.shutdown()


def test_worker_decodes_the_next_window_while_the_last_frames_cross_the_pipe(tmp_path, monkeypatch):
    """The next window goes to the worker before the last one's frames are read, its budget read
    only once the last decode was answered, and windows still reach the frames in start order."""
    worker = _WorkerDecodes(3)

    out = _composed_in_worker(tmp_path, monkeypatch, worker, worker.free_bytes)

    assert out == [0] * 3 + [1] * 3 + [2] * 13
    assert worker.next_sent_before_frames_read == [True, True]
    assert worker.readings_while_decoding == 0


def test_each_window_decodes_with_a_reading_taken_after_the_last_decode_and_within_the_plan_grant(
    tmp_path, monkeypatch, memory_records
):
    """#997, #1014: the first window was read before the video encoder and the frames in flight took their memory,
    and decoded with it. Each window's budget is read once the window before it was decoded, and never exceeds what
    the job's memory plan grants a decode beside those holders."""
    worker = _WorkerDecodes(3)
    free_after_decodes = [12 << 30, 7 << 30, 3 << 30]
    monkeypatch.setattr(vram_budget, "read_gpu_memory", lambda device: gpu_reading(free_after_decodes[worker.answered]))

    _composed_in_worker(tmp_path, monkeypatch, worker, vram_budget.free_vram_budget(torch.device("cpu"), 8 << 30))

    assert worker.budgets == [8 << 30, 7 << 30, 3 << 30]
    assert [(dict(record.inputs)["free"], dict(record.inputs)["plan"], record.outcome)
            for record in memory_records("decode budget")] == [
        (12 << 30, 8 << 30, 8 << 30), (7 << 30, 8 << 30, 7 << 30), (3 << 30, 8 << 30, 3 << 30)
    ]


class _FramesReadLater:
    """A worker reply whose frames ``frames(seed)`` makes once they are read."""

    def __init__(self, frames, seed: int):
        self._frames = frames
        self._seed = seed

    def answered(self) -> None:
        pass

    def tensors(self) -> list[torch.Tensor]:
        return [self._frames(self._seed)]


@pytest.mark.parametrize("in_worker", [False, True], ids=["decoded here", "decoded in the worker"])
def test_compose_frees_each_host_window_on_the_thread_that_made_it(tmp_path, monkeypatch, in_worker):
    crop = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))
    plan = track_plan(Window(index, 0, start, 13, (crop,) * 13) for index, start in enumerate((0, 3, 6)))
    made_on, freed_on, live_before_decode = [], [], []

    def frames(seed):
        live_before_decode.append(len(made_on) - len(freed_on))
        video = torch.full((13, 3, 4, 4), seed, dtype=torch.uint8)
        made_on.append(threading.current_thread())
        weakref.finalize(video, lambda: freed_on.append(threading.current_thread()))
        return video

    class Runtime:
        def send(self, op, params, tensors):
            return _FramesReadLater(frames, params["seed"])

    def source():
        yield torch.zeros(38, 3, 4, 4, dtype=torch.uint8), list(range(38))

    monkeypatch.setattr(compose_pass, "_decode_window", lambda decoder, latent, seed, canvas, budget, device: frames(seed))
    monkeypatch.setattr(compose_pass, "composite_frame", lambda source, candidates, *, feather, projector: source)
    segments = (ltx_spans.LtxSegment(0, 19, 0), ltx_spans.LtxSegment(19, 38, 1))
    span = ltx_spans.LtxSpan(source, segments, _Writer)
    compose_pass.compose_span(
        span, [[plan]] * 2, inference.WorkerDecoder(Runtime()) if in_worker else None, [_window_latents(tmp_path, 3)] * 2,
        [resume_files.LatentStore(tmp_path, "reference")] * 2, frame_h=64, budget=lambda canvas: 0,
        device=torch.device("cpu"), bar=NullProgressBar(),
        cancel=threading.Event(), super_res=None, projector=None,
        decode_stream=None, frame_stream=None,
    )
    assert len(made_on) == 6 and threading.main_thread() not in made_on
    assert freed_on == made_on
    assert live_before_decode[3] == 0


def test_compose_frees_each_basicvsrpp_window_on_the_thread_that_read_it(tmp_path, monkeypatch):
    crop = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))
    plan = track_plan(
        (Window(index, 0, start, 13, (crop,) * 13) for index, start in enumerate((0, 3, 6))), restorer="basicvsrpp"
    )
    made_on, freed_on = [], []

    class Restored:
        def get(self, index):
            video = torch.full((13, 3, 4, 4), index, dtype=torch.uint8)
            made_on.append(threading.current_thread())
            weakref.finalize(video, lambda: freed_on.append(threading.current_thread()))
            return video

    def source():
        yield torch.zeros(19, 3, 4, 4, dtype=torch.uint8), list(range(19))

    monkeypatch.setattr(compose_pass, "composite_frame", lambda source, candidates, *, feather, projector: source)
    span = ltx_spans.LtxSpan(source, (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 0),), _Writer)
    compose_pass.compose_span(
        span, [[plan]], None, [_window_latents(tmp_path, 0)], [Restored()], frame_h=64,
        budget=lambda canvas: 0, device=torch.device("cpu"), bar=NullProgressBar(), cancel=threading.Event(),
        super_res=None, projector=None,
        decode_stream=None, frame_stream=None,
    )
    assert len(made_on) == 3 and threading.main_thread() not in made_on
    assert freed_on == made_on


class _InlineExecutor(Executor):
    """Runs each task as it is submitted, so a window dropped on another thread is gone by the next frame."""

    def __init__(self, max_workers, thread_name_prefix):
        pass

    def submit(self, fn, /, *args, **kwargs):
        future = Future()
        future.set_result(fn(*args, **kwargs))
        return future


@pytest.mark.parametrize("restorer", ["ltx", "basicvsrpp"])
@pytest.mark.parametrize(
    "segments", [(ltx_spans.LtxSegment(0, 9, 0),), (ltx_spans.LtxSegment(0, 9, 0), ltx_spans.LtxSegment(9, 10, 1))],
    ids=["back from outside the ranges", "back from the next range"],
)
def test_compose_keeps_a_segment_windows_when_decode_order_leaves_it_and_comes_back(
    tmp_path, monkeypatch, restorer, segments
):
    """A frame stamped 8 decoded after 9 leaves the range 0-8 and comes back to it (#1013)."""
    crop = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))
    plan = track_plan([Window(0, 0, 0, 9, (crop,) * 9)], restorer=restorer)
    references = resume_files.LatentStore(tmp_path, "reference")
    references.put(0, torch.full((9, 3, 4, 4), 7, dtype=torch.uint8))
    decode_order = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10]

    def source():
        frames = torch.tensor(decode_order, dtype=torch.uint8).add(100).view(-1, 1, 1, 1).expand(-1, 3, 4, 4)
        yield frames.clone(), decode_order

    writers = []

    def open_writer():
        writers.append(_Writer())
        return writers[-1]

    monkeypatch.setattr(compose_pass, "ThreadPoolExecutor", _InlineExecutor)
    monkeypatch.setattr(
        compose_pass, "_decode_window",
        lambda decoder, latent, seed, canvas, budget, device: torch.full((9, 3, 4, 4), 7, dtype=torch.uint8),
    )
    monkeypatch.setattr(
        compose_pass, "composite_frame",
        lambda source, candidates, *, feather, projector: candidates[0].canvas if candidates else source,
    )
    compose_pass.compose_span(
        ltx_spans.LtxSpan(source, segments, open_writer), [[plan], []][: len(segments)], None,
        [_window_latents(tmp_path, 1)] * len(segments), [references] * len(segments), frame_h=64,
        budget=lambda canvas: 0, device=torch.device("cpu"), bar=NullProgressBar(), cancel=threading.Event(),
        super_res=None, projector=None, decode_stream=None, frame_stream=None,
    )
    assert writers[0].frames == [(pts, 7) for pts in range(8)] + [(9, 109), (8, 7), (10, 110)]


@pytest.mark.parametrize(
    ("free_before", "decoded_with", "cached_after"),
    [
        (5 << 30, 6 << 30, 0),
        (GPU_WINDOWS_MIN_FREE.bytes - 1, GPU_WINDOWS_MIN_FREE.bytes - 1 + (1 << 30), 0),
        (GPU_WINDOWS_MIN_FREE.bytes, GPU_WINDOWS_MIN_FREE.bytes, 1 << 30),
    ],
    ids=["tight budget", "just under the roomy budget", "roomy budget"],
)
def test_a_window_decode_returns_cached_memory_only_where_it_could_change_the_decode(
    monkeypatch, memory_records, free_before, decoded_with, cached_after
):
    memory = {"free": free_before, "cached": 1 << 30}

    def empty_cache():
        memory["free"] += memory["cached"]
        memory["cached"] = 0

    budgets = []
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(
        inference,
        "decode_latent",
        lambda decoder, latent, free_bytes, generator, limit_cache: budgets.append(free_bytes) or torch.zeros(1, 3, 2, 4, 4),
    )
    compose_pass._decode_window(object(), torch.zeros(1), 7, 512, lambda canvas: memory["free"], torch.device("cpu"))
    assert budgets == [decoded_with]
    assert memory["cached"] == cached_after
    (record,) = memory_records("decode budget")
    assert (dict(record.inputs), record.outcome) == (
        {"canvas": "512px", "kind": "free", "read": free_before // MIB * MIB, "emptied": cached_after == 0},
        decoded_with // MIB * MIB,
    )


def test_a_segment_window_decode_keeps_cached_memory_as_its_fixed_budget_cannot_grow(monkeypatch, memory_records):
    memory = {"cached": 1 << 30}
    budget = vram_budget.segment_decode_budget(8 << 30, encoder_bytes=0)
    budgets = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: memory.update(cached=0))
    monkeypatch.setattr(
        inference,
        "decode_latent",
        lambda decoder, latent, free_bytes, generator, limit_cache: budgets.append(free_bytes) or torch.zeros(1, 3, 2, 4, 4),
    )
    compose_pass._decode_window(object(), torch.zeros(1), 7, 512, budget, torch.device("cpu"))
    assert budgets == [budget(512)] and budget(512) < GPU_WINDOWS_MIN_FREE.bytes
    assert memory["cached"] == 1 << 30
    assert [(dict(record.inputs)["kind"], dict(record.inputs)["emptied"]) for record in memory_records("decode budget")] == [
        ("fixed", False)
    ]


def test_a_free_vram_decode_budget_logs_the_reading_it_was_rounded_from(monkeypatch, memory_records):
    """CUDA sees 14.3 GiB free of a 16 GB card, NVML more: the window decodes with 14 GiB, a whole budget step."""
    reading = GpuReading(total=16 << 30, view=(14 << 30) + 300 * MIB, device_free=21 << 30)
    monkeypatch.setattr(vram_budget, "read_gpu_memory", lambda device: reading)

    budget = compose_pass._decode_free_bytes(vram_budget.free_vram_budget(torch.device("cuda"), 1 << 50), 512, lambda: None)

    (record,) = memory_records("decode budget")
    assert (budget, record.outcome) == (14 << 30, 14 << 30)
    assert {key: dict(record.inputs)[key] for key in ("free", "view", "device_free", "total")} == {
        "free": (14 << 30) + 300 * MIB, "view": (14 << 30) + 300 * MIB, "device_free": 21 << 30, "total": 16 << 30
    }


@pytest.mark.parametrize(("budget", "place"), [
    (GPU_WINDOWS_MIN_FREE.bytes - MIB, "host"), (GPU_WINDOWS_MIN_FREE.bytes, "gpu"),
])
def test_a_decoded_window_waits_on_the_gpu_only_from_the_roomy_budget_on(memory_records, budget, place):
    held = compose_pass._held_device(torch.device("cuda"), budget)

    assert held.type == {"gpu": "cuda", "host": "cpu"}[place]
    assert [record.outcome for record in memory_records("decoded window place")] == [place]


class _Clock:
    """``time.monotonic`` and CUDA events on one settable clock."""

    def __init__(self, monkeypatch):
        self.now = 0.0
        clock = self
        monkeypatch.setattr(ltx_progress.time, "monotonic", lambda: clock.now)

        class Event:
            def __init__(self, enable_timing):
                self.at = None

            def record(self):
                self.at = clock.now

            def synchronize(self):
                pass

            def elapsed_time(self, end):
                return (end.at - self.at) * 1000.0

        monkeypatch.setattr(torch.cuda, "Event", Event)


def test_resume_reports_the_saved_work_check_without_advancing_the_overall_fraction(caplog):
    reports = []
    progress = _progress(50, lambda *args: reports.append(args))
    progress.skip_saved("scan")
    progress.checking_saves(0, 64)
    progress.checking_saves(32, 64)
    ltx_progress.StallWatch(progress).check(progress.advanced_at + 61)
    assert "32/64 saved windows" in caplog.text
    progress.checking_saves(64, 64)
    assert [step.fraction for _, _, step in reports] == [0, 0.5, 1]
    assert len({fraction for fraction, _, _ in reports}) == 1
    assert progress.position == (64, 64)


def test_progress_reports_the_stage_and_the_share_of_the_whole_run(monkeypatch):
    clock = _Clock(monkeypatch)
    reports = []
    progress = _progress(10, report=lambda *args: reports.append(args))
    with progress.bar("scan", 10) as bar:
        clock.now = 100.0
        bar.update(10)
    with progress.bar("denoise", 4, unit="step") as bar:
        clock.now = 300.0
        bar.update(2)
    assert [(stage.name, round(fraction, 3)) for fraction, _eta, stage in reports] == [
        ("scan", 0.0),
        ("scan", 0.02),
        ("denoise", 0.02),
        ("denoise", 0.42),
    ]
    assert [eta for _fraction, eta, _stage in reports[:3]] == [0.0, 0.0, 0.0]
    assert reports[-1][1] == pytest.approx(300.0 * 0.58 / 0.42)


@pytest.mark.parametrize(
    ("known", "name"),
    [
        pytest.param({"encode/graph512x65": 0.0}, "encode_first_time", id="a window length this PC has not met"),
        pytest.param({"encode/graph512x65": 0.0, "encode/graph512x121": 1.5}, "encode", id="every length met before"),
    ],
)
def test_the_encode_pass_is_reported_as_slower_the_first_time_it_meets_a_window_length(known, name):
    """The pass opens as ``encode`` while its model loads; its frames are reported under ``name``."""
    reports = []
    progress = _progress(10, report=lambda *args: reports.append(args))
    progress.expect(known)
    with progress.bar("encode", 10) as bar:
        bar.runs_graphs({(512, 65), (512, 121)})
        bar.update(5)
    with progress.bar("denoise", 4, unit="step") as bar:
        bar.update(2)

    assert [stage.name for _fraction, _eta, stage in reports] == ["encode", name, "denoise", "denoise"]


def test_an_eager_encoder_runs_no_graphs_and_a_compiled_one_runs_each_encoded_length(monkeypatch):
    encoded = {(512, 9): 121, (512, 121): 121, (768, 17): 17}

    assert encode_pass.encoder_graphs(torch.device("cpu"), encoded) == set()
    monkeypatch.setattr(encode_pass, "encoder_has_a_graph_per_window_length", lambda device: True)
    assert encode_pass.encoder_graphs(torch.device("cpu"), encoded) == {(512, 121), (768, 17)}


def test_progress_reports_each_pass_with_its_own_share_and_time_left(monkeypatch):
    clock = _Clock(monkeypatch)
    reports = []
    progress = _progress(100, report=lambda *args: reports.append(args))
    with progress.bar("scan", 100) as bar:
        clock.now = 1.0
        bar.update(10)
        clock.now = 5.0
        bar.update(20)
    first, second = reports[-2][2], reports[-1][2]
    assert (first.number, first.count, first.fraction, first.seconds_left) == (1, 4, 0.1, 0.0)
    assert second.fraction == pytest.approx(0.3)
    assert second.seconds_left == pytest.approx(4.0 / 20 * 70)


def _recorded_bar_options(monkeypatch) -> list[dict]:
    options = []
    real_tqdm = ltx_progress.tqdm

    def recording_tqdm(**kwargs):
        options.append(kwargs)
        return real_tqdm(**kwargs)

    monkeypatch.setattr(ltx_progress, "tqdm", recording_tqdm)
    return options


def test_speed_test_bars_are_labelled_as_the_speed_test(monkeypatch):
    options = _recorded_bar_options(monkeypatch)
    run = _progress(1000)
    with run.speed_test().bar("scan", 10):
        pass
    with run.bar("scan", 10):
        pass
    assert [option["desc"] for option in options] == ["LTX speed test 1/4 scan", "LTX 1/4 scan"]


@pytest.mark.parametrize(("video_frames", "speed_test_frames"), [(61, 61), (1000, ltx_progress.SPEED_TEST_FRAMES)])
def test_speed_test_counts_only_the_frames_the_video_has(video_frames, speed_test_frames):
    assert _progress(video_frames).speed_test().frames == speed_test_frames


def test_progress_begin_shows_the_next_pass_while_its_model_loads(monkeypatch):
    _Clock(monkeypatch)
    reports = []
    progress = _progress(10, report=lambda *args: reports.append(args))
    with progress.bar("scan", 10) as bar:
        bar.update(10)
    progress.begin("encode")
    fraction, _eta, stage = reports[-1]
    assert (stage.name, stage.number, stage.fraction) == ("encode", 2, 0.0)
    assert fraction == pytest.approx(0.02)


def test_a_run_without_progress_logs_every_thread_and_then_waits_twice_as_long(caplog):
    progress = _progress(10)
    progress.begin("encode")
    watch = ltx_progress.StallWatch(progress)
    quiet_from = progress.advanced_at
    limit = ltx_progress.STALL_WARN_SECONDS

    with caplog.at_level("WARNING", logger="jasna.ltx.progress"):
        watch.check(quiet_from + limit - 1)
        assert caplog.messages == []
        watch.check(quiet_from + limit + 1)
        watch.check(quiet_from + 2 * limit - 1)
        watch.check(quiet_from + 2 * limit + 1)

    first, second = caplog.messages
    assert first.startswith(f"LTX has reported no progress for {limit + 1:.0f} s in the encode pass")
    assert f"[{threading.current_thread().name}]" in first
    assert second.startswith(f"LTX has reported no progress for {2 * limit + 1:.0f} s")


def test_compose_stall_reports_completed_frames_and_last_sample_without_calling_the_gpu(monkeypatch, caplog):
    from jasna import gpu_memory

    reading = GpuReading(total=12 << 30, view=8 << 30, device_free=120 * MIB)
    with monkeypatch.context() as sample:
        sample.setattr(gpu_memory, "read_gpu_memory", lambda device: reading)
        gpu_memory.device_used_bytes(torch.device("cuda"))
    progress = _progress(300)
    watch = ltx_progress.StallWatch(progress)
    with progress.bar("compose", 300) as bar:
        bar.update(72)
        watch.check(progress.advanced_at + 61)
        gpu_memory.start_memory_log()
        watch.check(progress.advanced_at + 121)

    first, second = [record.getMessage() for record in caplog.records if record.name == ltx_progress.logger.name]
    assert "72/300 frames" in first
    assert "120 MiB VRAM free" in first and "120 MiB VRAM free" not in second
    assert "MiB RAM available" in first


def test_a_stall_warning_after_new_progress_waits_for_the_doubled_silence(caplog):
    progress = _progress(10)
    progress.begin("encode")
    watch = ltx_progress.StallWatch(progress)
    limit = ltx_progress.STALL_WARN_SECONDS

    with caplog.at_level("WARNING", logger="jasna.ltx.progress"):
        watch.check(progress.advanced_at + limit + 1)
        progress.begin("denoise")
        watch.check(progress.advanced_at + limit + 1)
        assert len(caplog.messages) == 1
        watch.check(progress.advanced_at + 2 * limit + 1)

    assert "in the denoise pass" in caplog.messages[1]


_RATES = {
    "encode/fixed": 5.0,
    "encode/frame": 0.01,
    "encode/window512": 0.5,
    "denoise/fixed": 20.0,
    "denoise/window512": 4.0,
    "compose/fixed": 3.0,
    "compose/crop": 0.1,
    "compose/window512": 1.0,
}


def test_progress_estimates_the_time_left_from_the_speed_profile_once_planned(monkeypatch):
    clock = _Clock(monkeypatch)
    reports = []
    progress = _progress(100, report=lambda *args: reports.append(args))
    progress.expect(_RATES)
    with progress.bar("scan", 100) as bar:
        clock.now = 10.0
        bar.update(100)
    assert reports[-1][:2] == (pytest.approx(0.02), 0.0)
    progress.plan(speed.Work(frames=100, megapixels=2.0, windows={512: 10}, crop_megapixels=40.0))
    with progress.bar("encode", 100) as bar:
        clock.now = 20.0
        bar.update(50)

    encode_left = 50 * 2.0 * 0.01 + 10 * 0.5
    later = 20.0 + 10 * 4.0 + 3.0 + max(40.0 * 0.1, 10 * 1.0)
    fraction, left, stage = reports[-1]
    assert stage.name == "encode"
    assert stage.seconds_left == pytest.approx(encode_left)
    assert left == pytest.approx(encode_left + later)
    assert fraction == pytest.approx(20.0 / (20.0 + left))


def test_run_fraction_does_not_count_the_speed_test_before_the_run(monkeypatch):
    clock = _Clock(monkeypatch)
    reports = []
    progress = _progress(100, report=lambda *args: reports.append(args))
    clock.now = 300.0
    progress.expect(_RATES)
    with progress.bar("scan", 100) as bar:
        clock.now = 310.0
        bar.update(100)
    progress.plan(speed.Work(frames=100, megapixels=2.0, windows={512: 10}, crop_megapixels=40.0))
    with progress.bar("encode", 100):
        pass

    fraction, left, _stage = reports[-1]
    assert fraction == pytest.approx(10.0 / (10.0 + left))


def test_pass_time_left_is_the_profile_work_left_scaled_by_the_measured_pace(monkeypatch):
    clock = _Clock(monkeypatch)
    reports = []
    progress = _progress(100, report=lambda *args: reports.append(args))
    progress.expect(_RATES)
    progress.plan(speed.Work(frames=100, megapixels=2.0, windows={512: 10}, crop_megapixels=40.0))
    with progress.bar("compose", 100) as bar:
        bar.update(10)
        clock.now = 2.0
        bar.windows_done(512, 1)
        clock.now = 3.0
        bar.update(40)

    compose_work = max(40.0 * 0.1, 10 * 1.0)
    done_work = max(40.0 * 0.1 * 50 / 100, 1.0)
    warm_done_work = done_work - max(40.0 * 0.1 * 10 / 100, 0.0)
    fraction, left, stage = reports[-1]
    assert stage.seconds_left == pytest.approx((compose_work - done_work) * 3.0 / warm_done_work)
    assert left == pytest.approx(stage.seconds_left)
    assert fraction == pytest.approx(3.0 / (3.0 + left))


def _window(index: int, start: int, frames: int, canvas: int = 512) -> Window:
    return Window(index, 0, start, frames, (CropFrame((0, 0, 4, 4), (canvas, canvas), (0, 0, 0, 0)),) * frames)


def test_decode_shares_spread_each_windows_work_over_the_frames_it_decodes_during():
    nine_frame_window = replace(_window(2, 6, 4, canvas=768), frames=9)
    shares = compose_pass._decode_shares([_window(0, 2, 4), _window(1, 2, 4), nine_frame_window])

    a_quarter_of_2_of_16_latents = 0.25 * 2 / 16
    assert shares == {
        0: [(512, 0.5), (512, 0.5)],
        1: [(512, 0.5), (512, 0.5)],
        **{frame: [(768, a_quarter_of_2_of_16_latents)] for frame in range(2, 6)},
    }


def test_compose_time_left_falls_steadily_while_windows_decode_ahead(monkeypatch):
    clock = _Clock(monkeypatch)
    reports = []
    progress = _progress(100, report=lambda *args: reports.append(args))
    progress.expect(_RATES)
    progress.plan(speed.Work(frames=100, megapixels=2.0, windows={512: 10}, crop_megapixels=40.0))
    shares = compose_pass._decode_shares([_window(index, index * 10, 10) for index in range(10)])
    first_window_blocking_decode_seconds = 1.0
    clock.now = 100.0
    with progress.bar("compose", 100) as bar:
        for batch_start in range(0, 100, 5):
            clock.now += 0.5
            bar.update(5)
            if batch_start == 0:
                clock.now += first_window_blocking_decode_seconds
            for frame_idx in range(batch_start, batch_start + 5):
                for canvas, share in shares.get(frame_idx, ()):
                    bar.windows_done(canvas, share)

    lefts = [left for _fraction, left, _stage in reports[2:]]
    assert all(later <= earlier + 1e-9 for earlier, later in zip(lefts, lefts[1:]))


def test_compose_writing_through_an_upscaler_is_timed_by_its_frame_pace(monkeypatch):
    clock = _Clock(monkeypatch)
    reports = []
    progress = _progress(100, report=lambda *args: reports.append(args), writer_adds_frame_work=True)
    progress.expect(_RATES)
    progress.plan(speed.Work(frames=100, megapixels=2.0, windows={512: 10}, crop_megapixels=40.0))
    clock.now = 100.0
    with progress.bar("compose", 100) as bar:
        bar.update(10)
        clock.now = 110.0
        bar.update(10)

    seconds_per_frame = 1.0
    fraction, left, stage = reports[-1]
    assert stage.seconds_left == pytest.approx(80 * seconds_per_frame)
    assert left == pytest.approx(stage.seconds_left)


@pytest.mark.parametrize(("writer_adds_frame_work", "learned_passes"), [(False, {"encode", "compose"}), (True, {"encode"})])
def test_compose_rates_are_learned_only_without_writer_frame_work(monkeypatch, writer_adds_frame_work, learned_passes):
    clock = _Clock(monkeypatch)
    progress = _progress(100, writer_adds_frame_work=writer_adds_frame_work)
    progress.expect(_RATES)
    progress.plan(speed.Work(frames=100, megapixels=2.0, windows={512: 10}, crop_megapixels=40.0))
    for stage in ("encode", "compose"):
        with progress.bar(stage, 100) as bar:
            bar.update(50)
            clock.now += 5.0
            bar.update(50)

    assert {name.split("/")[0] for name in progress.learned_rates()} == learned_passes


def test_skipped_frames_advance_encode_without_changing_the_decode_rate(monkeypatch):
    clock = _Clock(monkeypatch)
    progress = _progress(100)
    progress.expect(_RATES)
    progress.plan(speed.Work(frames=100, megapixels=2.0, windows={512: 10}, crop_megapixels=40.0))
    with progress.bar("encode", 100) as bar:
        bar.update(10)
        bar.skip_frames(80)
        clock.now += 2.0
        bar.update(10)
    assert progress.position == (100, 100)
    assert "encode/frame" not in progress.learned_rates()
    assert "encode/fixed" not in progress.learned_rates()


def test_run_fraction_never_goes_back_when_the_pace_drops(monkeypatch):
    clock = _Clock(monkeypatch)
    reports = []
    progress = _progress(100, report=lambda *args: reports.append(args))
    progress.expect(_RATES)
    progress.plan(speed.Work(frames=100, megapixels=2.0, windows={512: 10}, crop_megapixels=40.0))
    clock.now = 100.0
    with progress.bar("compose", 100) as bar:
        bar.update(10)
        clock.now = 101.0
        bar.windows_done(512, 1)
        bar.update(10)
        clock.now = 110.0
        bar.update(10)

    fractions = [fraction for fraction, _left, _stage in reports]
    assert reports[-1][1] > reports[-2][1]
    assert fractions == sorted(fractions)


def test_progress_without_rates_for_a_planned_canvas_keeps_the_fixed_shares(monkeypatch):
    _Clock(monkeypatch)
    reports = []
    progress = _progress(100, report=lambda *args: reports.append(args))
    progress.expect(_RATES)
    progress.plan(speed.Work(frames=100, megapixels=2.0, windows={512: 3, 768: 1}, crop_megapixels=40.0))
    with progress.bar("encode", 100) as bar:
        bar.update(50)
    assert reports[-1][:2] == (pytest.approx(0.04), 0.0)
    assert reports[-1][2].name == "encode"


def test_stage_bars_time_warm_units_for_the_profile(monkeypatch):
    clock = _Clock(monkeypatch)
    progress = _progress(10)
    clock.now = 2.0
    with progress.bar("compose", 10) as bar:
        clock.now = 3.0
        bar.update(4)
        with bar.window(512, 121):
            clock.now = 4.5
        with bar.waiting():
            clock.now = 5.0
        clock.now = 6.0
        bar.update(6)
    with progress.bar("denoise", 6, unit="step") as bar:
        advance = bar.tracks(512, [121, 121], 3)
        clock.now = 16.0
        advance(2)
        clock.now = 18.0
        advance(2)
        clock.now = 20.0
        advance(2)
        other = bar.tracks(512, [121, 121], 3)
        other(2)

    compose, denoise = progress.timings["compose"], progress.timings["denoise"]
    assert (compose.seconds, compose.warm_seconds, compose.warm_frames) == (6.0, 3.0, 6)
    assert compose.windows == [(512, 121, 1.5)]
    assert compose.waited_seconds == 0.5
    assert compose.units == 10
    assert denoise.seconds == 14.0
    assert denoise.units == 8
    assert denoise.windows == [(512, 121, pytest.approx(4.0 / 4 * 3))] * 2
    assert denoise.steps == [(512, 121, 1.0)] * 4


def test_a_one_step_track_is_timed_from_its_start(monkeypatch):
    clock = _Clock(monkeypatch)
    progress = _progress(10)
    with progress.bar("denoise", 3, unit="step") as bar:
        clock.now = 5.0
        advance = bar.tracks(512, [121, 121, 121], 1)
        clock.now = 8.0
        advance(3)

    assert progress.timings["denoise"].windows == [(512, 121, 1.0)] * 3


def test_worker_passes_are_timed_on_the_wall_clock(monkeypatch):
    clock = _Clock(monkeypatch)

    class BatchedEvent:
        """Windows batches this process's event records when only the worker used the GPU."""

        def __init__(self, enable_timing):
            pass

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return 0.0

    monkeypatch.setattr(torch.cuda, "Event", BatchedEvent)

    class Worker:
        def request(self, op, params, tensors, advance=None):
            for _ in range(3):
                clock.now += 0.5
                advance(len(tensors))
            return {}, tensors

    transformer = inference.WorkerTransformer(Worker(), {"steps": 3, "resident": 48, "count": 48})
    encoder = inference.WorkerEncoder(Worker())
    progress = _progress(10)
    with progress.bar("encode", 10, marks=ltx_progress.timing_marks(encoder)) as bar:
        bar.update(10)
        for _ in range(2):
            with bar.window(512, 121):
                clock.now += 2.0
    with progress.bar("denoise", 6, unit="step", marks=ltx_progress.timing_marks(transformer)) as bar:
        transformer.denoise_chain([torch.zeros(1), torch.zeros(1)], [1, 2], WINDOW_HOP, bar.tracks(512, [121, 121], 3))

    assert progress.timings["encode"].windows == [(512, 121, 2.0), (512, 121, 2.0)]
    assert progress.timings["denoise"].steps == [(512, 121, 0.25)] * 4


def test_restore_spans_logs_the_run_summary(ltx_model_fakes, tmp_path, caplog):
    video = _video(12, range(2, 10))
    with caplog.at_level("INFO", logger=restore.logger.name):
        _run_spans(tmp_path, [ltx_spans.LtxSpan(_source(video), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 1),), _Writer)])
    summary, profile = [r.getMessage() for r in caplog.records if r.getMessage().startswith("[timing] LTX")]
    assert "full windows 0.125 at 512" in summary
    assert profile.endswith(speed.profile_key("Test GPU", "t", VAES, "segment"))


def test_consecutive_jobs_report_ram_and_release_their_encode_buffers(
    ltx_model_fakes, tmp_path, monkeypatch, memory_records
):
    buffers = []

    class ObservedBuffers(encode_pass._WindowBuffers):
        def take(self, frames, canvas):
            pixels = super().take(frames, canvas)
            buffers.append(weakref.ref(pixels))
            return pixels

    monkeypatch.setattr(encode_pass, "_WindowBuffers", ObservedBuffers)
    for _ in range(2):
        _run_spans(tmp_path, _two_tracks())
        assert buffers and all(ref() is None for ref in buffers)
        buffers.clear()

    samples = memory_records("process RAM")
    assert [sample.outcome for sample in samples] == [
        "app after scan", "app during encode", "app during encode", "app before transformer", "app after denoise",
    ] * 2
    assert all(dict(sample.inputs)["rss"] > 0 for sample in samples)


def test_restore_spans_saves_the_speed_profile(ltx_model_fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(restore, "SPEED_TEST_MIN_FRAMES", 0)
    (tmp_path / "speed.json").unlink()
    video = _video(12, range(2, 10))
    _run_spans(tmp_path, [ltx_spans.LtxSpan(_source(video), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 1),), _Writer)])
    key = speed.profile_key("Test GPU", "t", VAES, "segment")
    assert speed.load_rates(tmp_path / "speed.json", key) == {}
    assert key in json.loads((tmp_path / "speed.json").read_text())


def test_a_whole_video_keeps_its_speed_profile_apart_from_segment_renders(ltx_model_fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(restore, "SPEED_TEST_MIN_FRAMES", 0)
    (tmp_path / "speed.json").unlink()
    _restore_video(tmp_path, _source(_video(12, range(2, 10))), _Writer, seed=1, progress=_progress(0))
    assert list(json.loads((tmp_path / "speed.json").read_text())) == [
        speed.profile_key("Test GPU", "t", VAES, "free VRAM")
    ]


def test_the_planned_work_counts_a_short_windows_share_and_its_crop_on_every_frame_it_covers(ltx_model_fakes, tmp_path, monkeypatch):
    planned = []
    monkeypatch.setattr(ltx_progress.Progress, "plan", lambda self, work: planned.append(work))
    span = ltx_spans.LtxSpan(_source(_video(30, range(3, 28))), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 1),), _Writer)
    progress = _progress(30)
    restore.prepare_spans(
        [span], _render(tmp_path), tmp_path, progress=progress, cancel=threading.Event(), runtime=_runtime()
    )
    (work,) = planned
    a_25_frame_windows_latents = 4 / 16
    assert (work.frames, work.windows) == (30, {512: a_25_frame_windows_latents})
    assert work.crop_megapixels == pytest.approx(25 * 60 * 60 / 1e6)


def test_a_prepared_span_denoises_with_many_seeds(ltx_model_fakes, tmp_path):
    video = _video(30, range(3, 28))
    span = ltx_spans.LtxSpan(_source(video), (ltx_spans.LtxSegment(50, 150, seed=1),), _Writer)
    progress = _progress(30)
    cancel = threading.Event()
    (prepared,) = restore.prepare_spans(
        [span], _render(tmp_path), tmp_path, progress=progress, cancel=cancel, runtime=_runtime()
    )
    transformer = _Transformer(None, None, None)
    _Transformer.seeds = []

    for seed in (11, 22):
        reseeded = restore.PreparedSpan(
            ltx_spans.LtxSpan(span.frames, (ltx_spans.LtxSegment(50, 150, seed=seed),), span.open_writer),
            prepared.plans,
            prepared.references,
        )
        finals = resume_files.final_stores([reseeded], tmp_path / str(seed))
        (tmp_path / str(seed)).mkdir()
        restore.denoise_spans([reseeded], finals, transformer, keep_references=True, progress=progress, cancel=cancel)

    assert _Transformer.seeds == [[11], [22]]
    assert prepared.windows == 1
    assert prepared.largest_canvas == 512


def test_restore_spans_shows_each_pass_before_its_model_loads(ltx_model_fakes, monkeypatch, tmp_path):
    reports = []
    shown_at_load = []

    def loading(model, made):
        def load(*args):
            shown_at_load.append((model, reports[-1][2].name))
            return made(*args)

        return load

    monkeypatch.setattr(inference, "load_video_encoder", loading("encoder", inference.load_video_encoder))
    monkeypatch.setattr(inference, "LtxTransformer", loading("transformer", inference.LtxTransformer))
    monkeypatch.setattr(inference, "load_video_decoder", loading("decoder", inference.load_video_decoder))
    video = _video(12, range(2, 10))
    restore.restore_spans(
        [ltx_spans.LtxSpan(_source(video), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 1),), _Writer)],
        _render(tmp_path),
        work_dir=tmp_path, resume_dir=_new_dir(tmp_path),
        progress=_progress(12, report=lambda *args: reports.append(args)),
        cancel=threading.Event(), runtime=_runtime(),
    )
    assert shown_at_load == [("encoder", "encode"), ("transformer", "denoise"), ("decoder", "compose")]


def test_restore_spans_frees_the_decoder_and_its_cached_memory_after_compose(ltx_model_fakes, monkeypatch, tmp_path):
    class Decoder:
        pass

    decoders = []
    released = []

    def load_decoder(vae, tuned, device):
        decoders.append(weakref.ref(decoder := Decoder()))
        return decoder

    monkeypatch.setattr(inference, "load_video_decoder", load_decoder)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(decoders[0]() is None if decoders else None))
    _run_spans(tmp_path, [ltx_spans.LtxSpan(_source(_video(30, range(3, 28))), (ltx_spans.LtxSegment(50, 150, seed=1),), _Writer)])
    assert decoders and released[-1] is True


def _own_lengths(windows):
    """Every window encoded at its own length, as a pass without a speed profile encodes."""
    return encode_pass.encoded_frames([track_plan(windows)], lambda canvas: 0.0, 1.0)


@pytest.mark.parametrize(
    ("windows", "full_window_seconds", "graph_seconds", "encoded"),
    [
        pytest.param({9: 3, 121: 5}, 0.0, 1.0, {9: 9, 121: 121}, id="unknown encode speed keeps every length"),
        pytest.param({17: 2, 121: 30}, 0.26, 1.0, {17: 121, 121: 121}, id="two short windows share the full graph"),
        pytest.param({17: 40, 121: 30}, 0.26, 1.0, {17: 17, 121: 121}, id="many short windows keep their graph"),
        pytest.param({17: 40, 121: 30}, 0.26, 10.0, {17: 121, 121: 121}, id="a slow graph load shares them too"),
        pytest.param({9: 30, 17: 30, 121: 10}, 0.26, 1.0, {9: 17, 17: 17, 121: 121}, id="neighbours share the longer of them"),
        pytest.param({113: 2, 121: 5}, 2.0, 1.0, {113: 121, 121: 121}, id="a slow encoder still shares a short padding"),
        pytest.param({97: 4, 121: 5}, 2.0, 1.0, {97: 97, 121: 121}, id="a slow encoder keeps what costs more to pad"),
        pytest.param({25: 1, 49: 1}, 0.26, 1.0, {25: 49, 49: 49}, id="the longest length in use is the longest graph"),
    ],
)
def test_window_lengths_share_an_encoder_graph_when_padding_costs_less_than_loading_one(
    windows, full_window_seconds, graph_seconds, encoded
):
    assert encode_pass.shared_encoder_lengths(windows, full_window_seconds, graph_seconds) == encoded


def _encode_bar_with_a_profile():
    progress = _progress(100)
    progress.expect(_RATES)
    progress.plan(speed.Work(frames=100, megapixels=2.0, windows={512: 10}, crop_megapixels=40.0))
    return progress.bar("encode", 100)


def test_an_eager_encoder_keeps_every_window_length():
    with _encode_bar_with_a_profile() as bar:
        assert bar.full_window_seconds(512) == 0.5
        assert encode_pass.graph_sharing_window_seconds(torch.device("cpu"), bar)(512) == 0.0


def test_a_compiled_encoder_shares_graphs_at_the_profiled_encode_speed(monkeypatch):
    monkeypatch.setattr(encode_pass, "encoder_has_a_graph_per_window_length", lambda device: True)
    with _encode_bar_with_a_profile() as bar:
        assert encode_pass.graph_sharing_window_seconds(torch.device("cpu"), bar)(512) == 0.5


def test_an_encode_pass_shares_graphs_at_the_graph_load_its_profile_timed():
    progress = _progress(100)
    progress.expect({**_RATES, "encode/graph512x121": 7.5, "encode/graph512x65": 0.0})
    with progress.bar("encode", 100) as bar:
        assert bar.encoder_graph_seconds() == 7.5


def test_window_lengths_keep_their_own_graphs_until_a_speed_profile_covers_the_run():
    with _progress(100).bar("encode", 100) as bar:
        assert bar.full_window_seconds(512) == 0.0


def test_encoded_frames_share_graphs_per_canvas_among_ltx_windows_only():
    def crop(canvas):
        return CropFrame(crop_box=(0, 0, canvas, canvas), resize_hw=(canvas, canvas), pad=(0, 0, 0, 0))

    ltx = track_plan((Window(0, 0, 0, 9, (crop(512),) * 9, 9), Window(1, 0, 9, 121, (crop(512),) * 121),
                      Window(2, 0, 130, 17, (crop(768),) * 17, 17)))
    basicvsrpp = track_plan((Window(3, 0, 0, 25, (crop(256),) * 25, 25),), restorer="basicvsrpp")

    encoded = encode_pass.encoded_frames([ltx, basicvsrpp], {512: 0.26, 768: 0.6}.__getitem__, 1.0)

    assert encoded == {(512, 9): 121, (512, 121): 121, (768, 17): 17}


def test_a_window_sharing_a_longer_graph_is_padded_with_its_last_frame_and_keeps_its_own_latent_frames(tmp_path):
    crop = CropFrame(crop_box=(0, 0, 8, 8), resize_hw=(8, 8), pad=(0, 0, 0, 0))
    window = Window(0, 0, 0, 2, (crop,) * 2, 9)
    encoded = []

    def one_latent_frame_per_eight(pixels):
        encoded.append(pixels)
        return pixels[:, :, ::8]

    store = resume_files.LatentStore(tmp_path, "reference")
    buffers = encode_pass._WindowBuffers(torch.device("cpu"), 0)
    encodes = encode_pass._WindowEncodes(one_latent_frame_per_eight, None, buffers, torch.device("cpu"), NullProgressBar())
    segment = encode_pass._SegmentEncoder([track_plan((window,))], store, buffers, encodes, None, {(8, 9): 25})
    try:
        for value in (10, 20):
            segment.frame(torch.full((3, 16, 16), value, dtype=torch.uint8))
        encodes.finish()
        segment.finish()
    finally:
        encodes.close()

    padded = torch.tensor([10.0] + [20.0] * 24).view(1, 1, -1, 1, 1).expand(1, 3, -1, 8, 8)
    assert torch.equal(encoded[0], padded.div(127.5).sub(1.0).to(half_dtype(torch.device("cpu"))))
    assert store.get(0).shape[2] == latent_frames(9)


@pytest.mark.parametrize(
    ("device", "gpu_bytes"),
    [("cpu", 0), pytest.param("cuda", 0, marks=requires_gpu), pytest.param("cuda", 1 << 30, marks=requires_gpu)],
)
def test_segment_encoder_feeds_each_window_its_crops_padded_with_the_last(tmp_path, device, gpu_bytes):
    crop = CropFrame(crop_box=(0, 0, 8, 8), resize_hw=(8, 8), pad=(0, 0, 0, 0))
    windows = (Window(0, 0, 1, 3, (crop,) * 3), Window(1, 0, 2, 2, (crop,) * 2), Window(2, 0, 4, 1, (crop,), 9))
    encoded = []

    def encode(pixels):
        encoded.append(pixels.cpu())
        return pixels

    store = resume_files.LatentStore(tmp_path, "reference")
    buffers = encode_pass._WindowBuffers(torch.device(device), gpu_bytes)
    encodes = encode_pass._WindowEncodes(encode, None, buffers, torch.device(device), NullProgressBar())
    encoder = encode_pass._SegmentEncoder([track_plan(windows)], store, buffers, encodes, None, _own_lengths(windows))
    try:
        for value in range(5):
            encoder.frame(torch.full((3, 16, 16), value * 10, dtype=torch.uint8, device=device))
        encodes.finish()
        encoder.finish()
    finally:
        encodes.close()

    def expected(values, window_frames=WINDOW_FRAMES):
        frames = values + [values[-1]] * (window_frames - len(values))
        pixels = torch.tensor(frames, dtype=torch.float32).view(1, 1, -1, 1, 1).expand(1, 3, -1, 8, 8)
        return pixels.div(127.5).sub(1.0).to(half_dtype(torch.device(device)))

    assert len(encoded) == 3
    assert torch.equal(encoded[0], expected([10, 20, 30]))
    assert torch.equal(encoded[1], expected([20, 30]))
    assert torch.equal(encoded[2], expected([40], 9))
    assert [store.has(index) for index in range(3)] == [True] * 3


def _two_window_encoder(encode, directory):
    crop = CropFrame(crop_box=(0, 0, 8, 8), resize_hw=(8, 8), pad=(0, 0, 0, 0))
    plan = track_plan((Window(0, 0, 0, 2, (crop,) * 2), Window(1, 0, 2, 2, (crop,) * 2)), window_hop=2)
    store = resume_files.LatentStore(directory, "reference")
    buffers = encode_pass._WindowBuffers(torch.device("cpu"), 0)
    encodes = encode_pass._WindowEncodes(encode, None, buffers, torch.device("cpu"), NullProgressBar())
    return encode_pass._SegmentEncoder([plan], store, buffers, encodes, None, _own_lengths(plan.windows)), encodes, store


def test_a_basicvsrpp_window_is_restored_while_an_ltx_window_encodes(tmp_path):
    restoring = threading.Event()
    encoded_beside_the_restore = []

    def encode(pixels):
        encoded_beside_the_restore.append(restoring.wait(timeout=5))
        return pixels

    def restore(crops):
        restoring.set()
        return crops

    crop = CropFrame(crop_box=(0, 0, 8, 8), resize_hw=(8, 8), pad=(0, 0, 0, 0))
    store = resume_files.LatentStore(tmp_path, "reference")
    buffers = encode_pass._WindowBuffers(torch.device("cpu"), 0)
    encodes = encode_pass._WindowEncodes(encode, restore, buffers, torch.device("cpu"), NullProgressBar())
    try:
        encodes.submit(store, Window(0, 0, 0, 2, (crop,) * 2), buffers.take(2, 8).zero_(), basicvsrpp=False)
        encodes.submit(store, Window(1, 1, 0, 2, (crop,) * 2), buffers.take(2, 8).zero_(), basicvsrpp=True)
        encodes.finish()
    finally:
        encodes.close()
    assert encoded_beside_the_restore == [True]
    assert [store.has(index) for index in (0, 1)] == [True, True]


def test_the_frame_loop_fills_the_next_window_while_a_window_encodes(tmp_path):
    next_window_filled = threading.Event()
    waited = []

    def encode(pixels):
        if not waited:
            waited.append(next_window_filled.wait(timeout=5))
        return pixels

    segment, encodes, store = _two_window_encoder(encode, tmp_path)
    try:
        for value in range(4):
            segment.frame(torch.full((3, 16, 16), value, dtype=torch.uint8))
        next_window_filled.set()
        encodes.finish()
    finally:
        encodes.close()
    assert waited == [True]
    assert [store.has(index) for index in (0, 1)] == [True, True]


class _WorkerEncodes:
    """The worker behind a ``WorkerEncoder``: a window's latent is its pixels' first frame, read
    once the window after it was sent."""

    def __init__(self, windows: int):
        self._sent = [threading.Event() for _ in range(windows)]
        self.next_sent_before_latent_read: list[bool] = []

    def send(self, op, params, tensors):
        index = next(index for index, sent in enumerate(self._sent) if not sent.is_set())
        self._sent[index].set()
        worker, latent = self, tensors[0][:, :, 0].clone()

        class Reply:
            def answered(self):
                pass

            def tensors(self):
                if index + 1 < len(worker._sent):
                    worker.next_sent_before_latent_read.append(worker._sent[index + 1].wait(timeout=5))
                return [latent]

        return Reply()


def test_the_next_window_goes_to_the_worker_while_it_encodes_the_last(tmp_path):
    worker = _WorkerEncodes(2)
    segment, encodes, store = _two_window_encoder(inference.WorkerEncoder(worker), tmp_path)
    try:
        for value in range(4):
            segment.frame(torch.full((3, 16, 16), value, dtype=torch.uint8))
        encodes.finish()
    finally:
        encodes.close()
    assert worker.next_sent_before_latent_read == [True]
    assert [store.get(index)[0, :, 0, 0].tolist() for index in (0, 1)] == [[0, 0, 0], [2, 2, 2]]


def test_a_failed_window_encode_fails_the_encode_pass(tmp_path):
    def encode(pixels):
        raise RuntimeError("encode failed")

    segment, encodes, store = _two_window_encoder(encode, tmp_path)
    try:
        with pytest.raises(RuntimeError, match="encode failed"):
            for value in range(4):
                segment.frame(torch.full((3, 16, 16), value, dtype=torch.uint8))
            encodes.finish()
    finally:
        encodes.close()
    assert [store.has(index) for index in (0, 1)] == [False, False]


def _encode_two_windows(encode, store):
    crop = CropFrame(crop_box=(0, 0, 8, 8), resize_hw=(8, 8), pad=(0, 0, 0, 0))
    windows = (Window(0, 0, 0, 1, (crop,)), Window(1, 0, 1, 1, (crop,)))
    buffers = encode_pass._WindowBuffers(torch.device("cpu"), 0)
    encodes = encode_pass._WindowEncodes(encode, None, buffers, torch.device("cpu"), NullProgressBar())
    segment = encode_pass._SegmentEncoder([track_plan(windows)], store, buffers, encodes, None, _own_lengths(windows))
    try:
        for value in range(2):
            segment.frame(torch.full((3, 16, 16), value, dtype=torch.uint8))
        encodes.finish()
    finally:
        encodes.close()


def test_the_encoder_runs_the_next_window_while_a_latent_is_written(tmp_path):
    second_encoded = threading.Event()
    calls = []
    waited = []

    def encode(pixels):
        calls.append(pixels)
        if len(calls) == 2:
            second_encoded.set()
        return pixels

    class SlowFirstWrite(resume_files.LatentStore):
        def put(self, index, latent):
            if index == 0:
                waited.append(second_encoded.wait(timeout=5))
            super().put(index, latent)

    _encode_two_windows(encode, SlowFirstWrite(tmp_path, "reference"))
    assert waited == [True]


def test_a_failed_latent_write_fails_the_encode_pass(tmp_path):
    with pytest.raises(FileNotFoundError):
        _encode_two_windows(lambda pixels: pixels, resume_files.LatentStore(tmp_path / "missing", "reference"))


def test_window_buffers_reuse_an_encoded_windows_buffer():
    buffers = encode_pass._WindowBuffers(torch.device("cpu"), 0)
    first = buffers.take(WINDOW_FRAMES, 8)
    assert first.shape == (3, WINDOW_FRAMES, 8, 8) and not first.is_pinned()
    buffers.give_back(first)
    assert buffers.take(9, 8) is not first
    assert buffers.take(WINDOW_FRAMES, 8) is first
    assert buffers.take(WINDOW_FRAMES, 8) is not first


@requires_gpu
def test_window_buffers_stay_on_the_gpu_up_to_their_budget():
    window_bytes = 3 * WINDOW_FRAMES * 8 * 8
    buffers = encode_pass._WindowBuffers(torch.device("cuda"), 2 * window_bytes + window_bytes // 2)
    taken = [buffers.take(WINDOW_FRAMES, 8) for _ in range(3)]
    assert [buffer.device.type for buffer in taken] == ["cuda", "cuda", "cpu"]
    buffers.give_back(taken[0])
    assert buffers.take(WINDOW_FRAMES, 8) is taken[0]


@requires_gpu
def test_window_buffers_leave_the_gpu_once_the_card_runs_low(monkeypatch, memory_records):
    """#1011: the LTX worker filled the card while the encode pass kept spare window buffers on it, and the video
    reader's next batch failed. A window that finds the card low gives them back; later windows use RAM."""
    free = {"now": 12 * GIB}
    monkeypatch.setattr(encode_pass, "read_gpu_memory", lambda device: gpu_reading(free["now"]))
    buffers = encode_pass._WindowBuffers(torch.device("cuda"), 1 << 30)
    spare, encoding = buffers.take(WINDOW_FRAMES, 8), buffers.take(WINDOW_FRAMES, 8)
    buffers.give_back(spare)
    free["now"] = 23 * MIB
    later = buffers.take(WINDOW_FRAMES, 8)
    buffers.give_back(encoding)
    last = buffers.take(WINDOW_FRAMES, 8)

    assert [buffer.device.type for buffer in (spare, encoding, later, last)] == ["cuda", "cuda", "cpu", "cpu"]
    assert [dict(record.inputs)["free"] for record in memory_records("encode windows")] == [23 * MIB]


@requires_gpu
def test_consecutive_jobs_hold_no_more_gpu_memory_than_the_first(ltx_model_fakes, monkeypatch, tmp_path):
    """cuBLAS keeps a workspace (32 MiB on an RTX 50) for every thread and stream it ran on until
    the process ends: passes on fresh threads and streams left more VRAM taken after every job of
    a session, and its later jobs kept fewer transformer blocks resident."""
    device = torch.device("cuda", 0)
    weights = torch.ones(64, 64, device=device)

    def on_gpu(result):
        torch.mm(weights, weights)
        return result

    monkeypatch.setattr(inference, "load_video_encoder", lambda path, device, encoder: lambda pixels: on_gpu(torch.zeros(1)))
    monkeypatch.setattr(inference, "decode_latent", lambda decoder, latent, free_bytes, generator, limit_cache: on_gpu(
        torch.zeros(1, 3, WINDOW_FRAMES, 2, 2, device=device)))
    monkeypatch.setattr(compose_pass, "composite_frame", lambda source, candidates, *, feather, projector: on_gpu(source))
    render = replace(_render(tmp_path), device=device, budget=vram_budget.free_vram_budget(device, 1 << 50))
    video = [(frame.to(device), pts) for frame, pts in _video(30, range(3, 28))]
    allocated = []
    for _job in range(3):
        restore.restore_spans(
            [ltx_spans.LtxSpan(_source(video), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 1),), _Writer)],
            render, work_dir=tmp_path, resume_dir=_new_dir(tmp_path),
            progress=_progress(30), cancel=threading.Event(),
            runtime=inference.ModelRuntime(FILES, device, threading.Event()),
        )
        torch.cuda.synchronize(device)
        allocated.append(torch.cuda.memory_allocated(device))
    assert allocated[2] == allocated[1] == allocated[0]


def test_encode_keeps_window_pixels_on_the_gpu_beyond_a_reserve(monkeypatch, memory_records):
    """Every byte beyond what the encoder's activations need may hold window pixels on the GPU; the reserve stays
    free, and the CPU holds none."""
    free = {"now": 0}
    monkeypatch.setattr(encode_pass, "read_gpu_memory", lambda device: gpu_reading(free["now"]))

    def held_with(reading):
        free["now"] = reading
        return encode_pass.encode_gpu_window_bytes(torch.device("cuda"))

    readings = range(0, 48 << 30, 333 * MIB + 1)
    held = [held_with(reading) for reading in readings]
    assert all(0 <= kept <= max(0, reading - ENCODE_GPU_RESERVE.bytes) for kept, reading in zip(held, readings))
    assert all(kept + ENCODE_GPU_RESERVE.bytes >= reading for kept, reading in zip(held, readings) if kept)
    assert held == sorted(held) and held[0] == 0 < held[-1]
    assert [(dict(record.inputs)["free"], record.outcome) for record in memory_records("encode windows on gpu")] == [
        (reading // MIB * MIB, kept // MIB * MIB) for reading, kept in zip(readings, held)
    ]
    assert encode_pass.encode_gpu_window_bytes(torch.device("cpu")) == 0


@requires_gpu
def test_worker_encoder_gets_host_pixels_of_a_gpu_window(tmp_path):
    sent = []

    class Runtime:
        def send(self, op, params, tensors):
            sent.append(tensors[0])
            return AnsweredReply([torch.zeros(1)])

    crop = CropFrame(crop_box=(0, 0, 8, 8), resize_hw=(8, 8), pad=(0, 0, 0, 0))
    store = resume_files.LatentStore(tmp_path, "reference")
    buffers = encode_pass._WindowBuffers(torch.device("cuda"), 1 << 30)
    encodes = encode_pass._WindowEncodes(inference.WorkerEncoder(Runtime()), None, buffers, torch.device("cuda"), NullProgressBar())
    plans = [track_plan((Window(0, 0, 0, 2, (crop,) * 2),))]
    segment = encode_pass._SegmentEncoder(plans, store, buffers, encodes, None, _own_lengths(plans[0].windows))
    try:
        for value in (5, 7):
            segment.frame(torch.full((3, 16, 16), value, dtype=torch.uint8, device="cuda"))
        encodes.finish()
    finally:
        encodes.close()
    expected = torch.tensor([5] + [7] * (WINDOW_FRAMES - 1), dtype=torch.uint8).view(1, 1, -1, 1, 1)
    assert sent[0].device.type == "cpu" and torch.equal(sent[0], expected.expand(1, 3, -1, 8, 8))


def _worker_reply(op, tensors, advance):
    """An LTX worker's answer to ``op``: an 8-step transformer, a latent per window and 2x2 px decodes."""
    if op == "load_transformer":
        return {"steps": 8, "resident": 40, "count": 48}, []
    if op == "encode":
        return {}, [torch.zeros(1)]
    if op == "denoise_chain":
        advance(8 * len(tensors))
        return {}, [torch.zeros(1) for _ in tensors]
    if op == "decode":
        return {}, [torch.zeros(WINDOW_FRAMES, 3, 2, 2, dtype=torch.uint8)]
    return {}, []


def test_encrypted_span_uses_worker_for_every_model_pass(ltx_model_fakes, monkeypatch, tmp_path):
    ops, encoded = [], []

    def forbidden(*_args):
        pytest.fail("licensed weights loaded in the parent")

    def request(self, op, params, tensors, advance=None):
        ops.append(op)
        if op == "encode":
            encoded.append((tensors[0].dtype, tuple(tensors[0].shape)))
        return _worker_reply(op, tensors, advance)

    monkeypatch.setattr(inference, "load_video_encoder", forbidden)
    monkeypatch.setattr(inference, "load_video_decoder", forbidden)
    monkeypatch.setattr(inference, "LtxTransformer", forbidden)
    monkeypatch.setattr(inference.ModelRuntime, "request", request)
    monkeypatch.setattr(inference.ModelRuntime, "send", answered_at_once(request))
    monkeypatch.setattr(encode_pass, "crop_to_canvas", lambda _frame, crop, _projector: torch.zeros(3, crop.canvas, crop.canvas, dtype=torch.uint8))
    files = LtxModelFiles(Path("t.enc"), Path("v.enc"), Path("d.enc"))
    render = replace(_render(tmp_path), files=files, window_hop=window_hop(17))
    writer = _Writer()
    restore.restore_spans(
        [ltx_spans.LtxSpan(_source(_video(12, range(2, 10))), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 5),), lambda: writer)],
        render, work_dir=tmp_path, resume_dir=_new_dir(tmp_path), progress=_progress(12), cancel=threading.Event(),
        runtime=_runtime(files),
    )
    assert writer.closed and len(writer.frames) == 12
    assert {pts for pts, marker in writer.frames if marker} == set(range(20, 100, 10))
    assert encoded == [(torch.uint8, (1, 3, 9, 512, 512))]
    assert {"encode", "denoise_chain", "decode"} <= set(ops)
    assert [op for op in ops if op.startswith(("load_", "unload_"))] == [
        f"{action}_{model}" for model in ("encoder", "transformer", "decoder") for action in ("load", "unload")
    ]


def test_encrypted_worker_starts_on_its_own_thread_while_the_scan_runs(ltx_model_fakes, monkeypatch, tmp_path):
    scanning, started = threading.Event(), threading.Event()
    requests = []
    scan = restore.scan_span

    def slow_scan(*args, **kwargs):
        scanning.set()
        assert started.wait(5), "the worker did not start during the scan"
        return scan(*args, **kwargs)

    def request(self, op, params, tensors, advance=None):
        requests.append((op, threading.current_thread() is threading.main_thread()))
        if op == "prepare_transformer":
            assert scanning.wait(5)
            started.set()
        return _worker_reply(op, tensors, advance)

    monkeypatch.setattr(restore, "scan_span", slow_scan)
    monkeypatch.setattr(inference.ModelRuntime, "request", request)
    monkeypatch.setattr(inference.ModelRuntime, "send", answered_at_once(request))
    monkeypatch.setattr(encode_pass, "crop_to_canvas", lambda _frame, crop, _projector: torch.zeros(3, crop.canvas, crop.canvas, dtype=torch.uint8))
    files = LtxModelFiles(Path("t.enc"), Path("v.enc"), Path("d.enc"))
    restore.restore_spans(
        [ltx_spans.LtxSpan(_source(_video(12, range(2, 10))), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 5),), _Writer)],
        replace(_render(tmp_path), files=files), work_dir=tmp_path, resume_dir=_new_dir(tmp_path),
        progress=_progress(12), cancel=threading.Event(), runtime=_runtime(files),
    )
    assert requests[0] == ("prepare_transformer", False)


def test_a_failed_scan_waits_for_the_worker_start_before_it_raises(ltx_model_fakes, monkeypatch, tmp_path):
    finished, scan_failed = [], threading.Event()

    def request(self, op, params, tensors, advance=None):
        assert scan_failed.wait(5)
        finished.append(op)
        return {}, []

    def failing_scan(*_args, **_kwargs):
        scan_failed.set()
        raise RuntimeError("synthetic scan failure")

    monkeypatch.setattr(restore, "scan_span", failing_scan)
    monkeypatch.setattr(inference.ModelRuntime, "request", request)
    files = LtxModelFiles(Path("t.enc"), Path("v.enc"), Path("d.enc"))
    runtime = inference.ModelRuntime(files, torch.device("cpu"), threading.Event())
    with pytest.raises(RuntimeError, match="synthetic scan failure"):
        restore.prepare_spans([ltx_spans.LtxSpan(_source(_video(12, range(2, 10))), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 5),), _Writer)],
                              replace(_render(tmp_path), files=files), tmp_path, progress=_progress(12),
                              cancel=threading.Event(), runtime=runtime)
    assert finished == ["prepare_transformer"]


def test_a_worker_that_fails_to_start_stops_the_scan(ltx_model_fakes, monkeypatch, tmp_path):
    started: list[Future] = []
    first_batch_scanned = threading.Event()

    class RecordingExecutor(ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            started.append(super().submit(*args, **kwargs))
            return started[-1]

    def request(self, op, params, tensors, advance=None):
        assert first_batch_scanned.wait(5)
        raise RuntimeError("LTX worker could not start")

    source = _source(_video(12, range(2, 10)))

    def frames():
        for index, batch in enumerate(source()):
            if index:
                first_batch_scanned.set()
                futures_wait(started, timeout=5)
            yield batch

    detector = _Detector()
    monkeypatch.setattr(restore, "ThreadPoolExecutor", RecordingExecutor)
    monkeypatch.setattr(inference.ModelRuntime, "request", request)
    files = LtxModelFiles(Path("t.enc"), Path("v.enc"), Path("d.enc"))
    runtime = inference.ModelRuntime(files, torch.device("cpu"), threading.Event())
    with pytest.raises(RuntimeError, match="LTX worker could not start"):
        restore.prepare_spans([ltx_spans.LtxSpan(frames, (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 5),), _Writer)],
                              replace(_render(tmp_path), files=files, detector=detector), tmp_path,
                              progress=_progress(12),
                              cancel=threading.Event(), runtime=runtime)
    assert detector.batches == [[0, 1, 2, 3]]


def test_a_short_video_without_a_speed_profile_runs_no_speed_test_and_leaves_no_profile(ltx_model_fakes, tmp_path):
    (tmp_path / "speed.json").unlink()
    reports = []
    writer = _Writer()
    restore.restore_spans(
        [ltx_spans.LtxSpan(_source(_video(12, range(2, 10))), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 7),), lambda: writer)],
        _render(tmp_path),
        work_dir=tmp_path, resume_dir=_new_dir(tmp_path),
        progress=_progress(12, report=lambda *args: reports.append(args)),
        cancel=threading.Event(), runtime=_runtime(),
    )
    assert _Transformer.seeds == [[7]]
    assert len(writer.frames) == 12
    assert "speed_test" not in {report[2].name for report in reports}
    assert not (tmp_path / "speed.json").exists()


def test_a_run_without_a_speed_profile_runs_a_speed_test_first(ltx_model_fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(restore, "SPEED_TEST_MIN_FRAMES", 0)
    (tmp_path / "speed.json").unlink()
    reports = []
    writer = _Writer()
    video = _video(12, range(2, 10))
    restore.restore_spans(
        [ltx_spans.LtxSpan(_source(video), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 7),), lambda: writer)],
        _render(tmp_path),
        work_dir=tmp_path, resume_dir=_new_dir(tmp_path),
        progress=_progress(12, report=lambda *args: reports.append(args)),
        cancel=threading.Event(), runtime=_runtime(),
    )
    assert _Transformer.seeds == [[0], [7]]
    assert len(writer.frames) == 12
    assert reports[0][:2] == (0.0, 0.0)
    assert (reports[0][2].name, reports[0][2].number, reports[0][2].count) == ("speed_test", 1, 1)
    assert [report[2].name for report in reports if report[2].name != "speed_test"] == ["encode", "denoise", "compose"]
    assert reports.index(next(r for r in reports if r[2].name == "encode")) > max(
        i for i, r in enumerate(reports) if r[2].name == "speed_test"
    )


def test_the_speed_test_folder_replaces_crashed_ones_and_is_removed_after(ltx_model_fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(restore, "SPEED_TEST_MIN_FRAMES", 0)
    (tmp_path / "speed.json").unlink()
    (tmp_path / ".ltx-crashed").mkdir()
    _run_spans(tmp_path, [ltx_spans.LtxSpan(_source(_video(12, range(2, 10))), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 7),), _Writer)])

    assert _Transformer.seeds == [[0], [7]]
    assert list(tmp_path.glob(".ltx-*")) == []


def _use_wall_clock_bars(monkeypatch):
    monkeypatch.setattr(
        ltx_progress.Progress, "bar",
        lambda self, stage, total, unit="frame", marks=None: REAL_BAR(self, stage, total, unit, ltx_progress._WallClockMark),
    )


def test_a_fresh_encode_pass_counts_frames_and_warms_up_after_its_first_batch(ltx_model_fakes, monkeypatch, tmp_path):
    _use_wall_clock_bars(monkeypatch)
    progress = _progress(12)
    restore.restore_spans(
        [ltx_spans.LtxSpan(_source(_video(12, range(2, 10))), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 7),), _Writer)],
        _render(tmp_path), work_dir=tmp_path, resume_dir=_new_dir(tmp_path), progress=progress, cancel=threading.Event(),
        runtime=_runtime(),
    )
    timing = progress.timings["encode"]
    assert (timing.units, timing.warm_frames) == (12, 8)


def test_skipping_reused_passes_keeps_the_profile_paced_fraction(monkeypatch):
    estimates = {"encode": (0.0, 100.0), "denoise": (0.0, 1000.0), "compose": (0.0, 100.0)}
    monkeypatch.setattr(restore.speed, "pass_estimates", lambda _rates, _work: dict(estimates))
    reports = []
    progress = _progress(100, report=lambda fraction, _left, _step: reports.append(fraction))
    progress.plan(speed.Work(100, 1.0, {512: 1}, 1.0))
    progress.skip("scan", "encode")
    progress.begin("denoise")
    assert reports[-1] < 0.01


def test_a_run_with_a_speed_profile_skips_the_speed_test(ltx_model_fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(restore, "SPEED_TEST_MIN_FRAMES", 0)
    render = _render(tmp_path)
    speed.save_rates(render.speed_profile, render.speed_key, _RATES)
    _run_spans(
        tmp_path,
        [ltx_spans.LtxSpan(_source(_video(12, range(2, 10))), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 7),), _Writer)],
    )
    assert _Transformer.seeds == [[7]]


def _resume_spans(tmp_path, spans):
    restore.restore_spans(
        spans, _render(tmp_path), work_dir=tmp_path, resume_dir=tmp_path / "saved",
        progress=_progress(50), cancel=threading.Event(), runtime=_runtime(),
    )


def _two_tracks():
    video = _video(50, range(0))
    for index in [*range(2, 10), *range(30, 38)]:
        video[index][0][0, 0, 0] = 1
    return [ltx_spans.LtxSpan(_source(video), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 7),), _Writer)]


@pytest.mark.parametrize(
    "seek",
    [
        "exact", "late", "failed", "short read", "duplicate pts", "double rate", "older plan",
        "one keyframe", "keyframe every 50 frames",
    ],
)
def test_whole_video_encode_skips_gaps_and_keeps_the_scanned_frames(ltx_model_fakes, monkeypatch, tmp_path, seek):
    from jasna.media import container_utils, video_decoder
    from jasna.media.frames import video_frames

    _, bars = ltx_model_fakes
    video = _video(200, [*range(40, 48), *range(150, 158)])
    pts = [700 + 10 * i + i // 3 for i in range(len(video))]
    if seek == "duplicate pts":
        pts[40] = pts[39]
    video = [(frame, p) for (frame, _), p in zip(video, pts)]
    metadata = video_metadata(
        num_frames=len(video), fps=2, start_pts=700, time_base=Fraction(1, 20), field_rate=seek == "double rate"
    )
    decoded = []

    class Reader:
        start_pts = metadata.start_pts

        def frames(self, seconds):
            first = 0
            if seconds is not None:
                if seek == "failed":
                    raise video_decoder.VideoDecodeError("cannot seek")
                target = self.start_pts + round(seconds / metadata.time_base)
                first = next(i for i, p in enumerate(pts) if p >= target) + (seek == "late")
            for batch, times in _source(video, first, batch=3)():
                decoded.extend(times)
                yield batch, times
                if seconds is not None and seek == "short read":
                    return

    keyframes = {"one keyframe": [0], "keyframe every 50 frames": range(0, len(pts), 50)}.get(seek, range(len(pts)))

    def keyframe_pts_before(path, target):
        return max(pts[k] for k in keyframes if pts[k] <= target)

    monkeypatch.setattr(video_decoder, "VideoReader", lambda *a, **kw: nullcontext(Reader()))
    monkeypatch.setattr(container_utils, "keyframe_pts_before", keyframe_pts_before)
    monkeypatch.setattr(encode_pass, "crop_to_canvas", lambda frame, *_: frame[1:2, :1, :1])
    monkeypatch.setattr(encode_pass, "vae_pixels", lambda pixels, device: pixels[0, :, 0, 0].clone())
    monkeypatch.setattr(inference, "load_video_encoder", lambda *args: lambda pixels: pixels)
    frames = video_frames(
        tmp_path / "input.mp4", metadata, batch_size=3, device=torch.device("cpu"), frame_stride=1,
        decode_backend="auto", deinterlace="off", seek_ts=None, cut=None,
    )
    span = ltx_spans.LtxSpan(frames, (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 7),), _Writer)

    def prepare():
        return restore.prepare_spans(
            [span], _render(tmp_path), tmp_path, progress=_progress(len(video)), cancel=threading.Event(), runtime=_runtime()
        )[0]

    if seek == "older plan":
        # A scan made before the plan stored timestamps.
        restore._scan_spans(
            [replace(span, frames=_source(video))], _render(tmp_path), tmp_path,
            progress=_progress(len(video)), cancel=threading.Event(), worker_ready=None,
        )
    saved = prepare().references[0]
    assert decoded[: len(video)] == pts
    assert bars[-1].n == len(video)
    assert saved.get(0).flatten()[:8].tolist() == list(range(40, 48))
    assert saved.get(1).flatten()[:8].tolist() == list(range(150, 158))
    if seek == "exact":
        assert not set(decoded[len(video) :]).intersection(pts[60:140])
        assert len(decoded) - len(video) < 30
        decoded.clear()
        saved.delete(1)
        assert prepare().references[0].get(1).flatten()[:8].tolist() == list(range(150, 158))
        assert len(decoded) < 15
        assert bars[-1].n == len(video)
    elif seek == "older plan":
        assert decoded == pts
    elif seek == "one keyframe":
        encoded = decoded[len(video) :]
        assert encoded == pts[: len(encoded)]
    elif seek == "keyframe every 50 frames":
        encoded = decoded[len(video) :]
        assert encoded[:48] == pts[:48]
        assert not set(encoded).intersection(pts[60:140])
    elif seek in ("double rate", "duplicate pts"):
        assert decoded == pts * 2


@pytest.mark.parametrize(
    ("keyframes", "upcoming", "expected"),
    [
        ([0, 50], 60, 60),
        ([0, 20], 60, 20),
        ([0], 60, 20),
        ([0, 50], 30, 20),
        ([0, 50], 20, 20),
    ],
    ids=["keyframe ahead", "keyframe at the current frame", "keyframe behind", "short gap", "no gap"],
)
def test_a_gap_is_skipped_only_when_its_seek_starts_past_the_current_frame(keyframes, upcoming, expected):
    pts = np.arange(100) * 10

    def keyframe_before(target):
        return max(pts[k] for k in keyframes if pts[k] <= target)

    assert encode_pass.gap_seek_frame(pts, 20, upcoming, 200, keyframe_before) == expected


def test_a_video_with_one_keyframe_reads_through_every_gap():
    pts = np.arange(1000) * 10
    frames = [encode_pass.gap_seek_frame(pts, current, current + 300, 200, lambda target: 0) for current in (0, 400, 650)]
    assert frames == [0, 400, 650]


def _tracks_of(window_counts, *, canvas: int = 4, hops=None) -> list:
    """One plan per count, with that many windows on ``canvas``; window indices run on."""
    crop = CropFrame((0, 0, canvas, canvas), (canvas, canvas), (0, 0, 0, 0))
    plans, index = [], 0
    for track, count in enumerate(window_counts):
        windows = [Window(index + offset, track, 3 * offset, 13, (crop,) * 13) for offset in range(count)]
        index += count
        plans.append(replace(track_plan(windows, window_hop=hops[track] if hops else 3), track_id=track))
    return plans


def test_consecutive_tracks_are_denoised_together_up_to_the_batch_size(monkeypatch):
    monkeypatch.setattr(restore, "DENOISE_BATCH_WINDOWS", 4)
    plans = _tracks_of([1, 2, 1, 1, 6, 1])
    assert [[p.track_id for p in batch] for batch in restore.track_batches(plans)] == [[0, 1, 2], [3], [4], [5]]


def test_a_batch_holds_one_canvas_and_one_window_hop():
    small, large, other_hop = _tracks_of([1, 1]), _tracks_of([1], canvas=8), _tracks_of([1], hops=[5])
    batches = restore.track_batches([*small, *large, *other_hop, *small])
    assert [len(batch) for batch in batches] == [2, 1, 1, 2]


def test_a_batch_denoises_every_window_in_one_call_with_each_track_starting_a_chain(tmp_path):
    plans = _tracks_of([1, 3, 2])
    references = _window_latents(tmp_path, 6)
    calls = []

    class Transformer:
        def denoise_chain(self, references, seeds, window_hop, advance, chain_starts):
            calls.append(([float(r) for r in references], list(seeds), window_hop, set(chain_starts)))
            return list(references)

    latents = restore.denoise_tracks(plans, Transformer(), references, seed=9, advance=lambda _n: None)
    assert calls == [([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [9] * 6, 3, {0, 1, 4})]
    assert [float(latent) for latent in latents] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def _record_latent_writes(monkeypatch, kind: str, fail_at: int | None = None) -> list[int]:
    """Window indices of the ``kind`` ("reference" or "final") latents saved from now on; the
    ``fail_at``-th save raises instead."""
    written = []

    def recording(path, mode):
        if path.name.endswith(f".{kind}.pt"):
            written.append(int(path.name.split(".")[0]))
            if len(written) == fail_at:
                raise RuntimeError(f"{kind} write interrupted")
        return atomic_write(path, mode)

    monkeypatch.setattr(resume_files, "atomic_write", recording)
    return written


def test_resume_reuses_plans_and_encoded_windows_after_encode_failure(ltx_model_fakes, monkeypatch, tmp_path):
    spans = _two_tracks()
    monkeypatch.setattr(restore, "DENOISE_BATCH_WINDOWS", 1)
    _record_latent_writes(monkeypatch, "reference", fail_at=2)
    with pytest.raises(RuntimeError, match="reference write interrupted"):
        _resume_spans(tmp_path, spans)
    monkeypatch.setattr(restore, "scan_span", lambda *_a, **_k: pytest.fail("scan repeated"))
    encoded = _record_latent_writes(monkeypatch, "reference")
    _resume_spans(tmp_path, spans)
    assert encoded == [1]
    assert _Transformer.seeds == [[7], [7]]


def test_resume_skips_finished_tracks_and_does_not_load_encoder(ltx_model_fakes, monkeypatch, tmp_path):
    spans = _two_tracks()
    _first_track_saved(monkeypatch, lambda: _resume_spans(tmp_path, spans))
    assert _Transformer.seeds == [[7]]
    monkeypatch.setattr(inference, "load_video_encoder", lambda *_a: pytest.fail("encoder loaded again"))
    monkeypatch.setattr(restore, "scan_span", lambda *_a, **_k: pytest.fail("scan repeated"))
    _Transformer.seeds.clear()
    _resume_spans(tmp_path, spans)
    assert _Transformer.seeds == [[7]]


LICENSED_FILES = LtxModelFiles(Path("t.enc"), Path("v.enc"), Path("d.enc"))
TWO_TRACKS_RESTORED = set(range(20, 100, 10)) | set(range(300, 380, 10))


def _resume_licensed(monkeypatch, tmp_path, spans, worker: FakeSavingLtxWorker) -> None:
    """``_resume_spans`` with the licensed model files, whose passes ``worker`` runs."""

    def request(runtime, op, params, tensors, advance=None):
        return worker.request(op, params, tensors, advance)

    monkeypatch.setattr(inference.ModelRuntime, "request", request)
    monkeypatch.setattr(inference.ModelRuntime, "send", answered_at_once(request))
    monkeypatch.setattr(encode_pass, "crop_to_canvas", lambda _frame, crop, _projector: torch.zeros(3, crop.canvas, crop.canvas, dtype=torch.uint8))
    restore.restore_spans(
        spans, replace(_render(tmp_path), files=LICENSED_FILES), work_dir=tmp_path, resume_dir=tmp_path / "saved",
        progress=_progress(50), cancel=threading.Event(), runtime=_runtime(LICENSED_FILES),
    )


def _first_track_saved(monkeypatch, run) -> None:
    """``run`` stops after the first of ``_two_tracks`` is denoised and saved."""
    monkeypatch.setattr(restore, "DENOISE_BATCH_WINDOWS", 1)
    denoise = restore.denoise_tracks

    def interrupted(plans, *args, **kwargs):
        if plans[0].track_id == 1:
            raise RuntimeError("denoise interrupted")
        return denoise(plans, *args, **kwargs)

    monkeypatch.setattr(restore, "denoise_tracks", interrupted)
    with pytest.raises(RuntimeError, match="denoise interrupted"):
        run()
    monkeypatch.setattr(restore, "denoise_tracks", denoise)


def test_licensed_resume_checks_short_tracks_together_and_repairs_only_the_bad_one(
    ltx_model_fakes, monkeypatch, tmp_path, caplog
):
    spans = _two_tracks()
    _resume_licensed(monkeypatch, tmp_path, spans, FakeSavingLtxWorker(1))
    (finals,) = resume_files.span_stores(spans[0], tmp_path / "saved", "final")
    finals.put(0, torch.tensor([2], dtype=torch.uint8))
    worker, writer = FakeSavingLtxWorker(1), _Writer()
    with caplog.at_level("INFO"):
        _resume_licensed(monkeypatch, tmp_path, [replace(spans[0], open_writer=lambda: writer)], worker)
    assert worker.requests.count("saved_windows") == 1
    assert worker.denoised == [1]
    assert {pts for pts, marker in writer.frames if marker} == TWO_TRACKS_RESTORED
    assert "2/2 saved windows" in caplog.text


def test_cancelling_a_saved_window_check_keeps_the_tracks_for_the_next_resume(tmp_path):
    cancel = threading.Event()
    plans = _tracks_of([1, 33])
    store = resume_files.LatentStore(tmp_path, "final")
    for plan in plans:
        for window in plan.windows:
            store.put(window.index, torch.zeros(1, dtype=torch.uint8))
        store.commit_track(plan)
    prepared = restore.PreparedSpan(_two_tracks()[0], (plans,), (resume_files.LatentStore(tmp_path, "reference"),))

    def stop_after_first_batch(_fraction, _eta, stage):
        if 0 < stage.fraction < 1:
            cancel.set()

    with pytest.raises(inference.Cancelled):
        restore._forget_unreadable_saves(
            [prepared], [(store,)], _runtime(), None, progress=_progress(50, stop_after_first_batch), cancel=cancel,
        )
    assert all(store.has_track(plan) for plan in plans)


def test_a_licensed_resume_reads_the_windows_its_worker_saved_and_denoises_only_the_rest(
    ltx_model_fakes, monkeypatch, tmp_path
):
    spans = _two_tracks()
    _first_track_saved(monkeypatch, lambda: _resume_licensed(monkeypatch, tmp_path, spans, FakeSavingLtxWorker(1)))
    first, _ = resume_files.saved_plans(spans[0], tmp_path / "saved").plans[0]
    (finals,) = resume_files.span_stores(spans[0], tmp_path / "saved", "final")
    assert finals.get(first.windows[0].index).dtype == torch.uint8
    worker, writer = FakeSavingLtxWorker(1), _Writer()
    _resume_licensed(monkeypatch, tmp_path, [replace(span, open_writer=lambda: writer) for span in spans], worker)
    assert worker.denoised == [1] and "encode" not in worker.requests
    assert [pts for pts, _ in writer.frames] == list(range(0, 500, 10))
    assert {pts for pts, marker in writer.frames if marker} == TWO_TRACKS_RESTORED


def test_a_licensed_resume_denoises_a_saved_track_its_worker_cannot_read_again_without_a_warning(
    ltx_model_fakes, monkeypatch, tmp_path, caplog
):
    spans = _two_tracks()
    _first_track_saved(monkeypatch, lambda: _resume_licensed(monkeypatch, tmp_path, spans, FakeSavingLtxWorker(1)))
    worker, writer = FakeSavingLtxWorker(2), _Writer()
    with caplog.at_level("WARNING"):
        _resume_licensed(monkeypatch, tmp_path, [replace(span, open_writer=lambda: writer) for span in spans], worker)
    assert worker.denoised == [1, 1] and "encode" in worker.requests
    assert [pts for pts, _ in writer.frames] == list(range(0, 500, 10))
    assert {pts for pts, marker in writer.frames if marker} == TWO_TRACKS_RESTORED
    assert _ltx_log(caplog) == []


def test_a_licensed_resume_denoises_windows_an_older_version_saved_in_the_clear_again(
    ltx_model_fakes, monkeypatch, tmp_path
):
    spans = _two_tracks()
    _first_track_saved(monkeypatch, lambda: _resume_spans(tmp_path, spans))
    worker, writer = FakeSavingLtxWorker(1), _Writer()
    _resume_licensed(monkeypatch, tmp_path, [replace(span, open_writer=lambda: writer) for span in spans], worker)
    assert worker.denoised == [1, 1]
    assert {pts for pts, marker in writer.frames if marker} == TWO_TRACKS_RESTORED


def test_a_local_resume_denoises_windows_a_licensed_worker_saved_again(ltx_model_fakes, monkeypatch, tmp_path):
    spans = _two_tracks()
    crop_to_canvas = encode_pass.crop_to_canvas
    _first_track_saved(monkeypatch, lambda: _resume_licensed(monkeypatch, tmp_path, spans, FakeSavingLtxWorker(1)))
    monkeypatch.setattr(encode_pass, "crop_to_canvas", crop_to_canvas)
    _Transformer.seeds.clear()
    writer = _Writer()
    _resume_spans(tmp_path, [replace(span, open_writer=lambda: writer) for span in spans])
    assert _Transformer.seeds == [[7], [7]]
    assert {pts for pts, marker in writer.frames if marker} == TWO_TRACKS_RESTORED


def _broken_second_track(value: float, loads: int | None = None):
    """A transformer whose second track (every denoise after the job's first) comes out as ``value`` on its
    first ``loads`` loads (all if None)."""
    loaded = []

    class BrokenSecondTrack(_Transformer):
        def __init__(self, *args):
            super().__init__(*args)
            loaded.append(self)
            self.broken = loads is None or len(loaded) <= loads

        def denoise_chain(self, references, seeds, window_hop, advance, chain_starts=(0,)):
            latents = super().denoise_chain(references, seeds, window_hop, advance, chain_starts)
            return [torch.full((1,), value)] if self.broken and len(_Transformer.seeds) > 1 else latents

    return BrokenSecondTrack


def _ltx_log(caplog) -> list[tuple[str, str]]:
    return [(r.name, r.levelname) for r in caplog.records if r.name in (restore.logger.name, inference.logger.name)]


@pytest.mark.parametrize("broken_value", [float("nan"), float("inf")])
def test_a_track_with_non_finite_latents_after_a_restart_stops_the_run_unsaved_and_resume_denoises_it(
    ltx_model_fakes, monkeypatch, tmp_path, caplog, broken_value
):
    spans = _two_tracks()
    monkeypatch.setattr(restore, "DENOISE_BATCH_WINDOWS", 1)
    monkeypatch.setattr(inference, "LtxTransformer", _broken_second_track(broken_value))
    with caplog.at_level("WARNING"), pytest.raises(inference.BrokenResultError, match="broken result"):
        _resume_spans(tmp_path, spans)
    assert _Transformer.seeds == [[7], [7], [7]]
    first, second = resume_files.saved_plans(spans[0], tmp_path / "saved").plans[0]
    (finals,) = resume_files.span_stores(spans[0], tmp_path / "saved", "final")
    assert finals.has_track(first)
    assert not finals.has_track(second)
    assert not any(finals.has(window.index) for window in second.windows)
    assert _ltx_log(caplog) == [
        (restore.logger.name, "ERROR"), (inference.logger.name, "WARNING"), (restore.logger.name, "ERROR")
    ]

    monkeypatch.setattr(inference, "LtxTransformer", _Transformer)
    _Transformer.seeds.clear()
    writer = _Writer()
    _resume_spans(tmp_path, [replace(span, open_writer=lambda: writer) for span in spans])
    assert _Transformer.seeds == [[7]]
    assert [pts for pts, _ in writer.frames] == list(range(0, 500, 10))


def test_a_broken_track_is_denoised_again_with_a_fresh_transformer_and_the_run_finishes(
    ltx_model_fakes, monkeypatch, tmp_path, caplog
):
    spans = _two_tracks()
    monkeypatch.setattr(restore, "DENOISE_BATCH_WINDOWS", 1)
    monkeypatch.setattr(inference, "LtxTransformer", _broken_second_track(float("nan"), loads=1))
    writer = _Writer()
    with caplog.at_level("WARNING"):
        _resume_spans(tmp_path, [replace(span, open_writer=lambda: writer) for span in spans])
    assert _Transformer.seeds == [[7], [7], [7]]
    assert [pts for pts, _ in writer.frames] == list(range(0, 500, 10))
    assert _ltx_log(caplog) == [(restore.logger.name, "ERROR"), (inference.logger.name, "WARNING")]


def test_a_license_refusal_while_denoising_stops_the_run_with_the_first_track_saved(
    ltx_model_fakes, monkeypatch, tmp_path
):
    """Only a model load gets a fresh worker for a license refusal; denoising restarts only for a broken result."""
    spans = _two_tracks()
    monkeypatch.setattr(restore, "DENOISE_BATCH_WINDOWS", 1)
    loaded = []
    refusal = f"LTX inference failed in the protected worker: {inference.LICENSE_CHECK_FAILED} (ref R)"

    class RefusingSecondTrack(_Transformer):
        def __init__(self, *args):
            super().__init__(*args)
            loaded.append(self)

        def denoise_chain(self, references, seeds, window_hop, advance, chain_starts=(0,)):
            if _Transformer.seeds:
                raise RuntimeError(refusal)
            return super().denoise_chain(references, seeds, window_hop, advance, chain_starts)

    monkeypatch.setattr(inference, "LtxTransformer", RefusingSecondTrack)
    with pytest.raises(RuntimeError) as refused:
        _resume_spans(tmp_path, spans)
    assert str(refused.value) == refusal
    assert len(loaded) == 1 and _Transformer.seeds == [[7]]
    first, second = resume_files.saved_plans(spans[0], tmp_path / "saved").plans[0]
    (finals,) = resume_files.span_stores(spans[0], tmp_path / "saved", "final")
    assert finals.has_track(first) and not finals.has_track(second)


@pytest.mark.parametrize("pixel", [float("nan"), float("inf"), -float("inf")])
def test_invalid_decoded_pixels_stop_compose_and_keep_denoised_windows(ltx_model_fakes, monkeypatch, tmp_path, pixel):
    spans = _two_tracks()
    pixels = torch.zeros(1, 3, WINDOW_FRAMES, 2, 2, dtype=torch.bfloat16)
    pixels[0, 1, 0, 0, 0] = pixel
    with monkeypatch.context() as broken:
        broken.setattr(inference, "load_video_decoder", lambda *_args: torch.nn.Identity())
        broken.setattr(inference, "decode_latent", lambda *args, **kwargs: pixels)
        with pytest.raises(RuntimeError, match="LTX decoder produced non-finite pixels"):
            _resume_spans(tmp_path, spans)

    plans = resume_files.saved_plans(spans[0], tmp_path / "saved").plans[0]
    (finals,) = resume_files.span_stores(spans[0], tmp_path / "saved", "final")
    assert len(plans) == 2 and all(finals.has_track(plan) for plan in plans)
    writer = _Writer()
    _resume_spans(tmp_path, [replace(span, open_writer=lambda: writer) for span in spans])
    assert [pts for pts, _ in writer.frames] == list(range(0, 500, 10))


@pytest.mark.parametrize("failure", [RuntimeError, MemoryError])
def test_resume_after_compose_failure_loads_only_decoder(ltx_model_fakes, monkeypatch, tmp_path, caplog, failure):
    spans = _two_tracks()
    compose = restore.compose_spans
    monkeypatch.setattr(restore, "compose_spans", lambda *_a, **_k: (_ for _ in ()).throw(failure("compose failed")))
    with pytest.raises(failure, match="compose failed"):
        _resume_spans(tmp_path, spans)
    assert ("MiB RAM available" in caplog.text) == (failure is MemoryError)
    monkeypatch.setattr(restore, "compose_spans", compose)
    monkeypatch.setattr(inference, "load_video_encoder", lambda *_a: pytest.fail("encoder loaded again"))
    monkeypatch.setattr(inference, "LtxTransformer", lambda *_a: pytest.fail("transformer loaded again"))
    writer = _Writer()
    _resume_spans(tmp_path, [replace(span, open_writer=lambda: writer) for span in spans])
    assert [pts for pts, _ in writer.frames] == list(range(0, 500, 10))
    assert {pts for pts, marker in writer.frames if marker} == set(range(20, 100, 10)) | set(range(300, 380, 10))


def test_incomplete_track_keeps_all_references_until_finals_are_committed(ltx_model_fakes, monkeypatch, tmp_path):
    spans = [ltx_spans.LtxSpan(_source(_video(180, range(2, 178))), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 7),), _Writer)]
    _record_latent_writes(monkeypatch, "final", fail_at=2)
    with pytest.raises(RuntimeError, match="final write interrupted"):
        _resume_spans(tmp_path, spans)
    assert len(list((tmp_path / "saved").glob("*.reference.pt"))) == 2
    assert not list((tmp_path / "saved").glob("*.done"))
    monkeypatch.setattr(resume_files, "atomic_write", atomic_write)
    monkeypatch.setattr(inference, "load_video_encoder", lambda *_a: pytest.fail("references were lost"))
    _Transformer.seeds.clear()
    _resume_spans(tmp_path, spans)
    assert _Transformer.seeds == [[7, 7]]


def test_resuming_only_the_remaining_span_uses_its_original_latents(ltx_model_fakes, monkeypatch, tmp_path):
    video = _video(50, range(2, 48))
    first = ltx_spans.LtxSpan(_source(video[:20]), (ltx_spans.LtxSegment(20, 180, 7),), _Writer)

    class FailedWriter(_Writer):
        def write(self, frame, pts):
            raise RuntimeError("second span interrupted")

    second = ltx_spans.LtxSpan(_source(video, 20), (ltx_spans.LtxSegment(220, 480, 9),), FailedWriter)
    with pytest.raises(RuntimeError, match="second span interrupted"):
        _resume_spans(tmp_path, [first, second])
    monkeypatch.setattr(restore, "scan_span", lambda *_a, **_k: pytest.fail("span rescanned"))
    monkeypatch.setattr(inference, "load_video_encoder", lambda *_a: pytest.fail("span reencoded"))
    monkeypatch.setattr(inference, "LtxTransformer", lambda *_a: pytest.fail("span denoised again"))
    writer = _Writer()
    _resume_spans(tmp_path, [replace(second, open_writer=lambda: writer)])
    assert [pts for pts, _ in writer.frames] == list(range(200, 500, 10))
    assert {pts for pts, marker in writer.frames if marker} == set(range(220, 480, 10))


def test_resume_encodes_only_the_span_whose_encode_was_interrupted(ltx_model_fakes, monkeypatch, tmp_path):
    video = _video(50, range(2, 48))
    spans = [
        ltx_spans.LtxSpan(_source(video[:20]), (ltx_spans.LtxSegment(20, 180, 7),), _Writer),
        ltx_spans.LtxSpan(_source(video, 20), (ltx_spans.LtxSegment(220, 480, 9),), _Writer),
    ]
    _record_latent_writes(monkeypatch, "reference", fail_at=2)
    with pytest.raises(RuntimeError, match="reference write interrupted"):
        _resume_spans(tmp_path, spans)
    encoded = _record_latent_writes(monkeypatch, "reference")
    _resume_spans(tmp_path, spans)
    assert len(encoded) == 1
    assert _Transformer.seeds == [[7], [9]]


@pytest.mark.parametrize(("frame_h", "frame_w"), [(720, 1280), (1080, 1920), (2160, 3840)])
def test_the_speed_test_mosaics_plan_two_windows_on_each_canvas(frame_h, frame_w):
    detections = restore._SpeedTestMosaics()(torch.zeros(1, 3, 8, 8), target_hw=(frame_h, frame_w))
    regions = restore.regions_per_frame(detections, frame_h, frame_w) * ltx_progress.SPEED_TEST_FRAMES
    plans = plan_video(
        regions, set(), frame_w=frame_w, frame_h=frame_h, stereo=None, large_canvas=True, window_hop=WINDOW_HOP,
        max_gap=MAX_GAP, min_duration=0, basicvsrpp_below=None,
    )
    assert sorted(w.canvas for plan in plans for w in plan.windows) == [512, 512, 768, 768]


@pytest.mark.parametrize("permanent", [False, True])
def test_denoise_oom_reloads_once_with_less_memory_and_only_redoes_the_unsaved_track(
    ltx_model_fakes, monkeypatch, tmp_path, permanent
):
    class TightGpu(_Transformer):
        def __init__(self, *args, low_memory=False):
            super().__init__(*args)
            self.tight = not low_memory or permanent

        def denoise_chain(self, *args, **kwargs):
            result = super().denoise_chain(*args, **kwargs)
            if self.tight and len(self.seeds) > 1:
                raise torch.OutOfMemoryError("denoise")
            return result

    monkeypatch.setattr(restore, "DENOISE_BATCH_WINDOWS", 1)
    monkeypatch.setattr(inference, "LtxTransformer", TightGpu)
    writer = _Writer()
    spans = [replace(span, open_writer=lambda: writer) for span in _two_tracks()]
    if permanent:
        with pytest.raises(torch.OutOfMemoryError, match="denoise"):
            _resume_spans(tmp_path, spans)
        assert not writer.frames
    else:
        _resume_spans(tmp_path, spans)
        assert [pts for pts, _ in writer.frames] == list(range(0, 500, 10))
    assert _Transformer.seeds == [[7], [7], [7]]


@pytest.mark.parametrize("detected", [range(0), range(2, 7)])
def test_run_reaches_completion_without_a_transformer(ltx_model_fakes, monkeypatch, tmp_path, detected):
    _use_wall_clock_bars(monkeypatch)
    fractions = []
    video = _video(10, detected)
    _restore_video(
        tmp_path, _source(video), _Writer, seed=3,
        progress=_progress(10, report=lambda fraction, *_: fractions.append(fraction)),
        routing=restore.BasicvsrppRouting(0.5, lambda crops: crops, lambda: None),
    )
    assert fractions == sorted(fractions)
    assert fractions[-1] == pytest.approx(1.0)


@pytest.mark.parametrize("overlap", [17, 25, 33, 41, 49])
def test_partial_profile_is_recalibrated_with_two_full_windows_across_short_spans(
    ltx_model_fakes, monkeypatch, tmp_path, overlap
):
    monkeypatch.setattr(restore, "SPEED_TEST_MIN_FRAMES", 1)
    monkeypatch.setattr(restore, "_SpeedTestMosaics", lambda: lambda batch, target_hw: torch.ones_like(batch))
    first, second = _video(20, range(0)), _video(200, range(0))
    spans = [
        ltx_spans.LtxSpan(_source(video), (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 7),), _Writer)
        for video in (first, second)
    ]
    calibrated = []
    lengths = restore.encoded_frames

    def observe(plans, *args, **kwargs):
        calibrated.extend([w.frames for w in p.windows] for p in plans)
        return lengths(plans, *args, **kwargs)

    monkeypatch.setattr(restore, "encoded_frames", observe)
    restore.restore_spans(
        spans, replace(_render(tmp_path), window_hop=WINDOW_FRAMES - overlap),
        work_dir=tmp_path, resume_dir=_new_dir(tmp_path), progress=_progress(220),
        cancel=threading.Event(), runtime=_runtime(),
    )
    assert calibrated and all(lengths == [121, 121] for lengths in calibrated)


@requires_gpu
def test_spans_reuse_compose_streams_to_share_cached_allocations(tmp_path, monkeypatch):
    device = torch.device("cuda:0")
    decode_streams, frame_streams = set(), set()
    crop = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))
    plan = track_plan([Window(0, 0, 0, 6, (crop,) * 6)])

    def frames():
        yield torch.zeros(6, 3, 4, 4, dtype=torch.uint8, device=device), list(range(6))

    def decode(*args, **kwargs):
        decode_streams.add(torch.cuda.current_stream())
        return next(frames())[0]

    def composite(source, *args, **kwargs):
        frame_streams.add(torch.cuda.current_stream())
        return source

    monkeypatch.setattr(compose_pass, "_decode_window", decode)
    monkeypatch.setattr(compose_pass, "composite_frame", composite)
    span = ltx_spans.LtxSpan(frames, (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 7),), _Writer)
    stores = (_window_latents(tmp_path, 1),)
    prepared = restore.PreparedSpan(span, ([plan],), stores)
    restore.compose_spans(
        [prepared] * 3, [stores] * 3, None, replace(_render(tmp_path), device=device),
        progress=_progress(18), cancel=threading.Event(),
    )
    assert len(frame_streams) == len(decode_streams) == 1
    assert frame_streams.isdisjoint(decode_streams)


def test_saved_latents_are_released_before_denoising_the_next_batch(ltx_model_fakes, monkeypatch, tmp_path):
    held = []

    class ObserveBatches(_Transformer):
        def denoise_chain(self, *args, **kwargs):
            assert not any(ref() is not None for ref in held)
            results = super().denoise_chain(*args, **kwargs)
            held.extend(weakref.ref(value) for value in results)
            return results

    monkeypatch.setattr(restore, "DENOISE_BATCH_WINDOWS", 1)
    monkeypatch.setattr(inference, "LtxTransformer", ObserveBatches)
    _resume_spans(tmp_path, _two_tracks())
    assert len(held) == 2


def test_encode_does_not_keep_spare_host_buffers_for_every_window_length():
    buffers = encode_pass._WindowBuffers(torch.device("cpu"), 0)
    held = []
    for frames in range(9, WINDOW_FRAMES + 1, 8):
        pixels = buffers.take(frames, 16)
        held.append(weakref.ref(pixels))
        buffers.give_back(pixels)
    assert sum(ref().nbytes for ref in held if ref() is not None) <= encode_pass.ENCODE_AHEAD * pixels.nbytes


def test_a_failed_store_stops_a_long_encode_before_all_windows_queue(tmp_path):
    count = 40
    encoded = []

    def encode(pixels):
        encoded.append(True)
        return pixels

    store = resume_files.LatentStore(tmp_path / "missing", "reference")
    buffers = encode_pass._WindowBuffers(torch.device("cpu"), 0)
    encodes = encode_pass._WindowEncodes(encode, None, buffers, torch.device("cpu"), NullProgressBar())
    try:
        with pytest.raises(FileNotFoundError):
            for window in _tracks_of([count])[0].windows:
                encodes.submit(store, window, buffers.take(window.frames, window.canvas), basicvsrpp=False)
            encodes.finish()
    finally:
        encodes.close()
    assert 0 < len(encoded) < count


def test_encode_can_continue_in_ram_when_the_gpu_refuses_another_window(monkeypatch):
    empty = torch.empty

    def refuse_device(*args, **kwargs):
        if kwargs.get("device") == torch.device("cuda:0"):
            raise torch.OutOfMemoryError("window pixels")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", refuse_device)
    monkeypatch.setattr(encode_pass, "read_gpu_memory", lambda device: gpu_reading(12 * GIB))
    buffers = encode_pass._WindowBuffers(torch.device("cuda:0"), 512 << 20)
    pixels = buffers.take(121, 8)
    assert pixels.device.type == "cpu"
    buffers.give_back(pixels)
    assert buffers.take(121, 8) is pixels


@requires_gpu
def test_spans_share_the_encoder_stream_and_thread(ltx_model_fakes, monkeypatch, tmp_path):
    video = _video(30, range(3, 28))
    spans = [
        ltx_spans.LtxSpan(_source(video[:15]), (ltx_spans.LtxSegment(50, 150, seed=1),), _Writer),
        ltx_spans.LtxSpan(_source(video, 15), (ltx_spans.LtxSegment(200, 260, seed=1),), _Writer),
    ]
    encodes = []

    def encoder(pixels):
        encodes.append((torch.cuda.current_stream(), threading.current_thread()))
        return torch.zeros(1)

    monkeypatch.setattr(inference, "load_video_encoder", lambda *args: encoder)
    restore.prepare_spans(
        spans, replace(_render(tmp_path), device=torch.device("cuda:0")), tmp_path,
        progress=_progress(30), cancel=threading.Event(), runtime=_runtime(),
    )
    assert len(encodes) == 2
    assert encodes[0] == encodes[1]
