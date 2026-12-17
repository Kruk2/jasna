# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import json
import logging
import threading
from contextlib import contextmanager
from fractions import Fraction
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from conftest import requires_nvidia
from factories import FakeLtxTransformer, MarkedFrameDetector, block_file_opens, make_pipeline, video_metadata, write_scene_source
from jasna.accelerator import AcceleratorVendor
from jasna.job_resume import ResumeJob
from jasna.ltx_job import ltx_estimate_seconds
from jasna.media.frames import SpanCut
from jasna.media.splice import KeyframeIndex, SmartRenderCompatibilityError, SplicePlan, SpliceSpan
from jasna.pipeline import Pipeline
from jasna.segments import SegmentRange, SegmentRestoration, job_restoration
from jasna.smart_render import _FragmentDir, _reencode_span, run_smart_render, smart_render_steps, without_rejected_b_frames

LTX = SegmentRestoration("ltx", 42)
STANDARD = SegmentRestoration("basicvsrpp", None)
METADATA = video_metadata(fps=30, num_frames=240, profile="Main")
FOUR_SPANS = (
    SpliceSpan("copy", 0, 60),
    SpliceSpan("render", 60, 120, ((75, 90),)),
    SpliceSpan("copy", 120, 180),
    SpliceSpan("render", 180, 240, ((195, 210),)),
)
ONE_RENDER = (SpliceSpan("copy", 0, 60), SpliceSpan("render", 60, 120, ((75, 90),)), SpliceSpan("copy", 120, 240))


pytestmark = pytest.mark.usefixtures("cpu_gpu_memory")


def _segment_pipeline(tmp_path, segments, spans, *, max_b_frames=0, **overrides) -> Pipeline:
    settings = dict(
        input_video=tmp_path / "input.mp4",
        output_video=tmp_path / "output.mp4",
        codec="h264",
        encoder_settings={},
        disable_progress=True,
        ltx_seed=5,
        ltx_window_hop=104,
    )
    settings.update(overrides)
    pipeline = make_pipeline(
        segments=segments,
        splice_plan=SplicePlan(
            index=KeyframeIndex(
                (0, 60, 120, 180), Fraction(1, 30), 0, 240,
                max_b_frames=max_b_frames, random_access_pts=(0, 60, 120, 180),
            ),
            spans=spans,
            segments=segments,
        ),
        ltx_files=MagicMock(transformer_name="ltx-restore-alpha1-distill2-int8.safetensors"),
        **settings,
    )
    pipeline.configure_vr(METADATA)
    return pipeline


def _smart_pipeline(tmp_path, segments, spans, **kwargs) -> Pipeline:
    """A segment pipeline with its checkpoint prepared, as ``run`` prepares it."""
    pipeline = _segment_pipeline(tmp_path, segments, spans, **kwargs)
    pipeline.input_video.touch()
    pipeline.resume = ResumeJob(pipeline.config, pipeline.input_video, pipeline.output_video, METADATA, pipeline.splice_plan)
    pipeline.resume.prepare()
    return pipeline


@contextmanager
def _smart_run():
    """Patch out decoding, encoding and the restorers; yields their mocks by name."""
    with (
        patch("jasna.smart_render.VideoEncoder") as encoder,
        patch("jasna.smart_render.fragment_encode_failure", return_value=None),
        patch("jasna.smart_render.Progressbar") as progressbar,
        patch("jasna.smart_render.create_copy_fragment") as copy_fragment,
        patch("jasna.smart_render.normalize_fragment"),
        patch("jasna.smart_render.concatenate_fragments") as concatenate,
        patch("jasna.smart_render.mux_final_output") as mux,
        patch.object(Pipeline, "_run_pass") as run_pass,
        patch("jasna.smart_render._reencode_span") as reencode_span,
    ):
        copy_fragment.side_effect = lambda _source, _span, _index, path, **_kwargs: path.write_bytes(b"copy")
        run_pass.side_effect = lambda **_kwargs: Path(encoder.call_args.args[0]).write_bytes(b"restored")
        yield dict(
            encoder=encoder, progressbar=progressbar, copy_fragment=copy_fragment, concatenate=concatenate,
            mux=mux, run_pass=run_pass, run_ltx_spans=MagicMock(), reencode_span=reencode_span,
            ltx_segment_render=MagicMock(return_value=MagicMock(large_canvas=True)),
        )


def _render(pipeline: Pipeline, mocks, metadata=METADATA) -> None:
    """Smart-render ``pipeline``'s plan into its checkpoint with the mocked restorers."""
    config, plan = pipeline.config, pipeline.splice_plan
    steps = smart_render_steps(
        plan, metadata, job_restoration(config.restoration_model_name, config.ltx_seed),
        config.codec, AcceleratorVendor(config.encoder_vendor),
    )
    run_smart_render(
        plan,
        steps,
        metadata,
        config=config,
        device=pipeline.device,
        input_video=pipeline.input_video,
        output_video=pipeline.output_video,
        lut=None,
        checkpoint=pipeline.resume.directory,
        cancel=threading.Event(),
        progress_callback=pipeline.progress_callback,
        job_settings=lambda _models, _ltx_large_canvas: {"output": {}},
        decoded_frames=MagicMock(),
        restore_span=mocks["run_pass"],
        ltx=MagicMock(
            segment_render=mocks["ltx_segment_render"],
            estimate_seconds=partial(ltx_estimate_seconds, pipeline.ltx_video()),
            restore_spans=mocks["run_ltx_spans"],
        ),
        log_memory_at_end=MagicMock(),
    )


def _fragment_names(mocks) -> list[str]:
    return [path.name for path, _ in mocks["concatenate"].call_args.args[0]]


@requires_nvidia
def test_fragments_reuse_the_nvenc_conversion_stream(tmp_path):
    from jasna.media.probe import get_video_meta_data
    from jasna.media.video_encoder import VideoEncoder

    pipeline = _smart_pipeline(
        tmp_path, (SegmentRange(2.5, 3.0), SegmentRange(6.5, 7.0)), FOUR_SPANS, device=torch.device("cuda:0")
    )
    source = write_scene_source(tmp_path / "source.mp4", [("black", 8)], fps=30)
    metadata = get_video_meta_data(str(source))
    frame = torch.zeros((3, metadata.video_height, metadata.video_width), device=pipeline.device, dtype=torch.uint8)
    streams = []

    def encode(*, encoder_ctx, **kwargs):
        with encoder_ctx as encoder:
            streams.append(encoder.stream)
            encoder.encode(frame, encoder.pts_origin)

    with _smart_run() as mocks:
        mocks["encoder"].side_effect = VideoEncoder
        mocks["run_pass"].side_effect = encode
        _render(pipeline, mocks, metadata)

    assert len(streams) == 2 and streams[0] == streams[1]


def test_smart_run_restores_only_render_spans_and_assembles_every_fragment(tmp_path) -> None:
    pipeline = _smart_pipeline(
        tmp_path, (SegmentRange(2.5, 3.0),), ONE_RENDER, max_b_frames=3, encoder_settings={"cq": 22}
    )

    with _smart_run() as mocks:
        _render(pipeline, mocks)

    assert mocks["copy_fragment"].call_count == 2
    encoder_kwargs = mocks["encoder"].call_args.kwargs
    assert (encoder_kwargs["pts_origin"], encoder_kwargs["smart_fragment"]) == (60, True)
    assert encoder_kwargs["encoder_settings"] == {
        "cq": 22, "profile": "main", "g": 60, "bf": 3, "b_ref_mode": "disabled",
    }
    pass_args = mocks["run_pass"].call_args.kwargs
    assert (pass_args["seek_ts"], pass_args["cut"], pass_args["effect_ranges"]) == (2.0, SpanCut(120, 60), ((75, 90),))
    assert _fragment_names(mocks) == ["0000.ts", "0001.ts", "0002.ts"]
    mocks["mux"].assert_called_once()


def test_the_ltx_vram_estimate_gets_the_options_the_fragment_encoders_run_with(tmp_path) -> None:
    pipeline = _smart_pipeline(
        tmp_path, (SegmentRange(2.5, 3.0), SegmentRange(6.5, 7.0, LTX)), FOUR_SPANS, max_b_frames=3
    )

    with _smart_run() as mocks:
        _render(pipeline, mocks)

    (_, estimated), _ = mocks["ltx_segment_render"].call_args
    assert estimated is mocks["encoder"].call_args.kwargs["resolved"]
    _, options = estimated
    assert (options["bf"], options["g"]) == ("3", "60")


@pytest.mark.parametrize(("codec", "mode"), [("hevc", "forced"), ("h264", None)])
def test_split_encoding_reaches_the_nvenc_fragment_encoders_that_have_it(tmp_path, codec, mode) -> None:
    pipeline = _smart_pipeline(tmp_path, (SegmentRange(2.5, 3.0),), ONE_RENDER, codec=codec, split_encode=True)

    with _smart_run() as mocks:
        _render(pipeline, mocks)

    _, options = mocks["encoder"].call_args.kwargs["resolved"]
    assert options.get("split_encode_mode") == mode


def test_smart_run_uses_working_dir_for_temp_files(tmp_path) -> None:
    pipeline = _smart_pipeline(
        tmp_path, (SegmentRange(2.5, 3.0),), ONE_RENDER,
        output_video=tmp_path / "out" / "output.mp4", working_dir=tmp_path / "scratch",
    )

    with _smart_run() as mocks:
        _render(pipeline, mocks)

    assert mocks["mux"].call_args.args[0].is_relative_to(tmp_path / "scratch")
    assert (tmp_path / "out").is_dir()


def test_a_failed_basicvsrpp_segment_job_keeps_its_finished_parts_for_the_next_run(tmp_path) -> None:
    first, rerun = (_segment_pipeline(tmp_path, (SegmentRange(2.5, 3.0),), ONE_RENDER) for _ in range(2))
    first.input_video.touch()

    with patch("jasna.pipeline.restoration_metadata", return_value=METADATA), _smart_run() as mocks:
        mocks["concatenate"].side_effect = [RuntimeError("assembly failed"), None]
        with pytest.raises(RuntimeError, match="assembly failed"):
            first.run()
        rerun.run()

    assert (mocks["run_pass"].call_count, mocks["copy_fragment"].call_count) == (1, 2)
    mocks["mux"].assert_called_once()
    assert rerun.completed and not rerun.resume.root.exists()


def test_smart_run_stops_at_a_span_that_wrote_no_frames(tmp_path) -> None:
    pipeline = _smart_pipeline(tmp_path, (SegmentRange(2.5, 3.0),), ONE_RENDER)

    with _smart_run() as mocks, pytest.raises(RuntimeError, match="span 1 wrote no video frames"):
        mocks["run_pass"].side_effect = None
        _render(pipeline, mocks)

    assert mocks["copy_fragment"].call_count == 1
    mocks["mux"].assert_not_called()


def _steps(segments, spans, *, codec="h264", max_b_frames=0, vendor=AcceleratorVendor.NVIDIA, default=STANDARD):
    plan = SplicePlan(
        index=KeyframeIndex((0, 60, 120, 180), Fraction(1, 30), 0, 240, max_b_frames=max_b_frames),
        spans=spans,
        segments=segments,
    )
    return smart_render_steps(plan, METADATA, default, codec, vendor)


def test_smart_render_steps_split_the_spans_between_ltx_and_the_standard_pass() -> None:
    steps = _steps((SegmentRange(2.5, 3.0), SegmentRange(6.5, 7.0, LTX)), FOUR_SPANS)

    assert steps.segments_of == {
        FOUR_SPANS[1]: (SegmentRange(2.5, 3.0, STANDARD),),
        FOUR_SPANS[3]: (SegmentRange(6.5, 7.0, LTX),),
    }
    assert (steps.ltx_spans, steps.standard_spans) == (frozenset({FOUR_SPANS[3]}), frozenset({FOUR_SPANS[1]}))
    assert (steps.standard_frames, steps.ltx_frames, steps.full_reencode_ranges) == (60, 60, None)


def test_ranges_without_a_model_follow_the_job_model() -> None:
    steps = _steps((SegmentRange(2.5, 3.0),), ONE_RENDER, default=SegmentRestoration("ltx", 5))

    assert steps.segments_of == {ONE_RENDER[1]: (SegmentRange(2.5, 3.0, SegmentRestoration("ltx", 5)),)}
    assert (steps.ltx_spans, steps.standard_spans) == (frozenset({ONE_RENDER[1]}), frozenset())


def test_a_render_span_resolving_to_two_models_is_rejected() -> None:
    segments = (SegmentRange(2.2, 2.4), SegmentRange(3.0, 3.2, STANDARD))
    spans = (SpliceSpan("copy", 0, 60), SpliceSpan("render", 60, 120, ((66, 72), (90, 96))), SpliceSpan("copy", 120, 240))

    with pytest.raises(SmartRenderCompatibilityError):
        _steps(segments, spans, default=SegmentRestoration("ltx", 5))


@pytest.mark.parametrize(
    ("vendor", "max_b_frames", "full_reencode"),
    [
        (AcceleratorVendor.AMD, 4, True),
        (AcceleratorVendor.AMD, 3, False),
        (AcceleratorVendor.NVIDIA, 4, False),
        (AcceleratorVendor.NVIDIA, 8, True),
    ],
)
def test_everything_is_encoded_again_only_when_h264_exceeds_the_encoder_b_frame_cap(
    vendor, max_b_frames, full_reencode
) -> None:
    steps = _steps((SegmentRange(2.5, 3.0),), ONE_RENDER, max_b_frames=max_b_frames, vendor=vendor)

    assert steps.full_reencode_ranges == (((75, 90),) if full_reencode else None)


def _rejects_b_frames(options: dict[str, str]) -> str | None:
    """An encoder that opens only without B-frames, like AMF on some Radeons (#975)."""
    return "encoder->Init() failed with error 4" if options.get("bf", "0") != "0" else None


@pytest.mark.parametrize(
    ("options", "without"),
    [
        (
            {"profile": "main", "bf": "3", "b_ref_mode": "middle", "forced-idr": "1"},
            {"profile": "main", "bf": "0", "b_ref_mode": "disabled", "forced-idr": "1"},
        ),
        (
            {"profile": "main", "bf": "2", "bf_ref": "1", "pa_adaptive_mini_gop": "0", "forced_idr": "1"},
            {"profile": "main", "bf": "0", "bf_ref": "0", "pa_adaptive_mini_gop": "0", "forced_idr": "1"},
        ),
    ],
    ids=["nvenc", "amf"],
)
def test_fragments_drop_the_b_frames_only_they_stop_the_encoder_from_opening(options, without, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="jasna.smart_render"):
        assert without_rejected_b_frames(options, _rejects_b_frames) == without

    assert len(caplog.records) == 1


@pytest.mark.parametrize(
    ("options", "failure_of"),
    [
        ({"bf": "2", "bf_ref": "0"}, lambda _options: None),
        ({"bf": "0", "bf_ref": "0"}, _rejects_b_frames),
        ({"rc": "cqp"}, _rejects_b_frames),
    ],
    ids=["opens", "no-b-frames", "no-b-frame-option"],
)
def test_fragments_keep_their_options_unless_only_b_frames_stop_the_encoder(options, failure_of, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="jasna.smart_render"):
        assert without_rejected_b_frames(options, failure_of) == options

    assert caplog.records == []


@pytest.mark.parametrize("codec", ["h264", "hevc", "av1"])
def test_the_cpu_encoder_encodes_everything_again_since_its_parts_cannot_sit_between_copied_ones(codec) -> None:
    steps = _steps((SegmentRange(2.5, 3.0),), ONE_RENDER, codec=codec, vendor=AcceleratorVendor.CPU)

    assert steps.full_reencode_ranges == ((75, 90),)


def test_mixed_job_batches_ltx_spans_and_keeps_fragments_in_span_order(tmp_path) -> None:
    pipeline = _smart_pipeline(tmp_path, (SegmentRange(2.5, 3.0), SegmentRange(6.5, 7.0, LTX)), FOUR_SPANS)

    with _smart_run() as mocks:
        _render(pipeline, mocks)

    assert [call.kwargs["effect_ranges"] for call in mocks["run_pass"].call_args_list] == [((75, 90),)]
    (_, _, _, ltx_spans, _, _), _ = mocks["run_ltx_spans"].call_args
    assert [(span, segs) for span, segs, _ in ltx_spans] == [(FOUR_SPANS[3], (SegmentRange(6.5, 7.0, LTX),))]
    assert _fragment_names(mocks) == ["0000.ts", "0001.ts", "0002.ts", "0003.ts"]


def test_mixed_job_reports_time_left_from_the_ltx_estimate_until_ltx_reports_its_own(tmp_path) -> None:
    pipeline = _smart_pipeline(
        tmp_path, (SegmentRange(2.5, 3.0), SegmentRange(6.5, 7.0, LTX)), FOUR_SPANS, progress_callback=MagicMock()
    )

    with (
        patch("jasna.ltx.speed.segment_estimate_seconds", return_value=900.0) as estimate,
        patch("torch.cuda.get_device_name", return_value="Test GPU"),
        _smart_run() as mocks,
    ):
        _render(pipeline, mocks)

    assert estimate.call_args.kwargs["frames"] == 60
    standard_callback = mocks["progressbar"].call_args.kwargs["callback"]
    standard_callback(50.0, 30.0, 10.0, 30, 60, None)
    assert pipeline.progress_callback.call_args.args[2] == pytest.approx(910.0)
    (*_, ltx_callback), _ = mocks["run_ltx_spans"].call_args
    ltx_callback(0.0, 0.0, 0.0, 0, 0, "scan")
    assert pipeline.progress_callback.call_args.args[2] == pytest.approx(900.0)
    ltx_callback(50.0, 0.0, 120.0, 0, 0, "compose")
    assert pipeline.progress_callback.call_args.args[2] == pytest.approx(120.0)


def test_ltx_estimate_on_variable_frame_rate_video_uses_the_mean_frame_rate(tmp_path) -> None:
    pipeline = _smart_pipeline(
        tmp_path, (SegmentRange(2.5, 3.0), SegmentRange(6.5, 7.0, LTX)), FOUR_SPANS, progress_callback=MagicMock()
    )
    vfr = video_metadata(fps=120, average_fps=30.0, num_frames=240, profile="Main")

    with (
        patch("jasna.ltx.speed.segment_estimate_seconds", return_value=900.0) as estimate,
        patch("torch.cuda.get_device_name", return_value="Test GPU"),
        _smart_run() as mocks,
    ):
        _render(pipeline, mocks, vfr)

    assert (estimate.call_args.kwargs["frames"], estimate.call_args.kwargs["fps"]) == (60, 30.0)
    assert mocks["run_pass"].call_args.kwargs["output_frame_count"] == 60


@pytest.mark.parametrize("look", [{"sharpen_strength": 0.4}, {"lut_path": "look.cube"}], ids=["sharpen", "lut"])
def test_a_job_with_a_look_encodes_the_parts_between_ranges_again_so_the_look_covers_them(tmp_path, look) -> None:
    if "lut_path" in look:
        (tmp_path / look["lut_path"]).write_text("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n")
        look = {"lut_path": str(tmp_path / look["lut_path"])}
    pipeline = _smart_pipeline(tmp_path, (SegmentRange(2.5, 3.0), SegmentRange(6.5, 7.0, LTX)), FOUR_SPANS, **look)
    pipeline.splice_plan = pipeline.splice_plan.reencoding_copies()

    with _smart_run() as mocks:
        _render(pipeline, mocks)

    mocks["copy_fragment"].assert_not_called()
    assert [reencode.args[2].start_pts for reencode in mocks["reencode_span"].call_args_list] == [0, 120]
    assert mocks["progressbar"].call_args.kwargs["total_frames"] == 180
    assert len(_fragment_names(mocks)) == 4


def test_a_span_that_cannot_be_copied_is_encoded_again_without_restoring(tmp_path) -> None:
    spans = (SpliceSpan("reencode", 0, 60), SpliceSpan("render", 60, 120, ((75, 90),)), SpliceSpan("copy", 120, 240))
    pipeline = _smart_pipeline(tmp_path, (SegmentRange(2.5, 3.0),), spans)

    with _smart_run() as mocks:
        _render(pipeline, mocks)

    assert [reencode.args[2] for reencode in mocks["reencode_span"].call_args_list] == [spans[0]]
    assert [restored.kwargs["cut"] for restored in mocks["run_pass"].call_args_list] == [SpanCut(120, 60)]
    assert mocks["progressbar"].call_args.kwargs["total_frames"] == 120


def test_reencoded_span_writes_every_decoded_frame_and_closes_its_writer() -> None:
    index = KeyframeIndex((0, 60, 120, 180), Fraction(1, 30), 0, 240)
    batches = [(torch.zeros(2, 3, 4, 4), [60, 61]), (torch.zeros(1, 3, 4, 4), [62])]
    writer, progress = MagicMock(), MagicMock()
    frames = MagicMock(return_value=lambda: iter(batches))

    _reencode_span(
        METADATA, index, SpliceSpan("copy", 60, 120), writer, progress,
        decoded_frames=frames, cancel=threading.Event(),
    )

    assert (frames.call_args.kwargs["seek_ts"], frames.call_args.kwargs["cut"]) == (2.0, SpanCut(120, 60))
    assert [written.args[1] for written in writer.write.call_args_list] == [60, 61, 62]
    assert [update.args[0] for update in progress.update.call_args_list] == [2, 1]
    writer.finish.assert_called_once_with()
    writer.close.assert_called_once_with()


def test_ltx_smart_resume_keeps_completed_fragments_and_retries_partial_span(tmp_path):
    segments = (SegmentRange(2.5, 3.0, LTX), SegmentRange(6.5, 7.0))
    pipeline = _smart_pipeline(tmp_path, segments, FOUR_SPANS)
    partial = pipeline.resume.directory / "segments" / "0001-partial.nut"
    completed = partial.with_name("0001-raw.nut")
    restored = []

    class Encoder:
        def __init__(self, path, **kwargs):
            self.path = Path(path)

        def __enter__(self):
            self.path.write_bytes(b"encoded")

        def encode(self, frame, pts):
            pass

        def __exit__(self, *exc):
            pass

        def abort(self):
            pass

    def ltx_run(_ltx_render, _metadata, _index, pending, *_args, **_kwargs):
        restored.extend(span for span, _, _ in pending)
        writer = pending[0][2]()
        writer.write(torch.zeros(1), 75)
        if len(restored) == 1:
            writer.close()
            raise RuntimeError("compose interrupted")
        writer.finish()

    with (
        _smart_run() as mocks,
        patch("jasna.smart_render.VideoEncoder", Encoder),
    ):
        mocks["run_ltx_spans"].side_effect = ltx_run
        mocks["run_pass"].side_effect = lambda **kwargs: kwargs["encoder_ctx"].path.write_bytes(b"basicvsrpp")
        mocks["copy_fragment"].side_effect = lambda _source, _span, _index, path, **_k: path.write_bytes(b"copy")
        with pytest.raises(RuntimeError, match="compose interrupted"):
            _render(pipeline, mocks)
        assert partial.exists() and not completed.exists()
        assert (mocks["run_pass"].call_count, mocks["copy_fragment"].call_count) == (1, 2)
        _render(pipeline, mocks)
        assert completed.read_bytes() == b"encoded"
        assert (mocks["run_pass"].call_count, mocks["copy_fragment"].call_count) == (1, 2)
        mocks["mux"].assert_called_once()
    assert restored == [FOUR_SPANS[1], FOUR_SPANS[1]]


@pytest.mark.parametrize(
    ("platform", "busy_opens", "committed"), [("win32", 3, True), ("win32", 1000, False), ("linux", 1, False)]
)
def test_fragment_commit_waits_for_another_program_only_on_windows(monkeypatch, tmp_path, platform, busy_opens, committed):
    fragments = _FragmentDir(tmp_path)
    fragments.partial(0).write_bytes(b"first")
    fragments.commit(0)
    fragments.partial(1).write_bytes(b"second")
    block_file_opens(monkeypatch, fragments.partial(1), busy_opens, platform)
    if committed:
        fragments.commit(1)
        assert fragments.final(1).read_bytes() == b"second"
    else:
        with pytest.raises(PermissionError):
            fragments.commit(1)
        assert fragments.partial(1).read_bytes() == b"second" and not fragments.done(1)
    assert fragments.final(0).read_bytes() == b"first"


SOURCE = video_metadata(fps=30, num_frames=240, profile="Main", video_height=64, video_width=64)


class _SourceDecoder:
    """Decodes ``SOURCE``: every frame shows a mosaic (``ltx_model_fakes``) and nothing restored."""

    def __init__(self, path, batch_size, device, metadata, **_options) -> None:
        self._batch_size = batch_size

    def __enter__(self):
        return self

    def __exit__(self, *_error) -> None:
        pass

    def frames(self, seek_ts):
        for start in range(round((seek_ts or 0) * 30), 240, self._batch_size):
            numbers = list(range(start, min(start + self._batch_size, 240)))
            batch = torch.zeros(len(numbers), 3, 64, 64, dtype=torch.uint8)
            batch[:, 0, 0, 0] = 1
            yield batch, numbers


class _RecordingEncoder:
    """Keeps each frame's timestamp and whether it came restored (a non-zero first blue value)."""

    def __init__(self, path: str, output_fps=30, **_options) -> None:
        self.path = Path(path)
        self.output_fps = output_fps
        self.frames: list[tuple[int, bool]] = []

    def __enter__(self):
        self.path.write_bytes(b"encoded")
        return self

    def __exit__(self, *_error) -> None:
        pass

    def encode(self, frame, pts) -> None:
        self.frames.append((int(pts), bool(frame[2, 0, 0])))

    def abort(self) -> None:
        pass

    @property
    def frames_encoded(self) -> int:
        return len(self.frames)

    def restored(self) -> list[int]:
        return [pts for pts, restored in self.frames if restored]


def _basicvsrpp_pass(pipeline, metadata, writer, _cancel, *, seek_ts, cut, effect_ranges, frame_stride, **_options):
    """BasicVSR++ without its models: marks the frames it would restore as ``ltx_model_fakes`` marks LTX's."""
    for batch, numbers in pipeline.decoded_frames(metadata, frame_stride=frame_stride, seek_ts=seek_ts, cut=cut)():
        for frame, number in zip(batch, numbers):
            frame[2, 0, 0] = effect_ranges is None or any(start <= number < end for start, end in effect_ranges)
            writer.write(frame, number)


@contextmanager
def _job_run():
    """A job on ``SOURCE`` with a fake decoder, encoders and BasicVSR++ pass, and no ffmpeg file
    work; yields the fragment encoders, the whole-video encoders and the final mux."""
    fragments: list[_RecordingEncoder] = []
    whole: list[_RecordingEncoder] = []

    def encoder_into(encoders):
        def encoder(path, **options):
            encoders.append(_RecordingEncoder(path, **options))
            return encoders[-1]

        return encoder

    with (
        patch("jasna.pipeline.restoration_metadata", return_value=SOURCE),
        patch("jasna.media.video_decoder.VideoReader", _SourceDecoder),
        patch("jasna.pipeline.run_restoration_pass", _basicvsrpp_pass),
        patch("jasna.pipeline.VideoEncoder", encoder_into(whole)),
        patch("jasna.smart_render.VideoEncoder", encoder_into(fragments)),
        patch("jasna.smart_render.fragment_encode_failure", return_value=None),
        patch(
            "jasna.smart_render.create_copy_fragment",
            side_effect=lambda _source, _span, _index, path, **_kwargs: path.write_bytes(b"copy"),
        ),
        patch("jasna.smart_render.normalize_fragment"),
        patch("jasna.smart_render.concatenate_fragments"),
        patch("jasna.smart_render.mux_final_output") as mux,
    ):
        yield fragments, whole, mux


def test_a_range_job_restores_each_range_with_its_model_and_copies_the_rest(
    tmp_path, ltx_model_fakes, cuda_total_memory, user_config_dir
) -> None:
    cuda_total_memory(24 << 30)
    progress = MagicMock()
    pipeline = _segment_pipeline(
        tmp_path, (SegmentRange(2.5, 3.0), SegmentRange(6.5, 7.0, LTX)), FOUR_SPANS,
        detection_model=MarkedFrameDetector(), progress_callback=progress,
    )
    pipeline.input_video.touch()

    with _job_run() as (fragments, whole, mux):
        pipeline.run()

    standard, ltx = fragments
    assert [pts for pts, _ in standard.frames] == list(range(60, 120))
    assert standard.restored() == list(range(75, 90))
    assert [pts for pts, _ in ltx.frames] == list(range(180, 240))
    assert ltx.restored() == list(range(195, 210))
    assert FakeLtxTransformer.seeds == [[42]]
    assert whole == []
    tag = json.loads(mux.call_args.kwargs["comment"])
    assert tag["segments"] == {
        "count": 2,
        "basicvsrpp": {"count": 1, "seconds": 0.5},
        "ltx": {"count": 1, "seconds": 0.5, "seeds": [42]},
    }
    assert "basicvsrpp" in tag
    assert (tag["ltx"]["weights"], tag["ltx"]["large_canvas"]) == ("ltx-restore-alpha1-distill2-int8.safetensors", True)
    _, stage_bars = ltx_model_fakes
    # Scan, encode and compose count the LTX range's 60 frames; denoise counts its 8 steps.
    assert [(bar.total, bar.n) for bar in stage_bars] == [(60, 60), (60, 60), (8, 8), (60, 60)]
    # Until LTX reports its own time left, the job reports the estimate for LTX's 60 frames.
    assert progress.call_args_list[0].args[2] == pytest.approx(ltx_estimate_seconds(pipeline.ltx_video(), SOURCE, 60))
    assert pipeline.completed


def test_a_range_job_encodes_the_whole_video_when_its_b_frames_rule_out_copied_parts(tmp_path) -> None:
    pipeline = _segment_pipeline(tmp_path, (SegmentRange(2.5, 3.0),), ONE_RENDER, max_b_frames=5)
    pipeline.input_video.touch()

    with _job_run() as (fragments, whole, mux):
        pipeline.run()

    (output,) = whole
    assert output.path == pipeline.output_video
    assert [pts for pts, _ in output.frames] == list(range(240))
    assert output.restored() == list(range(75, 90))
    assert fragments == []
    assert pipeline.completed


@pytest.mark.parametrize(
    ("options", "retries_without_b_frames"),
    [({"bf": "2", "bf_ref": "0"}, True), ({"bf": "0", "bf_ref": "0"}, False), ({"rc": "cqp"}, False)],
    ids=["with-b-frames", "no-b-frames", "no-b-frame-option"],
)
def test_unusable_fragment_encoder_fails_before_restoration(options, retries_without_b_frames):
    with pytest.raises(RuntimeError, match="AMF failed to initialise") as error:
        without_rejected_b_frames(options, lambda _options: "AMF failed to initialise")

    assert ("Also failed without B-frames" in str(error.value)) == retries_without_b_frames
