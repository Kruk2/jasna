from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from factories import make_pipeline, video_metadata
from jasna.accelerator import AcceleratorVendor
from jasna.job_resume import ResumeJob
from jasna.ltx.model_files import LtxModelFiles
from jasna.media.splice import KeyframeIndex, SmartRenderCompatibilityError, SplicePlan, SpliceSpan
from jasna.pipeline import Pipeline, smart_render_steps
from jasna.segments import SegmentRange, SegmentRestoration

LTX = SegmentRestoration("ltx", 42)
STANDARD = SegmentRestoration("basicvsrpp", None)
METADATA = video_metadata(fps=30, num_frames=240, profile="Main")
FOUR_SPANS = (
    SpliceSpan("copy", 0, 60),
    SpliceSpan("render", 60, 120, ((75, 90),)),
    SpliceSpan("copy", 120, 180),
    SpliceSpan("render", 180, 240, ((195, 210),)),
)
TRIAL_FILES = LtxModelFiles.placeholder("distilled2", fast=False)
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
        patch("jasna.pipeline.VideoEncoder") as encoder,
        patch("jasna.pipeline.Progressbar") as progressbar,
        patch("jasna.pipeline.create_copy_fragment") as copy_fragment,
        patch("jasna.pipeline.normalize_fragment"),
        patch("jasna.pipeline.concatenate_fragments") as concatenate,
        patch("jasna.pipeline.mux_final_output") as mux,
        patch.object(Pipeline, "_run_pass") as run_pass,
        patch.object(Pipeline, "_run_ltx_spans") as run_ltx_spans,
        patch.object(Pipeline, "ltx_segment_render", return_value=MagicMock(large_canvas=True)),
        patch.object(Pipeline, "_reencode_span") as reencode_span,
    ):
        copy_fragment.side_effect = lambda _source, _span, _index, path, **_kwargs: path.write_bytes(b"copy")
        run_pass.side_effect = lambda **_kwargs: Path(encoder.call_args.args[0]).write_bytes(b"restored")
        yield dict(
            encoder=encoder, progressbar=progressbar, copy_fragment=copy_fragment, concatenate=concatenate,
            mux=mux, run_pass=run_pass, run_ltx_spans=run_ltx_spans, reencode_span=reencode_span,
        )


def _fragment_names(mocks) -> list[str]:
    return [path.name for path, _ in mocks["concatenate"].call_args.args[0]]


def test_smart_run_restores_only_render_spans_and_assembles_every_fragment(tmp_path) -> None:
    pipeline = _smart_pipeline(
        tmp_path, (SegmentRange(2.5, 3.0),), ONE_RENDER, max_b_frames=3, encoder_settings={"cq": 22}
    )

    with _smart_run() as mocks:
        pipeline._run_smart(METADATA)

    assert mocks["copy_fragment"].call_count == 2
    encoder_kwargs = mocks["encoder"].call_args.kwargs
    assert (encoder_kwargs["pts_origin"], encoder_kwargs["smart_fragment"]) == (60, True)
    assert encoder_kwargs["encoder_settings"] == {
        "cq": 22, "profile": "main", "g": 60, "bf": 3, "b_ref_mode": "disabled",
    }
    pass_args = mocks["run_pass"].call_args.kwargs
    assert (pass_args["seek_ts"], pass_args["end_pts"], pass_args["effect_ranges"]) == (2.0, 120, ((75, 90),))
    assert _fragment_names(mocks) == ["0000.ts", "0001.ts", "0002.ts"]
    mocks["mux"].assert_called_once()


def test_smart_run_uses_working_dir_for_temp_files(tmp_path) -> None:
    pipeline = _smart_pipeline(
        tmp_path, (SegmentRange(2.5, 3.0),), ONE_RENDER,
        output_video=tmp_path / "out" / "output.mp4", working_dir=tmp_path / "scratch",
    )

    with _smart_run() as mocks:
        pipeline._run_smart(METADATA)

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
        pipeline._run_smart(METADATA)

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


@pytest.mark.parametrize("codec", ["h264", "hevc", "av1"])
def test_the_cpu_encoder_encodes_everything_again_since_its_parts_cannot_sit_between_copied_ones(codec) -> None:
    steps = _steps((SegmentRange(2.5, 3.0),), ONE_RENDER, codec=codec, vendor=AcceleratorVendor.CPU)

    assert steps.full_reencode_ranges == ((75, 90),)


def test_mixed_job_batches_ltx_spans_and_keeps_fragments_in_span_order(tmp_path) -> None:
    pipeline = _smart_pipeline(tmp_path, (SegmentRange(2.5, 3.0), SegmentRange(6.5, 7.0, LTX)), FOUR_SPANS)

    with _smart_run() as mocks:
        pipeline._run_smart(METADATA)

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
        pipeline._run_smart(METADATA)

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
        pipeline._run_smart(vfr)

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
        pipeline._run_smart(METADATA)

    mocks["copy_fragment"].assert_not_called()
    assert [reencode.args[2].start_pts for reencode in mocks["reencode_span"].call_args_list] == [0, 120]
    assert mocks["progressbar"].call_args.kwargs["total_frames"] == 180
    assert len(_fragment_names(mocks)) == 4


def test_a_span_that_cannot_be_copied_is_encoded_again_without_restoring(tmp_path) -> None:
    spans = (SpliceSpan("reencode", 0, 60), SpliceSpan("render", 60, 120, ((75, 90),)), SpliceSpan("copy", 120, 240))
    pipeline = _smart_pipeline(tmp_path, (SegmentRange(2.5, 3.0),), spans)

    with _smart_run() as mocks:
        pipeline._run_smart(METADATA)

    assert [reencode.args[2] for reencode in mocks["reencode_span"].call_args_list] == [spans[0]]
    assert [restored.kwargs["end_pts"] for restored in mocks["run_pass"].call_args_list] == [120]
    assert mocks["progressbar"].call_args.kwargs["total_frames"] == 120


def test_reencoded_span_writes_every_decoded_frame_and_closes_its_writer(tmp_path) -> None:
    pipeline = _segment_pipeline(tmp_path, (), (), batch_size=2)
    batches = [(torch.zeros(2, 3, 4, 4), [60, 61]), (torch.zeros(1, 3, 4, 4), [62])]
    writer, progress = MagicMock(), MagicMock()

    with patch("jasna.media.frames.video_frames", return_value=lambda: iter(batches)) as frames:
        pipeline._reencode_span(METADATA, pipeline.splice_plan.index, SpliceSpan("copy", 60, 120), writer, progress)

    assert (frames.call_args.kwargs["seek_ts"], frames.call_args.kwargs["end_pts"]) == (2.0, 120)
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

    def ltx_run(_render, _metadata, _index, pending, *_args):
        restored.extend(span for span, _, _ in pending)
        writer = pending[0][2]()
        writer.write(torch.zeros(1), 75)
        if len(restored) == 1:
            writer.close()
            raise RuntimeError("compose interrupted")
        writer.finish()

    with (
        _smart_run() as mocks,
        patch("jasna.pipeline.VideoEncoder", Encoder),
    ):
        mocks["run_ltx_spans"].side_effect = ltx_run
        mocks["run_pass"].side_effect = lambda **kwargs: kwargs["encoder_ctx"].path.write_bytes(b"basicvsrpp")
        mocks["copy_fragment"].side_effect = lambda _source, _span, _index, path, **_k: path.write_bytes(b"copy")
        with pytest.raises(RuntimeError, match="compose interrupted"):
            pipeline._run_smart(METADATA)
        assert partial.exists() and not completed.exists()
        assert (mocks["run_pass"].call_count, mocks["copy_fragment"].call_count) == (1, 2)
        pipeline._run_smart(METADATA)
        assert completed.read_bytes() == b"encoded"
        assert (mocks["run_pass"].call_count, mocks["copy_fragment"].call_count) == (1, 2)
        mocks["mux"].assert_called_once()
    assert restored == [FOUR_SPANS[1], FOUR_SPANS[1]]


@pytest.mark.parametrize("cancelled", [False, True])
def test_pipeline_keeps_ltx_checkpoint_until_success(tmp_path, cancelled):
    source = tmp_path / "in.mp4"
    source.touch()
    pipeline = make_pipeline(
        input_video=source, output_video=tmp_path / "out.mp4", restoration_model_name="ltx", ltx_files=TRIAL_FILES
    )
    if cancelled:
        pipeline.cancel()
    with (
        patch("jasna.pipeline.restoration_metadata", return_value=video_metadata()),
        patch.object(Pipeline, "_run_ltx"),
    ):
        pipeline.run()
    assert pipeline.resume.root.exists() is cancelled
    assert pipeline.completed is not cancelled


def test_an_8k_segment_decode_leaves_room_for_the_fragment_encoder(monkeypatch) -> None:
    from types import SimpleNamespace

    from jasna.media.encoder_options import nvenc_vram_bytes, resolve_encoder_options

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(total_memory=24 << 30))

    def large_window_budget(metadata) -> int:
        pipeline = make_pipeline(restoration_model_name="ltx", ltx_files=TRIAL_FILES, vr_mode="off", codec="hevc")
        pipeline.configure_vr(metadata)
        return pipeline.ltx_segment_render(metadata).budget(768)

    source_8k = video_metadata(video_width=8192, video_height=4096)
    spec, options = resolve_encoder_options(AcceleratorVendor.NVIDIA, "hevc", source_8k, {}, smart_fragment=True)
    fragment_encoder = nvenc_vram_bytes(spec, options, width=8192, height=4096)

    budget_4k = large_window_budget(video_metadata(video_width=3840, video_height=2160))
    assert large_window_budget(source_8k) + fragment_encoder <= budget_4k


@pytest.mark.parametrize(
    ("width", "height", "large"), [(3840, 2160, True), (8192, 4096, False)],
    ids=["4K source", "8K source, whose fragment encode shares the card"],
)
@pytest.mark.parametrize("free_gib", [1, 24])
def test_a_12_gb_card_restores_segments_at_768_px_whatever_vram_is_free(monkeypatch, width, height, large, free_gib) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(total_memory=12282 << 20))
    monkeypatch.setattr("jasna.pipeline.device_free_bytes", lambda _device: free_gib << 30)
    metadata = video_metadata(video_width=width, video_height=height)
    pipeline = make_pipeline(
        restoration_model_name="ltx", ltx_files=TRIAL_FILES, vr_mode="off", codec="hevc", ltx_large_canvas=True
    )
    pipeline.configure_vr(metadata)

    assert pipeline.ltx_segment_render(metadata).large_canvas is large
