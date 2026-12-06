from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from factories import make_pipeline, video_metadata
from jasna.accelerator import AcceleratorVendor
from jasna.ltx.model_files import LtxModelFiles
from jasna.pipeline import Pipeline

TRIAL_FILES = LtxModelFiles.placeholder("distilled2", fast=False)


pytestmark = pytest.mark.usefixtures("cpu_gpu_memory")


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
