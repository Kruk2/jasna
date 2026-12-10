from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from factories import gpu_reading
from jasna.gpu_memory import MIB, GpuReading, MemoryRecord
from jasna.ltx import resume_files, vram_budget
from jasna.ltx import spans as ltx_spans
from jasna.ltx.camera import CropFrame
from jasna.ltx.windows import Window
from jasna.session_config import LTX_LARGE_CANVAS_MIN_FREE_BYTES


def test_segment_decode_budget_never_shrinks_as_the_gpu_grows():
    budgets = [vram_budget.segment_decode_budget(total, encoder_bytes=0) for total in range(4 << 30, 33 << 30, 1 << 28)]
    for canvas in (512, 768):
        sizes = [budget(canvas) for budget in budgets]
        assert sizes == sorted(sizes)


def test_an_8_gb_card_decodes_512_px_windows_within_5_gib():
    """An 8 GB card's whole job must stay under 7 GiB beside BasicVSR++ and NVENC (#697)."""
    assert vram_budget.segment_decode_budget(int(7.8 * (1 << 30)), encoder_bytes=0)(512) <= 5 << 30


@pytest.mark.parametrize("large_canvas,free,stays", [
    (False, 2 << 30, True),
    (True, LTX_LARGE_CANVAS_MIN_FREE_BYTES, True),
    (True, LTX_LARGE_CANVAS_MIN_FREE_BYTES - 1, False),
])
def test_an_idle_worker_stays_through_the_canvas_reading_only_when_it_cannot_change_the_canvas(
    memory_records, large_canvas, free, stays
):
    assert vram_budget.idle_worker_may_stay(large_canvas, gpu_reading(free + (2 << 30)), encoder_bytes=2 << 30) is stays
    assert [record.outcome for record in memory_records("idle worker")] == ["stays" if stays else "stops"]


def test_free_vram_budget_keeps_one_value_while_free_vram_wanders_within_a_step(monkeypatch):
    mib = 1 << 20
    free = iter((6144 * mib + 1, 6400 * mib, 6655 * mib, 6656 * mib))
    monkeypatch.setattr(vram_budget, "read_gpu_memory", lambda device: gpu_reading(next(free)))
    budget = vram_budget.free_vram_budget(torch.device("cuda"))
    assert [budget(512) for _ in range(4)] == [6144 * mib, 6144 * mib, 6144 * mib, 6656 * mib]


def test_free_vram_budget_keeps_the_exact_figure_where_rounding_could_drop_a_fitting_tile(monkeypatch):
    mib = 1 << 20
    monkeypatch.setattr(vram_budget, "read_gpu_memory", lambda device: gpu_reading(4000 * mib))
    assert vram_budget.free_vram_budget(torch.device("cuda"))(512) == 4000 * mib


GIB = 1 << 30
CARD_11_GB = SimpleNamespace(total=11 * GIB, free=int(8.7 * GIB))
CARD_12_GB = SimpleNamespace(total=int(11.99 * GIB), free=int(9.7 * GIB))
CARD_16_GB = SimpleNamespace(total=16 * GIB, free=int(13.7 * GIB))


def _whole_video_canvas(requested, card, encoder_bytes, tmp_path):
    reading = GpuReading(total=card.total, view=card.free)
    return vram_budget.whole_video_large_canvas(requested, reading, tmp_path / "saved", encoder_bytes=encoder_bytes)


def _segment_canvas(requested, card, encoder_bytes, tmp_path):
    return vram_budget.segment_large_canvas(requested, card.total, encoder_bytes=encoder_bytes)


@pytest.mark.parametrize("canvas", [_whole_video_canvas, _segment_canvas], ids=["whole video", "segments"])
@pytest.mark.parametrize(
    ("requested", "card", "encoder_gib", "large"),
    [
        (True, CARD_12_GB, 0, True),
        (True, CARD_12_GB, 2, False),
        (True, CARD_16_GB, 2, True),
        (True, CARD_11_GB, 0, False),
        (False, CARD_16_GB, 0, False),
    ],
    ids=["12 GB card", "12 GB card beside an 8K encode", "16 GB card beside an 8K encode", "11 GB card", "not asked for"],
)
def test_a_whole_video_and_a_segment_get_the_same_canvas_on_a_card_with_a_desktop_on_it(
    tmp_path, canvas, requested, card, encoder_gib, large
):
    assert canvas(requested, card, encoder_gib * GIB, tmp_path) is large


def _save_whole_video_768_plan(resume_dir: Path) -> None:
    from jasna.ltx.plan import TrackPlan
    from jasna.ltx.resume_files import plans_to_arrays

    resume_dir.mkdir()
    crop = CropFrame((0, 0, 700, 700), (768, 768), (0, 0, 0, 0))
    polygon = np.array([[0, 0], [700, 0], [700, 700]], dtype=np.int32)
    plan = TrackPlan(0, 0, ((polygon,),), (1.0,), (Window(0, 0, 0, 1, (crop,)),), 88, "ltx")
    whole_video = resume_files.plans_file(resume_files.pts_key(*ltx_spans.WHOLE_VIDEO_PTS), resume_dir)
    np.savez(whole_video, frames=np.array(12), **plans_to_arrays([[plan]]))


def test_resume_replays_the_saved_whole_video_canvas_decision(tmp_path, memory_records):
    _save_whole_video_768_plan(tmp_path / "saved")

    assert vram_budget.whole_video_large_canvas(False, gpu_reading(16 << 30), tmp_path / "saved", encoder_bytes=0) is True
    assert [(dict(record.inputs)["saved"], record.outcome) for record in memory_records("large canvas")] == [
        ("768px", "768px")
    ]


@pytest.mark.parametrize(("free_gib", "encoder_gib"), [(8, 0), (10, 2)], ids=["short", "short beside the video encoder"])
def test_resume_of_saved_768_px_windows_fails_plainly_when_vram_is_short(tmp_path, memory_records, free_gib, encoder_gib):
    _save_whole_video_768_plan(tmp_path / "saved")
    with pytest.raises(RuntimeError, match="768 px"):
        vram_budget.whole_video_large_canvas(
            True, gpu_reading(free_gib << 30), tmp_path / "saved", encoder_bytes=encoder_gib << 30
        )
    assert [record.outcome for record in memory_records("large canvas")] == ["refused"]


def test_the_canvas_decisions_log_what_they_read(tmp_path, memory_records):
    """A 16 GB card on Windows beside an 8K encode: CUDA sees 14 GiB free, NVML 12 GiB, as other programs hold the
    rest; a segment counts a desktop on the card instead."""
    reading = GpuReading(total=16 * GIB, view=14 * GIB, device_free=12 * GIB)
    whole_video = vram_budget.whole_video_large_canvas(True, reading, tmp_path / "saved", encoder_bytes=2 * GIB)
    segment = vram_budget.segment_large_canvas(True, reading.total, encoder_bytes=2 * GIB)

    assert memory_records("large canvas") == [MemoryRecord("decision", "large canvas", (
        ("requested", True), ("free", 12 * GIB), ("view", 14 * GIB), ("device_free", 12 * GIB), ("total", 16 * GIB),
        ("encoder", 2 * GIB), ("needs", LTX_LARGE_CANVAS_MIN_FREE_BYTES), ("saved", "none"),
    ), "768px" if whole_video else "512px")]
    assert memory_records("segment large canvas") == [MemoryRecord("decision", "segment large canvas", (
        ("requested", True), ("total", 16 * GIB), ("desktop", vram_budget.SEGMENT_DESKTOP_ALLOWANCE_BYTES),
        ("encoder", 2 * GIB), ("needs", LTX_LARGE_CANVAS_MIN_FREE_BYTES),
    ), "768px" if segment else "512px")]


def test_a_segment_decode_budget_logs_each_canvas_budget_it_fixed(memory_records):
    budget = vram_budget.segment_decode_budget(12 * GIB, encoder_bytes=GIB)

    assert [(dict(record.inputs)["canvas"], record.outcome) for record in memory_records("segment decode budget")] == [
        ("512px", budget(512) // MIB * MIB), ("768px", budget(768) // MIB * MIB)
    ]
