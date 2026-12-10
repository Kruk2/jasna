from pathlib import Path

import numpy as np
import pytest
import torch

from factories import gpu_reading
from jasna.gpu_memory import MIB, GpuReading, MemoryRecord
from jasna.ltx import resume_files, vram_budget
from jasna.ltx import spans as ltx_spans
from jasna.ltx.camera import CropFrame
from jasna.ltx.windows import Window
from jasna.memory_costs import (
    DECODE_BUDGET_EXACT_BELOW, DECODE_BUDGET_STEP, GIB, LTX_LARGE_CANVAS_MIN_FREE, SEGMENT_DECODER_WEIGHTS,
    SEGMENT_DESKTOP_ALLOWANCE,
)


def test_segment_decode_budget_never_shrinks_as_the_gpu_grows():
    budgets = [vram_budget.segment_decode_budget(total, encoder_bytes=0) for total in range(4 << 30, 33 << 30, 1 << 28)]
    for canvas in (512, 768):
        sizes = [budget(canvas) for budget in budgets]
        assert sizes == sorted(sizes)


@pytest.mark.parametrize("card_gb", [
    pytest.param(6, marks=pytest.mark.xfail(strict=True, reason="the 6 GB tier was set without the allowance")),
    8, 10, 11, 12, 16, 20, 24, 32, 48,
])
def test_a_segment_decode_fits_on_the_card_beside_the_desktop_allowance(card_gb):
    """A segment's fixed decode budget at the canvas it picks, the decoder's weights included, fits on the card
    beside what segments count as held by the desktop and other programs. On an 8 GB card a budget past that
    left no room for BasicVSR++ and NVENC (#697)."""
    total = card_gb * GIB - 256 * MIB
    canvas = 768 if vram_budget.segment_large_canvas(True, total, encoder_bytes=0) else 512
    budget = vram_budget.segment_decode_budget(total, encoder_bytes=0)(canvas)
    assert budget + SEGMENT_DECODER_WEIGHTS.bytes + SEGMENT_DESKTOP_ALLOWANCE.bytes <= total


@pytest.mark.parametrize("large_canvas,free,stays", [
    (False, 2 << 30, True),
    (True, LTX_LARGE_CANVAS_MIN_FREE.bytes, True),
    (True, LTX_LARGE_CANVAS_MIN_FREE.bytes - 1, False),
])
def test_an_idle_worker_stays_through_the_canvas_reading_only_when_it_cannot_change_the_canvas(
    memory_records, large_canvas, free, stays
):
    assert vram_budget.idle_worker_may_stay(large_canvas, gpu_reading(free + (2 << 30)), encoder_bytes=2 << 30) is stays
    assert [record.outcome for record in memory_records("idle worker")] == ["stays" if stays else "stops"]


def test_a_free_vram_budget_holds_still_within_a_step_and_stays_exact_where_rounding_could_drop_a_tile(monkeypatch):
    """Each tile shape is a compiled decoder graph, so free VRAM wandering within one step keeps one budget (#690);
    a small figure stays exact, so the step never drops a decode the smallest tiles would fit."""
    free = {"now": 0}
    monkeypatch.setattr(vram_budget, "read_gpu_memory", lambda device: gpu_reading(free["now"]))
    budget = vram_budget.free_vram_budget(torch.device("cuda"))

    def budget_at(reading):
        free["now"] = reading
        return budget(512)

    budgets = {reading: budget_at(reading) for reading in range(0, 24 * GIB, 37 * MIB + 1)}
    step, exact_below = DECODE_BUDGET_STEP.bytes, DECODE_BUDGET_EXACT_BELOW.bytes

    assert all(budget == reading for reading, budget in budgets.items() if reading < exact_below)
    rounded = {reading: budget for reading, budget in budgets.items() if reading >= exact_below}
    assert all(exact_below <= budget <= reading < budget + step for reading, budget in rounded.items())
    assert all(len({budget for reading, budget in rounded.items() if reading // step == one}) == 1
               for one in {reading // step for reading in rounded})


def _whole_video_canvas(requested, total, encoder_bytes, tmp_path):
    reading = GpuReading(total=total, view=total - SEGMENT_DESKTOP_ALLOWANCE.bytes)
    return vram_budget.whole_video_large_canvas(requested, reading, tmp_path / "saved", encoder_bytes=encoder_bytes)


def _segment_canvas(requested, total, encoder_bytes, tmp_path):
    return vram_budget.segment_large_canvas(requested, total, encoder_bytes=encoder_bytes)


@pytest.mark.parametrize("requested", [True, False])
@pytest.mark.parametrize("encoder_bytes", [0, 1900 * MIB, 3800 * MIB], ids=["up to 4K", "8-bit 8K", "8K beside LTX"])
def test_a_whole_video_and_a_segment_get_the_same_canvas_on_a_card_with_a_desktop_on_it(
    tmp_path, requested, encoder_bytes
):
    """A whole video reads what the card has free beside a desktop; a segment counts the desktop allowance off the
    card's size: on every card they pick the same canvas."""
    needs = LTX_LARGE_CANVAS_MIN_FREE.bytes + SEGMENT_DESKTOP_ALLOWANCE.bytes + encoder_bytes
    totals = [*range(6 * GIB, 33 * GIB, 256 * MIB), needs - 1, needs]
    whole_video = [_whole_video_canvas(requested, total, encoder_bytes, tmp_path) for total in totals]
    assert whole_video == [_segment_canvas(requested, total, encoder_bytes, tmp_path) for total in totals]
    assert set(whole_video) == ({True, False} if requested else {False})


def test_a_12_gb_card_with_a_desktop_on_it_gets_the_768_px_canvas(tmp_path):
    """The 12 GB card the 768 px threshold was measured on had ~9.7 GiB free beside its desktop (#489)."""
    total, free = int(11.99 * GIB), int(9.7 * GIB)
    whole_video = vram_budget.whole_video_large_canvas(True, GpuReading(total, free), tmp_path / "saved", encoder_bytes=0)
    assert (whole_video, vram_budget.segment_large_canvas(True, total, encoder_bytes=0)) == (True, True)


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
        ("encoder", 2 * GIB), ("needs", LTX_LARGE_CANVAS_MIN_FREE.bytes), ("saved", "none"),
    ), "768px" if whole_video else "512px")]
    assert memory_records("segment large canvas") == [MemoryRecord("decision", "segment large canvas", (
        ("requested", True), ("total", 16 * GIB), ("desktop", SEGMENT_DESKTOP_ALLOWANCE.bytes),
        ("encoder", 2 * GIB), ("needs", LTX_LARGE_CANVAS_MIN_FREE.bytes),
    ), "768px" if segment else "512px")]


def test_a_segment_decode_budget_logs_each_canvas_budget_it_fixed(memory_records):
    budget = vram_budget.segment_decode_budget(12 * GIB, encoder_bytes=GIB)

    assert [(dict(record.inputs)["canvas"], record.outcome) for record in memory_records("segment decode budget")] == [
        ("512px", budget(512) // MIB * MIB), ("768px", budget(768) // MIB * MIB)
    ]
