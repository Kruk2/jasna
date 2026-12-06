from pathlib import Path

import numpy as np
import pytest
import torch

from jasna.ltx import resume_files, vram_budget
from jasna.ltx import spans as ltx_spans
from jasna.ltx.camera import CropFrame
from jasna.ltx.windows import Window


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
    (True, vram_budget.LARGE_CANVAS_MIN_FREE_BYTES, True),
    (True, vram_budget.LARGE_CANVAS_MIN_FREE_BYTES - 1, False),
])
def test_an_idle_worker_stays_through_the_canvas_reading_only_when_it_cannot_change_the_canvas(large_canvas, free, stays):
    assert vram_budget.idle_worker_may_stay(large_canvas, free) is stays


def test_free_vram_budget_keeps_one_value_while_free_vram_wanders_within_a_step(monkeypatch):
    mib = 1 << 20
    free = iter((6144 * mib + 1, 6400 * mib, 6655 * mib, 6656 * mib))
    monkeypatch.setattr(vram_budget, "device_free_bytes", lambda device: next(free))
    budget = vram_budget.free_vram_budget(torch.device("cuda"))
    assert [budget(512) for _ in range(4)] == [6144 * mib, 6144 * mib, 6144 * mib, 6656 * mib]


def test_free_vram_budget_keeps_the_exact_figure_where_rounding_could_drop_a_fitting_tile(monkeypatch):
    mib = 1 << 20
    monkeypatch.setattr(vram_budget, "device_free_bytes", lambda device: 4000 * mib)
    assert vram_budget.free_vram_budget(torch.device("cuda"))(512) == 4000 * mib


def test_large_canvas_fits_a_12_gb_card_with_a_desktop_on_it():
    gib = 1 << 30
    assert vram_budget.large_canvas_fits(True, int(9.7 * gib))
    assert not vram_budget.large_canvas_fits(True, int(8.5 * gib))
    assert not vram_budget.large_canvas_fits(False, 30 * gib)


def test_segment_large_canvas_follows_the_gpu_size():
    gib = 1 << 30
    assert vram_budget.segment_large_canvas(True, 16 * gib)
    assert not vram_budget.segment_large_canvas(True, 12 * gib)
    assert not vram_budget.segment_large_canvas(False, 32 * gib)


def _save_whole_video_768_plan(resume_dir: Path) -> None:
    from jasna.ltx.plan import TrackPlan
    from jasna.ltx.resume_files import plans_to_arrays

    resume_dir.mkdir()
    crop = CropFrame((0, 0, 700, 700), (768, 768), (0, 0, 0, 0))
    polygon = np.array([[0, 0], [700, 0], [700, 700]], dtype=np.int32)
    plan = TrackPlan(0, 0, ((polygon,),), (1.0,), (Window(0, 0, 0, 1, (crop,)),), 88, "ltx")
    whole_video = resume_files.plans_file(resume_files.pts_key(*ltx_spans.WHOLE_VIDEO_PTS), resume_dir)
    np.savez(whole_video, frames=np.array(12), **plans_to_arrays([[plan]]))


@pytest.mark.parametrize(
    ("free_gib", "encoder_gib", "large"), [(8, 0, False), (9.7, 0, True), (9.7, 2, False)],
    ids=["too little free", "enough free", "enough free but the video encoder's share"],
)
def test_whole_video_canvas_without_saved_work_follows_the_vram_free_beside_the_video_encoder(
    tmp_path, free_gib, encoder_gib, large
):
    gib = 1 << 30
    assert vram_budget.whole_video_large_canvas(
        True, int(free_gib * gib), tmp_path / "saved", encoder_bytes=encoder_gib * gib) is large


def test_resume_replays_the_saved_whole_video_canvas_decision(monkeypatch, tmp_path):
    _save_whole_video_768_plan(tmp_path / "saved")
    monkeypatch.setattr(vram_budget, "large_canvas_fits", lambda *_a: pytest.fail("canvas decision repeated"))

    assert vram_budget.whole_video_large_canvas(False, 16 << 30, tmp_path / "saved", encoder_bytes=0) is True


@pytest.mark.parametrize(("free_gib", "encoder_gib"), [(8, 0), (10, 2)], ids=["short", "short beside the video encoder"])
def test_resume_of_saved_768_px_windows_fails_plainly_when_vram_is_short(tmp_path, free_gib, encoder_gib):
    _save_whole_video_768_plan(tmp_path / "saved")
    with pytest.raises(RuntimeError, match="768 px"):
        vram_budget.whole_video_large_canvas(True, free_gib << 30, tmp_path / "saved", encoder_bytes=encoder_gib << 30)
