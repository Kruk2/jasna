# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import sys

import pytest
import torch

from factories import gpu_reading, parsed_memory_record, session_config
from jasna.accelerator import AcceleratorVendor
from jasna.gpu_memory import GpuReading, RamReading, format_record, memory_plan_followed
from jasna.ltx import compose_pass, vram_budget
from jasna.media.encoder_options import SPECS_BY_ENCODER_VENDOR, nvenc_vram_bytes
from jasna.memory_costs import GIB, MIB
from jasna.session_factory import job_memory_plan

ROOMY_RAM = RamReading(total=64 * GIB, left=48 * GIB)


def _plan(reading, models=frozenset({"ltx"}), *, source_size=(1920, 1080), encoder_bytes=0, ram=ROOMY_RAM, **config):
    return job_memory_plan(session_config(**config), frozenset(models), source_size=source_size, reading=reading,
                           ram=ram, video_encoder_bytes=encoder_bytes)


def _check_lines(memory_records, name):
    return [format_record(record) for record in memory_records(name) if record.kind == "check"]


def _nvenc_bytes(width, height):
    spec = SPECS_BY_ENCODER_VENDOR[AcceleratorVendor.NVIDIA]["hevc"]
    return nvenc_vram_bytes(spec, spec.default_options, width=width, height=height)


@pytest.mark.parametrize(("models", "passes"), [
    ({"ltx"}, ["scan", "encode", "denoise", "compose"]),
    ({"ltx", "basicvsrpp"}, ["scan", "encode", "denoise", "compose", "restore"]),
    ({"basicvsrpp"}, ["restore"]),
    ({"none"}, ["write"]),
], ids=["ltx", "ltx and basicvsrpp segments", "basicvsrpp", "no model"])
def test_a_job_plans_the_passes_of_the_models_it_runs(models, passes):
    plan = _plan(gpu_reading(16 * GIB), models)

    assert [plan_pass.name for plan_pass in plan.passes] == passes


@pytest.mark.parametrize(("decode_backend", "reading_passes"), [
    ("auto", ["scan", "encode", "compose"]),
    ("pyav-sw", []),
])
def test_the_passes_that_read_the_video_count_its_decoder_on_the_gpu(decode_backend, reading_passes):
    plan = _plan(gpu_reading(16 * GIB), decode_backend=decode_backend)

    assert [plan_pass.name for plan_pass in plan.passes
            if "video_decoder" in [holder.name for holder in plan_pass.holders]] == reading_passes


def test_a_pass_logs_its_holders_and_what_they_leave_the_decode(memory_records):
    _plan(gpu_reading(12 * GIB), encoder_bytes=512 * MIB).log()

    assert [format_record(record) for record in memory_records("compose")] == [
        "memory plan compose: usable=12288MiB detector=unmeasured video_decoder=62MiB decoder=1024MiB "
        "video_encoder=512MiB frames_in_flight=142MiB decode=10547MiB -> within"
    ]


@pytest.mark.parametrize("card_gib", [8, 12, 16, 32])
@pytest.mark.parametrize("requested", [True, False])
def test_a_whole_video_768_decision_stays_within_its_plan(tmp_path, memory_records, card_gib, requested):
    reading = gpu_reading(card_gib * GIB - GIB)
    plan = _plan(reading, ltx_large_canvas=requested)

    with memory_plan_followed(plan.check):
        large = vram_budget.whole_video_large_canvas(requested, reading, tmp_path, encoder_bytes=0)

    assert large is (requested and card_gib > 8)
    assert [record.kind for record in memory_records("large canvas")] == ["decision"]


def _segment_decisions(total: int) -> list[int | bool]:
    budget = vram_budget.segment_decode_budget(total, encoder_bytes=0)
    large = vram_budget.segment_large_canvas(True, total, encoder_bytes=0)
    return [large, compose_pass._decode_free_bytes(budget, 768 if large else 512, lambda: None)]


@pytest.mark.parametrize("card_gib", [8, 12, 16, 24])
def test_a_segment_decode_budget_fits_what_the_card_has_free_beside_the_desktop(memory_records, card_gib):
    """The card is read with the desktop's share of it held, as segments count it. A 6 GB card's budget leaves
    nothing for the video decoder and the frames in flight."""
    total = card_gib * GIB - 256 * MIB
    plan = _plan(GpuReading(total=total, view=total - 5 * GIB // 2), encoder_bytes=None)
    plain = _segment_decisions(total)

    with memory_plan_followed(plan.check):
        followed = _segment_decisions(total)

    assert followed == plain
    assert _check_lines(memory_records, "decode budget") == []


def test_a_plan_checks_only_the_decisions_taken_while_its_job_runs(memory_records):
    """Another program holds 512 MiB beyond the desktop's share, so the 6 GB tier's budget is over the plan."""
    total = 6 * GIB - 256 * MIB
    plan = _plan(GpuReading(total=total, view=total - 3 * GIB), encoder_bytes=None)
    with memory_plan_followed(plan.check):
        _segment_decisions(total)

    _segment_decisions(total)

    assert _check_lines(memory_records, "decode budget") == [
        "memory check decode budget: granted=1587MiB taken=2304MiB pass=compose -> over"
    ]


@pytest.mark.parametrize(("free_gib", "checks"), [
    (30, []),
    (16, ["memory check resident blocks: granted=13312MiB taken=20420MiB pass=denoise -> over"]),
])
def test_resident_blocks_are_checked_with_their_streaming_slots(free_gib, checks):
    record = parsed_memory_record(
        "memory decision resident blocks: free=30720MiB view=30720MiB total=32607MiB allocatable=27000MiB "
        "reserve=3072MiB slots=420MiB blocks=20000MiB -> 48/48 resident"
    )

    check = _plan(gpu_reading(free_gib * GIB)).check(record)

    assert ([] if check is None else [format_record(check)]) == checks


def test_a_768_decision_that_left_out_an_8k_encoder_is_flagged():
    """#790: the 768 px canvas was taken from the free VRAM without the 8K NVENC encode beside it."""
    record = parsed_memory_record(
        "memory decision large canvas: requested=yes free=9728MiB view=9728MiB total=12288MiB encoder=0MiB "
        "needs=9216MiB saved=none -> 768px"
    )

    check = _plan(gpu_reading(9728 * MIB), source_size=(7680, 3840), encoder_bytes=_nvenc_bytes(7680, 3840)).check(record)

    assert check is not None and (check.outcome, dict(check.inputs)["pass"]) == ("over", "compose")


@pytest.mark.parametrize(("left_gib", "outcome"), [(20, "within"), (10, "over")])
def test_an_ltx_job_on_windows_plans_the_page_locked_blocks_against_the_commit_left(
    monkeypatch, memory_records, left_gib, outcome
):
    monkeypatch.setattr(sys, "platform", "win32")

    _plan(gpu_reading(16 * GIB), ram=RamReading(total=32 * GIB, left=left_gib * GIB)).log()

    assert [record.outcome for record in memory_records("ram")] == [outcome]


@pytest.mark.xfail(strict=True, reason="frame generation's VRAM is not measured (#973)")
def test_frame_generation_beside_a_4k_decode_on_an_8_gb_card_is_over_its_plan(memory_records):
    _plan(gpu_reading(7 * GIB), source_size=(3840, 2160), encoder_bytes=_nvenc_bytes(3840, 2160),
          frame_generation="2x").log()

    assert [record.outcome for record in memory_records("compose")] == ["over"]


@pytest.mark.xfail(strict=True, reason="BasicVSR++ beside a segment job's decode is not measured (#697)")
def test_basicvsrpp_beside_a_segment_decode_on_an_8_gb_card_is_flagged(memory_records):
    total = 8 * GIB - 256 * MIB
    plan = _plan(GpuReading(total=total, view=total - 5 * GIB // 2), encoder_bytes=None, ltx_auto_split_percent=50)

    with memory_plan_followed(plan.check):
        _segment_decisions(total)

    assert _check_lines(memory_records, "decode budget") != []


@pytest.mark.parametrize("started", ["none", "the encoder", "all"])
@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160), (8192, 4096)], ids=["1080p", "4K", "8K"])
@pytest.mark.parametrize("effects", [{}, {"frame_generation": "2x", "secondary_restoration": "rtx-super-res"}],
                         ids=["no effects", "frame generation and super resolution"])
def test_a_window_decode_leaves_the_compose_holders_not_started_yet_their_share(monkeypatch, started, size, effects):
    """#997, #1014: the first windows are read before the compose pass's writer side takes its memory. Whichever of
    its holders already run, a window gets the budget it gets once they all do, and never more than the card has."""
    plan = _plan(gpu_reading(16 * GIB), source_size=size, encoder_bytes=_nvenc_bytes(*size), **effects)
    (compose,) = [plan_pass for plan_pass in plan.passes if plan_pass.name == "compose"]
    sizes = {holder.name: holder.size or 0 for holder in compose.holders}
    running = {"none": {"decoder"}, "the encoder": {"decoder", "video_encoder"}, "all": set(sizes)}[started]
    free = {"now": compose.usable - sum(sizes[name] for name in running)}
    monkeypatch.setattr(vram_budget, "read_gpu_memory", lambda device: gpu_reading(free["now"]))
    budget = vram_budget.free_vram_budget(torch.device("cuda"), plan.grants["decode budget"].size)

    first = budget(512)
    free["now"] = compose.usable - sum(sizes.values())

    assert 0 < first == budget(512) <= free["now"]
