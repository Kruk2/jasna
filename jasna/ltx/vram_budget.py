# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The VRAM decisions of an LTX run: the 768 px canvas and the window decode budget."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from jasna.gpu_memory import GpuReading, log_memory_decision, read_gpu_memory
from jasna.ltx.camera import PLAN_CANVAS
from jasna.ltx.plan import LARGE_CANVAS
from jasna.ltx.resume_files import plans_file, pts_key, read_plans
from jasna.ltx.spans import WHOLE_VIDEO_PTS
from jasna.memory_costs import (
    DECODE_BUDGET_EXACT_BELOW, DECODE_BUDGET_STEP, LTX_LARGE_CANVAS_MIN_FREE, SEGMENT_DECODE_BUDGETS,
    SEGMENT_DECODER_WEIGHTS, SEGMENT_DESKTOP_ALLOWANCE,
)

logger = logging.getLogger(__name__)

DecodeBudget = Callable[[int], int]


@dataclass(frozen=True)
class FixedDecodeBudget:
    """A decode budget per canvas that is the same whatever VRAM is free, so handing cached
    memory back to the driver before a decode cannot raise it."""

    bytes_per_canvas: Mapping[int, int]

    def __call__(self, canvas: int) -> int:
        return self.bytes_per_canvas[canvas]


@dataclass(frozen=True)
class FreeVramBudget:
    """A decode budget read from the free VRAM at each window, never above the job's memory plan ``grant``
    for it: a reading taken before the compose pass's video encoder, reader, effects and frames in flight
    took their memory would give a decode what they are about to claim."""

    device: torch.device
    grant: int

    def granted(self, canvas: int) -> tuple[int, GpuReading]:
        """The budget for a ``canvas`` window and the reading it came from."""
        reading = read_gpu_memory(self.device)
        free = max(0, min(reading.usable, self.grant))
        rounded = free // DECODE_BUDGET_STEP.bytes * DECODE_BUDGET_STEP.bytes
        return (rounded if rounded >= DECODE_BUDGET_EXACT_BELOW.bytes else free), reading

    def __call__(self, canvas: int) -> int:
        return self.granted(canvas)[0]


def free_vram_budget(device: torch.device, grant: int) -> FreeVramBudget:
    """Free VRAM, at most ``grant``, rounded down to ``DECODE_BUDGET_STEP``: decode tiling follows the
    budget and each tile shape is a compiled graph, so an exact figure that wanders (8 GB cards) runs
    past the compile limit (#690). Under ``DECODE_BUDGET_EXACT_BELOW`` the exact figure stays, so the
    step never drops a decode that the smallest tiles would fit."""
    return FreeVramBudget(device, grant)


def segment_decode_budget(total_bytes: int, *, encoder_bytes: int) -> FixedDecodeBudget:
    """A decode budget fixed by the GPU's size, so a segment's tile layout (and pixels) never
    depend on the VRAM free at that moment, less the ``encoder_bytes`` the fragment encoder
    holds beside the decode: the budgets were set with an encode of 4K or less on the card (#923)."""
    tier = SEGMENT_DECODE_BUDGETS.for_card(total_bytes)
    budgets = {PLAN_CANVAS: tier.plan_canvas, LARGE_CANVAS: tier.large_canvas}
    # The desktop allowance applies even below the smallest measured tier. A positive
    # budget below the smallest tile still takes the existing over-budget fallback.
    room = total_bytes - SEGMENT_DESKTOP_ALLOWANCE.bytes
    fixed = FixedDecodeBudget({
        canvas: max(1, min(size, room) - encoder_bytes - SEGMENT_DECODER_WEIGHTS.bytes)
        for canvas, size in budgets.items()
    })
    for canvas, size in budgets.items():
        log_memory_decision("segment decode budget", fixed(canvas), canvas=f"{canvas}px", total=total_bytes,
                            table=size, encoder=encoder_bytes, weights=SEGMENT_DECODER_WEIGHTS.bytes)
    return fixed


def large_canvas_fits(requested: bool, available_bytes: int) -> bool:
    """The 768 px rule of every run: asked for, and ``LTX_LARGE_CANVAS_MIN_FREE`` of VRAM available
    to LTX. Each kind of run says what is available to it."""
    return requested and available_bytes >= LTX_LARGE_CANVAS_MIN_FREE.bytes


def _large_canvas_or_warning(requested: bool, available_bytes: int) -> bool:
    fits = large_canvas_fits(requested, available_bytes)
    if requested and not fits:
        logger.warning("LTX: %.1f GiB of VRAM available, restoring large mosaics at 512 px", available_bytes / 2**30)
    return fits


def _canvas_name(large: bool) -> str:
    return f"{LARGE_CANVAS if large else PLAN_CANVAS}px"


def idle_worker_may_stay(large_canvas_requested: bool, beside_it: GpuReading, *, encoder_bytes: int) -> bool:
    """Whether the idle LTX worker the previous job left running may stay while a whole-video
    job reads the free VRAM that decides its 768 px canvas. That figure is read with no worker
    running, and beside an idle one it is short by what the worker holds (~1 GiB): it stays when
    768 px is not asked for, or the short figure ``beside_it``, less the ``encoder_bytes`` the video
    encoder will hold, fits it anyway."""
    stays = not large_canvas_requested or large_canvas_fits(True, beside_it.usable - encoder_bytes)
    log_memory_decision("idle worker", "stays" if stays else "stops", requested=large_canvas_requested,
                        **beside_it.figures(), encoder=encoder_bytes, needs=LTX_LARGE_CANVAS_MIN_FREE.bytes)
    return stays


def whole_video_large_canvas(requested: bool, reading: GpuReading, resume_dir: Path, *, encoder_bytes: int) -> bool:
    """The 768 px decision of a whole-video run: saved work keeps the one it was made with,
    else the free VRAM of ``reading``, taken before the job's LTX worker started, decides, less the
    ``encoder_bytes`` the video encoder will hold beside LTX (#790)."""
    beside_encoder = reading.usable - encoder_bytes
    saved = read_plans(plans_file(pts_key(*WHOLE_VIDEO_PTS), resume_dir))

    def decided(outcome: str) -> None:
        log_memory_decision("large canvas", outcome, requested=requested, **reading.figures(), encoder=encoder_bytes,
                            needs=LTX_LARGE_CANVAS_MIN_FREE.bytes,
                            saved="none" if saved is None else _canvas_name(saved.large_canvas))

    if saved is None:
        large = _large_canvas_or_warning(requested, beside_encoder)
        decided(_canvas_name(large))
        return large
    if saved.large_canvas and not large_canvas_fits(True, beside_encoder):
        decided("refused")
        raise RuntimeError(
            f"The saved LTX work for this video uses 768 px windows, which need "
            f"{LTX_LARGE_CANVAS_MIN_FREE.bytes / 2**30:.0f} GiB of free GPU memory beside the video encoder; "
            f"{beside_encoder / 2**30:.1f} GiB is free. Close other programs that use the GPU and try again."
        )
    decided(_canvas_name(saved.large_canvas))
    return saved.large_canvas


def segment_large_canvas(requested: bool, total_bytes: int, *, encoder_bytes: int) -> bool:
    """The 768 px decision for segments, the same every run: the GPU's size decides, less
    ``SEGMENT_DESKTOP_ALLOWANCE`` and the ``encoder_bytes`` the fragment encoder holds."""
    large = _large_canvas_or_warning(requested, total_bytes - SEGMENT_DESKTOP_ALLOWANCE.bytes - encoder_bytes)
    log_memory_decision("segment large canvas", _canvas_name(large), requested=requested, total=total_bytes,
                        desktop=SEGMENT_DESKTOP_ALLOWANCE.bytes, encoder=encoder_bytes,
                        needs=LTX_LARGE_CANVAS_MIN_FREE.bytes)
    return large
