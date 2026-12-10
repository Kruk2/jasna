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
from jasna.session_config import LTX_LARGE_CANVAS_MIN_FREE_BYTES

logger = logging.getLogger(__name__)

DecodeBudget = Callable[[int], int]


@dataclass(frozen=True)
class FixedDecodeBudget:
    """A decode budget per canvas that is the same whatever VRAM is free, so handing cached
    memory back to the driver before a decode cannot raise it."""

    bytes_per_canvas: Mapping[int, int]

    def __call__(self, canvas: int) -> int:
        return self.bytes_per_canvas[canvas]


SEGMENT_DESKTOP_ALLOWANCE_BYTES = 5 << 29
"""VRAM a segment render counts as held by the desktop and other programs. Its 768 px decision
must be the same every run, so it takes this off the GPU's size instead of reading the free
VRAM; a 12 GB card with a desktop on it has ~2.3 GiB in use."""


SEGMENT_DECODE_BUDGETS = (
    (22 << 30, {PLAN_CANVAS: 8 << 30, LARGE_CANVAS: 16 << 30}),
    (15 << 30, {PLAN_CANVAS: 8 << 30, LARGE_CANVAS: 10 << 30}),
    (9 << 30, {PLAN_CANVAS: 6 << 30, LARGE_CANVAS: 8 << 30}),
    (7 << 30, {PLAN_CANVAS: 5 << 30, LARGE_CANVAS: 8 << 30}),
    (0, {PLAN_CANVAS: 4 << 30, LARGE_CANVAS: 8 << 30}),
)
"""(least total VRAM, decode budget per canvas, the decoder's weights included): 8 GiB decodes a
512 window in one tile, 16 GiB a 768 window (both with room to spare); 5 GiB keeps an 8 GB
card's whole job under 7 GiB while BasicVSR++ and NVENC share it (#697), and a 6 GB card gets
less again for the same reason."""


SEGMENT_DECODER_WEIGHTS_BYTES = 1 << 30
"""What a segment budget sets aside for the decoder's weights (0.8 GiB): the tile chooser takes
a budget read after they loaded, which already leaves them out."""


DECODE_BUDGET_STEP_BYTES = 512 << 20


DECODE_BUDGET_EXACT_BELOW = 4 << 30


@dataclass(frozen=True)
class FreeVramBudget:
    """A decode budget read from the free VRAM at each window."""

    device: torch.device

    def granted(self, canvas: int) -> tuple[int, GpuReading]:
        """The budget for a ``canvas`` window and the reading it came from."""
        reading = read_gpu_memory(self.device)
        free = reading.usable
        rounded = free // DECODE_BUDGET_STEP_BYTES * DECODE_BUDGET_STEP_BYTES
        return (rounded if rounded >= DECODE_BUDGET_EXACT_BELOW else free), reading

    def __call__(self, canvas: int) -> int:
        return self.granted(canvas)[0]


def free_vram_budget(device: torch.device) -> FreeVramBudget:
    """Free VRAM rounded down to ``DECODE_BUDGET_STEP_BYTES``: decode tiling follows the budget and
    each tile shape is a compiled graph, so an exact figure that wanders (8 GB cards) runs past
    the compile limit (#690). Under ``DECODE_BUDGET_EXACT_BELOW`` the exact figure stays, so the
    step never drops a decode that the smallest tiles (~1.9 GiB at 512) would fit."""
    return FreeVramBudget(device)


def segment_decode_budget(total_bytes: int, *, encoder_bytes: int) -> FixedDecodeBudget:
    """A decode budget fixed by the GPU's size, so a segment's tile layout (and pixels) never
    depend on the VRAM free at that moment, less the ``encoder_bytes`` the fragment encoder
    holds beside the decode: the budgets were set with an encode of 4K or less on the card (#923)."""
    budgets = next(budgets for least, budgets in SEGMENT_DECODE_BUDGETS if total_bytes >= least)
    fixed = FixedDecodeBudget({canvas: size - encoder_bytes - SEGMENT_DECODER_WEIGHTS_BYTES
                               for canvas, size in budgets.items()})
    for canvas, size in budgets.items():
        log_memory_decision("segment decode budget", fixed(canvas), canvas=f"{canvas}px", total=total_bytes,
                            table=size, encoder=encoder_bytes, weights=SEGMENT_DECODER_WEIGHTS_BYTES)
    return fixed


def large_canvas_fits(requested: bool, available_bytes: int) -> bool:
    """The 768 px rule of every run: asked for, and ``LTX_LARGE_CANVAS_MIN_FREE_BYTES`` of VRAM
    available to LTX. Each kind of run says what is available to it."""
    return requested and available_bytes >= LTX_LARGE_CANVAS_MIN_FREE_BYTES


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
                        **beside_it.figures(), encoder=encoder_bytes, needs=LTX_LARGE_CANVAS_MIN_FREE_BYTES)
    return stays


def whole_video_large_canvas(requested: bool, reading: GpuReading, resume_dir: Path, *, encoder_bytes: int) -> bool:
    """The 768 px decision of a whole-video run: saved work keeps the one it was made with,
    else the free VRAM of ``reading``, taken before the job's LTX worker started, decides, less the
    ``encoder_bytes`` the video encoder will hold beside LTX (#790)."""
    beside_encoder = reading.usable - encoder_bytes
    saved = read_plans(plans_file(pts_key(*WHOLE_VIDEO_PTS), resume_dir))

    def decided(outcome: str) -> None:
        log_memory_decision("large canvas", outcome, requested=requested, **reading.figures(), encoder=encoder_bytes,
                            needs=LTX_LARGE_CANVAS_MIN_FREE_BYTES,
                            saved="none" if saved is None else _canvas_name(saved.large_canvas))

    if saved is None:
        large = _large_canvas_or_warning(requested, beside_encoder)
        decided(_canvas_name(large))
        return large
    if saved.large_canvas and not large_canvas_fits(True, beside_encoder):
        decided("refused")
        raise RuntimeError(
            f"The saved LTX work for this video uses 768 px windows, which need "
            f"{LTX_LARGE_CANVAS_MIN_FREE_BYTES / 2**30:.0f} GiB of free GPU memory beside the video encoder; "
            f"{beside_encoder / 2**30:.1f} GiB is free. Close other programs that use the GPU and try again."
        )
    decided(_canvas_name(saved.large_canvas))
    return saved.large_canvas


def segment_large_canvas(requested: bool, total_bytes: int, *, encoder_bytes: int) -> bool:
    """The 768 px decision for segments, the same every run: the GPU's size decides, less
    ``SEGMENT_DESKTOP_ALLOWANCE_BYTES`` and the ``encoder_bytes`` the fragment encoder holds."""
    large = _large_canvas_or_warning(requested, total_bytes - SEGMENT_DESKTOP_ALLOWANCE_BYTES - encoder_bytes)
    log_memory_decision("segment large canvas", _canvas_name(large), requested=requested, total=total_bytes,
                        desktop=SEGMENT_DESKTOP_ALLOWANCE_BYTES, encoder=encoder_bytes,
                        needs=LTX_LARGE_CANVAS_MIN_FREE_BYTES)
    return large
