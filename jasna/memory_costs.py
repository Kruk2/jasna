"""The memory cost table: the sizes, reserves and shares Jasna's VRAM and RAM decisions take, each
with its provenance, so a figure a card was measured on reads apart from one nothing backs yet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GIB = 1 << 30
MIB = 1 << 20

Basis = Literal["measured", "derived", "assumed", "not retuned"]


@dataclass(frozen=True)
class Provenance:
    """Where a memory figure comes from. ``measured``: the card and day, and what was measured.
    ``derived``: the figures it follows from. ``assumed``: why it was picked; no measurement backs
    it. ``not retuned``: set from a measurement that has changed since; it keeps its value until it
    is measured again."""

    basis: Basis
    source: str


@dataclass(frozen=True)
class Cost:
    """A memory figure in bytes and where it comes from."""

    bytes: int
    provenance: Provenance


@dataclass(frozen=True)
class SegmentDecodeTier:
    """A segment render's window decode budget per canvas on a card of at least ``least_total``
    bytes, the decoder's weights included."""

    least_total: int
    plan_canvas: int
    large_canvas: int


@dataclass(frozen=True)
class SegmentDecodeBudgets:
    """Segment decode budgets by the card's size, largest card first."""

    tiers: tuple[SegmentDecodeTier, ...]
    provenance: Provenance

    def for_card(self, total: int) -> SegmentDecodeTier:
        return next(tier for tier in self.tiers if total >= tier.least_total)


LTX_LARGE_CANVAS_MIN_FREE = Cost(9 * GIB, Provenance(
    "measured",
    "RTX 5070 12 GB, 2026-11-15: 768 px windows complete with ~9.7 GiB free at ~2.2x the 512 px time; "
    "under ~7.5 GiB the small decode tiles slow sharply; the LTX worker takes ~0.5 GiB beyond the figure "
    "read before it starts",
))
"""VRAM a run needs free for LTX to use 768 px windows (``vram_budget.large_canvas_fits``); a 12 GB
card with a desktop on it has ~9.7 GiB. With less, more transformer blocks stream from RAM and decode
tiles shrink."""

SEGMENT_DESKTOP_ALLOWANCE = Cost(5 * GIB // 2, Provenance(
    "assumed", "one figure behind it: a 12 GB card with a desktop on it has ~2.3 GiB in use",
))
"""VRAM a segment render counts as held by the desktop and other programs. Its 768 px decision must
be the same every run, so it takes this off the GPU's size instead of reading the free VRAM."""

SEGMENT_DECODE_BUDGETS = SegmentDecodeBudgets(
    (
        SegmentDecodeTier(22 * GIB, 8 * GIB, 16 * GIB),
        SegmentDecodeTier(15 * GIB, 8 * GIB, 10 * GIB),
        SegmentDecodeTier(9 * GIB, 6 * GIB, 8 * GIB),
        SegmentDecodeTier(7 * GIB, 5 * GIB, 8 * GIB),
        SegmentDecodeTier(0, 4 * GIB, 8 * GIB),
    ),
    Provenance(
        "assumed",
        "8 GiB decodes a 512 px window in one tile and 16 GiB a 768 px one, both with room to spare; 5 GiB "
        "keeps an 8 GB card's whole job under 7 GiB beside BasicVSR++ and NVENC (#697), and a 6 GB card gets "
        "less again; no tier was measured",
    ),
)

SEGMENT_DECODER_WEIGHTS = Cost(GIB, Provenance(
    "measured", "RTX 5090, 2026-12-07: the decoder's weights take 0.8 GiB",
))
"""What a segment budget sets aside for the decoder's weights: the tile chooser takes a budget read
after they loaded, which already leaves them out."""

DECODE_BUDGET_STEP = Cost(512 * MIB, Provenance(
    "assumed", "coarse enough that free VRAM wandering on an 8 GB card keeps one tile layout (#690)",
))
"""What a free-VRAM decode budget is rounded down to: each tile shape is a compiled decoder graph."""

DECODE_BUDGET_EXACT_BELOW = Cost(4 * GIB, Provenance(
    "not retuned",
    "set above the ~3.3 GiB the smallest 512 px tiles needed; since the decoder rework of 2026-12-07 they "
    "need ~1.9 GiB",
))
"""Free VRAM under which a decode budget stays the exact figure, so the rounding step never drops a
decode that the smallest tiles would fit."""

DENOISE_ACTIVATION_RESERVE = Cost(3 * GIB, Provenance(
    "assumed", "set with the first LTX release; no denoise peak was measured",
))
"""VRAM the resident transformer blocks leave for the denoise's activations, beside the two slots
that streamed blocks pass through."""

_TRANSFORMER_WIDTH = 4096
_FEED_FORWARD_WIDTH = 16384

_DENOISE_WINDOW_STATE = Provenance(
    "derived", "the transformer's width: two bf16 vectors of 4096 values per token and pass",
)
_DENOISE_WINDOW_WORKSPACE = Provenance(
    "assumed", "ten times one pass's window state plus three fp32 feed-forward chunks; no denoise peak was measured",
)


def denoise_window_state(tokens: int, *, stg: bool) -> Cost:
    """Hidden states one denoise window keeps between transformer blocks: the conditional pass, plus
    the perturbed one with STG."""
    return Cost((2 if stg else 1) * 2 * tokens * _TRANSFORMER_WIDTH * 2, _DENOISE_WINDOW_STATE)


def denoise_window_workspace(tokens: int, *, feed_forward_chunk_rows: int) -> Cost:
    """Transient activations of one denoise window inside one transformer block, whose feed-forward
    runs ``feed_forward_chunk_rows`` tokens at a time."""
    return Cost(
        2 * tokens * _TRANSFORMER_WIDTH * 2 * 10 + feed_forward_chunk_rows * _FEED_FORWARD_WIDTH * 4 * 3,
        _DENOISE_WINDOW_WORKSPACE,
    )
