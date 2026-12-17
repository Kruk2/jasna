# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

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
class Share:
    """A fraction of a memory figure and where it comes from."""

    numerator: int
    denominator: int
    provenance: Provenance

    def of(self, size: int) -> int:
        return size * self.numerator // self.denominator

    @property
    def fraction(self) -> float:
        return self.numerator / self.denominator


@dataclass(frozen=True)
class Count:
    """A number of events a memory decision waits for and where it comes from."""

    value: int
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

LINUX_LOAD_HEADROOM = Cost(3 * GIB, Provenance(
    "measured", "3060 12 GB, 2026-12-12: worker killed with 2070 MiB beyond streamed weights, passed with 3311 MiB",
))


def stream_budget(available: int, platform: str) -> int:
    """Linux needs physical headroom during loading. Windows already reports remaining commit."""
    return max(0, available - LINUX_LOAD_HEADROOM.bytes) if platform == "linux" else available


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

DECODE_TILE_SAFETY = Cost(GIB, Provenance(
    "assumed", "set with the first LTX release; no decode peak beyond the tile estimate was measured",
))
"""VRAM the decode tile chooser keeps out of a budget beside its own estimate of a tile's peak; the LTX
worker's decode leaves it to the app, whose compose runs beside it."""

GPU_WINDOWS_MIN_FREE = Cost(18 * GIB, Provenance(
    "not retuned",
    "RTX 5090 on Windows, 2026-11-09: set so the windows held on the GPU still left the 14.75 GiB that "
    "decoded a 768 px window in one tile; since the decoder rework of 2026-12-07 that takes 9.2 GiB",
))
"""Decode budget from which decoded windows stay on the GPU: a window only stays there while the
budget it was decoded with reaches this, so the ones held (~95 MB each at 512 px, ~210 MB at 768)
still leave every later decode one tile, no tile layout changes, and each frame skips uploading its
canvases. From it on, an allocator's cached blocks stay cached between decodes: freeing them could
change neither."""

VIDEO_DECODER_SURFACES = Count(21, Provenance(
    "assumed",
    "VALI's NVDEC options: 20 surfaces plus one extra frame, each an 8-bit NV12 frame of the video; not measured, "
    "and the FFmpeg GPU decoder was not checked",
))
"""Frames the GPU video decoder keeps while it reads a video."""


def video_decoder_vram(width: int, height: int) -> Cost:
    """VRAM the GPU video decoder holds reading a ``width`` x ``height`` video."""
    return Cost(VIDEO_DECODER_SURFACES.value * width * height * 3 // 2, VIDEO_DECODER_SURFACES.provenance)


READER_BATCHES_IN_FLIGHT = Count(3, Provenance(
    "derived", "video_decoder.BatchPrefetcher: one batch queued, one being decoded, one in the compose frame loop",
))
ENCODER_FRAMES_IN_FLIGHT = Count(12, Provenance(
    "derived", "video_encoder: ENCODE_BUFFER_SIZE (8) frames queued plus the 4 its EncodeOrder holds back",
))


def compose_frames_in_flight(source: tuple[int, int], output: tuple[int, int], batch_size: int) -> Cost:
    """RGB frames the compose pass holds on the GPU between its video reader (``batch_size`` frames a batch of the
    ``source`` size) and the video encoder's queue (frames of the ``output`` size), at most."""
    source_frame, output_frame = source[0] * source[1] * 3, output[0] * output[1] * 3
    return Cost(
        READER_BATCHES_IN_FLIGHT.value * batch_size * source_frame + ENCODER_FRAMES_IN_FLIGHT.value * output_frame,
        Provenance("derived", "READER_BATCHES_IN_FLIGHT and ENCODER_FRAMES_IN_FLIGHT uint8 RGB frames"),
    )


_COMPOSE_EFFECTS = Provenance(
    "assumed",
    "#997 (8 GB, 4K, 2026-12-14): the compose side took 2785 MiB after the first decode budget, ~500 MiB beyond "
    "the encoder, video decoder and frames in flight figures, for frame generation and RTX Super Resolution "
    "together; split evenly, neither measured alone",
)
FRAME_GENERATION_VRAM = Cost(256 * MIB, _COMPOSE_EFFECTS)
"""VRAM frame generation holds beside the video encoder."""

SUPER_RESOLUTION_VRAM = Cost(256 * MIB, _COMPOSE_EFFECTS)
"""VRAM RTX Super Resolution of LTX windows holds in the compose pass."""

SEED_PREVIEW_DECODE_HEADROOM = Cost(2 * GIB, Provenance("assumed", "no measurement behind it"))
"""VRAM a seed preview wants free beyond its decode budget to keep the transformer loaded."""

ENCODE_GPU_RESERVE = Cost(10 * GIB, Provenance(
    "measured",
    "RTX 5090, 2026-11-13: the encoder's activations reach ~5.7 GiB for a bf16 768 px window; an eager AMD "
    "encoder reserves up to ~8.3 GiB (card not recorded)",
))
"""VRAM an encode pass leaves free beside the window pixels it keeps on the GPU: the encoder's
activations."""

REFUSAL_RETRY_SHARE = Share(3, 4, Provenance(
    "assumed", "a quarter less each time the GPU refuses part of what it reported free (#839, #878)",
))
"""What a decode budget or a count of resident transformer blocks keeps on a retry after the GPU
refused an allocation."""

DECODE_SHARE_RAISE_AFTER = Count(4, Provenance(
    "derived",
    "one share step lower gives a 121-frame 512 px window 25-72 % more tiled pixels wherever it changes the "
    "tile layout (LTX 2.5 decoder, budgets 2.2-9 GiB, 2026-12-15); a refused raise wastes at most one "
    "window's decode, so trying one every 4 windows costs at most 25 % (#997)",
))
"""Windows on the same canvas before its decode budget share first goes back up one step."""

DECODE_SHARE_MAX_DOUBLINGS = Count(2, Provenance(
    "assumed",
    "wait 4, then 8, then at most 16 windows between raises to limit repeated retries without leaving "
    "a canvas in small tiles for hundreds of windows after temporary memory pressure (#997)",
))

PAGE_LOCK_RAM_SHARE = Share(1, 2, Provenance(
    "assumed", "Windows refuses to page-lock much more than about half the RAM (#495); the cap was not measured",
))
"""The share of the RAM Windows lets one process page-lock."""

PAGE_LOCK_MARGIN = Cost(2 * GIB, Provenance(
    "assumed", "keeps the CUDA driver locked memory for its own work under the Windows cap; not measured",
))
"""What the page-lock budget of streamed transformer weights stays under ``PAGE_LOCK_RAM_SHARE``:
once the cap is reached, every later CUDA call fails out of memory."""


def page_lock_budget(ram: int) -> int:
    """Bytes of streamed transformer weights Windows lets LTX page-lock on a PC with ``ram`` bytes of RAM."""
    return max(0, PAGE_LOCK_RAM_SHARE.of(ram) - PAGE_LOCK_MARGIN.bytes)


OFFLOADER_HEADROOM = Cost(750 * MIB, Provenance("assumed", "no measurement behind it"))
"""VRAM under the card's size from which a restoration pass moves its held frames and crops to RAM, and the LTX
encode pass its window pixels."""

SCAN_VRAM_RESERVE = Cost(750 * MIB, Provenance("assumed", "no measurement behind it"))
"""Free VRAM the Segment Editor's mosaic scan leaves on the card: under it, the scan keeps its masks
in RAM."""
