"""Deinterlacing of NV12/P010 frames on the GPU with bwdif.

bwdif is FFmpeg's "Bob Weaver" deinterlacer (LGPL, by Thomas Mundt), ported here: each output
frame keeps one field of a decoded frame and rebuilds the other one from the fields before and
after it. Single rate keeps each frame's first field; double rate makes a frame of each field.
Every rebuilt sample reads only its own column, so the interleaved UV plane of NV12/P010 is
filtered like the planar U and V planes FFmpeg sees.

GPUs with precompiled kernels run ``deinterlace.cu``; others use the Torch implementation here,
which gives identical results.
"""
from __future__ import annotations

import ctypes
from typing import Literal

import torch

from jasna.media.cuda_kernel import Kernel, grid_size, has_precompiled_kernels

FieldOrder = Literal["tff", "bff"]

_COEF_LF = (4309, 213)
_COEF_HF = (5570, 3801, 1016)
_COEF_SP = (5077, 981)

# P010 carries 10-bit codes in the high bits of each 16-bit sample.
_P010_SHIFT = 6

_KERNEL_MODULE = "deinterlace"
_BLOCK_WIDTH = 32
_BLOCK_HEIGHT = 8


def _rows(index: torch.Tensor, plane: torch.Tensor) -> torch.Tensor:
    return plane.index_select(0, index)


def bwdif_plane(
    prev: torch.Tensor | None,
    cur: torch.Tensor,
    next_: torch.Tensor,
    kept_parity: int,
    second_field: bool,
    intra: bool,
    peak: int,
    sample_bytes: int,
) -> torch.Tensor:
    """One int32 plane of ``cur`` with the rows of parity ``1 - kept_parity`` rebuilt from ``prev``,
    ``cur`` and ``next_``, bit-exact with FFmpeg's ``bwdif`` with ``deint=all``.

    ``second_field`` says that the kept rows are ``cur``'s second field in time: the rebuilt field
    then lies between ``cur``'s and ``next_``'s copy of it instead of ``prev``'s and ``cur``'s.
    Single-rate output (``mode=send_frame``) keeps the first field; double-rate output
    (``mode=send_field``) also keeps the second one in a frame of its own.

    The last frame passes itself as ``next_``; the first frame has no ``prev`` and filters with
    ``cur`` in its place. ``intra`` (FFmpeg's first field of the first frame, and the second field
    of the last one at double rate) interpolates from ``cur`` alone, except within three rows of
    the top and bottom. FFmpeg's row bounds count ``sample_bytes`` (1 for 8-bit, 2 for 16-bit
    storage) as rows; that quirk is kept so the output matches it exactly."""
    height = cur.shape[0]
    out = cur.clone()
    y = torch.arange(1 - kept_parity, height, 2, device=cur.device)
    if y.numel() == 0:
        return out
    last = height - 1
    reach = sample_bytes
    m1 = torch.where(y > reach - 1, y - 1, y + 1)
    p1 = torch.where(y + reach < height, y + 1, y - 1)
    m2, p2 = (y - 2).clamp(0, last), (y + 2).clamp(0, last)
    m3, p3 = (y - 3).clamp(0, last), (y + 3).clamp(0, last)
    m4, p4 = (y - 4).clamp(0, last), (y + 4).clamp(0, last)
    edge = ((y < 4) | (y + 5 > height))[:, None]
    spatial = (~((y < 2) | (y + 3 > height)))[:, None]
    sp0, sp1 = _COEF_SP
    if prev is None:
        prev = cur
    # The two copies of the rebuilt field around it in time: FFmpeg's prev2 and next2.
    early, late = (cur, next_) if second_field else (prev, cur)

    c, e = _rows(m1, cur), _rows(p1, cur)
    early0, late0 = _rows(y, early), _rows(y, late)
    d = (early0 + late0) >> 1
    temporal_diff0 = (early0 - late0).abs()
    temporal_diff1 = ((_rows(m1, prev) - c).abs() + (_rows(p1, prev) - e).abs()) >> 1
    temporal_diff2 = ((_rows(m1, next_) - c).abs() + (_rows(p1, next_) - e).abs()) >> 1
    diff = torch.maximum(torch.maximum(temporal_diff0 >> 1, temporal_diff1), temporal_diff2)

    above2 = _rows(m2, early) + _rows(m2, late)
    below2 = _rows(p2, early) + _rows(p2, late)
    b = (above2 >> 1) - c
    f = (below2 >> 1) - e
    dc, de = d - c, d - e
    highest = torch.maximum(torch.maximum(de, dc), torch.minimum(b, f))
    lowest = torch.minimum(torch.minimum(de, dc), torch.maximum(b, f))
    checked = torch.maximum(torch.maximum(diff, lowest), -highest)
    bound = torch.where(edge & ~spatial, diff, checked)

    outer3 = _rows(m3, cur) + _rows(p3, cur)
    lf0, lf1 = _COEF_LF
    hf0, hf1, hf2 = _COEF_HF
    high_frequency = (
        hf0 * (early0 + late0)
        - hf1 * (above2 + below2)
        + hf2 * (_rows(m4, early) + _rows(m4, late) + _rows(p4, early) + _rows(p4, late))
    ) >> 2
    line = torch.where(
        (c - e).abs() > temporal_diff0,
        (high_frequency + lf0 * (c + e) - lf1 * outer3) >> 13,
        (sp0 * (c + e) - sp1 * outer3) >> 13,
    )
    interpol = torch.where(edge, (c + e) >> 1, line)
    interpol = torch.minimum(torch.maximum(interpol, d - bound), d + bound).clamp(0, peak)
    rebuilt = torch.where(diff == 0, d, interpol)

    if intra:
        intra_m3 = torch.where(y > 3 * reach - 1, y - 3, y + 1).clamp(0, last)
        intra_p3 = torch.where(y + 3 * reach < height, y + 3, y - 1).clamp(0, last)
        intra = (sp0 * (c + e) - sp1 * (_rows(intra_m3, cur) + _rows(intra_p3, cur))) >> 13
        inner = ((y >= 3) & (y + 3 < height))[:, None]
        rebuilt = torch.where(inner, intra.clamp(0, peak), rebuilt)
    out[y] = rebuilt
    return out


_DEINTERLACE_ARG_TYPES = (
    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
)


class Deinterlacer:
    """bwdif over a run of decoded NV12/P010 frames, one frame behind the input.

    Each decoded frame is written into ``slot()``, then ``push()`` takes it; once the frame
    before it is complete, ``rebuild(field)`` rebuilds that frame into ``output`` keeping its
    first (0) or second (1) field in time. ``finish()`` makes the last pushed frame the one to
    rebuild. ``output`` holds one frame at a time, so use it before the next ``rebuild()``.
    Everything runs on the current stream: keep the writes, the rebuilds and the reads of
    ``output`` on one stream."""

    def __init__(
        self, height: int, width: int, is_10bit: bool, field_order: FieldOrder, device: torch.device
    ):
        self.height = height
        self.width = width
        self.is_10bit = is_10bit
        dtype = torch.uint16 if is_10bit else torch.uint8
        rows = height + height // 2
        self._frames = torch.empty((3, rows, width), dtype=dtype, device=device)
        self.output = torch.empty((rows, width), dtype=dtype, device=device)
        self._first_parity = 0 if field_order == "tff" else 1
        self._pushed = 0
        self._finished = False
        self._kernel = (
            Kernel(_KERNEL_MODULE, "bwdif_p010" if is_10bit else "bwdif_nv12", _DEINTERLACE_ARG_TYPES)
            if has_precompiled_kernels(device)
            else None
        )

    def slot(self) -> torch.Tensor:
        """Where the next decoded frame goes: the luma rows, then the interleaved chroma rows."""
        return self._frames[self._pushed % 3]

    def push(self) -> bool:
        """Take the frame written into ``slot()``. True when the frame before it can be rebuilt."""
        self._pushed += 1
        return self._pushed >= 2

    def finish(self) -> bool:
        """Make the last pushed frame the one to rebuild; False when nothing was pushed."""
        self._finished = True
        return self._pushed > 0

    def rebuild(self, field: int) -> None:
        """Rebuild the frame before the last pushed one (after ``finish()``, the last one) into
        ``output``, keeping its ``field``: 0 for its first field in time, 1 for its second."""
        index = self._pushed - 1 if self._finished else self._pushed - 2
        first_frame = index == 0
        second_field = field == 1
        # FFmpeg interpolates within the field where no copy of the other field lies on one side.
        intra = (first_frame and not second_field) or (self._finished and second_field)
        cur = self._frames[index % 3]
        prev = cur if first_frame else self._frames[(index - 1) % 3]
        next_ = self._frames[min(index + 1, self._pushed - 1) % 3]
        kept_parity = self._first_parity ^ field
        if self._kernel is not None:
            self._kernel.launch(
                (grid_size(self.width, _BLOCK_WIDTH), grid_size(cur.shape[0], _BLOCK_HEIGHT), 1),
                (_BLOCK_WIDTH, _BLOCK_HEIGHT, 1),
                (
                    prev.data_ptr(), cur.data_ptr(), next_.data_ptr(), self.output.data_ptr(),
                    self.output.stride(0), self.height, self.width, kept_parity, int(second_field), int(intra),
                ),
                torch.cuda.current_stream(cur.device).cuda_stream,
            )
            return
        shift = _P010_SHIFT if self.is_10bit else 0
        peak, sample_bytes = (1023, 2) if self.is_10bit else (255, 1)
        for rows in (slice(0, self.height), slice(self.height, None)):
            planes = [frame[rows].to(torch.int32) >> shift for frame in (prev, cur, next_)]
            rebuilt = bwdif_plane(*planes, kept_parity, second_field, intra, peak, sample_bytes)
            self.output[rows].copy_(rebuilt << shift)
