# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Limited-workspace 3D neighborhood attention (NATTEN ``na3d`` semantics) in pure torch.

Vendored via ltx-core ``fallback_na/eager.py`` from comfy-kitchen ``backends/eager/na.py``
(non-causal, pre-scaled Q only). Queries are tiled; tiles that share window geometry
stack into batched ``scaled_dot_product_attention`` calls with one additive mask per group.
"""

from __future__ import annotations

import functools
import math

import torch
from torch.nn import functional

# Element budget for one CPU tile's [Nq, Nk] attention mask (bounds the mask allocation and the
# math-backend score materialization).
NA_SCORE_BUDGET = 2**25
# CUDA query tile (T, H, W): small tiles waste few masked scores and keep each tile's K/V window cheap
# to gather (fastest of 24 shapes on an RTX 2080 Ti, where 4x4x4 is 4-7 % slower).
NA_CUDA_QUERY_TILE = (8, 4, 4)
# fp32 calls (GTX 16 decodes) take 4x4x4: 2.4-3.5 % faster than 8x4x4 on a GTX 1660 Super, smaller tiles slower.
NA_CUDA_FP32_QUERY_TILE = (4, 4, 4)
# Element budget for the stacked K/V copies of one batched SDPA call on CUDA. On an RTX 2080 Ti, 2**27
# decodes 3 % faster for a 0.2 GiB higher peak and 2**28 5 % faster for 0.6 GiB, which small cards lack.
NA_KV_STACK_BUDGET = 2**26


def _window_bounds(length: int, kernel: int) -> tuple[list[int], list[int]]:
    """Per-index (start, end) of the attended window along one axis (NATTEN shifts it inward at borders)."""
    starts: list[int] = []
    ends: list[int] = []
    kernel = min(kernel, length)
    lo = length - kernel
    half = kernel // 2
    for i in range(length):
        start = min(max(i - half, 0), lo)
        starts.append(start)
        ends.append(start + kernel)
    return starts, ends


def _pick_tiles(dims: tuple[int, int, int], kernels: list[int], budget: int) -> list[int]:
    """Per-axis query-tile lengths keeping one tile's [Nq, Nk] under budget."""
    tiles = list(dims)

    def cost(ts: list[int]) -> int:
        nq = math.prod(ts)
        nk = math.prod(min(d, t + k - 1) for t, k, d in zip(ts, kernels, dims, strict=True))
        return nq * nk

    while cost(tiles) > budget and max(tiles) > 1:
        i = max(range(3), key=lambda a: tiles[a] / kernels[a])
        if tiles[i] <= 1:
            break
        tiles[i] = max(1, (tiles[i] + 1) // 2)
    return tiles


def _group_mask(
    rel_bounds: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Additive ``[1, 1, Nq, Nk]`` mask for one tile-geometry group."""
    bools = []
    for starts, ends in rel_bounds:
        st = torch.tensor(starts, device=device)
        en = torch.tensor(ends, device=device)
        kj = torch.arange(max(ends), device=device)
        bools.append((kj[None, :] >= st[:, None]) & (kj[None, :] < en[:, None]))
    visible = (
        bools[0][:, None, None, :, None, None]
        & bools[1][None, :, None, None, :, None]
        & bools[2][None, None, :, None, None, :]
    )
    nq = visible.shape[0] * visible.shape[1] * visible.shape[2]
    nk = visible.shape[3] * visible.shape[4] * visible.shape[5]
    mask = torch.zeros((nq, nk), dtype=dtype, device=device)
    mask.masked_fill_(~visible.reshape(nq, nk), torch.finfo(dtype).min)
    return mask.reshape(1, 1, nq, nk)


def _box_offsets(extent: tuple[int, int, int], grid: tuple[int, int]) -> torch.Tensor:
    """Row-major token offsets of a box of size ``extent`` in a flattened ``(T, H, W)`` grid (``grid`` = H, W)."""
    height, width = grid
    return (
        torch.arange(extent[0])[:, None, None] * (height * width)
        + torch.arange(extent[1])[None, :, None] * width
        + torch.arange(extent[2])[None, None, :]
    ).flatten()


def _box_bases(origins: list[tuple[int, int, int]], grid: tuple[int, int]) -> torch.Tensor:
    """Flattened token index of each box origin ``(t, h, w)`` in a ``(T, H, W)`` grid (``grid`` = H, W)."""
    height, width = grid
    return torch.tensor([(t0 * height + h0) * width + w0 for t0, h0, w0 in origins])


TilePlan = tuple[tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], ...]


def _build_plan(
    dims: tuple[int, int, int],
    kernels: tuple[int, int, int],
    query_w_start: int,
    query_w: int,
    query_tile: tuple[int, int, int],
    stack_budget: int,
    key_row_elements: int,
    dtype: torch.dtype,
    device: torch.device,
) -> TilePlan:
    """Per tile-geometry group: its additive mask, how many tiles one SDPA call stacks (``stack_budget``
    0 = one), and the flattened token index of each query tile's and K/V window's origin with the offsets
    of the tokens inside them."""
    t, h, w = dims
    query_w_stop = query_w_start + query_w
    bounds = [_window_bounds(d, k_) for d, k_ in zip(dims, kernels, strict=True)]
    tile_t, tile_h, tile_w = query_tile

    groups: dict[
        tuple[
            tuple[tuple[int, ...], tuple[int, ...]],
            tuple[tuple[int, ...], tuple[int, ...]],
            tuple[tuple[int, ...], tuple[int, ...]],
        ],
        list[tuple[tuple[int, int, int], tuple[int, int, int]]],
    ] = {}
    for t0 in range(0, t, tile_t):
        t1 = min(t0 + tile_t, t)
        rt0 = bounds[0][0][t0]
        rel_t = (
            tuple(s - rt0 for s in bounds[0][0][t0:t1]),
            tuple(e - rt0 for e in bounds[0][1][t0:t1]),
        )
        for h0 in range(0, h, tile_h):
            h1 = min(h0 + tile_h, h)
            rh0 = bounds[1][0][h0]
            rel_h = (
                tuple(s - rh0 for s in bounds[1][0][h0:h1]),
                tuple(e - rh0 for e in bounds[1][1][h0:h1]),
            )
            for w0 in range(query_w_start, query_w_stop, tile_w):
                w1 = min(w0 + tile_w, query_w_stop)
                rw0 = bounds[2][0][w0]
                rel_w = (
                    tuple(s - rw0 for s in bounds[2][0][w0:w1]),
                    tuple(e - rw0 for e in bounds[2][1][w0:w1]),
                )
                groups.setdefault((rel_t, rel_h, rel_w), []).append(((t0, h0, w0 - query_w_start), (rt0, rh0, rw0)))

    plan = []
    for rel, tiles in groups.items():
        mask = _group_mask(rel, dtype, device)
        g_max = max(1, stack_budget // max(1, key_row_elements * mask.shape[3]))
        query_box = tuple(len(starts) for starts, _ in rel)
        key_box = tuple(max(ends) for _, ends in rel)
        plan.append((
            mask,
            g_max,
            _box_bases([qo for qo, _ in tiles], (h, query_w)).to(device),
            _box_offsets(query_box, (h, query_w)).to(device),
            _box_bases([ko for _, ko in tiles], (h, w)).to(device),
            _box_offsets(key_box, (h, w)).to(device),
        ))
    return tuple(plan)


# The decoder repeats a few call geometries in every block; a CPU plan's masks are too big to keep.
_cached_plan = functools.lru_cache(maxsize=16)(_build_plan)


def na3d(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kernel_size: tuple[int, int, int], query_w_start: int
) -> torch.Tensor:
    """3D neighborhood attention over ``(B, T, H, W, NH, HD)`` K/V; Q must already be scaled and
    holds the queries of W columns ``[query_w_start, query_w_start + q.shape[3])``."""
    batch, t, h, w, nh, hd = k.shape
    dims = (t, h, w)
    kernels = tuple(min(k_, d) for k_, d in zip(kernel_size, dims, strict=True))
    device = q.device
    on_cuda = device.type == "cuda"
    if not on_cuda:
        query_tile = tuple(_pick_tiles((t, h, q.shape[3]), list(kernels), NA_SCORE_BUDGET))
    else:
        query_tile = NA_CUDA_FP32_QUERY_TILE if q.dtype == torch.float32 else NA_CUDA_QUERY_TILE
    plan = (_cached_plan if on_cuda else _build_plan)(
        dims, kernels, query_w_start, q.shape[3], query_tile, NA_KV_STACK_BUDGET if on_cuda else 0,
        batch * nh * hd * 2, q.dtype, device,
    )

    # Tokens flattened so that one gather per call collects every stacked tile's Q and K/V and one
    # scatter places its outputs.
    q_rows, k_rows, v_rows = (x.reshape(batch, -1, nh, hd) for x in (q, k, v))
    out = torch.empty(q_rows.shape, device=device, dtype=v.dtype)
    for mask, g_max, q_bases, q_offsets, k_bases, k_offsets in plan:
        nq, nk = q_offsets.numel(), k_offsets.numel()
        for c0 in range(0, q_bases.numel(), g_max):
            q_index = (q_bases[c0 : c0 + g_max, None] + q_offsets).flatten()
            k_index = (k_bases[c0 : c0 + g_max, None] + k_offsets).flatten()
            g = q_index.numel() // nq
            q_s = q_rows.index_select(1, q_index).view(batch * g, nq, nh, hd).transpose(1, 2)
            k_s = k_rows.index_select(1, k_index).view(batch * g, nk, nh, hd).transpose(1, 2)
            v_s = v_rows.index_select(1, k_index).view(batch * g, nk, nh, hd).transpose(1, 2)
            o = functional.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=mask, scale=1.0)
            out.index_copy_(1, q_index, o.transpose(1, 2).reshape(batch, g * nq, nh, hd))

    return out.view(q.shape)
