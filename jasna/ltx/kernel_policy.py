"""Launch policy of the LTX Triton kernels (``kernels.py``) that needs no Triton: launch constants,
per-GPU tile tables and the block widths the kernels are specialized for. ``kernels.py`` and the
native block (``jasna/ltx/native``) both read it, so the native block also loads where Triton is
missing (Windows ROCm) and runs the kernels a release prebuilt."""

from __future__ import annotations

import functools
import importlib.metadata
import re
from dataclasses import dataclass

import torch

from jasna.accelerator import TRITON_HIP_ARCHITECTURES, amd_gpu_architecture, is_amd_device

ROTATE_QUANTIZE_WARPS = 8
GROUP_M = 8
# Outputs narrower than SMALL_MM_MAX_N (the per-head gate logits) take SMALL_MM_TILE; inputs
# wider than WIDE_K (the FF down projection) take the second tile of INT8_MM_TILES.
SMALL_MM_MAX_N = 128
SMALL_MM_TILE = (32, 32, 256, 3, 2)
WIDE_K = 4096
# Stream-K only pays when the grid is a few waves long.
STREAM_K_MAX_WAVES = 8
# (BM, BN) of the cuBLAS-path epilogue: wide row strips, from a sweep over the LTX block shapes
# on an RTX 2080 Ti (8-17 % faster than 64x64 on every large shape).
CUBLAS_EPILOGUE_TILE = (8, 512)
CUBLAS_EPILOGUE_WARPS = 8
# NVFP4 quantize tiles: 16 x 128 from a sweep on an RTX 5090 (a block's quantizers 0.53 -> 0.44 ms at a
# 512 canvas vs 32 x 256; the same codes).
FP4_QUANTIZE_ROWS = 16
FP4_QUANTIZE_COLS = 128
FP4_QUANTIZE_WARPS = 4
# cuBLAS block-scale layout: 128 x 4 tiles of float8 scales, zero padded.
FP4_SCALE_TILE_ROWS = 128
FP4_SCALE_TILE_COLS = 4

# (BM, BN, BK, stages, warps) per GPU for LTX GEMMs of width up to 4096 and wider, from tile
# sweeps over the attention, FF-up and FF-down shapes.
INT8_MM_TILES = {
    (8, 6): ((128, 128, 64, 3, 4),) * 2,  # RTX 3090
    (8, 9): ((256, 128, 128, 3, 8),) * 2,  # RTX 4090
    (12, 0): ((128, 256, 128, 3, 8), (128, 128, 128, 3, 4)),  # RTX 5090
    (12, 1): ((128, 256, 128, 3, 8), (128, 128, 128, 3, 4)),
}
# The same per AMD architecture, keyed by name: ROCm reports gfx1201 as capability 12.0. Swept on
# a Radeon AI PRO R9700 (gfx1201) at the block's 8192-row shapes, 64-256 BM/BN/BK x 1-3 stages x
# 4-8 warps: one tile is fastest on all three (4096x4096 227 TOPS, FF up with GELU 202, FF down 204;
# 128x256 / 128x128 tiles gave 199, 130 and 193). gfx1200, RDNA3 (gfx110x) and RDNA3.5 (gfx115x)
# take the same tiles, unmeasured.
AMD_INT8_MM_TILES = dict.fromkeys(TRITON_HIP_ARCHITECTURES, ((64, 128, 128, 1, 4), (64, 128, 128, 1, 4)))
# GPUs whose int8 GEMM runs on cuBLAS (``torch._int_mm``) with only its epilogue in Triton: SM 7.5, where
# Triton runs dots as scalar FMA (no tensor-core dot below SM 8.0), and SM 8.0, where the Triton int8
# tiles of SM 8.6 / 8.9 / 12.0 measured 0.23-0.38x of bf16 cuBLAS on one SM 8.0 GPU (GA100) against
# 1.04-1.34x for the fused rotate-quantize + ``torch._int_mm`` + epilogue chain.
CUBLAS_INT8_MM = {(7, 5), (8, 0)}  # RTX 20 series, SM 8.0 (measured on one GA100 GPU)
# SM 8.6 and 8.9 join SM 8.0 in all three gates (cuBLAS int8 GEMM, kitchen feed-forward, int4) from the Triton version
# in this table on. Triton 3.9.0 compiles the tiles of ``INT8_MM_TILES`` to a GEMM that runs a transformer block in
# 2.18x (SM 8.9) and 7.12x (SM 8.6) the time of the same block on cuBLAS (torch path, 8192 rows, denominator: the cuBLAS
# chain of the same run); on Triton 3.7.1 they run in 0.94x of the cuBLAS chain's time (SM 8.6, torch chain of that run). Triton
# 3.8.x was not run, so it keeps the tiles. The native block takes the same GEMM (``cublas_int8_mm``) when it builds its
# kernels, and launches the GEMM family of a shipped kernel set otherwise. Below the version the tiles and the native
# block stay.
AMPERE_GATES_SINCE_TRITON = {(8, 6): (3, 9), (8, 9): (3, 9)}
# GPUs whose linears can run as ConvRot W4A4 on comfy-kitchen's int4 MMA, opt-in with ``JASNA_LTX_INT4=1``. A ConvRot
# W4A4 linear measured 2.3-3.2x of bf16 cuBLAS at 8192 rows on one SM 8.0 GPU (GA100). A whole block runs in 0.80x (SM 8.0),
# 0.83x (SM 8.9) and 0.85x (SM 8.6) of the cuBLAS int8 chain's time (same process, Triton 3.9.0). Not the default:
# against the int8 chain's output on identical inputs the velocity error is about 4-5x the int8 run-to-run floor
# (0.37 vs 0.07-0.09, real LTX-2.5 weights, synthetic inputs). Torch path only; the native block keeps int8.
CONVROT_INT4_ARCHS = {(8, 0)}
# GPUs whose INT8 feed-forward runs on comfy-kitchen's ConvRot int8 linear (``JASNA_LTX_KITCHEN_FF=0`` opts out). A whole
# block runs in 0.93x (SM 8.0), 0.95x (SM 8.9) and 0.95-0.97x (SM 8.6) of its time without it (compiled path, kitchen
# on against off, alternating in one process, minimum of 9 rounds, Triton 3.9.0); the 4096 x 4096 attention
# projections run in 1.54x there, so they keep the chain. Torch path only; the native block keeps its own feed-forward.
KITCHEN_INT8_FF_ARCHS = {(8, 0)}
FP4_ARCHS = ((12, 0), (12, 1))
AMD_ATTENTION_KEY_TILE = 64
"""The key tile comfy-kitchen 0.2.38's HIP INT8 attention always launches (``_sage_cta_k``)."""


@dataclass(frozen=True)
class BlockDims:
    """Widths of one transformer block: hidden, feed-forward and attention heads."""

    dim: int
    ff_dim: int
    heads: int

    @classmethod
    def from_specs(cls, specs: dict[str, tuple[object, tuple[int, ...]]]) -> BlockDims:
        """From a block's ``{name: (dtype, shape)}``; works for INT8 and NVFP4 files."""
        def out_features(name: str) -> int:
            return specs[f"{name}.qdata" if f"{name}.qdata" in specs else f"{name}.weight"][1][0]

        return cls(
            dim=specs["attn1.q_norm.weight"][1][0],
            ff_dim=out_features("ff.net.0.proj"),
            heads=out_features("attn1.to_gate_logits"),
        )


def is_amd(architecture: tuple[int, int] | str) -> bool:
    """Whether ``architecture`` (``gpu_architecture``) is an AMD gfx name."""
    return isinstance(architecture, str)


def profile_name(architecture: tuple[int, int] | str, *, fp4: bool) -> str:
    """Directory prefix of one architecture's ahead-of-time kernels: ``sm120-int8``, ``gfx1201-int8``."""
    gpu = architecture if is_amd(architecture) else f"sm{architecture[0]}{architecture[1]}"
    return f"{gpu}-{'nvfp4' if fp4 else 'int8'}"


def has_tma(architecture: tuple[int, int] | str) -> bool:
    return not is_amd(architecture) and architecture[0] >= 9


def gemm_tile(n: int, k: int, architecture: tuple[int, int] | str) -> tuple[int, int, int, int, int]:
    """(BM, BN, BK, stages, warps) of the Triton int8 GEMM for ``n`` outputs of width ``k``."""
    if n < SMALL_MM_MAX_N:
        return SMALL_MM_TILE
    tiles = AMD_INT8_MM_TILES if is_amd(architecture) else INT8_MM_TILES
    return tiles[architecture][k > WIDE_K]


def gpu_architecture(device: torch.device) -> tuple[int, int] | str:
    """Key of the tile tables: the CUDA capability on NVIDIA, the gfx name on AMD."""
    return amd_gpu_architecture(device) if is_amd_device(device) else torch.cuda.get_device_capability(device)


def attention_key_tile(architecture: tuple[int, int] | str, head_dim: int, rows: int) -> int:
    """The INT8 attention key tile for ``rows`` tokens, as comfy-kitchen 0.2.38 picks it unmasked."""
    if is_amd(architecture):
        return AMD_ATTENTION_KEY_TILE
    return 128 if head_dim >= 128 and rows > 1024 else 64


def int8_cross_attention(architecture: tuple[int, int] | str) -> bool:
    """Whether the prompt cross-attention runs the INT8 attention: on AMD (twice AOTriton's flash speed on
    RDNA4, and Windows ROCm ships no AOTriton kernels) and from SM 12.0 (twice cuDNN's bf16 speed on an
    RTX 5090); elsewhere SDPA."""
    return is_amd(architecture) or architecture[0] >= 12


@functools.cache
def triton_version() -> tuple[int, int] | None:
    """(major, minor) of the installed Triton, or None without one; read from the package metadata so the
    policy still imports where Triton is missing."""
    for distribution in ("triton", "triton-windows"):
        try:
            match = re.match(r"(\d+)\.(\d+)", importlib.metadata.version(distribution))
        except importlib.metadata.PackageNotFoundError:
            continue
        if match:
            return int(match[1]), int(match[2])
    return None


def newer_triton(architecture: tuple[int, int] | str) -> bool:
    """Whether the installed Triton is one the SM 8.6 / 8.9 ``AMPERE_GATES_SINCE_TRITON`` opens the SM 8.0 gates for."""
    since, installed = AMPERE_GATES_SINCE_TRITON.get(architecture), triton_version()
    return since is not None and installed is not None and installed >= since


def cublas_int8_mm(architecture: tuple[int, int] | str) -> bool:
    """Whether the INT8 GEMM of ``architecture`` runs on cuBLAS (``torch._int_mm``) with only its epilogue in Triton."""
    return architecture in CUBLAS_INT8_MM or newer_triton(architecture)


def kitchen_int8_ff(architecture: tuple[int, int] | str) -> bool:
    return architecture in KITCHEN_INT8_FF_ARCHS or newer_triton(architecture)


def convrot_int4(architecture: tuple[int, int] | str) -> bool:
    return architecture in CONVROT_INT4_ARCHS or newer_triton(architecture)


def supports(device: torch.device) -> bool:
    architecture = gpu_architecture(device)
    return architecture in INT8_MM_TILES or architecture in AMD_INT8_MM_TILES or architecture in CUBLAS_INT8_MM


@functools.cache
def programs(device: torch.device) -> int:
    """Persistent-kernel program count: one per SM."""
    return torch.cuda.get_device_properties(device).multi_processor_count
