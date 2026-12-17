# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import functools
import threading
from collections.abc import Callable

import torch

from jasna.accelerator import KernelBackend, has_triton, is_amd_device, kernel_backend


def pad_batch_with_last(x: torch.Tensor, *, batch_size: int) -> torch.Tensor:
    n = int(x.shape[0])
    bs = int(batch_size)
    if n <= 0:
        raise ValueError("cannot pad an empty batch")
    if bs <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if n > bs:
        raise ValueError(f"input batch {n} exceeds target batch_size {bs}")
    if n == bs:
        return x
    pad = x[-1:].expand(bs - n, *x.shape[1:])
    return torch.cat([x, pad], dim=0)


def half_dtype(device: torch.device) -> torch.dtype:
    """The 16-bit float for tensor-core math on ``device``: bf16, or fp16 on CUDA GPUs before
    SM 8.0, which have no bf16 tensor cores, no fused bf16 attention and no Inductor bf16."""
    if device.type == "cuda" and torch.cuda.get_device_properties(device).major < 8:
        return torch.float16
    return torch.bfloat16


def compiles(device: torch.device, dtype: torch.dtype) -> bool:
    """Whether :func:`compile_static` compiles a function computing in ``dtype`` on ``device``."""
    if is_amd_device(device) and kernel_backend(device) is KernelBackend.AMD_PREBUILT:
        return False
    return has_triton() and (dtype != torch.bfloat16 or half_dtype(device) == torch.bfloat16)


_limits_raised = threading.local()


def _raise_recompile_limits() -> None:
    """Dynamo settings are per thread, so each thread that runs a compiled function sets them.
    An LTX run can meet 15 window lengths on two canvases, and a frame compiled on its own
    (``transformer.linear``) takes about 13 graphs per length."""
    if getattr(_limits_raised, "done", False):
        return
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 512)
    torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 4096)
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    _limits_raised.done = True


def compile_static(fn: Callable, mode: str, device: torch.device, dtype: torch.dtype) -> Callable:
    """``fn`` (computing in ``dtype``) compiled with static shapes. Raises dynamo's recompile
    limits so every shape a run meets gets its own graph, and makes hitting them an error
    instead of a silent eager run. ``fn`` stays eager for packaged AMD kernels, without
    Triton, and in bf16 where inductor has no bf16 (:func:`half_dtype` is fp16)."""
    if not compiles(device, dtype):
        return fn
    compiled = torch.compile(fn, dynamic=False, mode=mode)

    @functools.wraps(fn)
    def run(*args, **kwargs):
        _raise_recompile_limits()
        return compiled(*args, **kwargs)

    return run
