# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path

import torch

from jasna.engine_paths import engine_exports_verified
from jasna.gpu_memory import log_memory_decision, read_gpu_memory
from jasna.os_utils import commit_file
from jasna.trt import BUILDER_OPTIMIZATION_LEVEL

logger = logging.getLogger(__name__)

_torchtrt_muted = False


def _mute_torch_tensorrt() -> None:
    global _torchtrt_muted
    if _torchtrt_muted:
        return
    _torchtrt_muted = True
    import tensorrt as trt
    from jasna._frozen import patch_frozen_torch
    patch_frozen_torch()
    import torch_tensorrt
    torch_tensorrt.logging._LOGGER.setLevel(logging.ERROR)
    torch_tensorrt.logging._LOGGER.handlers.clear()
    torch_tensorrt.logging._LOGGER.addHandler(logging.NullHandler())
    torch_tensorrt.logging._LOGGER.propagate = False
    torch.ops.tensorrt.set_logging_level(int(trt.ILogger.Severity.ERROR))


def get_workspace_size_bytes() -> int:
    """The TensorRT builder's workspace: nearly all the VRAM free on the whole current GPU."""
    reading = read_gpu_memory(torch.device("cuda", torch.cuda.current_device()))
    workspace = int(reading.usable * 0.95)
    log_memory_decision("tensorrt workspace", workspace, **reading.figures())
    return workspace


def load_torchtrt_export(*, checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    _mute_torch_tensorrt()

    if engine_exports_verified():
        from jasna.protection.export_cache import load
        return load(checkpoint_path, device).to(device)

    logger.debug("Loading TensorRT export from %s", checkpoint_path)
    fake_reg_logger = logging.getLogger("torch._library.fake_class_registry")
    prev_level = fake_reg_logger.level
    fake_reg_logger.setLevel(logging.ERROR)
    try:
        export_logger = logging.getLogger("torch.export")
        prev_export_level = export_logger.level
        export_logger.setLevel(logging.ERROR)
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*PytorchStreamReader.*")
                try:
                    with open(checkpoint_path, "rb") as f:
                        trt_module = torch.export.load(f).module()
                except Exception:
                    logger.debug(
                        "torch.export.load failed for %s, falling back to torch.load",
                        checkpoint_path,
                        exc_info=True,
                    )
                    trt_module = torch.load(checkpoint_path, map_location=device, weights_only=False)
                result = trt_module.to(device)
        finally:
            export_logger.setLevel(prev_export_level)
        return result
    finally:
        fake_reg_logger.setLevel(prev_level)


def compile_and_save_torchtrt_dynamo(
    *,
    module: torch.nn.Module,
    inputs: list,
    output_path: str,
    dtype: torch.dtype,
    workspace_size_bytes: int,
    message: str,
    device: torch.device | None = None,
) -> str:
    """Compile a module to TensorRT and save the result.

    ``inputs`` may be plain tensors (static shapes) or
    ``torch_tensorrt.Input`` specs (dynamic shapes).  Pass ``device``
    explicitly when using ``torch_tensorrt.Input`` objects.
    """
    import torch_tensorrt  # type: ignore[import-not-found]
    _mute_torch_tensorrt()

    has_dynamic = any(isinstance(inp, torch_tensorrt.Input) for inp in inputs)
    if device is None:
        device = inputs[0].device
    print(message)
    logger.info("%s", message)
    with torch.cuda.device(device):
        trt_gm = torch_tensorrt.compile(
            module,
            ir="dynamo",
            inputs=inputs,
            min_block_size=1,
            workspace_size=int(workspace_size_bytes),
            enabled_precisions={dtype},
            use_fp32_acc=False,
            use_explicit_typing=False,
            sparse_weights=False,
            optimization_level=BUILDER_OPTIMIZATION_LEVEL,
            hardware_compatible=False,
            use_python_runtime=False,
            cache_built_engines=False,
            reuse_cached_engines=False,
            truncate_double=True,
        )
        fake_reg_logger = logging.getLogger("torch._library.fake_class_registry")
        prev_level = fake_reg_logger.level
        fake_reg_logger.setLevel(logging.ERROR)
        try:
            if engine_exports_verified():
                from jasna.protection.export_cache import save
                save(trt_gm, output_path)
            else:
                # Saved whole or not at all: a file at ``output_path`` counts as a compiled engine.
                partial = Path(f"{output_path}.{os.getpid()}.part")
                try:
                    if has_dynamic:
                        _save_with_dynamic_shapes(trt_gm, str(partial), inputs, device, dtype)
                    else:
                        torch_tensorrt.save(trt_gm, str(partial), inputs=inputs)
                except BaseException:
                    partial.unlink(missing_ok=True)
                    raise
                commit_file(partial, Path(output_path))
        finally:
            fake_reg_logger.setLevel(prev_level)
    del trt_gm
    return output_path


def _save_with_dynamic_shapes(
    trt_gm: torch.nn.Module,
    output_path: str,
    inputs: list,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Save a TRT-compiled GraphModule that uses dynamic shapes.

    Builds sample tensors and a ``dynamic_shapes`` spec from
    ``torch_tensorrt.Input`` objects so that ``torch.export.export``
    records the correct symbolic dimension constraints.
    """
    import torch_tensorrt  # type: ignore[import-not-found]
    from torch.export import Dim

    sample_args: list[torch.Tensor] = []
    dyn_shapes: list[dict[int, Dim] | None] = []

    for inp in inputs:
        if isinstance(inp, torch_tensorrt.Input):
            shape_dict = inp.shape
            opt = shape_dict["opt_shape"]
            sample_args.append(torch.randn(*opt, dtype=dtype, device=device))

            min_s, max_s = shape_dict["min_shape"], shape_dict["max_shape"]
            dim_map: dict[int, Dim] = {}
            for d in range(len(opt)):
                if min_s[d] != max_s[d]:
                    dim_map[d] = Dim(f"d{d}", min=int(min_s[d]), max=int(max_s[d]))
            dyn_shapes.append(dim_map if dim_map else None)
        else:
            sample_args.append(inp)
            dyn_shapes.append(None)

    try:
        ep = torch.export.export(
            trt_gm,
            tuple(sample_args),
            dynamic_shapes=tuple(dyn_shapes),
            strict=False,
        )
        torch.export.save(ep, output_path)
    except RuntimeError:
        logger.debug(
            "torch.export.export failed (multi-subgraph dynamic shapes); "
            "falling back to torch.save for %s", output_path,
        )
        torch.save(trt_gm, output_path)
