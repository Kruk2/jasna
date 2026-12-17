# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import functools
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from jasna.engine_paths import get_onnx_tensorrt_engine_path
from jasna.os_utils import atomic_write

if TYPE_CHECKING:
    import tensorrt as trt


# TensorRT's highest builder optimization level; every engine Jasna builds uses it.
BUILDER_OPTIMIZATION_LEVEL = 5


def require_engine_file(path: Path) -> Path:
    """``path`` when its engine was compiled, else a FileNotFoundError naming it."""
    if not path.exists():
        raise FileNotFoundError(
            f"TensorRT engine not found: {path}. Run engine compilation first via ensure_engines_compiled()."
        )
    return path


@functools.cache
def _error_only_trt_logger() -> trt.ILogger:
    import tensorrt as trt

    return trt.Logger(trt.Logger.ERROR)


def get_trt_logger() -> trt.ILogger:
    torchtrt = sys.modules.get("torch_tensorrt")
    if torchtrt is not None:
        return torchtrt.logging.TRT_LOGGER
    return _error_only_trt_logger()


def _engine_io_names(engine: trt.ICudaEngine) -> tuple[list[str], list[str]]:
    import tensorrt as trt

    input_names: list[str] = []
    output_names: list[str] = []

    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            input_names.append(name)
        else:
            output_names.append(name)
    return input_names, output_names


def _trt_dtype_to_torch(trt_dtype: trt.DataType) -> torch.dtype:
    import tensorrt as trt

    if trt_dtype == trt.DataType.FLOAT:
        return torch.float32
    if trt_dtype == trt.DataType.HALF:
        return torch.float16
    if trt_dtype == trt.DataType.INT8:
        return torch.int8
    if trt_dtype == trt.DataType.INT32:
        return torch.int32
    if trt_dtype == trt.DataType.BOOL:
        return torch.bool
    raise ValueError(f"Unsupported TensorRT dtype: {trt_dtype}")


def build_engine_bytes(
    onnx_bytes: bytes,
    device: torch.device,
    *,
    batch_size: int | None,
    fp16: bool,
    workspace_gb: int,
    dynamic_batch: bool,
) -> bytes:
    import tensorrt as trt

    logger = get_trt_logger()
    builder = trt.Builder(logger)
    explicit_batch = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(explicit_batch)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse(onnx_bytes):
        errors = [parser.get_error(i) for i in range(parser.num_errors)]
        raise ValueError("TensorRT ONNX parse failed:\n" + "\n".join(str(e) for e in errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb) * 1024**3)
    config.builder_optimization_level = BUILDER_OPTIMIZATION_LEVEL

    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    needs_profile = False
    has_dynamic_batch_input = False
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        t = network.get_input(i)
        shape = tuple(int(d) for d in t.shape)
        dynamic_axes = [axis for axis, dimension in enumerate(shape) if dimension < 0]
        if any(axis != 0 for axis in dynamic_axes):
            raise ValueError(
                f"ONNX input '{t.name}' has unsupported non-batch dynamic shape {shape}"
            )
        if dynamic_axes:
            if batch_size is None:
                raise ValueError(
                    f"ONNX input '{t.name}' has dynamic shape {shape}; "
                    "provide batch_size to fix dynamic dimensions."
                )
            opt = (int(batch_size), *shape[1:])
            min_shape = (1, *shape[1:]) if dynamic_batch else opt
            profile.set_shape(t.name, min=min_shape, opt=opt, max=opt)
            needs_profile = True
            has_dynamic_batch_input = True
        elif dynamic_batch:
            raise ValueError(
                "dynamic_batch=True requires an ONNX input with a dynamic batch axis"
            )
        elif (
            batch_size is not None
            and shape
            and shape[0] != int(batch_size)
        ):
            raise ValueError(
                f"ONNX input '{t.name}' has fixed batch {shape[0]}, "
                f"requested batch_size={batch_size}"
            )
        if fp16 and t.dtype == trt.DataType.FLOAT:
            t.dtype = trt.DataType.HALF
    if dynamic_batch and not has_dynamic_batch_input:
        raise ValueError(
            "dynamic_batch=True requires an ONNX input with a dynamic batch axis"
        )
    if needs_profile:
        config.add_optimization_profile(profile)

    if fp16:
        for i in range(network.num_outputs):
            t = network.get_output(i)
            if t.dtype == trt.DataType.FLOAT:
                t.dtype = trt.DataType.HALF

    with torch.cuda.device(device):
        engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        raise ValueError("TensorRT engine build returned None")
    return bytes(engine_bytes)


def compile_onnx_to_tensorrt_engine(
    onnx_path: str | Path,
    device: torch.device,
    *,
    batch_size: int | None = None,
    fp16: bool = True,
    workspace_gb: int,
    dynamic_batch: bool = False,
) -> Path:
    from jasna.accelerator import cuda_arch_name

    onnx_path = Path(onnx_path)
    engine_path = get_onnx_tensorrt_engine_path(
        onnx_path, gpu=cuda_arch_name(device), batch_size=batch_size, fp16=bool(fp16), dynamic_batch=dynamic_batch,
    )

    if engine_path.exists():
        return engine_path

    if not onnx_path.exists():
        raise FileNotFoundError(str(onnx_path))
    _announce(f"Compiling TensorRT engine for {onnx_path} (this can take a few minutes). Output: {engine_path}")
    engine_bytes = build_engine_bytes(
        onnx_path.read_bytes(),
        device,
        batch_size=batch_size,
        fp16=bool(fp16),
        workspace_gb=workspace_gb,
        dynamic_batch=dynamic_batch,
    )
    return save_engine(engine_path, engine_bytes)


def compile_onnx_bytes_to_encrypted_engine(
    onnx_bytes: bytes,
    model_id: str,
    engine_path: Path,
    device: torch.device,
    *,
    batch_size: int | None = None,
    fp16: bool = True,
    workspace_gb: int,
) -> Path:
    from jasna.protection import protected_model

    if engine_path.exists():
        return engine_path

    _announce(f"Compiling encrypted TensorRT engine for '{model_id}'. Output: {engine_path}")
    engine_bytes = build_engine_bytes(
        onnx_bytes,
        device,
        batch_size=batch_size,
        fp16=bool(fp16),
        workspace_gb=workspace_gb,
        dynamic_batch=False,
    )
    return save_engine(engine_path, protected_model.encrypt_engine_bytes(model_id, engine_bytes))


def _announce(message: str) -> None:
    print(message)
    logging.getLogger(__name__).info("%s", message)


def save_engine(engine_path: Path, engine_bytes: bytes) -> Path:
    """Write a compiled engine whole or not at all: an engine file that exists counts as compiled."""
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(engine_path, "wb") as stream:
        stream.write(engine_bytes)
    return engine_path


def engine_runs_here(engine_bytes: bytes, device: torch.device) -> bool:
    """Whether a serialized engine loads on ``device``; TensorRT refuses one built for another GPU."""
    import tensorrt as trt

    with torch.cuda.device(device):
        return trt.Runtime(get_trt_logger()).deserialize_cuda_engine(engine_bytes) is not None
