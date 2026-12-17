# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Lightweight engine-path helpers — no torch / tensorrt imports."""
from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable
from pathlib import Path

from jasna._frozen import is_frozen
from jasna.os_utils import install_dir

logger = logging.getLogger(__name__)


def model_weights_dir() -> Path:
    """Resolve the ``model_weights`` directory.

    When running as a frozen executable, models are bundled next to the executable.
    In a dev / source checkout we fall back to a CWD-relative path so existing dev
    workflows keep working.
    """
    if is_frozen():
        return install_dir() / "model_weights"
    return Path("model_weights")


def configure_torch_compile_cache() -> None:
    """Keep torch.compile's kernels and autotuning picks under ``model_weights`` (unless
    ``TORCHINDUCTOR_CACHE_DIR`` is set), so they survive reboots and later runs reuse the same
    kernels and autotuning picks."""
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str((model_weights_dir() / "torch-compile-cache").resolve()))
    cache = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"])
    nearest = next(path for path in (cache, *cache.parents) if path.exists())
    if not os.access(nearest, os.W_OK):
        logger.warning("Compile cache %s is not writable: every LTX run will tune its kernels again", cache)


_DEFAULT_RESTORATION_MODELS = {
    "basicvsrpp": "lada_mosaic_restoration_model_generic_v1.2.pth",
    "ltx": "ltx-restore",
}


def default_restoration_model_path(model_name: str) -> Path:
    return model_weights_dir() / _DEFAULT_RESTORATION_MODELS[model_name]


def _operating_system_suffix() -> str:
    return ".win" if os.name == "nt" else ".linux"


def engine_system_suffix(gpu: str) -> str:
    """The end of an engine name: the GPU architecture it was built for (``cuda_arch_name``, e.g. ``sm89``)
    and the operating system. A TensorRT engine runs only on the GPU architecture it was built for."""
    return f".{gpu}{_operating_system_suffix()}"


def legacy_engine_path(path: str | Path, gpu: str) -> Path:
    """The name Jasna 0.12.3 and older gave the engine at ``path``: without the GPU architecture."""
    path = Path(path)
    return path.with_name(path.name.replace(engine_system_suffix(gpu), _operating_system_suffix()))


def adopt_legacy_engine(path: str | Path, gpu: str, runs_on_this_gpu: Callable[[Path], bool]) -> None:
    """Rename a missing engine's legacy file to ``path`` when it runs on this GPU, so an upgrade does
    not recompile it."""
    path = Path(path)
    legacy = legacy_engine_path(path, gpu)
    if not path.exists() and legacy.is_file() and runs_on_this_gpu(legacy):
        legacy.rename(path)
        logger.info("Renamed TensorRT engine %s to %s", legacy.name, path.name)


def engine_precision_name(*, fp16: bool) -> str:
    return "fp16" if bool(fp16) else "fp32"


def get_onnx_tensorrt_engine_path(
    onnx_path: str | Path,
    *,
    gpu: str,
    batch_size: int | None = None,
    fp16: bool = True,
    dynamic_batch: bool = False,
) -> Path:
    onnx_path = Path(onnx_path)
    suffix = ""
    if batch_size is not None:
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        suffix += f".bs1-{batch_size}" if dynamic_batch else f".bs{batch_size}"
    suffix += ".fp16" if bool(fp16) else ""
    suffix += engine_system_suffix(gpu)
    suffix += ".engine"
    return onnx_path.with_suffix(suffix)


def get_yolo_tensorrt_engine_path(model_path: str | Path, *, gpu: str, batch_size: int, fp16: bool) -> Path:
    model_path = Path(model_path)
    if model_path.suffix.lower() != ".pt":
        raise ValueError(f"Expected a .pt YOLO checkpoint, got: {model_path}")
    onnx_path = model_path.with_suffix(".onnx")
    return get_onnx_tensorrt_engine_path(onnx_path, gpu=gpu, batch_size=batch_size, fp16=bool(fp16))


UNET4X_ONNX_PATH = model_weights_dir() / "unet-4x.onnx"
UNET4X_ONNX_ENC_PATH = model_weights_dir() / "unet-4x.onnx.enc"

SD15_HF_REPO = "Kruk2/sd-15-jav"
SD15_DIR = model_weights_dir() / "sd-15-jav"
SD15_CKPT_PATH = SD15_DIR / "sd15-200000.ckpt"
SD15_CKPT_ENC_PATH = SD15_DIR / "sd15-200000.ckpt.enc"


def get_unet4x_engine_path(onnx_path: str | Path | None = None, fp16: bool = True, *, gpu: str) -> Path:
    if onnx_path is None:
        onnx_path = UNET4X_ONNX_PATH
    return get_onnx_tensorrt_engine_path(onnx_path, gpu=gpu, batch_size=None, fp16=fp16)


def get_unet4x_encrypted_engine_path(fp16: bool = True, *, gpu: str) -> Path:
    plain = get_unet4x_engine_path(UNET4X_ONNX_PATH, fp16=fp16, gpu=gpu)
    return plain.parent / (plain.name + ".enc")


def unet4x_plaintext_available() -> bool:
    return UNET4X_ONNX_PATH.exists() and not is_frozen()


def expected_unet4x_engine_path(fp16: bool = True, *, gpu: str) -> Path:
    """The unet-4x engine file that should exist on disk for this build: the plaintext
    engine in source/dev, the encrypted engine in frozen builds. Single source of truth
    for "is unet-4x already compiled?" used by both the compiler and the GUI preflight."""
    if unet4x_plaintext_available():
        return get_unet4x_engine_path(fp16=fp16, gpu=gpu)
    return get_unet4x_encrypted_engine_path(fp16=fp16, gpu=gpu)


BASICVSRPP_DIRECTIONS = ("backward_1", "forward_1", "backward_2", "forward_2")

# The preprocess and upsample stages run in fixed-size batches instead of one
# call per clip. TensorRT sizes an engine's scratch for its largest profile
# shape and that scratch scales linearly with the batch, so a clip-sized engine
# reserves gigabytes the batched one does not: at 180 frames, b180 upsample
# costs 3.2 GB more than b30 (identical speed) and b180 preprocess 0.8 GB more
# than b60 (+2 ms per clip). Both are also independent of the clip length, so
# changing the max clip size no longer recompiles any engine.
BASICVSRPP_UPSAMPLE_BATCH = 30
BASICVSRPP_PREPROCESS_BATCH = 60


BASICVSRPP_TENSORRT_MIN_VRAM_BYTES = 4 * 1024**3


def basicvsrpp_runs_on_tensorrt(*, requested: bool, nvidia: bool, fp16: bool, total_vram_bytes: int) -> bool:
    """The one rule for running BasicVSR++ through TensorRT sub-engines instead of PyTorch: when
    asked for, on a usable NVIDIA GPU with at least 4 GiB of VRAM, in fp16 (fp32 engines are not built)."""
    return requested and nvidia and fp16 and total_vram_bytes >= BASICVSRPP_TENSORRT_MIN_VRAM_BYTES


def basicvsrpp_tensorrt_on_device(device, *, requested: bool, fp16: bool) -> bool:
    """``basicvsrpp_runs_on_tensorrt`` for ``device`` (a torch device or its name)."""
    import torch

    from jasna.accelerator import is_nvidia_device

    nvidia = is_nvidia_device(device) and torch.cuda.is_available()
    return basicvsrpp_runs_on_tensorrt(
        requested=requested,
        nvidia=nvidia,
        fp16=fp16,
        total_vram_bytes=torch.cuda.get_device_properties(device).total_memory if nvidia else 0,
    )


def basicvsrpp_sub_engine_dir(model_weights_path: str) -> str:
    stem = os.path.splitext(os.path.basename(model_weights_path))[0]
    return os.path.join(os.path.dirname(model_weights_path), f"{stem}_sub_engines")


def get_basicvsrpp_sub_engine_paths(model_weights_path: str, fp16: bool, gpu: str) -> dict[str, str]:
    engine_dir = basicvsrpp_sub_engine_dir(model_weights_path)
    prec = engine_precision_name(fp16=fp16)
    suf = engine_system_suffix(gpu)
    paths: dict[str, str] = {}
    for d in BASICVSRPP_DIRECTIONS:
        paths[f"loop_body_{d}"] = os.path.join(engine_dir, f"loop_body_{d}.trt_{prec}{suf}.engine")
    paths["preprocess"] = os.path.join(
        engine_dir, f"preprocess_b{BASICVSRPP_PREPROCESS_BATCH}.trt_{prec}{suf}.engine"
    )
    paths["upsample"] = os.path.join(
        engine_dir, f"upsample_dyn_b{BASICVSRPP_UPSAMPLE_BATCH}.trt_{prec}{suf}.engine"
    )
    return paths


def all_basicvsrpp_sub_engines_exist(model_weights_path: str, fp16: bool, gpu: str) -> bool:
    return all(basicvsrpp_sub_engine_exists(p)
               for p in get_basicvsrpp_sub_engine_paths(model_weights_path, fp16, gpu).values())


def engine_exports_verified() -> bool:
    """Engine exports are verified before loading in Linux release builds."""
    return sys.platform == "linux" and is_frozen()


def basicvsrpp_sub_engine_exists(path: str) -> bool:
    if engine_exports_verified():
        from jasna.protection.export_cache import available
        return available(path)
    return os.path.isfile(path)
