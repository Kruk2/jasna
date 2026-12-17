# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from contextlib import nullcontext
from enum import StrEnum
import functools
import hashlib
import importlib.util
import logging
import ntpath
import os
import platform
import re
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn.functional as F

from jasna._frozen import is_frozen
from jasna.rocm_bootstrap import TRITON_HIP_ARCHITECTURES

log = logging.getLogger(__name__)

HIP_KERNEL_ARCHITECTURES = frozenset({"gfx1030", *TRITON_HIP_ARCHITECTURES, "gfx908", "gfx90a", "gfx942", "gfx950"})
"""The targets of the ``jasna/media/*.cu`` bundles: the Triton set plus RDNA2 and Instinct."""

# BasicVSR++ meets a new convolution batch for every clip length. FAST never
# writes the user FindDb, and the Windows ROCm wheels ship no system FindDb
# (ROCm/TheRock#7958), so every miss falls back to slow heuristic kernels forever.
# HYBRID runs a real find once per new problem and keeps the result across runs
# (issue #481: 4x faster primary restoration once the DB is seeded).
#
# That first find also benchmarks the im2col/GEMM conv solvers, whose workspace
# is about 27x the conv input: 17 GiB for the LTX VAE encoder at 768, so a
# 16 GB card runs out of memory, the find never finishes and every run fails.
# The CK solvers win those benchmarks anyway; without GEMM the peak is 4.3 GiB.
#
# Expandable segments release memory by unmapping virtual address ranges rather
# than by a device-synchronizing free, so a VramOffloader empty_cache() could
# pull pages out from under kernels another thread still had in flight — issue
# #252 caught a restorer fp16 GEMM faulting with "Page not present". The env
# names cover the versions in the field; whichever one the build reads wins.
def apply_rocm_env_defaults(environ: MutableMapping[str, str]) -> None:
    environ.setdefault("MIOPEN_FIND_MODE", "HYBRID")
    environ.setdefault("MIOPEN_DEBUG_CONV_GEMM", "0")
    # MIOpen's find also times its naive conv, which takes seconds on a big 3D conv (an LTX window length
    # the shipped tuning lacks): past Windows' 2 s GPU timeout the driver resets the GPU mid-job.
    environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_NAIVE_CONV_FWD", "0")
    environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:False")
    environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")


def has_aotriton_flash_images(torch_lib: Path) -> bool:
    return any((torch_lib / "aotriton.images").glob("*/flash/attn_fwd.zip"))


def rocm_libraries_dir() -> Path | None:
    """The ROCm wheels' ``_rocm_sdk_libraries`` folder: beside a frozen app's executable, else the installed package."""
    if is_frozen():
        from jasna.os_utils import install_dir

        return install_dir() / "_rocm_sdk_libraries"
    spec = importlib.util.find_spec("_rocm_sdk_libraries")
    return Path(next(iter(spec.submodule_search_locations))) if spec and spec.submodule_search_locations else None


def windows_miopen_system_db(platform: str, libraries: Path | None) -> Path | None:
    """The folder MIOpen should read its system databases (tuned solvers) from on Windows. The Windows ROCm
    wheels ship none, so Jasna's release build puts its own tuning in ``share/miopen/db``
    (``jasna.miopen_tuning``); MIOpen there looks beside MIOpen.dll in ``bin`` instead."""
    if platform != "win32" or libraries is None:
        return None
    database = libraries / "share" / "miopen" / "db"
    return database if database.is_dir() else None


def windows_ascii_miopen_user_folders(platform: str, environ: Mapping[str, str]) -> dict[str, str]:
    """MIOpen keeps its user database and kernel cache in ``%USERPROFILE%\\.miopen`` and fails every conv
    with miopenStatusInternalError when that path has non-ASCII letters, e.g. a Chinese user name
    (issue #808). Then both move to a per-user folder under ProgramData, or Public; values the user set win."""
    names = [name for name in ("MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR") if name not in environ]
    profile = environ.get("USERPROFILE", "")
    if platform != "win32" or profile.isascii() or not names:
        return {}
    root = next((environ[name] for name in ("PROGRAMDATA", "PUBLIC") if environ.get(name) and environ[name].isascii()), None)
    if root is None:
        log.warning("MIOpen may fail: the user folder %s has non-ASCII letters and no ASCII folder was found for its cache", profile)
        return {}
    user = hashlib.sha256(profile.encode()).hexdigest()[:12]
    folders = {"MIOPEN_USER_DB_PATH": "db", "MIOPEN_CUSTOM_CACHE_DIR": "cache"}
    return {name: ntpath.join(root, "Jasna", "miopen", user, folders[name]) for name in names}


def configure_rocm_process_env() -> None:
    """Apply the ROCm defaults to this process; call at entry points before GPU work."""
    if not torch.version.hip:
        return
    apply_rocm_env_defaults(os.environ)
    if sys.platform == "win32":
        # Windows counts cached allocations from both the app and LTX against the same VRAM budget.
        os.environ.setdefault("GPU_MAX_RESOURCE_CACHE_SIZE", "256")
    system_db = windows_miopen_system_db(sys.platform, rocm_libraries_dir())
    if system_db is not None:
        os.environ.setdefault("MIOPEN_SYSTEM_DB_PATH", str(system_db))
    user_folders = windows_ascii_miopen_user_folders(sys.platform, os.environ)
    if user_folders:
        log.info("The user folder name has non-ASCII letters; MIOpen keeps its cache in %s", user_folders)
        os.environ.update(user_folders)
    # MIOpen then runs channels-last 3D convs in NDHWC instead of transposing every input, weight
    # and output: the compiled LTX VAE encoder 5 % faster and 0.5 GiB lighter on an R9700. Eager
    # encoders (no Triton: Windows ROCm, AMD releases) run 1.6x slower with it, and BasicVSR++ and
    # RF-DETR pass no channels-last conv inputs.
    if kernel_backend(torch.device("cuda")) is KernelBackend.AMD_TRITON:
        os.environ.setdefault("PYTORCH_MIOPEN_SUGGEST_NHWC", "1")
    # Windows ROCm ships the AOTriton kernel images in a separate device wheel;
    # without them the first flash/mem-efficient SDPA launch dies with a HIP error.
    if not has_aotriton_flash_images(Path(torch.__file__).parent / "lib"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)


class AcceleratorVendor(StrEnum):
    NVIDIA = "nvidia"
    AMD = "amd"
    CPU = "cpu"


def vendor_for_device(device: torch.device | str | None = None) -> AcceleratorVendor:
    resolved = torch.device(device) if device is not None else None
    if resolved is not None and resolved.type == "cpu":
        return AcceleratorVendor.CPU
    if torch.version.hip:
        return AcceleratorVendor.AMD
    if torch.version.cuda:
        return AcceleratorVendor.NVIDIA
    return AcceleratorVendor.CPU


def is_nvidia_device(device: torch.device | str | None = None) -> bool:
    return vendor_for_device(device) is AcceleratorVendor.NVIDIA


def is_amd_device(device: torch.device | str | None = None) -> bool:
    return vendor_for_device(device) is AcceleratorVendor.AMD


@functools.cache
def has_triton() -> bool:
    """Whether Triton is installed; shared by source runs and both vendors' releases."""
    from torch.utils._triton import has_triton_package

    return has_triton_package()


class KernelBackend(StrEnum):
    """Which GPU kernels a device runs."""

    NVIDIA = "nvidia"
    NVIDIA_PRE_SM80 = "nvidia-pre-sm80"
    """No bf16 and no Triton tensor-core dot: fp16 torch kernels where Triton would run."""
    AMD_TRITON = "amd-triton"
    AMD_PREBUILT = "amd-prebuilt"
    """AMD kernels built ahead of time; packaged builds compile UNet 4x separately."""
    CPU = "cpu"

    @property
    def is_amd(self) -> bool:
        return self in (KernelBackend.AMD_TRITON, KernelBackend.AMD_PREBUILT)


def kernel_backend(device: torch.device | str) -> KernelBackend:
    resolved = torch.device(device)
    if resolved.type != "cuda":
        return KernelBackend.CPU
    if is_amd_device(resolved):
        # A release ships Triton only for UNet 4x; LTX runs on prebuilt kernels without importing it.
        return KernelBackend.AMD_PREBUILT if is_frozen() or not has_triton() else KernelBackend.AMD_TRITON
    if torch.cuda.get_device_capability(resolved) < (8, 0):
        return KernelBackend.NVIDIA_PRE_SM80
    return KernelBackend.NVIDIA


def load_gpu_libraries_ahead(device: torch.device, dtype: torch.dtype) -> None:
    """Pay what a process's first conv, first ``x @ wᵀ`` in ``dtype``, first fp32 ``a @ b`` and first
    ``torch.compile`` (hashing the Triton install) cost once, off the critical path: on ROCm each loads
    a library (MIOpen, a GEMM library per dtype and layout) or hashes ~1 GB, 0.4-1.2 s apiece."""
    if device.type != "cuda":
        return
    square = torch.zeros(8, 8, device=device, dtype=dtype)
    F.conv2d(square[None, None], square[None, None, :3, :3])
    F.linear(square, square)
    square.float() @ square.float()
    if has_triton():
        from triton.runtime.cache import triton_key

        triton_key()


_AMD_TUNING_ENV = ("MIOPEN_FIND_MODE", "MIOPEN_DEBUG_CONV_GEMM", "PYTORCH_MIOPEN_SUGGEST_NHWC")


@functools.cache
def log_amd_backend(device: torch.device) -> None:
    """Log once per process what decides AMD speed; a missing attention or video runtime warns."""
    from jasna.os_utils import check_amd_amf_runtime

    aotriton = has_aotriton_flash_images(Path(torch.__file__).parent / "lib")
    amf, _ = check_amd_amf_runtime()
    log.log(
        logging.INFO if aotriton and amf else logging.WARNING,
        "AMD backend: %s (%s), torch %s, HIP %s, %s kernels, AOTriton attention %s, AMF video %s, %s",
        torch.cuda.get_device_name(device),
        amd_gpu_architecture(device),
        torch.__version__,
        torch.version.hip,
        "Triton" if has_triton() else "prebuilt",
        "yes" if aotriton else "missing (attention runs slower)",
        "yes" if amf else "missing",
        " ".join(f"{name}={os.environ.get(name, '-')}" for name in _AMD_TUNING_ENV),
    )


RTX_30_CAPABILITY = (8, 6)
RTX_40_CAPABILITY = (8, 9)


def supports_nvfp4(device: torch.device | str) -> bool:
    """The GPUs the LTX FP4 kernels are built for."""
    from jasna.ltx.kernel_policy import FP4_ARCHS

    return is_nvidia_device(device) and torch.cuda.get_device_capability(device) in FP4_ARCHS


def linux_arm64() -> bool:
    return sys.platform == "linux" and platform.machine().lower() == "aarch64"


def supports_frame_generation(device: torch.device | str) -> bool:
    """NVIDIA's Video Frame Generation runs on RTX 40-series (Ada) and newer only."""
    return not linux_arm64() and is_nvidia_device(device) and torch.cuda.get_device_capability(device) >= RTX_40_CAPABILITY


def lacks_tensor_cores(name: str, capability: tuple[int, int]) -> bool:
    """Turing GPUs without tensor cores: GTX 16-series, MX450/MX550 and Quadro/NVIDIA T400-T2000.
    Their fp16 matmuls, convolutions and attention run 3-6x slower than fp32 (GTX 1660 Ti, 2026-12-04)."""
    return capability == (7, 5) and re.search(r"GTX|\bMX\d{3}\b|\bT\d{3,4}\b", name) is not None


def is_geforce_rtx_20(name: str, capability: tuple[int, int]) -> bool:
    """GeForce RTX 20 (Turing): its tensor cores sum fp16 products in fp16 at twice their fp32-sum rate (2080 Ti
    108 vs 54 TFLOPS). Titan, Quadro and Tesla Turing cards sum in fp32 at the full rate."""
    return capability == (7, 5) and "GeForce RTX" in name


def has_fast_fp16(device: torch.device | str) -> bool:
    """Whether fp16 math beats fp32 on ``device``: every GPU but those that ``lacks_tensor_cores``."""
    return not (is_nvidia_device(device) and lacks_tensor_cores(
        torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device)))


def cuda_arch_name(device: torch.device | str) -> str:
    """An NVIDIA GPU's compute capability as TensorRT engine names carry it, e.g. ``sm89``."""
    major, minor = torch.cuda.get_device_capability(device)
    return f"sm{major}{minor}"


def cuda_gpu_uuid(device: torch.device | str) -> str:
    """nvidia-smi's UUID of the NVIDIA GPU torch calls ``device``. Unlike a GPU number, it names the same card
    in every process, whatever their ``CUDA_DEVICE_ORDER`` and ``CUDA_VISIBLE_DEVICES``."""
    return f"GPU-{torch.cuda.get_device_properties(device).uuid}"


def gpu_pci_address(properties) -> str:
    """The PCI address (``domain:bus:device.0``) of the GPU torch describes with ``properties``."""
    return f"{properties.pci_domain_id:04x}:{properties.pci_bus_id:02x}:{properties.pci_device_id:02x}.0"


def amd_gpu_architecture(device: torch.device | str) -> str:
    """The AMD GPU's architecture without target features, e.g. ``gfx1201``."""
    return torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]


_PCI_DEVICES = Path("/sys/bus/pci/devices")


def limit_amf_to_gpu(device: torch.device | str) -> None:
    """Show AMF only the Radeon the job runs on. On Linux AMF opens its GPU through Vulkan and takes the
    first one. Beside a Ryzen's integrated GPU that is often the integrated one, where no encoder can be
    made, so the video was encoded on the CPU. A ``MESA_VK_DEVICE_SELECT`` the user set stays."""
    if sys.platform != "linux" or not torch.version.hip or "MESA_VK_DEVICE_SELECT" in os.environ:
        return
    properties = torch.cuda.get_device_properties(device)
    try:
        gpu = _PCI_DEVICES / gpu_pci_address(properties)
        vendor, model = (int((gpu / name).read_text(), 16) for name in ("vendor", "device"))
    except (AttributeError, OSError, ValueError):
        log.debug("No PCI ids for %s; AMF picks its own GPU", device)
        return
    if vendor != 0x1002:
        return
    # shortcut: the first job's GPU stays selected for the whole process, and two cards of one model look
    # alike to this filter; select per job by PCI address when a PC with several Radeons needs it.
    os.environ["MESA_VK_DEVICE_SELECT"] = f"{vendor:04x}:{model:04x}!"
    log.info("AMF video uses %s (MESA_VK_DEVICE_SELECT=%s)", properties.name, os.environ["MESA_VK_DEVICE_SELECT"])


def device_module(device: torch.device | str):
    return torch.get_device_module(torch.device(device))


def device_context(device: torch.device | str):
    resolved = torch.device(device)
    if resolved.type == "cpu":
        return nullcontext()
    return device_module(resolved).device(resolved)


def stream_context(stream: Any):
    if stream is None:
        return nullcontext()
    try:
        return device_module(stream.device).stream(stream)
    except (TypeError, ValueError):
        # Also supports lightweight stream doubles used by callers/tests.
        return torch.cuda.stream(stream)


def new_stream(device: torch.device | str):
    resolved = torch.device(device)
    return device_module(resolved).Stream(resolved)


def current_stream(device: torch.device | str):
    resolved = torch.device(device)
    return device_module(resolved).current_stream(resolved)


def new_event(device: torch.device | str):
    return device_module(torch.device(device)).Event()


def set_device(device: torch.device | str) -> None:
    resolved = torch.device(device)
    if resolved.type != "cpu":
        device_module(resolved).set_device(resolved)


def synchronize(device: torch.device | str | None = None) -> None:
    if device is None:
        torch.accelerator.synchronize()
        return
    resolved = torch.device(device)
    if resolved.type != "cpu":
        device_module(resolved).synchronize(resolved)


def empty_cache(device: torch.device | str | None = None) -> None:
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        torch.accelerator.empty_cache()
        return
    if device is not None:
        module = device_module(torch.device(device))
        if hasattr(module, "empty_cache"):
            module.empty_cache()


def release_blas_workspaces() -> None:
    """Free the workspace cuBLAS/hipBLAS keeps for every thread handle and stream it ran on
    (32 MiB each on an RTX 50). They stay allocated until the process ends otherwise, so passes
    on fresh threads and streams take more VRAM after every job of a session. Only while no
    other thread runs GPU work."""
    if torch.cuda.is_initialized():
        torch._C._cuda_clearCublasWorkspaces()


def ipc_collect(device: torch.device | str) -> None:
    module = device_module(torch.device(device))
    if hasattr(module, "ipc_collect"):
        module.ipc_collect()


def device_name(device: torch.device | str) -> str:
    resolved = torch.device(device)
    if resolved.type == "cpu":
        return "CPU"
    return str(device_module(resolved).get_device_name(resolved))
