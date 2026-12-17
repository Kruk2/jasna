# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from pathlib import Path
import threading

from jasna.nvidia_gpus import NvidiaGpu, clamp_pct, read_nvidia_gpus

_DRM_CLASS_PATH = Path("/sys/class/drm")


@dataclass(frozen=True)
class SystemStats:
    gpu_util: int | None
    vram_util: int | None
    ram_util: int
    cpu_util: int
    nvidia_gpus: tuple[NvidiaGpu, ...]


def working_gpu(gpus: tuple[NvidiaGpu, ...], uuid: str | None) -> NvidiaGpu | None:
    """The GPU with ``uuid`` (the one Jasna works on); the first one while that is not known yet."""
    return next((gpu for gpu in gpus if gpu.uuid == uuid), gpus[0] if gpus else None)


def _read_amd_sysfs() -> tuple[int | None, int | None]:
    for card in sorted(_DRM_CLASS_PATH.glob("card[0-9]*")):
        device = card / "device"
        try:
            if (device / "vendor").read_text(encoding="utf-8").strip().lower() != "0x1002":
                continue
            gpu_path = device / "gpu_busy_percent"
            gpu_util = (
                clamp_pct(float(gpu_path.read_text(encoding="utf-8").strip()))
                if gpu_path.is_file()
                else None
            )
            used = int((device / "mem_info_vram_used").read_text(encoding="utf-8"))
            total = int((device / "mem_info_vram_total").read_text(encoding="utf-8"))
            vram_util = clamp_pct((used / total) * 100.0) if total > 0 else None
            return gpu_util, vram_util
        except (OSError, ValueError):
            continue
    return None, None


def working_gpu_uuid() -> str | None:
    """nvidia-smi's UUID of cuda:0, the GPU this Jasna works on, once CUDA has started."""
    import torch

    if not torch.cuda.is_initialized():
        return None
    from jasna.accelerator import cuda_gpu_uuid

    return cuda_gpu_uuid(0)


def read_gpu_vram(nvidia_gpus: tuple[NvidiaGpu, ...]) -> tuple[int | None, int | None]:
    if not nvidia_gpus:
        return _read_amd_sysfs()
    gpu = working_gpu(nvidia_gpus, working_gpu_uuid())
    return gpu.gpu_util, gpu.vram_util


def read_cpu_ram() -> tuple[int, int]:
    import psutil
    cpu_util = clamp_pct(psutil.cpu_percent(interval=None))
    ram_util = clamp_pct(psutil.virtual_memory().percent)
    return cpu_util, ram_util


def read_system_stats() -> SystemStats:
    cpu_util, ram_util = read_cpu_ram()
    nvidia_gpus = read_nvidia_gpus(timeout=0.5)
    gpu_util, vram_util = read_gpu_vram(nvidia_gpus)
    return SystemStats(
        gpu_util=gpu_util,
        vram_util=vram_util,
        ram_util=ram_util,
        cpu_util=cpu_util,
        nvidia_gpus=nvidia_gpus,
    )


def start_poller(stop: threading.Event, on_stats: Callable[[SystemStats], None]) -> threading.Thread:
    """Call ``on_stats(read_system_stats())`` on a daemon thread every 1.5 s until ``stop`` is set."""

    def loop():
        while not stop.is_set():
            on_stats(read_system_stats())
            stop.wait(1.5)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread
