"""NVIDIA GPUs as nvidia-smi lists them (PCI bus order), read without starting CUDA."""
from __future__ import annotations

from dataclasses import dataclass
import subprocess

from jasna import os_utils


@dataclass(frozen=True)
class NvidiaGpu:
    uuid: str
    name: str
    gpu_util: int
    vram_util: int


def clamp_pct(value: float) -> int:
    v = int(round(float(value)))
    if v < 0:
        return 0
    if v > 100:
        return 100
    return v


def parse_nvidia_smi(stdout: str) -> tuple[NvidiaGpu, ...]:
    """The GPUs in ``nvidia-smi --query-gpu=uuid,name,utilization.gpu,memory.used,memory.total
    --format=csv,noheader,nounits`` output, in its (PCI bus) order."""
    gpus = []
    for line in stdout.splitlines():
        try:
            uuid, name, gpu_util, mem_used, mem_total = (part.strip() for part in line.split(","))
            vram_util = clamp_pct(float(mem_used) / float(mem_total) * 100.0)
            gpus.append(NvidiaGpu(uuid, name, clamp_pct(float(gpu_util)), vram_util))
        except (ValueError, ZeroDivisionError):
            continue  # a blank line, or a GPU reporting [N/A]
    return tuple(gpus)


def read_nvidia_gpus(timeout: float) -> tuple[NvidiaGpu, ...]:
    """Every NVIDIA GPU with its usage; empty without nvidia-smi or when it fails."""
    exe_path = os_utils.find_executable("nvidia-smi")
    if exe_path is None:
        return ()
    cmd = [
        exe_path,
        "--query-gpu=uuid,name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            **os_utils.subprocess_no_window_kwargs(),
        )
    except (subprocess.TimeoutExpired, OSError):
        return ()
    if completed.returncode != 0:
        return ()
    return parse_nvidia_smi(completed.stdout or "")


def visible_device_for(index: int, visible: str | None, pci_uuids: list[str]) -> str:
    """The ``CUDA_VISIBLE_DEVICES`` value that leaves only what torch numbers ``cuda:<index>``: the
    ``index``-th entry of ``visible``, else ``index`` itself. With ``pci_uuids`` (nvidia-smi's order,
    passed when ``CUDA_DEVICE_ORDER=PCI_BUS_ID``) a number becomes that GPU's UUID, because the LTX
    worker does not get ``CUDA_DEVICE_ORDER``. Raises IndexError when there is no such GPU."""
    chosen = visible.split(",")[index].strip() if visible is not None else str(index)
    if pci_uuids and chosen.isdigit():
        return pci_uuids[int(chosen)]
    return chosen
