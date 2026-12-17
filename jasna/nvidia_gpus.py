# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""NVIDIA GPUs as nvidia-smi lists them (PCI bus order), read without starting CUDA."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

from jasna import os_utils


@dataclass(frozen=True)
class NvidiaGpu:
    uuid: str
    name: str
    gpu_util: int
    vram_util: int
    vram_gb: int
    """Total VRAM, rounded to whole GB; 0 when nvidia-smi can't read it."""


def clamp_pct(value: float) -> int:
    v = int(round(float(value)))
    if v < 0:
        return 0
    if v > 100:
        return 100
    return v


def _usage_pct(compute) -> int:
    try:
        return clamp_pct(compute())
    except (ValueError, ZeroDivisionError):
        return 0  # nvidia-smi prints [N/A] for usage some GPUs cannot report


def _vram_gb(mem_total_mib: str) -> int:
    try:
        return round(float(mem_total_mib) / 1024)
    except ValueError:
        return 0


def parse_nvidia_smi(stdout: str) -> tuple[NvidiaGpu, ...]:
    """The GPUs in ``nvidia-smi --query-gpu=uuid,name,utilization.gpu,memory.used,memory.total
    --format=csv,noheader,nounits`` output, in its (PCI bus) order. A GPU whose usage is unreadable
    stays in the list with usage 0, so a position in it is still a PCI index."""
    gpus = []
    for line in stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            continue
        uuid, name, gpu_util, mem_used, mem_total = parts
        gpus.append(NvidiaGpu(
            uuid,
            name,
            _usage_pct(lambda: float(gpu_util)),
            _usage_pct(lambda: float(mem_used) / float(mem_total) * 100.0),
            _vram_gb(mem_total),
        ))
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


class MissingGpuError(LookupError):
    pass


LIMITED_TO_ENV = "JASNA_CUDA_LIMITED_TO"
"""The GPU ``limit_cuda_to`` last limited CUDA to, so a second limit to it changes nothing."""


def limit_cuda_to(gpu: int | str) -> None:
    """Show CUDA only ``gpu``, so Jasna and every process it starts use it as cuda:0: an int is the
    GPU torch numbers ``cuda:<gpu>``, a str a GPU's UUID. A ``CUDA_VISIBLE_DEVICES`` the user set is
    chosen from, never widened. With ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` a number becomes the GPU's
    UUID, because the LTX worker does not get ``CUDA_DEVICE_ORDER``. Must run before CUDA starts.
    Raises ``MissingGpuError`` (``CUDA_VISIBLE_DEVICES`` left as it is) when there is no such GPU. Limiting
    again to the same GPU keeps the first limit (launch and then GUI/CLI setup both apply it)."""
    if os.environ.get(LIMITED_TO_ENV) == str(gpu):
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = None if visible is None else ([] if visible == "" else [entry.strip() for entry in visible.split(",")])
    pci_order = os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    needs_list = isinstance(gpu, str) or pci_order or (allowed is None and gpu > 0)
    listed = read_nvidia_gpus(timeout=5.0) if needs_list else ()
    pci_uuids = [found.uuid for found in listed]

    def no_such_gpu() -> MissingGpuError:
        return MissingGpuError(f"this PC has no such GPU; its GPUs: {', '.join(found.name for found in listed)}")

    def as_uuid(entry: str) -> str:
        if not (pci_order and entry.isdigit()):
            return entry
        if not pci_uuids:
            raise MissingGpuError(
                "nvidia-smi did not list the GPUs, which CUDA_DEVICE_ORDER=PCI_BUS_ID needs; "
                "set CUDA_VISIBLE_DEVICES to the GPU's UUID instead"
            )
        if int(entry) >= len(pci_uuids):
            raise no_such_gpu()
        return pci_uuids[int(entry)]

    if isinstance(gpu, str):
        if gpu not in pci_uuids:
            raise MissingGpuError(f"this PC has no GPU {gpu}")
        if allowed is not None and gpu not in map(as_uuid, allowed):
            raise MissingGpuError(f"CUDA_VISIBLE_DEVICES={visible} leaves out GPU {gpu}")
        chosen = gpu
    elif allowed is None:
        if listed and gpu >= len(listed):
            raise no_such_gpu()
        chosen = as_uuid(str(gpu))
    elif gpu < len(allowed):
        chosen = as_uuid(allowed[gpu])
    else:
        raise MissingGpuError("this PC has no such GPU")
    os.environ["CUDA_VISIBLE_DEVICES"] = chosen
    os.environ[LIMITED_TO_ENV] = str(gpu)
