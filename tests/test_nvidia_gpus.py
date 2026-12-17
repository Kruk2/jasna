# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import os
import subprocess

import pytest

from jasna import nvidia_gpus
from jasna.nvidia_gpus import MissingGpuError, NvidiaGpu, limit_cuda_to, parse_nvidia_smi, read_nvidia_gpus

TWO_GPUS = (
    "GPU-5090, NVIDIA GeForce RTX 5090, 85, 1200, 2400\n"
    "GPU-4090, NVIDIA GeForce RTX 4090, 10, 600, 2400\n"
)


def test_parse_nvidia_smi_keeps_every_gpu_in_order_with_unreadable_usage_as_zero() -> None:
    unreadable = "GPU-old, Tesla K80, [N/A], [N/A], [N/A]\n\n"
    assert parse_nvidia_smi(unreadable + TWO_GPUS) == (
        NvidiaGpu("GPU-old", "Tesla K80", 0, 0, 0),
        NvidiaGpu("GPU-5090", "NVIDIA GeForce RTX 5090", 85, 50, 2),
        NvidiaGpu("GPU-4090", "NVIDIA GeForce RTX 4090", 10, 25, 2),
    )


def test_read_nvidia_gpus_is_empty_without_nvidia_smi(monkeypatch) -> None:
    monkeypatch.setattr(nvidia_gpus.os_utils, "find_executable", lambda name: None)

    def _should_not_run(*args, **kwargs):
        raise AssertionError("subprocess.run should not be called when nvidia-smi is missing")

    monkeypatch.setattr(nvidia_gpus.subprocess, "run", _should_not_run)

    assert read_nvidia_gpus(timeout=0.5) == ()


def test_read_nvidia_gpus_parses_nvidia_smi(monkeypatch) -> None:
    monkeypatch.setattr(nvidia_gpus.os_utils, "find_executable", lambda name: "nvidia-smi")
    monkeypatch.setattr(
        nvidia_gpus.subprocess, "run", lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout=TWO_GPUS, stderr="")
    )

    assert [gpu.name for gpu in read_nvidia_gpus(timeout=0.5)] == [
        "NVIDIA GeForce RTX 5090",
        "NVIDIA GeForce RTX 4090",
    ]


@pytest.fixture
def cuda_env(monkeypatch):
    """``setup(visible, pci_order, smi)``: the CUDA variables the user set (None: unset) and what nvidia-smi
    prints; returns a reader of ``CUDA_VISIBLE_DEVICES``."""

    def setup(visible, *, pci_order=False, smi=TWO_GPUS):
        order = "PCI_BUS_ID" if pci_order else None
        for name, value in (("CUDA_VISIBLE_DEVICES", visible), ("CUDA_DEVICE_ORDER", order)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        monkeypatch.setattr(nvidia_gpus, "read_nvidia_gpus", lambda timeout: parse_nvidia_smi(smi))
        return lambda: os.environ.get("CUDA_VISIBLE_DEVICES")

    return setup


@pytest.mark.parametrize(
    ("gpu", "visible", "pci_order", "smi", "chosen"),
    [
        (1, None, False, TWO_GPUS, "1"),
        (1, None, False, "", "1"),
        (1, "3, 2", False, TWO_GPUS, "2"),
        (1, "GPU-a,GPU-b", True, TWO_GPUS, "GPU-b"),
        (1, None, True, TWO_GPUS, "GPU-4090"),
        (0, "1,0", True, TWO_GPUS, "GPU-4090"),
        (1, None, True, "GPU-old, Tesla K80, [N/A], [N/A], [N/A]\n" + TWO_GPUS, "GPU-5090"),
        ("GPU-4090", None, False, TWO_GPUS, "GPU-4090"),
        ("GPU-4090", "GPU-5090,GPU-4090", False, TWO_GPUS, "GPU-4090"),
        ("GPU-4090", "0,1", True, TWO_GPUS, "GPU-4090"),
    ],
    ids=["index", "index-without-nvidia-smi", "within-visible", "visible-uuids", "pci-uuid", "visible-pci-index", "unreadable-card",
         "uuid", "uuid-within-visible", "uuid-within-visible-pci-indexes"],
)
def test_limit_cuda_to_leaves_only_the_chosen_gpu(cuda_env, gpu, visible, pci_order, smi, chosen) -> None:
    visible_devices = cuda_env(visible, pci_order=pci_order, smi=smi)

    limit_cuda_to(gpu)

    assert visible_devices() == chosen


@pytest.mark.parametrize(
    ("gpu", "visible", "pci_order", "smi", "problem"),
    [
        (1, "0", False, TWO_GPUS, "no such GPU"),
        (0, "", False, TWO_GPUS, "no such GPU"),
        (0, "", True, TWO_GPUS, "no such GPU"),
        (2, None, False, TWO_GPUS, "no such GPU; its GPUs: NVIDIA GeForce RTX 5090, NVIDIA GeForce RTX 4090"),
        (1, None, True, TWO_GPUS.splitlines()[0], "no such GPU"),
        (0, None, True, "", "nvidia-smi"),
        ("GPU-gone", None, False, TWO_GPUS, "GPU-gone"),
        ("GPU-4090", "GPU-5090", False, TWO_GPUS, "CUDA_VISIBLE_DEVICES"),
    ],
    ids=["past-visible", "empty-visible", "empty-visible-pci-order", "past-gpu-list", "past-pci-list", "pci-order-without-nvidia-smi", "gone-uuid", "uuid-outside-visible"],
)
def test_limit_cuda_to_refuses_a_gpu_that_is_not_there(cuda_env, gpu, visible, pci_order, smi, problem) -> None:
    visible_devices = cuda_env(visible, pci_order=pci_order, smi=smi)

    with pytest.raises(MissingGpuError, match=problem):
        limit_cuda_to(gpu)
    assert visible_devices() == visible
