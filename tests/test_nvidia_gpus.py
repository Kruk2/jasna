import subprocess

import pytest

from jasna import nvidia_gpus
from jasna.nvidia_gpus import NvidiaGpu, parse_nvidia_smi, read_nvidia_gpus, visible_device_for

TWO_GPUS = (
    "GPU-5090, NVIDIA GeForce RTX 5090, 85, 1200, 2400\n"
    "GPU-4090, NVIDIA GeForce RTX 4090, 10, 600, 2400\n"
)


def test_parse_nvidia_smi_reads_every_gpu_in_order_and_skips_unreadable_ones() -> None:
    unreadable = "GPU-old, Tesla K80, [N/A], 0, 0\n\n"
    assert parse_nvidia_smi(unreadable + TWO_GPUS) == (
        NvidiaGpu("GPU-5090", "NVIDIA GeForce RTX 5090", 85, 50),
        NvidiaGpu("GPU-4090", "NVIDIA GeForce RTX 4090", 10, 25),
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


@pytest.mark.parametrize(
    ("index", "visible", "pci_uuids", "chosen"),
    [
        (1, None, [], "1"),
        (1, "3, 2", [], "2"),
        (1, "GPU-a,GPU-b", ["GPU-x"], "GPU-b"),
        (1, None, ["GPU-5090", "GPU-4090"], "GPU-4090"),
        (0, "1,0", ["GPU-5090", "GPU-4090"], "GPU-4090"),
    ],
)
def test_visible_device_for_names_the_gpu_torch_numbers_index(index, visible, pci_uuids, chosen) -> None:
    assert visible_device_for(index, visible, pci_uuids) == chosen


@pytest.mark.parametrize(("visible", "pci_uuids"), [("0", []), (None, ["GPU-5090"])])
def test_visible_device_for_rejects_a_gpu_that_is_not_there(visible, pci_uuids) -> None:
    with pytest.raises(IndexError):
        visible_device_for(1, visible, pci_uuids)
