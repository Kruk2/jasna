# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import ctypes
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from conftest import requires_gpu
from factories import driver_refused_allocation
from jasna import gpu_memory, windows_gpu_memory
from jasna.gpu_memory import GpuReading
from jasna.memory_costs import DENOISE_ACTIVATION_RESERVE, MIB

GIB = 1 << 30


@pytest.mark.usefixtures("nvidia_vendor")
def test_windows_caps_the_process_view_with_the_device_wide_free_vram(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (30 * GIB, 32 * GIB))
    monkeypatch.setattr(windows_gpu_memory, "nvml_free_bytes", lambda device: 12 * GIB)
    assert gpu_memory.device_free_bytes(torch.device("cuda:0")) == 12 * GIB


WHOLE_CARD_FREE = 512 * MIB


@pytest.fixture
def windows_nvidia_beside_other_programs(monkeypatch):
    """Windows NVIDIA with other programs on the card: CUDA sees 20 GiB of 32 free, NVML ``WHOLE_CARD_FREE``
    on the whole card."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpu_memory, "is_nvidia_device", lambda device: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (20 * GIB, 32 * GIB))
    monkeypatch.setattr(windows_gpu_memory, "nvml_free_bytes", lambda device: WHOLE_CARD_FREE)


@pytest.mark.usefixtures("windows_nvidia_beside_other_programs")
def test_the_tensorrt_workspace_stays_within_the_vram_free_on_the_whole_card(monkeypatch, memory_records):
    from jasna.trt import torch_tensorrt_export

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    workspace = torch_tensorrt_export.get_workspace_size_bytes()
    assert 0 < workspace <= WHOLE_CARD_FREE
    (record,) = memory_records("tensorrt workspace")
    assert (dict(record.inputs)["free"], dict(record.inputs)["view"]) == (WHOLE_CARD_FREE, 20 * GIB)


@pytest.mark.usefixtures("windows_nvidia_beside_other_programs")
def test_the_editor_scan_keeps_its_masks_in_ram_when_other_programs_hold_the_vram(memory_records):
    """CUDA's figure leaves room for the masks; the whole card has less free than the scan leaves on it."""
    from jasna.gui.mosaic_scan import _ScanTensorCollector
    from jasna.memory_costs import SCAN_VRAM_RESERVE

    assert WHOLE_CARD_FREE <= SCAN_VRAM_RESERVE.bytes
    spills = []
    _ScanTensorCollector(capacity=10, mask_hw=(2, 2), batch_size=2, device="cpu", on_spill=lambda: spills.append(True))
    assert spills == [True]
    assert [record.outcome for record in memory_records("scan masks")] == ["host"]


@pytest.mark.parametrize(("integrated", "available", "expected"), [(True, 85, 85), (True, 127, 120), (False, 85, 3)])
def test_spark_counts_reclaimable_cache_once_across_processes(monkeypatch, integrated, available, expected):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(gpu_memory, "linux_arm64", lambda: True)
    props = SimpleNamespace(major=12, minor=1, is_integrated=integrated)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (3 * GIB, 120 * GIB))
    monkeypatch.setattr(gpu_memory, "committable_bytes", lambda: available * GIB)
    device = torch.device("cuda:0")
    assert gpu_memory.device_free_bytes(device) == expected * GIB
    beside = gpu_memory.read_gpu_memory_beside(device, GIB)
    assert beside.usable == (expected if integrated else expected - 1) * GIB


def test_linux_reads_cuda_alone(monkeypatch):
    monkeypatch.setattr(gpu_memory, "linux_arm64", lambda: False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (11 * GIB, 32 * GIB))
    monkeypatch.setattr(windows_gpu_memory, "nvml_free_bytes", lambda device: pytest.fail("NVML read on Linux"))
    assert gpu_memory.device_free_bytes(torch.device("cuda:0")) == 11 * GIB


_DGPU_LUID = bytes.fromhex("8f6a010000000000")
_IGPU_LUID = bytes.fromhex("1c7b010000000000")


@pytest.fixture
def amd_windows(monkeypatch):
    """Windows AMD with an RX 9070 XT; ``set_adapters`` sets this process's budget and use of each
    display adapter Windows lists, or the error DXGI raises."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.version, "hip", "7.16.26385")
    monkeypatch.setattr(windows_gpu_memory, "nvml_free_bytes", lambda device: pytest.fail("NVML read on AMD"))
    monkeypatch.setattr(windows_gpu_memory, "hip_device_luid", lambda index: _DGPU_LUID)

    def set_adapters(adapters):
        def video_memory(luid):
            if isinstance(adapters, OSError):
                raise adapters
            return adapters.get(luid)

        monkeypatch.setattr(windows_gpu_memory, "process_video_memory", video_memory)

    return set_adapters


@pytest.mark.parametrize(
    ("free", "budget", "usage", "expected"),
    [(20 * GIB, 15 * GIB, 3 * GIB, 12 * GIB), (10 * GIB, 15 * GIB, 3 * GIB, 10 * GIB), (20 * GIB, 15 * GIB, 16 * GIB, 0)],
)
def test_free_vram_is_capped_at_what_the_windows_budget_has_left(free, budget, usage, expected):
    assert gpu_memory.budget_capped_free_bytes(free, budget - usage) == expected


@pytest.mark.parametrize(("reading", "usable"), [
    # Linux: the driver's figure is device-wide already
    (GpuReading(total=32 * GIB, view=11 * GIB), 11 * GIB),
    # Windows NVIDIA: CUDA counts only this process, NVML the whole GPU, so the smaller one is what is free
    (GpuReading(total=32 * GIB, view=30 * GIB, device_free=12 * GIB), 12 * GIB),
    (GpuReading(total=32 * GIB, view=10 * GIB, device_free=12 * GIB), 10 * GIB),
    # Windows AMD: HIP's figure capped at what this process's Windows budget has left, never below none
    (GpuReading(total=16 * GIB, view=14 * GIB, budget_left=9 * GIB), 9 * GIB),
    (GpuReading(total=16 * GIB, view=14 * GIB, budget_left=-GIB), 0),
], ids=["linux", "nvml-smaller", "cuda-smaller", "amd-budget", "amd-over-budget"])
def test_a_reading_keeps_its_figures_apart_and_uses_the_smallest(reading, usable):
    assert reading.usable == usable


@pytest.mark.parametrize(("reading", "low"), [
    (GpuReading(total=15909 * MIB, view=12263 * MIB), False),
    # #1011: the LTX worker beside the encode pass filled the card until the video reader's next batch failed
    (GpuReading(total=15909 * MIB, view=23 * MIB), True),
    # Windows NVIDIA: CUDA sees room, other programs hold the rest of the card
    (GpuReading(total=16 * GIB, view=12 * GIB, device_free=100 * MIB), True),
    # Windows AMD: past the budget Windows moves VRAM to system RAM
    (GpuReading(total=16 * GIB, view=12 * GIB, budget_left=100 * MIB), True),
], ids=["room", "card-full", "nvml-full", "amd-budget-spent"])
def test_the_card_runs_low_when_the_whole_card_has_little_free(reading, low):
    assert gpu_memory.gpu_runs_low(reading) is low


@pytest.mark.parametrize(
    ("adapters", "expected"),
    [
        ({_IGPU_LUID: (30 * GIB, 0), _DGPU_LUID: (15 * GIB, 3 * GIB)}, 12 * GIB),
        # no adapter with the GPU's LUID: HIP's figure, as before
        ({_IGPU_LUID: (30 * GIB, 0)}, 20 * GIB),
        # DXGI refused (as it might inside the restricted LTX worker): HIP's figure, the job goes on
        (OSError("DXGI CreateDXGIFactory1 failed (HRESULT 0x80070005)"), 20 * GIB),
    ],
)
def test_amd_windows_caps_hip_with_the_gpus_windows_budget(monkeypatch, amd_windows, adapters, expected):
    amd_windows(adapters)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (20 * GIB, 32 * GIB))
    assert gpu_memory.device_free_bytes(torch.device("cuda:0")) == expected


def test_worker_free_vram_on_amd_windows_is_capped_by_its_own_budget(monkeypatch, amd_windows):
    from jasna.ltx import inference

    amd_windows({_DGPU_LUID: (13 * GIB, 3 * GIB)})
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (15 * GIB, 16 * GIB))
    free_vram = inference.free_vram_beside_parent(torch.device("cuda:0"), 12 * GIB)
    assert free_vram(torch.device("cuda:0")).usable == 10 * GIB


@pytest.mark.parametrize(("usage", "over"), [(16 * GIB, True), (14 * GIB, False)])
def test_amd_windows_warns_when_windows_moved_vram_to_system_ram(caplog, amd_windows, usage, over):
    amd_windows({_DGPU_LUID: (15 * GIB, usage)})
    with caplog.at_level("WARNING", logger=gpu_memory.logger.name):
        assert gpu_memory.warn_over_windows_budget(torch.device("cuda:0")) is over
    assert bool(caplog.records) is over


_NvmlQuery = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(windows_gpu_memory._NvmlMemory))


def _fake_nvml(total: int, free: int):
    def query(handle, out):
        out.contents.total = total
        out.contents.free = free
        out.contents.used = total - free
        return 0

    return SimpleNamespace(nvmlDeviceGetMemoryInfo=_NvmlQuery(query))


@pytest.mark.parametrize(
    ("nvml_total", "cuda_total", "disagrees"),
    [
        # Measured GB10 row: NVML answers the v1 query with a bogus ~62.5 GiB pool while CUDA sees 86.68 GiB.
        (67_108_864_000, 93_066_629_120, True),
        # A real dGPU: NVML's total stays within the WDDM reservation, well under 5% of CUDA's.
        (105 * GIB, 110 * GIB, False),
    ],
)
def test_nvml_total_disagrees_with_cuda(nvml_total, cuda_total, disagrees):
    assert windows_gpu_memory._nvml_total_disagrees_with_cuda(nvml_total, cuda_total) is disagrees


@pytest.mark.usefixtures("nvidia_vendor")
def test_windows_soc_gpu_caps_the_process_view_at_the_host_available_ram(monkeypatch):
    # Same measured GB10 row through device_free_bytes.
    monkeypatch.setattr(sys, "platform", "win32")
    props = SimpleNamespace(uuid="abc", total_memory=93_066_629_120, pci_domain_id=0, pci_bus_id=1, pci_device_id=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (92_648_583_168, 93_066_629_120))
    monkeypatch.setattr(windows_gpu_memory, "_nvml_device", lambda uuid, pci_address: (_fake_nvml(67_108_864_000, 475_320_320), None))
    monkeypatch.setattr(windows_gpu_memory.psutil, "virtual_memory", lambda: SimpleNamespace(available=14_832_648_192))
    assert gpu_memory.device_free_bytes(torch.device("cuda:0")) == 14_832_648_192


def test_nvml_total_within_wddm_reserve_keeps_nvml_figure(monkeypatch):
    # A real dGPU: NVML's total stays within 5% of CUDA's (the WDDM reservation).
    props = SimpleNamespace(uuid="abc", total_memory=110 * GIB, pci_domain_id=0, pci_bus_id=1, pci_device_id=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (109 * GIB, 110 * GIB))
    monkeypatch.setattr(windows_gpu_memory, "_nvml_device", lambda uuid, pci_address: (_fake_nvml(105 * GIB, 40 * GIB), None))
    assert windows_gpu_memory.nvml_free_bytes(torch.device("cuda:0")) == 40 * GIB


_HOLD_VRAM = """
import sys
import torch
held = torch.ones(int(sys.argv[1]), dtype=torch.uint8, device="cuda")
torch.cuda.synchronize()
print("held", flush=True)
sys.stdin.read()
"""


@requires_gpu
def test_vram_held_by_another_process_is_not_free():
    device = torch.device("cuda:0")
    # On a SoC GPU the NVML clamp is replaced by the host's available-RAM bound, which
    # a commit-backed unified pool does not track, so the device-wide check cannot apply.
    if sys.platform == "win32" and not torch.version.hip:
        props, memory = windows_gpu_memory._nvml_memory(device)
        if windows_gpu_memory._nvml_total_disagrees_with_cuda(memory.total, props.total_memory):
            pytest.skip("SoC GPU (NVML/CUDA total mismatch): the NVML clamp is replaced by the host available bound")
    before = gpu_memory.device_free_bytes(device)
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_VRAM, str(2 * GIB)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        assert gpu_memory.device_free_bytes(device) <= before - int(1.5 * GIB)
    finally:
        holder.communicate("")


@requires_gpu
@pytest.mark.parametrize("device", [torch.device("cuda"), torch.device("cuda:0")])
def test_reserving_at_most_hands_the_cache_back_instead_of_growing_past_the_budget(device):
    torch.empty(1, device=device)
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    with gpu_memory.reserving_at_most(device, GIB):
        smaller = torch.empty(600 << 20, dtype=torch.uint8, device=device)
        del smaller
        larger = torch.empty(700 << 20, dtype=torch.uint8, device=device)
        del larger
    assert torch.cuda.max_memory_reserved(device) - reserved <= GIB
    torch.empty(3 * GIB, dtype=torch.uint8, device=device)


@requires_gpu
def test_allocatable_vram_stops_where_allocations_fail_and_frees_the_probe():
    device = torch.device("cuda:0")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved(device)
    torch.cuda.set_per_process_memory_fraction((reserved + GIB) / total, device)
    try:
        allocatable = gpu_memory.allocatable_bytes(device, total)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0, device)
    assert GIB // 2 < allocatable <= GIB
    assert torch.cuda.memory_reserved(device) == reserved


_IMPOSSIBLE_ALLOCATION_BYTES = 1 << 50
"""More than any GPU and its system-memory fallback: the driver refuses it at once, allocating nothing."""

_REFUSE_WITHOUT_ALLOCATOR_CACHE = f"""
import torch
from jasna.gpu_memory import gpu_refused_allocation
try:
    torch.empty({_IMPOSSIBLE_ALLOCATION_BYTES}, dtype=torch.uint8, device="cuda")
except RuntimeError as error:
    print(type(error).__name__, error.error_code, gpu_refused_allocation(error))
"""


@requires_gpu
def test_an_allocation_the_gpu_refuses_counts_as_refused_and_other_gpu_errors_do_not():
    with pytest.raises(torch.OutOfMemoryError) as refused:
        torch.empty(_IMPOSSIBLE_ALLOCATION_BYTES, dtype=torch.uint8, device="cuda:0")
    with pytest.raises(torch.AcceleratorError) as invalid_device:
        torch.cuda.set_device(torch.cuda.device_count())
    assert gpu_memory.gpu_refused_allocation(refused.value)
    assert not gpu_memory.gpu_refused_allocation(invalid_device.value)


@requires_gpu
def test_with_the_allocator_cache_off_a_refused_allocation_still_counts_as_refused():
    """The cache switch is read once per process, so the allocation runs in a child (#847). The tests' stand-in
    for that refusal is the error the child gets."""
    child = subprocess.run(
        [sys.executable, "-c", _REFUSE_WITHOUT_ALLOCATOR_CACHE],
        env={**os.environ, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1", "PYTORCH_NO_HIP_MEMORY_CACHING": "1"},
        capture_output=True, text=True, check=True,
    )
    stand_in = driver_refused_allocation()
    assert child.stdout.split() == [type(stand_in).__name__, str(stand_in.error_code), "True"]


@pytest.mark.parametrize(("free", "resident"), [
    (40 * GIB, 4), (DENOISE_ACTIVATION_RESERVE.bytes + 2 * GIB + 2 * GIB, 2),
], ids=["room for all", "two beside the reserve and both slots"])
def test_resident_blocks_probe_only_what_all_resident_needs(free, resident):
    """Four 1 GiB blocks, of which the streamed ones pass through two slots of the largest block's size."""
    from jasna.ltx import sampler

    limits = []
    assert sampler.resident_block_count([GIB] * 4, lambda limit: limits.append(limit) or min(free, limit)) == resident
    assert limits == [4 * GIB + DENOISE_ACTIVATION_RESERVE.bytes + 2 * GIB]


@pytest.mark.usefixtures("nvidia_vendor")
def test_used_vram_is_what_the_whole_gpu_does_not_have_free(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (30 * GIB, 32 * GIB))
    monkeypatch.setattr(windows_gpu_memory, "nvml_free_bytes", lambda device: 12 * GIB)
    assert gpu_memory.device_used_bytes(torch.device("cuda:0")) == 20 * GIB
