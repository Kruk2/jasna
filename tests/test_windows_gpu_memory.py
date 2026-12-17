# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import ctypes
import re
from types import SimpleNamespace

import pytest
import torch

from jasna import windows_gpu_memory

GIB = 1 << 30

LUID = bytes.fromhex("8f6a010000000000")


@pytest.fixture
def dxgi(monkeypatch):
    """A PC whose one display adapter has ``LUID``; records each time the adapters are listed and
    lets a test set the next answers (a budget and use, or the error DXGI raises)."""
    monkeypatch.setattr(windows_gpu_memory, "_adapters", {})
    listings = []
    answers = []

    def find_adapter(luid):
        listings.append(luid)
        return "adapter" if luid == LUID else None

    def query_video_memory(adapter):
        answer = answers.pop(0)
        if isinstance(answer, OSError):
            raise answer
        return answer

    monkeypatch.setattr(windows_gpu_memory, "_find_adapter", find_adapter)
    monkeypatch.setattr(windows_gpu_memory, "_query_video_memory", query_video_memory)
    return listings, answers


def test_polling_the_budget_lists_the_display_adapters_once(dxgi):
    listings, answers = dxgi
    answers += [(15, 3), (15, 4)]

    assert [windows_gpu_memory.process_video_memory(LUID) for _ in range(2)] == [(15, 3), (15, 4)]
    assert listings == [LUID]


def test_an_adapter_windows_does_not_list_has_no_budget(dxgi):
    assert windows_gpu_memory.process_video_memory(bytes(8)) is None


def test_the_adapter_is_found_again_after_dxgi_failed_on_it(dxgi):
    listings, answers = dxgi
    answers += [OSError("DXGI QueryVideoMemoryInfo failed (HRESULT 0x887A0005)"), (15, 3)]

    with pytest.raises(OSError, match="QueryVideoMemoryInfo"):
        windows_gpu_memory.process_video_memory(LUID)
    assert windows_gpu_memory.process_video_memory(LUID) == (15, 3)
    assert listings == [LUID, LUID]


_NVML_NO_PERMISSION, _NVML_NOT_FOUND = 4, 6
_HandleLookup = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p))
_MemoryQuery = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(windows_gpu_memory._NvmlMemory))
_GPUS = [
    {"uuid": "GPU-aaaaaaaa-0000-0000-0000-000000000001", "pci": (0, 0x01, 0), "free": 3 * GIB},
    {"uuid": "GPU-bbbbbbbb-0000-0000-0000-000000000002", "pci": (0, 0x41, 0), "free": 7 * GIB},
]


def _pci_ids(text: bytes) -> tuple[int, int, int]:
    domain, bus, device, _function = (int(part, 16) for part in re.split(r"[:.]", text.decode()))
    return domain, bus, device


def _nvml_dll(uuid_status: int | None = None):
    """nvml.dll on a PC with ``_GPUS`` in NVML's order; a handle is the GPU's NVML position + 1.
    ``uuid_status`` replaces every UUID lookup's answer."""

    def lookup(matches):
        def find(text, handle):
            for position, gpu in enumerate(_GPUS, start=1):
                if matches(gpu, text):
                    handle[0] = position
                    return 0
            return _NVML_NOT_FOUND

        return find

    find_by_uuid = lookup(lambda gpu, text: gpu["uuid"] == text.decode())

    def uuid_lookup(text, handle):
        return find_by_uuid(text, handle) if uuid_status is None else uuid_status

    def memory_info(handle, out):
        out.contents.total = out.contents.free = _GPUS[handle - 1]["free"]
        return 0

    def error_string(status):
        return {_NVML_NO_PERMISSION: b"Insufficient Permissions", _NVML_NOT_FOUND: b"Not Found"}[status]

    return SimpleNamespace(
        nvmlInit_v2=lambda: 0,
        nvmlDeviceGetHandleByUUID=_HandleLookup(uuid_lookup),
        nvmlDeviceGetHandleByPciBusId_v2=_HandleLookup(lookup(lambda gpu, text: gpu["pci"] == _pci_ids(text))),
        nvmlDeviceGetMemoryInfo=_MemoryQuery(memory_info),
        nvmlErrorString=error_string,
    )


@pytest.fixture
def nvidia_windows(monkeypatch):
    """A Windows PC where CUDA sees only NVML's second GPU, as ``cuda:0``; the test picks the UUID CUDA
    reports for it, the PCI bus it reports and how nvml.dll answers."""
    windows_gpu_memory._nvml_device.cache_clear()

    def setup(cuda_uuid, pci_bus=0x41, nvml=None):
        props = SimpleNamespace(uuid=cuda_uuid, total_memory=7 * GIB, pci_domain_id=0, pci_bus_id=pci_bus,
                                pci_device_id=0)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
        monkeypatch.setattr(ctypes, "WinDLL", lambda name: nvml or _nvml_dll(), raising=False)

    yield setup
    windows_gpu_memory._nvml_device.cache_clear()


@pytest.mark.parametrize(
    "cuda_uuid",
    [
        "bbbbbbbb-0000-0000-0000-000000000002",
        # Some drivers give CUDA a UUID NVML does not know (#1008); the card is found by its PCI bus.
        "cccccccc-0000-0000-0000-000000000003",
    ],
)
def test_nvml_reads_the_card_cuda_runs_on(nvidia_windows, cuda_uuid):
    nvidia_windows(cuda_uuid)
    assert windows_gpu_memory.nvml_free_bytes(torch.device("cuda:0")) == 7 * GIB


@pytest.mark.parametrize(
    ("cuda_uuid", "pci_bus", "uuid_status", "error"),
    [
        ("bbbbbbbb-0000-0000-0000-000000000002", 0x41, _NVML_NO_PERMISSION, "Insufficient Permissions"),
        ("cccccccc-0000-0000-0000-000000000003", 0x65, None, "Not Found"),
    ],
)
def test_nvml_failures_raise(nvidia_windows, cuda_uuid, pci_bus, uuid_status, error):
    nvidia_windows(cuda_uuid, pci_bus, _nvml_dll(uuid_status))
    with pytest.raises(RuntimeError, match=f"NVML: {error}"):
        windows_gpu_memory.nvml_free_bytes(torch.device("cuda:0"))
