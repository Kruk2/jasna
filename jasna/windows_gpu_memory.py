# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""GPU memory figures only Windows can give: NVML's device-wide free VRAM (NVIDIA) and the
VRAM budget Windows gives this process (DXGI). ``jasna.accelerator`` decides when to read them."""

from __future__ import annotations

import ctypes
import functools
import itertools
import uuid

import psutil
import torch

from jasna.accelerator import gpu_pci_address

_NVML_ERROR_NOT_FOUND = 6


class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


@functools.cache
def _nvml_device(uuid: str, pci_address: str):
    nvml = ctypes.WinDLL("nvml.dll")
    _nvml_check(nvml, nvml.nvmlInit_v2())
    handle = ctypes.c_void_p()
    status = nvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}".encode(), ctypes.byref(handle))
    if status == _NVML_ERROR_NOT_FOUND:
        # Some drivers give CUDA and NVML different UUIDs for the same GPU (#1008).
        status = nvml.nvmlDeviceGetHandleByPciBusId_v2(pci_address.encode(), ctypes.byref(handle))
    _nvml_check(nvml, status)
    return nvml, handle


def _nvml_check(nvml, status: int) -> None:
    if status:
        nvml.nvmlErrorString.restype = ctypes.c_char_p
        raise RuntimeError(f"NVML: {nvml.nvmlErrorString(status).decode()}")


def _nvml_total_disagrees_with_cuda(nvml_total: int, cuda_total: int) -> bool:
    # A real dGPU's NVML total stays within the WDDM reservation, well under 5% of
    # CUDA's; SoC GPUs (NVIDIA GB10 and friends) answer the v1 query with a bogus
    # small pool, so their totals disagree outright.
    return nvml_total * 20 < cuda_total * 19


def _nvml_memory(device: torch.device):
    """NVML's device-wide memory info for ``device``, with the CUDA properties a caller needs
    to compare NVML's total against CUDA's (``_nvml_total_disagrees_with_cuda``), so the query
    is not repeated at each call site."""
    props = torch.cuda.get_device_properties(device)
    nvml, handle = _nvml_device(str(props.uuid), gpu_pci_address(props))
    memory = _NvmlMemory()
    _nvml_check(nvml, nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)))
    return props, memory


def nvml_free_bytes(device: torch.device) -> int:
    """VRAM free on the whole NVIDIA GPU ``device``, other programs' use included."""
    props, memory = _nvml_memory(device)
    if _nvml_total_disagrees_with_cuda(memory.total, props.total_memory):
        # CUDA's own free figure is pinned at ~99.5% of its total on these boxes, so
        # it cannot cap the budget either; the host's available RAM is the honest
        # bound on a unified-memory box, and the caller's min() caps the process
        # view at it.
        return psutil.virtual_memory().available
    return memory.free


class _Guid(ctypes.Structure):
    _fields_ = [("data1", ctypes.c_uint32), ("data2", ctypes.c_uint16), ("data3", ctypes.c_uint16),
                ("data4", ctypes.c_ubyte * 8)]


def _guid(text: str) -> _Guid:
    return _Guid.from_buffer_copy(uuid.UUID(text).bytes_le)


class _DxgiAdapterDesc1(ctypes.Structure):
    _fields_ = [("description", ctypes.c_wchar * 128), ("vendor_id", ctypes.c_uint32), ("device_id", ctypes.c_uint32),
                ("sub_sys_id", ctypes.c_uint32), ("revision", ctypes.c_uint32),
                ("dedicated_video_memory", ctypes.c_size_t), ("dedicated_system_memory", ctypes.c_size_t),
                ("shared_system_memory", ctypes.c_size_t), ("luid", ctypes.c_ubyte * 8), ("flags", ctypes.c_uint32)]


class _DxgiVideoMemoryInfo(ctypes.Structure):
    _fields_ = [("budget", ctypes.c_uint64), ("current_usage", ctypes.c_uint64),
                ("available_for_reservation", ctypes.c_uint64), ("current_reservation", ctypes.c_uint64)]


_IID_IDXGI_FACTORY1 = "770aae78-f26f-4dba-a829-253c83d1b387"
_IID_IDXGI_ADAPTER3 = "645967a4-1392-4310-a798-8053ce3e93fd"
_DXGI_ERROR_NOT_FOUND = 0x887A0002 - (1 << 32)
_DXGI_MEMORY_SEGMENT_GROUP_LOCAL = 0
_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x800
# vtable slots: IUnknown 0-2, IDXGIObject 3-6, IDXGIFactory 7-11, IDXGIFactory1 12-13;
# IDXGIAdapter 7-9, IDXGIAdapter1 10, IDXGIAdapter2 11, IDXGIAdapter3 12-17
_QUERY_INTERFACE, _RELEASE = 0, 2
_FACTORY_ENUM_ADAPTERS1 = 12
_ADAPTER_GET_DESC1 = 10
_ADAPTER_QUERY_VIDEO_MEMORY_INFO = 14


def _com_method(interface: ctypes.c_void_p, slot: int, *argtypes):
    function = ctypes.cast(interface, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0][slot]
    method = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(function)
    return lambda *args: method(interface, *args)


def _check_hresult(result: int, call: str) -> None:
    if result < 0:
        raise OSError(f"DXGI {call} failed (HRESULT 0x{result & 0xFFFFFFFF:08X})")


def _adapter_luid(adapter: ctypes.c_void_p) -> bytes:
    desc = _DxgiAdapterDesc1()
    _check_hresult(_com_method(adapter, _ADAPTER_GET_DESC1, ctypes.POINTER(_DxgiAdapterDesc1))(ctypes.byref(desc)),
                   "GetDesc1")
    return bytes(desc.luid)


def _memory_interface(adapter: ctypes.c_void_p) -> ctypes.c_void_p:
    adapter3 = ctypes.c_void_p()
    _check_hresult(_com_method(adapter, _QUERY_INTERFACE, ctypes.POINTER(_Guid), ctypes.POINTER(ctypes.c_void_p))(
        ctypes.byref(_guid(_IID_IDXGI_ADAPTER3)), ctypes.byref(adapter3)), "QueryInterface(IDXGIAdapter3)")
    return adapter3


def _find_adapter(luid: bytes) -> ctypes.c_void_p | None:
    """The IDXGIAdapter3 of the display adapter with ``luid``, for the caller to keep; None when
    Windows lists no such adapter. Finding it lists every display adapter."""
    factory = ctypes.c_void_p()
    dxgi = ctypes.WinDLL("dxgi.dll", winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32)
    _check_hresult(dxgi.CreateDXGIFactory1(ctypes.byref(_guid(_IID_IDXGI_FACTORY1)), ctypes.byref(factory)),
                   "CreateDXGIFactory1")
    try:
        enum_adapters = _com_method(factory, _FACTORY_ENUM_ADAPTERS1, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        for index in itertools.count():
            adapter = ctypes.c_void_p()
            result = enum_adapters(index, ctypes.byref(adapter))
            if result == _DXGI_ERROR_NOT_FOUND:
                return None
            _check_hresult(result, "EnumAdapters1")
            try:
                if _adapter_luid(adapter) == luid:
                    return _memory_interface(adapter)
            finally:
                _com_method(adapter, _RELEASE)()
    finally:
        _com_method(factory, _RELEASE)()


def _query_video_memory(adapter: ctypes.c_void_p) -> tuple[int, int]:
    info = _DxgiVideoMemoryInfo()
    _check_hresult(_com_method(adapter, _ADAPTER_QUERY_VIDEO_MEMORY_INFO, ctypes.c_uint, ctypes.c_int,
                               ctypes.POINTER(_DxgiVideoMemoryInfo))(
        0, _DXGI_MEMORY_SEGMENT_GROUP_LOCAL, ctypes.byref(info)), "QueryVideoMemoryInfo")
    return info.budget, info.current_usage


_adapters: dict[bytes, ctypes.c_void_p] = {}
"""The adapter of each LUID a caller asked about, kept until the process ends so a poll does not
list every display adapter again."""


def process_video_memory(luid: bytes) -> tuple[int, int] | None:
    """This process's budget and use of the dedicated VRAM of the display adapter with ``luid``, as
    Windows (DXGI) reports them; None when Windows lists no such adapter. The budget is what Windows
    lets this process keep in VRAM; past it Windows moves the process's allocations to system RAM
    instead of failing them. Raises ``OSError`` when DXGI fails."""
    adapter = _adapters.get(luid)
    if adapter is None:
        adapter = _find_adapter(luid)
        if adapter is None:
            return None
        _adapters[luid] = adapter
    try:
        return _query_video_memory(adapter)
    except OSError:
        # A driver restart leaves the kept adapter unusable: the next call finds it again.
        del _adapters[luid]
        raise


# hipDeviceProp_t (R0600) starts with char name[256] and a 16-byte hipUUID, then char luid[8] (filled on Windows).
_HIP_PROPERTIES_LUID_OFFSET = 272
_HIP_PROPERTIES_BYTES = 4096


@functools.cache
def hip_device_luid(index: int) -> bytes:
    """The LUID of the display adapter behind HIP device ``index``."""
    from jasna.media.cuda_kernel import check_hip, hip_runtime

    hip = hip_runtime()
    hip.hipGetDevicePropertiesR0600.argtypes = [ctypes.c_void_p, ctypes.c_int]
    hip.hipGetDevicePropertiesR0600.restype = ctypes.c_int
    properties = ctypes.create_string_buffer(_HIP_PROPERTIES_BYTES)
    check_hip(hip.hipGetDevicePropertiesR0600(properties, index), "hipGetDevicePropertiesR0600")
    return properties.raw[_HIP_PROPERTIES_LUID_OFFSET:_HIP_PROPERTIES_LUID_OFFSET + 8]
