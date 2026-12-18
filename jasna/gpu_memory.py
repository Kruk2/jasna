# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""GPU and system memory as Jasna's memory decisions see it: one reading of a GPU's memory, and every
decision's log line in one format.

Every place that sizes work from a memory reading logs what it read and what it decided::

    memory decision <name>: <key>=<value> ... -> <outcome>

and a pass that can measure what it used logs that against what it was granted::

    memory check <name>: granted=<size> measured=<size> ... -> <outcome>

and a job's memory plan (``jasna.memory_plan``) logs each of its passes::

    memory plan <pass>: usable=<size> <holder>=<size> ... -> <outcome>

A value is a size in bytes, logged in whole MiB rounded down (``12288MiB``), ``yes``/``no``, or one word.
The outcome may be several words. A user's log then says what each decision saw, and its lines can
be replayed as test cases."""

from __future__ import annotations

import functools
import logging
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import psutil
import torch

from jasna import windows_gpu_memory
from jasna.accelerator import is_amd_device, is_nvidia_device, linux_arm64
from jasna.memory_costs import MIB, OFFLOADER_HEADROOM
from jasna.os_utils import committable_bytes

logger = logging.getLogger(__name__)


def budget_capped_free_bytes(free: int, budget_left: int | None) -> int:
    """``free`` VRAM capped at what this process's Windows budget has left; ``None`` when no budget was read."""
    return free if budget_left is None else max(0, min(free, budget_left))


@dataclass(frozen=True)
class GpuReading:
    """One reading of a GPU's memory, its figures kept apart. ``view`` is CUDA's or HIP's free figure, which on
    Windows counts only this process's VRAM (WDDM hides every other process's). ``device_free`` is NVML's
    device-wide figure (Windows NVIDIA; on a unified-memory GPU the host's available RAM). ``budget_left`` is
    what this process's Windows budget has left (Windows AMD): past it Windows quietly moves VRAM to system
    RAM and kernels wait on PCIe (#823). ``hidden`` is VRAM another process holds that ``view`` misses: the
    LTX worker's parent's, as the worker measured it once at load."""

    total: int
    view: int
    device_free: int | None = None
    budget_left: int | None = None
    hidden: int | None = None

    @property
    def usable(self) -> int:
        """VRAM free on the whole GPU for this process: the smallest of its figures."""
        free = self.view if self.device_free is None else min(self.view, self.device_free)
        if self.hidden is not None:
            free = max(0, free - self.hidden)
        return budget_capped_free_bytes(free, self.budget_left)

    def figures(self) -> dict[str, int]:
        """This reading as a memory record's inputs: ``free`` is what the decisions take, the rest what it came
        from."""
        read = {"free": self.usable, "view": self.view, "device_free": self.device_free,
                "budget_left": self.budget_left, "hidden": self.hidden, "total": self.total}
        return {key: value for key, value in read.items() if value is not None}

    @property
    def used(self) -> int:
        """VRAM in use on the whole GPU, by every program on it: CUDA/HIP contexts, allocator caches and
        native allocations included."""
        return self.total - self.usable


@functools.cache
def _warn_without_windows_budget(reason: str) -> None:
    logger.warning("VRAM: no Windows budget for this GPU (%s); sizing from the GPU's own free figure, which misses "
                   "other programs' VRAM", reason)


def reads_windows_budget(device: torch.device) -> bool:
    """Whether the free and used figures of ``device`` ask Windows for this process's VRAM budget (Windows
    AMD). A caller that polls reads it about once a second."""
    return sys.platform == "win32" and is_amd_device(device)


def _amd_windows_video_memory(device: torch.device) -> tuple[int, int] | None:
    """This process's Windows budget and use of ``device``'s VRAM, on Windows AMD only: HIP's free figure
    there counts only this process's VRAM and there is no NVML. ``None`` elsewhere or when DXGI lists no
    adapter with the device's LUID or DXGI fails (unverified inside the restricted LTX worker; the cap is then
    lost, never the job)."""
    if not reads_windows_budget(device):
        return None
    index = torch.device(device).index
    luid = windows_gpu_memory.hip_device_luid(index if index is not None else torch.cuda.current_device())
    try:
        memory = windows_gpu_memory.process_video_memory(luid)
    except OSError as error:
        _warn_without_windows_budget(str(error))
        return None
    if memory is None:
        _warn_without_windows_budget(f"Windows lists no display adapter with LUID {luid.hex()}")
    return memory


def _windows_budget_left(device: torch.device) -> int | None:
    memory = _amd_windows_video_memory(device)
    return None if memory is None else memory[0] - memory[1]


def _spark_memory(device: torch.device, total: int) -> GpuReading | None:
    # On GB10 cudaMemGetInfo excludes reclaimable page cache. The Linux figure includes
    # it, respects container limits and already accounts for the parent and worker.
    if linux_arm64():
        props = torch.cuda.get_device_properties(device)
        if (props.major, props.minor) == (12, 1) and props.is_integrated:
            return GpuReading(total, min(total, committable_bytes()))
    return None


def read_gpu_memory(device: torch.device) -> GpuReading:
    """``device``'s memory now: NVML's device-wide figure beside CUDA's on Windows NVIDIA, this process's
    Windows budget beside HIP's on Windows AMD, available system RAM on GB10, the driver's figure elsewhere."""
    view, total = torch.cuda.mem_get_info(device)
    if sys.platform == "win32" and is_nvidia_device(device):
        return GpuReading(total, view, device_free=windows_gpu_memory.nvml_free_bytes(device))
    return _spark_memory(device, total) or GpuReading(total, view, budget_left=_windows_budget_left(device))


def read_gpu_memory_beside(device: torch.device, hidden: int) -> GpuReading:
    """``device``'s memory as a process reads it beside another that holds ``hidden`` bytes its own view misses:
    CUDA's or HIP's figure, and this process's Windows budget on Windows AMD."""
    view, total = torch.cuda.mem_get_info(device)
    return _spark_memory(device, total) or GpuReading(
        total, view, budget_left=_windows_budget_left(device), hidden=hidden
    )


def gpu_runs_low(reading: GpuReading) -> bool:
    """Whether the whole card has less than ``OFFLOADER_HEADROOM`` free in ``reading``: from there a pass moves
    what it keeps on the GPU for later to RAM."""
    return reading.usable < OFFLOADER_HEADROOM.bytes


def device_free_bytes(device: torch.device) -> int:
    return read_gpu_memory(device).usable


def device_used_bytes(device: torch.device) -> int:
    reading = read_gpu_memory(device)
    _log.last_sample = time.monotonic(), reading
    return reading.used


def stall_memory() -> str:
    """Use the peak sampler's last reading. A fresh GPU call can block behind the stalled work."""
    figures = []
    sample = _log.last_sample
    if sample is not None:
        when, reading = sample
        figures.append(f"{reading.usable // MIB} MiB VRAM free of {reading.total // MIB} MiB "
                       f"(sampled {time.monotonic() - when:.1f} s ago)")
    try:
        left = committable_bytes()
        if sys.platform == "win32":
            figures.append(f"{left // MIB} MiB commit left")
            left = psutil.virtual_memory().available
        figures.append(f"{left // MIB} MiB RAM available")
    except (OSError, psutil.Error):
        figures.append("RAM reading unavailable")
    return ", ".join(figures)


def warn_over_windows_budget(device: torch.device) -> bool:
    """Warns, and returns True, when this process holds more of ``device``'s VRAM than its Windows budget
    (Windows AMD only)."""
    memory = _amd_windows_video_memory(device)
    if memory is None or memory[1] <= memory[0]:
        return False
    logger.warning("VRAM: this process uses %d MiB, more than the %d MiB Windows lets it keep on the GPU; Windows "
                   "moved the rest to system RAM, so the GPU runs slower. Closing other programs that use the GPU "
                   "helps", memory[1] >> 20, memory[0] >> 20)
    return True


_ALLOCATION_PROBE_CHUNK_BYTES = 64 << 20
_DRIVER_OUT_OF_MEMORY = 2
"""``cudaErrorMemoryAllocation`` and ``hipErrorOutOfMemory``."""


def gpu_refused_allocation(error: BaseException) -> bool:
    """Whether ``error`` is the GPU refusing an allocation: PyTorch's caching allocator raises
    ``OutOfMemoryError``, but with its cache off (``PYTORCH_NO_CUDA_MEMORY_CACHING=1``, used to debug
    GPU faults) the driver's out-of-memory error comes through as an ``AcceleratorError`` (#847)."""
    return isinstance(error, torch.OutOfMemoryError) or (
        isinstance(error, torch.AcceleratorError) and error.error_code == _DRIVER_OUT_OF_MEMORY
    )


@contextmanager
def reserving_at_most(device: torch.device, budget: int) -> Iterator[None]:
    """This process's allocator holds at most ``budget`` more than now: past it, it hands its unused
    cache back to the driver before it asks for more. Without it a decode's cache rises well past what
    the decode uses (6.0 GiB for 3.3 GiB) and fills an 8 GB card beside the app."""
    index = torch.cuda.current_device() if device.index is None else device.index
    total = torch.cuda.get_device_properties(index).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, (torch.cuda.memory_reserved(index) + budget) / total), index)
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0, index)


def allocatable_bytes(device: torch.device, limit: int) -> int:
    """How much of ``limit`` this process can really allocate on ``device`` now, found by
    allocating it in chunks and freeing them again. Windows can allow less than the free figure
    says, and without sysmem fallback the extra fails instead of spilling to RAM (#678)."""
    torch.cuda.empty_cache()
    chunks = []
    allocated = 0
    while allocated < limit:
        size = min(_ALLOCATION_PROBE_CHUNK_BYTES, limit - allocated)
        try:
            chunks.append(torch.empty(size, dtype=torch.uint8, device=device))
        except (torch.OutOfMemoryError, torch.AcceleratorError) as error:
            if not gpu_refused_allocation(error):
                raise
            logger.info("VRAM: %d of %d MiB free can be allocated", allocated >> 20, limit >> 20)
            break
        allocated += size
    chunks.clear()
    torch.cuda.empty_cache()
    return allocated


Value = bool | int | str
"""``yes``/``no``, a size in bytes, or a word."""

RecordKind = Literal["decision", "check", "plan"]


@dataclass(frozen=True)
class MemoryRecord:
    kind: RecordKind
    name: str
    inputs: tuple[tuple[str, Value], ...]
    outcome: Value


def _is_size(value: Value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _formatted(value: Value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if _is_size(value):
        return f"{value // MIB}MiB"
    return value


def format_record(record: MemoryRecord) -> str:
    inputs = " ".join(f"{key}={_formatted(value)}" for key, value in record.inputs)
    return f"memory {record.kind} {record.name}: {inputs} -> {_formatted(record.outcome)}"


REPEAT_SIZE_STEP = 512 * MIB
"""A size must move by more than this from the last info line of its kind before a repeating decision logs at
info again: free VRAM wanders by a few MiB between windows, and a decode budget, kept in 512 MiB steps, often
moves one step back and forth from window to window."""


def _changed(before: Value, after: Value) -> bool:
    if _is_size(before) and _is_size(after):
        return abs(after - before) > REPEAT_SIZE_STEP
    return before != after


def record_changed(logged: MemoryRecord | None, record: MemoryRecord) -> bool:
    """Whether ``record`` says something its kind's last info line ``logged`` did not: another
    outcome or word, another set of inputs, or a size that moved by more than ``REPEAT_SIZE_STEP``."""
    if logged is None or [key for key, _ in logged.inputs] != [key for key, _ in record.inputs]:
        return True
    before = (logged.outcome, *(value for _, value in logged.inputs))
    after = (record.outcome, *(value for _, value in record.inputs))
    return any(_changed(old, new) for old, new in zip(before, after))


class _MemoryLog:
    """Each record at info when it changed since the last info line of its kind, else at debug, so
    a decision taken for every window logs only what moved."""

    def __init__(self) -> None:
        self._logged: dict[tuple[RecordKind, str], MemoryRecord] = {}
        self.last_sample: tuple[float, GpuReading] | None = None
        self.plan_check: Callable[[MemoryRecord], MemoryRecord | None] | None = None

    def log(self, record: MemoryRecord) -> None:
        key = (record.kind, record.name)
        changed = record_changed(self._logged.get(key), record)
        if changed:
            self._logged[key] = record
        self._write(record, logging.INFO if changed else logging.DEBUG)

    def log_per_track(self, record: MemoryRecord, limited: bool) -> None:
        key = (record.kind, record.name)
        first_limited = limited and key not in self._logged
        if first_limited:
            self._logged[key] = record
        self._write(record, logging.INFO if first_limited else logging.DEBUG)

    def _write(self, record: MemoryRecord, level: int) -> None:
        logger.log(level, format_record(record))
        if record.kind == "decision" and self.plan_check is not None:
            checked = self.plan_check(record)
            if checked is not None:
                self.log(checked)

    def forget(self) -> None:
        self._logged.clear()
        self.last_sample = None


_log = _MemoryLog()


def log_memory_decision(name: str, outcome: Value, **inputs: Value) -> None:
    _log.log(MemoryRecord("decision", name, tuple(inputs.items()), outcome))


def log_per_track_memory_decision(name: str, outcome: Value, *, limited: bool, **inputs: Value) -> None:
    """A decision taken for every track, with inputs that differ each time: at info for the first one of a job
    that memory ``limited``, else at debug, so the info log of a long job says once that memory limits it."""
    _log.log_per_track(MemoryRecord("decision", name, tuple(inputs.items()), outcome), limited)


def log_memory_check(name: str, outcome: Value, **inputs: Value) -> None:
    _log.log(MemoryRecord("check", name, tuple(inputs.items()), outcome))


def log_memory_plan(name: str, outcome: Value, **inputs: Value) -> None:
    _log.log(MemoryRecord("plan", name, tuple(inputs.items()), outcome))


@contextmanager
def memory_plan_followed(check: Callable[[MemoryRecord], MemoryRecord | None] | None) -> Iterator[None]:
    """While the block runs, each decision is handed to ``check`` too (``MemoryPlan.check``), and the check
    record it gives back is logged after it; None for a job without a plan."""
    _log.plan_check = check
    try:
        yield
    finally:
        _log.plan_check = None


@dataclass(frozen=True)
class RamReading:
    """The system's RAM, and what this process can still take of it (``os_utils.committable_bytes``)."""

    total: int
    left: int


def read_ram() -> RamReading:
    return RamReading(psutil.virtual_memory().total, committable_bytes())


def log_process_memory(stage: str) -> None:
    """Separate the app's and worker's share of host memory across jobs."""
    try:
        info = psutil.Process().memory_info()
    except (OSError, psutil.Error):
        logger.warning("Could not read process RAM at %s", stage, exc_info=True)
        return
    # On Windows vms is private commit. On Linux it includes virtual reservations.
    private = {"private_commit": info.vms} if sys.platform == "win32" else {}
    log_memory_check("process RAM", stage, rss=info.rss, **private)


def start_memory_log() -> None:
    """A new job logs each of its decisions at info again."""
    _log.forget()
