"""GPU and system memory as Jasna's memory decisions see it, logged in one format.

Every place that sizes work from a memory reading logs what it read and what it decided::

    memory decision <name>: <key>=<value> ... -> <outcome>

and a pass that can measure what it used logs that against what it was granted::

    memory check <name>: granted=<size> measured=<size> ... -> <outcome>

A value is a size in bytes, logged in whole MiB rounded down (``12288MiB``), ``yes``/``no``, or one word.
The outcome may be several words. A user's log then says what each decision saw, and its lines can
be replayed as test cases."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

logger = logging.getLogger(__name__)

MIB = 1 << 20

Value = bool | int | str
"""``yes``/``no``, a size in bytes, or a word."""

RecordKind = Literal["decision", "check"]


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

    def log(self, record: MemoryRecord) -> None:
        key = (record.kind, record.name)
        if record_changed(self._logged.get(key), record):
            self._logged[key] = record
            logger.info(format_record(record))
        else:
            logger.debug(format_record(record))

    def forget(self) -> None:
        self._logged.clear()


_log = _MemoryLog()


def log_memory_decision(name: str, outcome: Value, **inputs: Value) -> None:
    _log.log(MemoryRecord("decision", name, tuple(inputs.items()), outcome))


def log_memory_check(name: str, outcome: Value, **inputs: Value) -> None:
    _log.log(MemoryRecord("check", name, tuple(inputs.items()), outcome))


def start_memory_log() -> None:
    """A new job logs each of its decisions at info again."""
    _log.forget()
