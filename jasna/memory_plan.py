# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""One job's memory plan: who holds GPU memory and RAM in each pass of the job and how much each is
expected to take, from the memory cost table and the one GPU reading the job starts from.

The plan only checks. It logs itself once per job, one line per pass::

    memory plan <pass>: usable=<size> <holder>=<size or unmeasured> ... <rest>=<size> -> within|over

where ``<rest>`` is the consumer that takes what the holders leave (the decode workspace, the resident
blocks). Each memory decision the job then logs is compared with what the plan gives it, and one
that took more logs a check::

    memory check <decision>: granted=<size> taken=<size> pass=<pass> -> over

One decision follows the plan: a whole video's window decode takes no more than the compose pass's ``decode``
grant (``vram_budget.FreeVramBudget``), so the holders that start only once compose writes are left their share
before they run."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from jasna.gpu_memory import MemoryRecord, Value, log_memory_plan

UNMEASURED = "unmeasured"


@dataclass(frozen=True)
class Holder:
    """A consumer the plan counts in a pass; ``size`` is None while the cost table has no figure for it."""

    name: str
    size: int | None


@dataclass(frozen=True)
class PassPlan:
    """One pass of a job: what is usable, who holds part of it, and the consumer (``rest``) that is
    given what the holders leave, if the pass has one."""

    name: str
    usable: int
    holders: tuple[Holder, ...]
    rest: str | None

    @property
    def planned(self) -> int:
        """What the holders with a known size take."""
        return sum(holder.size for holder in self.holders if holder.size is not None)

    @property
    def left(self) -> int:
        """What the holders leave of ``usable``: the ``rest`` consumer's grant."""
        return self.usable - self.planned

    @property
    def fits(self) -> bool:
        return self.left >= 0

    def record_inputs(self) -> dict[str, Value]:
        inputs: dict[str, Value] = {"usable": self.usable}
        inputs |= {holder.name: UNMEASURED if holder.size is None else holder.size for holder in self.holders}
        if self.rest is not None:
            inputs[self.rest] = max(0, self.left)
        return inputs


@dataclass(frozen=True)
class Grant:
    """What the plan gives a memory decision, and the pass it counts that in."""

    pass_name: str
    size: int


def _named_size(record: MemoryRecord, key: str) -> int:
    return dict(record.inputs)[key]


def _resident_bytes(record: MemoryRecord) -> int:
    """The resident blocks and their two streaming slots, from ``resident blocks: ... -> <n>/<count> resident``."""
    resident, count = (int(part) for part in str(record.outcome).split()[0].split("/"))
    return _named_size(record, "blocks") * resident // count + _named_size(record, "slots")


def _large_canvas_bytes(record: MemoryRecord) -> int | None:
    return _named_size(record, "needs") if record.outcome == "768px" else None


TAKEN: dict[str, Callable[[MemoryRecord], int | None]] = {
    "large canvas": _large_canvas_bytes,
    "segment large canvas": _large_canvas_bytes,
    "resident blocks": _resident_bytes,
    "decode budget": lambda record: record.outcome,
}
"""What each checked decision took, read from its record; None when it took nothing the plan counts. A
segment's fixed budgets are checked as the ``decode budget`` of each window, which names the canvas it
decodes at."""


@dataclass(frozen=True)
class MemoryPlan:
    passes: tuple[PassPlan, ...]
    grants: dict[str, Grant]
    """Keyed by the names of the decisions in ``TAKEN`` that this job takes."""

    def log(self) -> None:
        """Log each pass once; ``over`` when its holders need more than is usable."""
        for plan in self.passes:
            log_memory_plan(plan.name, "within" if plan.fits else "over", **plan.record_inputs())

    def check(self, record: MemoryRecord) -> MemoryRecord | None:
        """The check record of a decision ``record`` that took more than the plan gives it, else None."""
        grant = self.grants.get(record.name)
        if grant is None or record.kind != "decision":
            return None
        taken = TAKEN[record.name](record)
        if taken is None or taken <= grant.size:
            return None
        return MemoryRecord("check", record.name,
                            (("granted", grant.size), ("taken", taken), ("pass", grant.pass_name)), "over")
