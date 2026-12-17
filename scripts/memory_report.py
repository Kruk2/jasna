# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""List what in a Jasna log took a slower or smaller path because of a memory figure: the memory
decisions that took a reduced path, the checks and plans that came out over, and the warnings of a GPU
refusal or a job that ran out of memory. On a PC with plenty of VRAM and RAM the list should be empty.

Usage:
    python scripts/memory_report.py LOG [LOG ...] [--expect-roomy]

``--expect-roomy`` exits with status 1 when any log lists something.
"""

import argparse
import re
import sys
from pathlib import Path

_RECORD = re.compile(r"memory (?P<kind>decision|check|plan) (?P<name>[^:]+): (?P<inputs>.*?) -> (?P<outcome>.*)$")


def _resident_fewer(outcome: str) -> bool:
    resident, count = outcome.split()[0].split("/")
    return int(resident) < int(count)


def _smaller_canvas(outcome: str, inputs: dict[str, str]) -> bool:
    return inputs.get("requested") == "yes" and outcome != "768px"


_REDUCED = {
    "decode tiles": lambda outcome, inputs: outcome == "none fits" or int(outcome.split()[0]) > 1,
    "decode share": lambda outcome, inputs: float(outcome) < 1,
    "resident blocks": lambda outcome, inputs: _resident_fewer(outcome),
    "large canvas": _smaller_canvas,
    "segment large canvas": _smaller_canvas,
    "decoded window place": lambda outcome, inputs: outcome == "host",
    "encode windows on gpu": lambda outcome, inputs: outcome == "0MiB",
    "encode windows": lambda outcome, inputs: True,
    "window groups": lambda outcome, inputs: "+" in outcome,
    "denoise host": lambda outcome, inputs: True,
    "denoise refusal": lambda outcome, inputs: True,
    "scan masks": lambda outcome, inputs: outcome == "host",
    "seed preview transformer": lambda outcome, inputs: outcome == "dropped",
    "idle worker": lambda outcome, inputs: outcome == "stops",
}
"""Each decision with a full-speed outcome, and whether an outcome is the reduced path. The other
decisions (budgets and figures in bytes, the RAM floor of streamed blocks) only inform."""

_WARNINGS = (
    "could not allocate",
    "Not enough free GPU memory",
    "needs more free GPU memory",
    "ran out of GPU memory",
    "ran out of system memory",
    "ran short of RAM",
    "more free RAM",
)


def memory_findings(lines) -> dict[tuple[str, str], list[str]]:
    """The lines that took a reduced path, keyed by ``(kind, name)`` in the order first seen: a decision
    by its name, a check or plan that came out over by its name, a warning by the text it matched. Each
    line is given from ``memory`` on (a record) or whole (a warning)."""
    found: dict[tuple[str, str], list[str]] = {}
    for line in lines:
        line = line.strip()
        match = _RECORD.search(line)
        if match:
            kind, name, outcome = match["kind"], match["name"], match["outcome"]
            if kind == "decision":
                rule = _REDUCED.get(name)
                inputs = dict(item.split("=", 1) for item in match["inputs"].split())
                reduced = rule is not None and rule(outcome, inputs)
            else:
                reduced = outcome.startswith("over")
            if reduced:
                found.setdefault((kind, name), []).append(line[match.start():])
            continue
        warning = next((text for text in _WARNINGS if text in line), None)
        if warning is not None:
            found.setdefault(("warning", warning), []).append(line)
    return found


def _report(path: Path, found: dict[tuple[str, str], list[str]]) -> str:
    order = ("decision", "check", "plan", "warning")
    rows = [f"{path}"]
    for (kind, name), lines in sorted(found.items(), key=lambda item: order.index(item[0][0])):
        example = lines[0].split(": ", 1)[1] if kind != "warning" else lines[0]
        rows.append(f"  {kind} {name} x{len(lines)}: {example}")
    counts = {kind: sum(len(lines) for (each, _), lines in found.items() if each == kind) for kind in order}
    rows.append(f"  {counts['decision']} reduced decisions, {counts['check'] + counts['plan']} over checks or plans, "
                f"{counts['warning']} memory warnings")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--expect-roomy", action="store_true", help="exit with status 1 when any log lists something")
    args = parser.parse_args(argv)
    listed = False
    for path in args.logs:
        found = memory_findings(path.read_text(encoding="utf-8", errors="replace").splitlines())
        print(_report(path, found))
        listed = listed or bool(found)
    return 1 if args.expect_roomy and listed else 0


if __name__ == "__main__":
    sys.exit(main())
