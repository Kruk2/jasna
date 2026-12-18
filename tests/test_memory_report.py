# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import sys

import pytest

from jasna.gpu_memory import MemoryRecord, format_record
from memory_report import main, memory_findings

GIB = 1 << 30


def _decision(name: str, outcome, **inputs) -> MemoryRecord:
    return MemoryRecord("decision", name, tuple(inputs.items()), outcome)


ROOMY = [
    _decision("decode tiles", "1 x 64x768x768 tiles", window="57x768x768", budget=20 * GIB),
    _decision("decode share", "1.00", canvas="768x768", budget_steps="0", refused_windows="1"),
    _decision("resident blocks", "48/48 resident", free=28 * GIB),
    _decision("large canvas", "768px", requested=True, free=28 * GIB, saved="none"),
    _decision("large canvas", "512px", requested=False, free=28 * GIB, saved="none"),
    _decision("segment large canvas", "768px", requested=True, total=32 * GIB),
    _decision("decoded window place", "gpu", budget=20 * GIB),
    _decision("encode windows on gpu", 18 * GIB, free=28 * GIB, reserve=10 * GIB),
    _decision("window groups", "10", free=12 * GIB, windows="10"),
    _decision("scan masks", "gpu", free=28 * GIB),
    _decision("seed preview transformer", "kept", free=20 * GIB),
    _decision("idle worker", "stays", requested=True),
    _decision("decode budget", 4 * GIB, canvas="512px"),
    _decision("tensorrt workspace", 26 * GIB, free=28 * GIB),
    _decision("streamed blocks ram", "at least 40/48 resident", ram_left=2 * GIB),
    MemoryRecord("check", "denoise pass", (("granted", 11 * GIB), ("measured", 9 * GIB)), "within"),
    MemoryRecord("check", "process RAM", (("rss", 3 * GIB),), "app before transformer"),
    MemoryRecord("plan", "compose", (("usable", 28 * GIB),), "within"),
]

TIGHT = [
    _decision("decode tiles", "2 x 128x448x768 tiles", window="121x768x768", budget=9 * GIB),
    _decision("decode tiles", "none fits", window="121x768x768", budget=GIB),
    _decision("decode share", "0.75", canvas="768x768", budget_steps="1", refused_windows="1"),
    _decision("resident blocks", "28/48 resident", free=11 * GIB),
    _decision("large canvas", "512px", requested=True, free=9 * GIB, saved="none"),
    _decision("large canvas", "refused", requested=True, free=9 * GIB, saved="768px"),
    _decision("segment large canvas", "512px", requested=True, total=8 * GIB),
    _decision("decoded window place", "host", budget=9 * GIB, needs=18 * GIB),
    _decision("encode windows on gpu", 0, free=9 * GIB, reserve=10 * GIB),
    _decision("encode windows", "using RAM, GPU low", free=GIB),
    _decision("window groups", "1+1+1", free=0, windows="3"),
    _decision("denoise host", "pageable RAM", refused="4096KiB"),
    _decision("denoise refusal", "out of memory", step="3", ram_left=5 * GIB),
    _decision("scan masks", "host", free=GIB),
    _decision("seed preview transformer", "dropped", free=3 * GIB),
    _decision("idle worker", "stops", requested=True),
    MemoryRecord("check", "denoise pass", (("granted", 9 * GIB), ("measured", 10 * GIB)), "over"),
    MemoryRecord("check", "compose pass", (("granted", 9 * GIB), ("windows", "10")), "over in 2"),
    MemoryRecord("plan", "compose", (("usable", 11 * GIB),), "over"),
]


@pytest.mark.parametrize("prefix", ["", "LTX worker: ", "09:16:21 AM INFO     ", "09:16:21 AM INFO     LTX worker: "])
def test_a_roomy_log_lists_nothing(prefix):
    assert memory_findings([prefix + format_record(record) for record in ROOMY]) == {}


@pytest.mark.parametrize("record", TIGHT, ids=lambda record: f"{record.name} {record.outcome}")
def test_each_reduced_path_is_listed_under_its_name(record):
    line = format_record(record)
    assert memory_findings([f"09:22:22 AM INFO     LTX worker: {line}"]) == {(record.kind, record.name): [line]}


def test_a_tight_log_lists_each_reduced_name_once_with_every_line():
    lines = [format_record(record) for record in [*ROOMY, *TIGHT]]
    found = memory_findings(lines)
    assert {key: len(listed) for key, listed in found.items()} == {
        ("decision", "decode tiles"): 2, ("decision", "decode share"): 1, ("decision", "resident blocks"): 1,
        ("decision", "large canvas"): 2, ("decision", "segment large canvas"): 1,
        ("decision", "decoded window place"): 1, ("decision", "encode windows on gpu"): 1,
        ("decision", "encode windows"): 1, ("decision", "window groups"): 1, ("decision", "denoise host"): 1,
        ("decision", "denoise refusal"): 1, ("decision", "scan masks"): 1,
        ("decision", "seed preview transformer"): 1, ("decision", "idle worker"): 1,
        ("check", "denoise pass"): 1, ("check", "compose pass"): 1, ("plan", "compose"): 1,
    }


@pytest.mark.parametrize("line", [
    "09:22:30 AM WARNING  LTX worker: LTX could not allocate GPU memory. Retrying with a smaller tile budget.",
    "09:22:30 AM WARNING  LTX worker: LTX could not allocate the smallest tiles. Retrying once without the cache limit.",
    "WARNING:jasna.models.ltx_vae.loader:Not enough free GPU memory to decode 121 frames x 768x768 px with LTX",
    "09:20:01 AM WARNING  LTX ran out of GPU memory during denoise. Retrying once with one window at a time.",
    "09:25:40 AM ERROR    LTX needs more free GPU memory. Close other GPU applications and try again.",
])
def test_a_memory_warning_is_listed(line):
    assert [listed for lines in memory_findings([line]).values() for listed in lines] == [line]


ROOMY_SUMMARY = "  0 reduced decisions, 0 over checks or plans, 0 memory warnings"
TIGHT_SUMMARY = "  16 reduced decisions, 3 over checks or plans, 0 memory warnings"


@pytest.mark.parametrize(("records", "expect_roomy", "status", "summary"), [
    (ROOMY, True, 0, ROOMY_SUMMARY),
    (TIGHT, True, 1, TIGHT_SUMMARY),
    (TIGHT, False, 0, TIGHT_SUMMARY),
])
def test_expect_roomy_fails_only_when_something_is_listed(tmp_path, capsys, monkeypatch, records, expect_roomy, status, summary):
    log = tmp_path / "clip.log"
    log.write_text("\n".join(format_record(record) for record in records), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["memory_report.py", str(log), *(["--expect-roomy"] if expect_roomy else [])])
    assert main() == status
    assert capsys.readouterr().out.splitlines()[-1] == summary
