# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import logging

import pytest

from factories import logged_memory_levels, logged_memory_records, parsed_memory_record
from jasna import gpu_memory
from jasna.gpu_memory import MIB, GpuReading, MemoryRecord, format_record, record_changed

GIB = 1 << 30


def _decode_budget(budget: int, *, emptied: bool = True, canvas: str = "512px") -> MemoryRecord:
    return MemoryRecord("decision", "decode budget", (("canvas", canvas), ("read", budget), ("emptied", emptied)), budget)


@pytest.mark.parametrize("record", [
    _decode_budget(12 * GIB),
    MemoryRecord("decision", "resident blocks", (("free", 11 * GIB + 7 * MIB), ("reserve", 3 * GIB)), "25/48 resident"),
    MemoryRecord("check", "denoise pass", (("granted", 9 * GIB), ("measured", 10 * GIB)), "over"),
    MemoryRecord("decision", "encode windows on gpu", (("free", 3 * GIB), ("reserve", 10 * GIB)), -7 * GIB),
    MemoryRecord("decision", "resident blocks", (
        *GpuReading(total=16 * GIB, view=15 * GIB, budget_left=-GIB, hidden=2 * GIB).figures().items(), ("reserve", 3 * GIB)
    ), "0/48 resident"),
], ids=["size outcome", "words outcome", "check", "negative size", "reading"])
def test_a_logged_record_parses_back_to_itself(record):
    assert parsed_memory_record(format_record(record)) == record


def test_a_record_logs_sizes_in_whole_mib_rounded_down():
    record = _decode_budget(12 * GIB + MIB - 1)
    assert format_record(record) == "memory decision decode budget: canvas=512px read=12288MiB emptied=yes -> 12288MiB"


def test_a_worker_line_parses_with_the_prefix_this_process_adds():
    record = _decode_budget(6 * GIB)
    assert parsed_memory_record(f"LTX worker: INFO:jasna.gpu_memory:{format_record(record)}") == record


@pytest.mark.parametrize(("logged", "record", "changed"), [
    (None, _decode_budget(8 * GIB), True),
    (_decode_budget(8 * GIB), _decode_budget(8 * GIB), False),
    (_decode_budget(8 * GIB), _decode_budget(8 * GIB + 511 * MIB), False),
    (_decode_budget(8 * GIB), _decode_budget(8 * GIB - 512 * MIB), False),
    (_decode_budget(8 * GIB), _decode_budget(8 * GIB - 1024 * MIB), True),
    (_decode_budget(8 * GIB), _decode_budget(8 * GIB, emptied=False), True),
    (_decode_budget(8 * GIB), _decode_budget(8 * GIB, canvas="768px"), True),
    (_decode_budget(8 * GIB), MemoryRecord("decision", "decode budget", (("canvas", "512px"),), 8 * GIB), True),
    (_decode_budget(8 * GIB), MemoryRecord("decision", "decode budget", _decode_budget(8 * GIB).inputs, "8 GiB"), True),
], ids=["first", "same", "wandered", "one budget step", "two budget steps", "word", "canvas", "inputs", "outcome"])
def test_a_repeated_record_counts_as_changed_only_when_it_says_something_new(logged, record, changed):
    assert record_changed(logged, record) is changed


def test_a_decision_taken_again_unchanged_logs_at_debug_until_its_figures_add_up_to_a_step(caplog):
    gpu_memory.start_memory_log()
    with caplog.at_level(logging.DEBUG, logger=gpu_memory.logger.name):
        for free in (8 * GIB, 8 * GIB + 300 * MIB, 8 * GIB + 600 * MIB, 8 * GIB + 700 * MIB):
            gpu_memory.log_memory_decision("window groups", "1 group", free=free)
        gpu_memory.start_memory_log()
        gpu_memory.log_memory_decision("window groups", "1 group", free=8 * GIB + 700 * MIB)

    assert logged_memory_levels(caplog, "window groups") == [
        logging.INFO, logging.DEBUG, logging.INFO, logging.DEBUG, logging.INFO
    ]
    assert [record.inputs for record in logged_memory_records(caplog, "window groups")][2] == (("free", 8 * GIB + 600 * MIB),)


def test_a_per_track_decision_reaches_the_info_log_once_per_job_and_only_when_memory_limits_it(caplog):
    gpu_memory.start_memory_log()
    with caplog.at_level(logging.DEBUG, logger=gpu_memory.logger.name):
        for outcome, limited in (("3", False), ("2+1", True), ("1+2", True), ("3", False), ("1+1+1", True)):
            gpu_memory.log_per_track_memory_decision("window groups", outcome, limited=limited, free=2 * GIB, windows="3")
        gpu_memory.start_memory_log()
        gpu_memory.log_per_track_memory_decision("window groups", "2+1", limited=True, free=2 * GIB, windows="3")

    assert logged_memory_levels(caplog, "window groups") == [
        logging.DEBUG, logging.INFO, logging.DEBUG, logging.DEBUG, logging.DEBUG, logging.INFO
    ]


def test_a_per_track_decision_is_still_checked_against_the_job_s_plan(caplog):
    gpu_memory.start_memory_log()

    def over_its_grant(record):
        return MemoryRecord("check", record.name, (("taken", record.outcome),), "over")

    with caplog.at_level(logging.DEBUG, logger=gpu_memory.logger.name), gpu_memory.memory_plan_followed(over_its_grant):
        gpu_memory.log_per_track_memory_decision("decode budget", 4 * GIB, limited=False, canvas="512px")

    assert logged_memory_levels(caplog, "decode budget") == [logging.DEBUG, logging.INFO]



def test_process_ram_distinguishes_private_commit_from_linux_address_space(monkeypatch, memory_records):
    monkeypatch.setattr("sys.platform", "linux")
    gpu_memory.log_process_memory("job start")
    monkeypatch.setattr("sys.platform", "win32")
    gpu_memory.log_process_memory("job end")
    linux, windows = [dict(record.inputs) for record in memory_records("process RAM")]
    assert linux["rss"] > 0
    assert "private_commit" not in linux
    assert windows["private_commit"] > 0
