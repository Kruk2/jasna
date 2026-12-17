# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import csv

import measure_memory_costs as measure
from jasna import memory_costs
from jasna.memory_costs import MIB

TYPEPERF_OUTPUT = """\
"(PDH-CSV 4.0)","\\\\PC\\GPU Adapter Memory(luid_0x00000000_0x0001887F_phys_0)\\Dedicated Usage","\\\\PC\\GPU Adapter Memory(luid_0x00000000_0x00019C8D_phys_0)\\Dedicated Usage"
"12/10/2026 21:25:47.550","1457324032.000000","0.000000"
"12/10/2026 21:25:48.555","1457324032.000000","2147483648.000000"
Exiting, please wait...
The command completed successfully.
"""


def test_the_adapter_counter_reads_the_busiest_adapter_of_each_sample():
    rows = csv.reader(TYPEPERF_OUTPUT.splitlines())
    assert [used for used in map(measure.busiest_adapter_bytes, rows) if used is not None] == [1457324032, 2147483648]


def test_a_measured_line_pastes_into_the_cost_table_as_the_figure_rounded_up():
    line = measure.measured_line("VIDEO_ENCODER_2160P", 1234 * MIB + 1, "RTX 5090 32 GB", "what the encoder adds")
    name, expression = line.split(" = ", 1)
    cost = eval(expression, vars(memory_costs))
    assert (name, cost.bytes, cost.provenance.basis) == ("VIDEO_ENCODER_2160P", 1235 * MIB, "measured")
    assert cost.provenance.source.startswith("RTX 5090 32 GB, ") and cost.provenance.source.endswith(": what the encoder adds")
