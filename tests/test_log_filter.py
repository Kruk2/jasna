# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import logging

from jasna.gui.log_filter import runtime_log_level_for_filter, should_include_log_entry


def test_should_include_log_entry_respects_filter_level() -> None:
    assert should_include_log_entry(level="DEBUG", filter_level="debug")
    assert should_include_log_entry(level="INFO", filter_level="debug")

    assert not should_include_log_entry(level="DEBUG", filter_level="info")
    assert should_include_log_entry(level="INFO", filter_level="info")
    assert should_include_log_entry(level="WARNING", filter_level="info")
    assert should_include_log_entry(level="ERROR", filter_level="info")

    assert not should_include_log_entry(level="INFO", filter_level="warning")
    assert should_include_log_entry(level="WARNING", filter_level="warning")
    assert should_include_log_entry(level="ERROR", filter_level="warning")

    assert not should_include_log_entry(level="WARNING", filter_level="error")
    assert should_include_log_entry(level="ERROR", filter_level="error")


def test_critical_records_pass_every_filter() -> None:
    assert all(
        should_include_log_entry(level="CRITICAL", filter_level=filter_level)
        for filter_level in ("debug", "info", "warning", "error")
    )


def test_runtime_log_level_for_filter_only_enables_debug_on_debug_filter() -> None:
    assert runtime_log_level_for_filter(filter_level="debug") == logging.DEBUG
    assert runtime_log_level_for_filter(filter_level="info") == logging.INFO
    assert runtime_log_level_for_filter(filter_level="warning") == logging.INFO
    assert runtime_log_level_for_filter(filter_level="error") == logging.INFO

