# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""What every thread of this process is doing, for the log of a run that stopped advancing."""

from __future__ import annotations

import sys
import threading
import traceback


def thread_stack_lines(excluding: str) -> list[str]:
    """One ``[thread name]`` entry with its call stack per running thread, without the thread
    named ``excluding`` (the one that asks)."""
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    lines = []
    for ident, frame in sys._current_frames().items():
        name = names.get(ident, f"Thread-{ident}")
        if name != excluding:
            lines.append(f"  [{name}]\n{''.join(traceback.format_stack(frame))}")
    return lines
