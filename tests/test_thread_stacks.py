# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import threading

from jasna.thread_stacks import thread_stack_lines


def _park(parked: threading.Event, leave: threading.Event) -> None:
    parked.set()
    leave.wait()


def test_thread_stacks_name_each_thread_and_where_it_waits_without_the_asking_one():
    parked, leave = threading.Event(), threading.Event()
    thread = threading.Thread(target=_park, args=(parked, leave), name="ParkedWorker")
    thread.start()
    try:
        parked.wait()
        lines = thread_stack_lines(excluding=threading.current_thread().name)
    finally:
        leave.set()
        thread.join()

    (parked_stack,) = [line for line in lines if "[ParkedWorker]" in line]
    assert "in _park" in parked_stack
    assert not any(f"[{threading.current_thread().name}]" in line for line in lines)
