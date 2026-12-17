# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import threading
from collections import deque
from queue import Empty
from typing import Any


def must_wait(current_frames: int, frame_count: int, max_frames: int) -> bool:
    """Whether a put of ``frame_count`` frames waits: past ``max_frames``, unless the queue holds no
    frames (an oversized item still goes into an empty queue) or the item has none (sentinels)."""
    return frame_count > 0 and current_frames > 0 and current_frames + frame_count > max_frames


class FrameQueue:
    def __init__(self, max_frames: int):
        self._deque: deque[tuple[Any, int]] = deque()
        self._cond = threading.Condition()
        self.max_frames = max_frames
        self._current_frames = 0
        self._unfinished_tasks = 0

    def put(self, item: Any, frame_count: int = 0) -> None:
        with self._cond:
            while must_wait(self._current_frames, frame_count, self.max_frames):
                self._cond.wait()
            self._deque.append((item, frame_count))
            self._current_frames += frame_count
            self._unfinished_tasks += 1
            self._cond.notify_all()

    def get(self, timeout: float | None = None) -> Any:
        with self._cond:
            if not self._deque:
                self._cond.wait(timeout=timeout)
            if not self._deque:
                raise Empty
            item, frame_count = self._deque.popleft()
            self._current_frames -= frame_count
            self._cond.notify_all()
            return item

    def get_nowait(self) -> Any:
        with self._cond:
            if not self._deque:
                raise Empty
            item, frame_count = self._deque.popleft()
            self._current_frames -= frame_count
            self._cond.notify_all()
            return item

    def task_done(self) -> None:
        with self._cond:
            self._unfinished_tasks -= 1
            if self._unfinished_tasks <= 0:
                self._cond.notify_all()

    def join(self) -> None:
        with self._cond:
            while self._unfinished_tasks > 0:
                self._cond.wait()

    def qsize(self) -> int:
        with self._cond:
            return len(self._deque)

    @property
    def current_frames(self) -> int:
        with self._cond:
            return self._current_frames
