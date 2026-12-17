# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Restoration preview for the segment editor.

Runs the real restoration pipeline (decode/detect -> primary -> secondary ->
blend) over bounded still or playback windows through
``jasna.pipeline_threads.run_restoration_pass``.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image

from jasna.gui.models import AppSettings
from jasna.gui.preview_frames import downscaled_size, gpu_frame_image, preview_image
from jasna.gui.queues import Cancel
from jasna.gui.video_session import PreviewPipelineWorker, build_video_session
from jasna.session_factory import RestorationSession
from jasna.media.probe import VideoMetadata
from jasna.vr180 import left_eye


@dataclass(frozen=True)
class RestorationStatus:
    message: str
    generation: int


@dataclass(frozen=True)
class RestorationFrame:
    seconds: float
    image: Image.Image
    generation: int


@dataclass(frozen=True)
class RestoredClipFrame:
    seconds: float
    image: Image.Image


@dataclass(frozen=True)
class RestorationClip:
    frames: tuple[RestoredClipFrame, ...]
    generation: int


@dataclass(frozen=True)
class RestorationFailed:
    message: str
    generation: int


RestorationEvent = RestorationStatus | RestorationFrame | RestorationClip | RestorationFailed


@dataclass(frozen=True)
class _Request:
    center_seconds: float
    settings: AppSettings
    generation: int
    playback: bool


@dataclass(frozen=True)
class PreviewWindow:
    seek_ts: float
    end_pts: int
    center_pts: int


def preview_window(metadata: VideoMetadata, center_seconds: float, max_clip_size: int) -> PreviewWindow:
    window_duration = max_clip_size / float(metadata.video_fps)
    start_seconds = min(
        max(0.0, center_seconds - window_duration / 2),
        max(0.0, float(metadata.duration) - window_duration),
    )
    time_base = float(metadata.time_base)
    end_pts = metadata.start_pts + round((start_seconds + window_duration) / time_base)
    center_pts = metadata.start_pts + round(max(start_seconds, center_seconds) / time_base)
    return PreviewWindow(seek_ts=start_seconds, end_pts=end_pts, center_pts=center_pts)


def playback_window(metadata: VideoMetadata, start_seconds: float, max_clip_size: int) -> PreviewWindow:
    start_seconds = min(max(0.0, start_seconds), float(metadata.duration))
    end_seconds = min(
        float(metadata.duration),
        start_seconds + max_clip_size / float(metadata.video_fps),
    )
    time_base = float(metadata.time_base)
    start_pts = metadata.start_pts + round(start_seconds / time_base)
    end_pts = metadata.start_pts + round(end_seconds / time_base)
    return PreviewWindow(seek_ts=start_seconds, end_pts=end_pts, center_pts=start_pts)


class _CenterFrameCollector:
    """PassFrameWriter that keeps the restored frame closest to ``center_pts`` and
    cancels the pass once the center has been written."""

    def __init__(
        self,
        center_pts: int,
        cancel_event: threading.Event,
        lut_applier=None,
        *,
        stereo: str = "off",
    ) -> None:
        self._center_pts = center_pts
        self._cancel_event = cancel_event
        self._lut_applier = lut_applier
        self._stereo = stereo
        self.best_pts: int | None = None
        self._best_frame = None
        self.done = False

    def write(self, frame, pts: int) -> None:
        if self.done:
            return
        if self.best_pts is None or abs(pts - self._center_pts) < abs(self.best_pts - self._center_pts):
            self.best_pts = pts
            frame = left_eye(frame, self._stereo)
            if self._lut_applier is not None:
                frame = self._lut_applier.apply(frame)
            self._best_frame = frame.clone()
        if pts >= self._center_pts:
            self.done = True
            self._cancel_event.set()

    def after_write(self, frames_written: int, stop_event: threading.Event) -> None:
        pass

    @property
    def has_result(self) -> bool:
        return self._best_frame is not None

    def result_image(self, max_size: tuple[int, int]) -> Image.Image:
        frame = self._best_frame
        return gpu_frame_image(frame, downscaled_size((int(frame.shape[-1]), int(frame.shape[-2])), max_size))


class _PlaybackFrameCollector:
    def __init__(
        self,
        metadata: VideoMetadata,
        max_size: tuple[int, int],
        lut_applier=None,
        *,
        stereo: str = "off",
    ) -> None:
        self._metadata = metadata
        self._max_size = max_size
        self._lut_applier = lut_applier
        self._stereo = stereo
        self._frames: list[tuple[int, Image.Image]] = []

    @property
    def done(self) -> bool:
        return bool(self._frames)

    def write(self, frame, pts: int) -> None:
        self._frames.append(
            (
                pts,
                preview_image(frame, self._max_size, lut_applier=self._lut_applier, stereo=self._stereo),
            )
        )

    def after_write(self, frames_written: int, stop_event: threading.Event) -> None:
        pass

    def result_frames(self) -> tuple[RestoredClipFrame, ...]:
        time_base = float(self._metadata.time_base)
        return tuple(
            RestoredClipFrame(
                seconds=max(0.0, (pts - self._metadata.start_pts) * time_base),
                image=image,
            )
            for pts, image in self._frames
        )


class RestorationPreviewWorker(PreviewPipelineWorker):
    """Background worker that restores one bounded window per request.

    Requests are coalesced (queue of one); a new request cancels the in-flight
    pass. The heavy session is cached and rebuilt only when the relevant
    settings (``video_session_key``) change.
    """

    def __init__(
        self,
        path: str | Path,
        metadata: VideoMetadata,
        *,
        max_size: tuple[int, int] = (640, 360),
        on_stopped: Callable[[], None],
    ) -> None:
        super().__init__(
            Path(path), metadata, thread_name=f"restoration-preview-{Path(path).name}", on_stopped=on_stopped
        )
        self.max_size = max_size
        self.events: queue.Queue[RestorationEvent] = queue.Queue()

    def request(
        self,
        center_seconds: float,
        settings: AppSettings,
        *,
        projection: str,
        playback: bool = False,
    ) -> int:
        self._generation += 1
        self._cancel_active_pass()
        self._send(
            _Request(
                center_seconds=max(0.0, float(center_seconds)),
                settings=replace(settings, vr_projection=projection),
                generation=self._generation,
                playback=bool(playback),
            )
        )
        return self._generation

    def cancel(self) -> None:
        if self._closed.is_set():
            return
        self._generation += 1
        self._cancel_active_pass()
        self._send(Cancel())

    def _load_session(self, command: _Request) -> RestorationSession:
        self.events.put(RestorationStatus("loading_models", command.generation))
        return build_video_session(
            command.settings,
            log=lambda msg: self.events.put(RestorationStatus(msg, command.generation)),
        )

    def _run_command(self, command: _Request, pipeline, session: RestorationSession) -> None:
        self.events.put(RestorationStatus("restoring", command.generation))
        result = self._run_preview_pass(command, pipeline)
        if result is not None:
            self.events.put(result)

    def _report_failure(self, command: _Request, exc: Exception) -> None:
        self.events.put(RestorationFailed(str(exc), command.generation))

    def _run_preview_pass(self, command: _Request, pipeline) -> RestorationFrame | RestorationClip | None:
        from jasna.media.frames import SpanCut
        from jasna.pipeline_threads import run_restoration_pass

        settings = command.settings
        stereo = pipeline.vr_resolution.resolved
        window = (
            playback_window(self.metadata, command.center_seconds, settings.max_clip_size)
            if command.playback
            else preview_window(self.metadata, command.center_seconds, settings.max_clip_size)
        )
        from jasna.media.lut import lut_applier

        with self._cancellable_pass() as cancel_event:
            lut = lut_applier(settings.lut_path, pipeline.device)
            collector = (
                _PlaybackFrameCollector(self.metadata, self.max_size, lut, stereo=stereo)
                if command.playback
                else _CenterFrameCollector(window.center_pts, cancel_event, lut, stereo=stereo)
            )
            error = run_restoration_pass(
                pipeline,
                self.metadata,
                collector,
                cancel_event,
                seek_ts=window.seek_ts if window.seek_ts > 0 else None,
                use_async_secondary=False,
                cut=SpanCut(window.end_pts),
                poll=self._superseded,
            )

        superseded = self._superseded()
        if error is not None and not collector.done and not superseded:
            raise error
        if not superseded:
            if isinstance(collector, _PlaybackFrameCollector) and collector.done:
                return RestorationClip(collector.result_frames(), command.generation)
            if isinstance(collector, _CenterFrameCollector) and collector.has_result:
                return RestorationFrame(
                    max(
                        0.0,
                        (collector.best_pts - self.metadata.start_pts)
                        * float(self.metadata.time_base),
                    ),
                    collector.result_image(self.max_size),
                    command.generation,
                )
        return None
