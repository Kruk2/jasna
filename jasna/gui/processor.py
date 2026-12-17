# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Background processor for video processing jobs."""

import logging
import threading
import traceback
import time
from concurrent.futures import Future
from pathlib import Path
from dataclasses import dataclass, replace
from typing import Callable

from jasna.job_resume import ResumeMismatchError, resume_directories, run_with_resume_prompt
from jasna.license_api import InstalledFileBlocked, LicenseCheckStopped
from jasna.gui.job_history import add_to_history, entry_from_job
from jasna.gui.job_log import JobLog, job_log_path
from jasna.gui.job_queue import JobQueue
from jasna.gui.validation import job_output_path
from jasna.locales import t
from jasna.gui.models import DEFAULT_OUTPUT_PATTERN, JobItem, JobProcessingSnapshot, JobStatus, AppSettings, job_settings
from jasna.gui.video_session import (
    GUI_DEVICE,
    SessionCache,
    build_image_session,
    build_video_session,
    image_session_key,
    next_video_keeps_ltx_worker,
    release_session_memory,
    restorer_session_key,
    video_session_config,
)
from jasna.media.probe import UnsupportedVideoError
from jasna.media import media_files
from jasna.media.media_files import unique_path
from jasna.os_utils import keep_system_awake
from jasna.post_export_action import uses_log_placeholder
from jasna.progressbar import StageProgress
from jasna.session_config import SessionConfig
from jasna.system_report import log_system_summary
from jasna.segment_job import NoMosaics, SegmentJob, WholeVideo, plan_segment_job, splice_source
from jasna.segments import SegmentRange
from jasna.session_factory import (
    ImageSession,
    RestorationSession,
    build_job_pipeline,
    find_mosaic_segments,
    find_resume_output,
)

logger = logging.getLogger(__name__)


@dataclass
class ProgressUpdate:
    job_id: int
    status: JobStatus
    progress: float = 0.0
    fps: float = 0.0
    eta_seconds: float = 0.0
    message: str = ""
    stage: StageProgress | None = None
    resumable: bool | None = None
    license_problem: str = ""


class ProgressGate:
    """Lets one progress update through per ``interval`` seconds, and always the first
    update of an LTX pass, so a pass that starts by loading a model never shows the last one."""

    def __init__(self, interval: float) -> None:
        self._interval = interval
        self._last_time = float("-inf")
        self._last_stage: str | None = None

    def admits(self, now: float, stage: StageProgress | None) -> bool:
        name = stage.name if stage is not None else None
        if now - self._last_time < self._interval and name == self._last_stage:
            return False
        self._last_time = now
        self._last_stage = name
        return True


FIND_SEGMENTS_STAGE = "find_segments"
"""The stage of a scan for the scenes with mosaics (``ltx_stage_find_segments``)."""


class ProcessingStopped(Exception):
    """Raised inside a job when the user stopped processing."""


def _pipeline_was_stopped(pipeline) -> bool:
    return bool(pipeline.cancel_requested) and not bool(pipeline.completed)


def job_config(settings: AppSettings) -> SessionConfig:
    """The config of a video job; the saved-work lookup and the run both use it. Its encoder
    is resolved per job (not cached in the video session), so a codec change between queued
    jobs is always validated against the selected codec."""
    from jasna.media.video_encoder import resolve_job_encoder

    encoder_vendor, encoder_settings = resolve_job_encoder(
        settings.encoder_custom_args,
        cq=settings.encoder_cq,
        codec=settings.codec,
        choice=settings.video_encoder,
        device=GUI_DEVICE,
    )
    return video_session_config(
        settings, codec=settings.codec, encoder_vendor=encoder_vendor, encoder_settings=encoder_settings
    )


class Processor:
    """Handles video processing in a background thread."""
    
    def __init__(
        self,
        *,
        on_progress: Callable[[ProgressUpdate], None],
        on_log: Callable[[str, str], None],
        on_complete: Callable[[bool], None],
        on_resume_conflict: Callable[[Path], Future[bool]],
        on_segments_found: Callable[[JobItem, tuple[SegmentRange, ...]], None],
    ):
        self._on_progress = on_progress
        self._on_log = on_log
        self._on_complete = on_complete
        self._on_resume_conflict = on_resume_conflict
        self._on_segments_found = on_segments_found
        
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._license_stopped = False
        
        self._jobs = JobQueue()
        self._settings: AppSettings | None = None
        self._presets: dict[str, AppSettings] = {}
        self._output_folder: str = ""
        self._output_pattern: str = DEFAULT_OUTPUT_PATTERN

        # Heavy models are loaded once and reused across consecutive jobs of the same type and
        # settings; the other session is unloaded when the type switches. Per-job detector
        # overrides swap inside the video session.
        self._image_sessions = SessionCache(key=image_session_key)
        self._video_sessions = SessionCache(key=restorer_session_key)
        self._current_pipeline = None
        self._job_log: JobLog | None = None
        
    def start(
        self,
        jobs: JobQueue,
        settings: AppSettings,
        output_folder: str,
        output_pattern: str,
        *,
        presets: dict[str, AppSettings],
    ):
        """Work through ``jobs``: unpinned jobs run with ``settings``, pinned ones with their preset in
        ``presets`` as it was at Start."""
        if self._thread and self._thread.is_alive():
            return
            
        self._jobs = jobs
        self._settings = settings
        self._presets = presets
        self._output_folder = output_folder
        self._output_pattern = output_pattern
        self._stop_event.clear()
        self._license_stopped = False

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        
    def stop(self):
        self._stop_event.set()
        pipeline = self._current_pipeline
        if pipeline is not None:
            pipeline.cancel()

    def join(self, timeout: float = 5.0):
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def was_stopped(self) -> bool:
        return self._stop_event.is_set()
        
    def _log(self, level: str, message: str):
        job_log = self._job_log
        if job_log is not None:
            job_log.add_entry(level, message)
        self._on_log(level, message)
            
    def _progress(self, update: ProgressUpdate):
        self._on_progress(update)
            
    def _run(self):
        self._log("INFO", "Processing started")
        log_system_summary()

        with keep_system_awake():
            try:
                while not self._stop_event.is_set():
                    job = self._jobs.next_pending()
                    if job is None:
                        break

                    self._process_job(job)
                    if job.status is JobStatus.PENDING or self._license_stopped:
                        break  # stopped mid-job it stays queued; a failed license check fails every later job too
            finally:
                self._close_image_session()
                self._close_video_session()

        queue_finished = not self._stop_event.is_set() and not self._license_stopped
        if queue_finished:
            self._log("INFO", "Processing completed")
        elif self._license_stopped:
            self._log("WARNING", "Processing stopped: the license check failed")
        else:
            self._log("INFO", "Processing stopped by user")
        self._on_complete(queue_finished)

    def _process_job(self, job: JobItem):
        snapshot = job.begin_processing(time.time())
        if snapshot is None:
            return
        preset, settings = job_settings(self._settings, snapshot.preset, self._presets.get)
        if preset is not None:
            self._log("INFO", f"Using preset: {preset}")
        self._start_job_log(job.path, settings)
        try:
            ending = self._run_job(job, snapshot, settings)
        finally:
            self._end_job_log()
        self._end_job(job, ending)

        try:
            release_session_memory(GUI_DEVICE)
        except Exception:
            logger.warning("Torch cleanup failed after job", exc_info=True)

    def _start_job_log(self, input_path: Path, settings: AppSettings) -> None:
        """Collect the video's log when the post-export command asks for it with ``{log}``."""
        if media_files.is_image(input_path) or not uses_log_placeholder(settings.post_export_video_command):
            return
        self._job_log = JobLog()
        logging.getLogger("jasna").addHandler(self._job_log)

    def _end_job_log(self) -> Path | None:
        """Stop collecting and close the log file; returns its path when one was written."""
        job_log, self._job_log = self._job_log, None
        if job_log is None:
            return None
        logging.getLogger("jasna").removeHandler(job_log)
        job_log.close()
        return job_log.path

    def _end_job(self, job: JobItem, ending: ProgressUpdate) -> None:
        """Show how the run ended, then (not for a stopped run) add the job to the history."""
        ended_at = time.time()
        job.end_processing(ending.status, ended_at)
        self._progress(ending)
        if ending.status is not JobStatus.PENDING:
            add_to_history(entry_from_job(job, ending.status, ending.message, ended_at, job.elapsed_seconds))

    def _run_job(self, job: JobItem, snapshot: JobProcessingSnapshot, settings: AppSettings) -> ProgressUpdate:
        """Run the job; returns the update of how it ended (status PENDING when it was stopped)."""
        segments = snapshot.segments
        from jasna.gui.validation import job_is_resumable

        self._log("INFO", f"Started processing {job.filename}")
        self._progress(ProgressUpdate(
            job_id=job.id,
            status=JobStatus.PROCESSING,
            message=f"Starting {job.filename}",
            resumable=job_is_resumable(job, settings),
        ))
        
        input_path = job.path
        is_image = media_files.is_image(input_path)
        if not is_image:
            overrides = {}
            if snapshot.detection_model is not None:
                overrides["detection_model"] = snapshot.detection_model
            if snapshot.detection_score_threshold is not None:
                overrides["detection_score_threshold"] = snapshot.detection_score_threshold
            if snapshot.vr_projection is not None:
                overrides["vr_projection"] = snapshot.vr_projection
            if overrides:
                settings = replace(settings, **overrides)

        output_path = job_output_path(self._output_folder, input_path, settings.output_pattern, self._output_pattern)
        
        try:
            resumed_output = None
            config = None  # a video job's job_config, made once so the saved-work lookup and the run pick one encoder
            if not is_image:
                root = Path(settings.working_directory) if settings.working_directory else output_path.parent
                if resume_directories(root, output_path):
                    config = job_config(settings)
                    resumed_output = find_resume_output(config, input_path, output_path, segments)
            if resumed_output is not None:
                output_path = resumed_output
            # Handle file conflict based on settings
            if output_path.exists() and resumed_output is None:
                file_conflict = settings.file_conflict
                unfinished = job.unfinished_output
                if unfinished is not None and unfinished.exists() and media_files.is_unique_path_of(unfinished, output_path):
                    output_path = unfinished
                    self._log("INFO", f"Replacing {output_path.name}, left unfinished by the last run")
                elif file_conflict == "skip":
                    self._log("WARNING", f"Skipped {job.filename}: output file already exists")
                    return ProgressUpdate(
                        job_id=job.id,
                        status=JobStatus.SKIPPED,
                        message=f"Output file already exists: {output_path.name}",
                    )
                elif file_conflict == "auto_rename" or (
                    media_files.path_collision_key(output_path) == media_files.path_collision_key(input_path)
                ):
                    output_path = unique_path(output_path)
                    self._log("INFO", f"Renamed output to {output_path.name} to avoid overwrite")
                # "overwrite" - just proceed and let the file be replaced
        
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if self._job_log is not None:
                self._job_log.save_to(job_log_path(output_path))

            if is_image:
                self._close_video_session()
            else:
                from jasna.media.video_encoder import log_cpu_fallback

                self._close_image_session()
                if config is None:
                    config = job_config(settings)
                log_cpu_fallback(
                    settings.encoder_custom_args,
                    codec=settings.codec,
                    choice=settings.video_encoder,
                    device=GUI_DEVICE,
                )
                if config.auto_segments and not segments:
                    found = self._find_mosaic_segments(job, input_path, output_path, settings, config)
                    if isinstance(found, NoMosaics):
                        self._log("INFO", f"Skipped {job.filename}: no mosaics found")
                        return ProgressUpdate(job_id=job.id, status=JobStatus.SKIPPED, message=t("job_no_mosaics"))
                    segments = () if isinstance(found, WholeVideo) else found
            job.unfinished_output = output_path
            self._run_pipeline(job, input_path, output_path, segments=segments, settings=settings, config=config)
            if not is_image:
                self._run_post_export_video_command(input_path, output_path, settings.post_export_video_command)

            job.unfinished_output = None
            job.output_path = output_path
            self._log("INFO", f"Finished processing {job.filename}")
            return ProgressUpdate(job_id=job.id, status=JobStatus.COMPLETED, progress=100.0)

        except ProcessingStopped:
            self._log("INFO", f"Stopped processing {job.filename}")
            return ProgressUpdate(job_id=job.id, status=JobStatus.PENDING)

        except ResumeMismatchError:
            self._log("WARNING", f"Skipped {job.filename}: saved work kept")
            return ProgressUpdate(job_id=job.id, status=JobStatus.SKIPPED, message="Saved work kept")

        except LicenseCheckStopped as e:
            self._license_stopped = True
            logger.warning("Failed to process %s: %s", job.filename, e)
            return ProgressUpdate(
                job_id=job.id,
                status=JobStatus.ERROR,
                message=t(f"license_problem_{e.code}"),
                license_problem=e.code,
            )

        except InstalledFileBlocked as e:
            message = t("ltx_file_blocked", path=e.path)
            self._log("WARNING", f"{job.filename}: {message}")
            return ProgressUpdate(job_id=job.id, status=JobStatus.ERROR, message=message)

        except UnsupportedVideoError as e:
            e.__traceback__ = None
            self._log("WARNING", f"Skipped {job.filename}: {e}")
            return ProgressUpdate(job_id=job.id, status=JobStatus.SKIPPED, message=str(e))

        except Exception as e:
            tb = traceback.format_exc()
            e.__traceback__ = None
            self._log("ERROR", f"Failed to process {job.filename}: {e}\n{tb}")
            return ProgressUpdate(job_id=job.id, status=JobStatus.ERROR, message=str(e))

    def _run_post_export_video_command(self, input_path: Path, output_path: Path, command: str) -> None:
        command = command.strip()
        if not command:
            return
        if self._stop_event.is_set():
            raise ProcessingStopped("Processing stopped")
        from jasna.post_export_action import (
            PostExportVideoCommandCancelled,
            run_post_export_video_command,
        )

        self._log("INFO", f"Running post-export command for {output_path.name}")
        log_path = self._end_job_log()
        try:
            run_post_export_video_command(
                command,
                input_path,
                output_path,
                self._stop_event.is_set,
                log_path=log_path,
            )
        except PostExportVideoCommandCancelled as exc:
            raise ProcessingStopped("Processing stopped") from exc

    def _run_pipeline(
        self,
        job: JobItem,
        input_path: Path,
        output_path: Path,
        *,
        segments: tuple[SegmentRange, ...] | SegmentJob,
        settings: AppSettings,
        config: SessionConfig | None,
    ):
        """Run one job (``config``: a video job's ``job_config``, None for an image); raises ProcessingStopped when
        the user stopped it."""
        if config is None:
            self._run_image_job(job.id, input_path, output_path, settings)
        else:
            self._run_video_job(job, input_path, output_path, segments=segments, settings=settings, config=config)

    def _ensure_video_session(self, settings: AppSettings) -> RestorationSession:
        """Compile engines + build the BasicVSR++ (and optional secondary) restorer
        once; reused across consecutive video jobs."""

        def build() -> RestorationSession:
            session = build_video_session(settings, log=lambda msg: self._log("INFO", msg))
            self._log("INFO", "Restoration models loaded (reused across video jobs)")
            return session

        return self._video_sessions.get(settings, build)

    def _find_mosaic_segments(
        self, job: JobItem, input_path: Path, output_path: Path, settings: AppSettings, config: SessionConfig
    ) -> SegmentJob | WholeVideo | NoMosaics:
        """Scan a video without ranges of its own for its scenes with mosaics and keep them on the
        job and its row. Reuse the scan's keyframe index and plan for this run."""
        from jasna.gui.validation import job_is_resumable

        session = self._ensure_video_session(settings)
        gate = ProgressGate(0.1)

        def on_progress(fraction: float, seconds_left: float) -> None:
            if self._stop_event.is_set():
                raise ProcessingStopped("Processing stopped")
            stage = StageProgress(FIND_SEGMENTS_STAGE, 1, 1, fraction, seconds_left)
            if gate.admits(time.monotonic(), stage) or fraction >= 1.0:
                self._progress(ProgressUpdate(job_id=job.id, status=JobStatus.PROCESSING, stage=stage))

        on_progress(0.0, 0.0)
        found = find_mosaic_segments(config, session, input_path, output_path, on_progress=on_progress)
        if isinstance(found, NoMosaics):
            return found
        if isinstance(found, WholeVideo):
            resumable = job_is_resumable(job, replace(settings, auto_segments=False))
            self._progress(ProgressUpdate(job_id=job.id, status=JobStatus.PROCESSING, resumable=resumable))
            return found
        segments = found.splice_plan.segments
        job.set_found_segments(segments)
        self._on_segments_found(job, segments)
        return found

    def _run_video_job(self, job: JobItem, input_path, output_path, *, segments, settings, config):
        def replaces_outdated_progress(error: ResumeMismatchError) -> bool:
            if not self._replaces_outdated_progress(error, settings.saved_progress_conflict):
                return False
            job.restart_timing(time.time())
            return True

        run_with_resume_prompt(
            lambda: self._run_video_pipeline(
                job.id, input_path, output_path, segments=segments, settings=settings, config=config
            ),
            replaces_outdated_progress,
        )

    def _replaces_outdated_progress(self, error: ResumeMismatchError, choice: str) -> bool:
        """What ``choice`` (the job's ``saved_progress_conflict``) says; "ask" never waits for an
        answer while other videos are queued, it keeps the progress and skips the video instead."""
        if choice == "start_over":
            self._log("INFO", "Replacing saved progress that no longer matches, as set in the settings")
            return True
        if choice == "skip":
            return False
        if self._jobs.next_pending() is not None:
            self._log("INFO", "Not asking about saved progress while other videos are queued")
            return False
        return self._confirm_replacing_progress(error)

    def _confirm_replacing_progress(self, error: ResumeMismatchError) -> bool:
        answer = self._on_resume_conflict(error.directory)
        while not answer.done():
            if self._stop_event.wait(0.1):
                answer.cancel()
                raise ProcessingStopped("Processing stopped")
        if self._stop_event.is_set():
            raise ProcessingStopped("Processing stopped")
        if answer.result():
            self._log("INFO", "Replacing saved progress after confirmation")
        return answer.result()

    def _run_video_pipeline(
        self,
        job_id: int,
        input_path: Path,
        output_path: Path,
        *,
        segments: tuple[SegmentRange, ...] | SegmentJob,
        settings: AppSettings,
        config: SessionConfig,
    ):
        if self._stop_event.is_set():
            raise ProcessingStopped("Processing stopped")
        segment_job = None
        if isinstance(segments, SegmentJob):
            segment_job = segments
        elif segments:
            segment_job = plan_segment_job(config, input_path, splice_source(config, input_path, output_path), segments)
        s = self._ensure_video_session(settings)
        if self._stop_event.is_set():
            raise ProcessingStopped("Processing stopped")
        gate = ProgressGate(0.1)

        def progress_callback(
            progress_pct: float, fps: float, eta_seconds: float, frames_done: int, total: int, stage: StageProgress | None
        ):
            if not gate.admits(time.monotonic(), stage):
                return

            if self._stop_event.is_set():
                raise ProcessingStopped("Processing stopped")

            self._progress(ProgressUpdate(
                job_id=job_id,
                status=JobStatus.PROCESSING,
                progress=progress_pct,
                fps=fps,
                eta_seconds=eta_seconds,
                stage=stage,
            ))

        if segment_job is not None and segment_job.reencodes_whole_video:
            self._progress(ProgressUpdate(job_id=job_id, status=JobStatus.PROCESSING, resumable=False))

        pipeline = None
        try:
            pipeline = build_job_pipeline(
                config, s, input_path, output_path, segment_job, progress_callback=progress_callback,
                keeps_ltx_worker=lambda: self._next_job_keeps_ltx_worker(settings),
                streaming=False,
            )
            self._current_pipeline = pipeline
            if self._stop_event.is_set():
                pipeline.cancel()
            pipeline.run()
            if _pipeline_was_stopped(pipeline):
                raise ProcessingStopped("Processing stopped")
        finally:
            self._current_pipeline = None

    def _next_job_keeps_ltx_worker(self, settings: AppSettings) -> bool:
        next_job = self._jobs.next_pending()
        if next_job is None or self._stop_event.is_set() or media_files.is_image(next_job.path):
            return False
        _, next_settings = job_settings(self._settings, next_job.preset, self._presets.get)
        return next_video_keeps_ltx_worker(settings, next_settings)

    def _close_video_session(self):
        if self._video_sessions.session is None:
            return
        self._video_sessions.close()
        self._log("INFO", "Restoration models unloaded")

    def _ensure_image_session(self, settings: AppSettings) -> ImageSession:
        """Load the detector + SD 1.5 restorer once; reused across image jobs."""

        def build() -> ImageSession:
            session = build_image_session(settings, log=lambda msg: self._log("INFO", msg))
            self._log("INFO", "SD 1.5 model loaded (reused across image jobs)")
            return session

        return self._image_sessions.get(settings, build)

    def _run_image_job(self, job_id: int, input_path: Path, output_path: Path, settings: AppSettings):
        """Restore a still image with the (shared) SD 1.5 inpaint session."""
        from jasna.image_restore import ImageRestoreOptions, restore_image_file

        session = self._ensure_image_session(settings)

        if self._stop_event.is_set():
            raise ProcessingStopped("Processing stopped")
        self._progress(ProgressUpdate(job_id=job_id, status=JobStatus.PROCESSING, progress=20.0, message="Detecting mosaics"))

        options = ImageRestoreOptions(
            steps=int(settings.image_restore_steps),
            strength=float(settings.image_restore_strength),
            seed=int(settings.image_restore_seed),
            variants=int(settings.image_restore_variants),
            freeu=bool(settings.image_restore_freeu),
        )
        for path in restore_image_file(session, options, input_path, output_path):
            self._log("INFO", f"Wrote {path.name}")
        self._progress(ProgressUpdate(job_id=job_id, status=JobStatus.PROCESSING, progress=100.0))

    def _close_image_session(self):
        if self._image_sessions.session is None:
            return
        self._image_sessions.close()
        self._log("INFO", "SD 1.5 model unloaded")

