# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from pathlib import Path

from jasna.gui.models import AppSettings, JobItem
from jasna.locales import t
from jasna.gui.video_session import SETTINGS_LEFT_OUT, job_option_problems, settings_left_out
from jasna.media.media_files import folder_output_path, is_image, path_collision_key
from jasna.os_utils import tvai_setup_problems
from jasna.segments import job_models
from jasna.session_config import UPSCALE_MAX_HEIGHT, UPSCALE_MIN_HEIGHT, is_valid_upscale_height


def _uses_ltx(job: JobItem, settings: AppSettings) -> bool:
    return "ltx" in job_models(settings.restoration_model, job.snapshot_segments())


def any_job_uses_ltx(jobs: list[JobItem], settings: AppSettings) -> bool:
    return any(_uses_ltx(job, settings) for job in jobs)


def _finds_own_ranges(job: JobItem, settings: AppSettings) -> bool:
    """Whether ``job`` is a video without ranges whose scan finds the scenes with mosaics to restore."""
    return (
        settings.auto_segments
        and settings.restoration_model != "none"
        and not is_image(job.path)
        and not job.snapshot_segments()
    )


def job_is_resumable(job: JobItem, settings: AppSettings) -> bool:
    """Whether a stopped run keeps the job's finished work: LTX and segment jobs save it,
    whole-video BasicVSR++ jobs and images do not."""
    return not is_image(job.path) and (
        bool(job.snapshot_segments()) or _finds_own_ranges(job, settings) or _uses_ltx(job, settings)
    )


def option_errors(settings: AppSettings, jobs: list[JobItem]) -> list[str]:
    """The options of ``settings`` that ``jobs`` cannot be started with (``option_problems``);
    one that only videos with ranges cannot use names those videos, or the switch that restores
    only the scenes with mosaics."""
    with_ranges = [job.filename for job in jobs if job.snapshot_segments()]
    finds_ranges = any(_finds_own_ranges(job, settings) for job in jobs)
    whole_video = {problem.key for problem in job_option_problems(settings, has_ranges=False)}
    errors = []
    for problem in job_option_problems(settings, has_ranges=bool(with_ranges) or finds_ranges):
        if problem.option in SETTINGS_LEFT_OUT:
            continue
        if problem.key in whole_video or with_ranges:
            errors.append(t(f"error_{problem.key}", files=", ".join(with_ranges)))
        if problem.key not in whole_video and finds_ranges:
            errors.append(t(f"error_auto_segments_{problem.option}"))
    return errors


def valid_output_pattern(pattern: str) -> bool:
    """A filename pattern names the file, never the queue's output folder."""
    return not any(char in pattern for char in ("/", "\\", ":", "\0"))


def job_output_path(output_folder: str, input_path: Path, preset_pattern: str, queue_pattern: str) -> Path:
    """Where a queued file is written: the queue's folder (blank: next to the input), named by its preset's
    pattern or else the queue's."""
    return folder_output_path(output_folder or input_path.parent, input_path, preset_pattern or queue_pattern)


def output_errors(
    runs: list[tuple[str | None, AppSettings, list[JobItem]]], output_folder: str, queue_pattern: str
) -> list[str]:
    """What stops ``runs`` (``jobs_by_preset``) from being written safely: a queue pattern that names a folder,
    or files that resolve to the same output while one of them overwrites."""
    if not valid_output_pattern(queue_pattern):
        return [t("error_queue_output_pattern")]
    shared: dict[str, list[tuple[JobItem, AppSettings, Path]]] = {}
    for _preset, settings, jobs in runs:
        for job in jobs:
            output = job_output_path(output_folder, job.path, settings.output_pattern, queue_pattern)
            shared.setdefault(path_collision_key(output), []).append((job, settings, output))
    return [
        t("error_same_output", files=", ".join(job.filename for job, _settings, _output in group), output=group[0][2].name)
        for group in shared.values()
        if len(group) > 1 and any(settings.file_conflict == "overwrite" for _job, settings, _output in group)
    ]


def validate_gui_start(settings: AppSettings, jobs: list[JobItem], *, ltx_available: bool) -> list[str]:
    errors: list[str] = []
    if not valid_output_pattern(settings.output_pattern):
        errors.append(t("error_preset_output_pattern"))

    from jasna.post_export_action import validate_post_export_action
    try:
        validate_post_export_action(settings.post_export_action, settings.post_export_command)
    except ValueError:
        errors.append(t("error_post_export_command_required"))

    if not is_valid_upscale_height(settings.upscale_height):
        errors.append(t("error_upscale_height", min=UPSCALE_MIN_HEIGHT, max=UPSCALE_MAX_HEIGHT))

    if not ltx_available:
        needs_ltx = [job.filename for job in jobs if _uses_ltx(job, settings)]
        if needs_ltx:
            errors.append(t("error_ltx_ranges_unavailable", files=", ".join(needs_ltx)))

    errors += option_errors(settings, jobs)

    lut_path = (settings.lut_path or "").strip()
    if lut_path and not Path(lut_path).exists():
        errors.append(t("error_lut_not_found", path=lut_path))

    if settings.secondary_restoration != "tvai" or "secondary_restoration" in settings_left_out(settings):
        return errors

    return errors + [
        t(f"error_tvai_{problem.key}", path=problem.path) for problem in tvai_setup_problems(str(settings.tvai_ffmpeg_path))
    ]
