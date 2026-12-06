from pathlib import Path

from jasna.gui.models import AppSettings, JobItem
from jasna.gui.locales import t
from jasna.gui.video_session import SETTINGS_LEFT_OUT, job_option_problems, settings_left_out
from jasna.media.media_files import is_image
from jasna.os_utils import tvai_setup_problems
from jasna.segments import job_models
from jasna.session_config import UPSCALE_MAX_HEIGHT, UPSCALE_MIN_HEIGHT, is_valid_upscale_height


def _uses_ltx(job: JobItem, settings: AppSettings) -> bool:
    return "ltx" in job_models(settings.restoration_model, job.snapshot_segments())


def any_job_uses_ltx(jobs: list[JobItem], settings: AppSettings) -> bool:
    return any(_uses_ltx(job, settings) for job in jobs)


def job_is_resumable(job: JobItem, settings: AppSettings) -> bool:
    """Whether a stopped run keeps the job's finished work: LTX and segment jobs save it,
    whole-video BasicVSR++ jobs and images do not."""
    return not is_image(job.path) and (bool(job.snapshot_segments()) or _uses_ltx(job, settings))


def option_errors(settings: AppSettings, jobs: list[JobItem]) -> list[str]:
    """The options of ``settings`` that ``jobs`` cannot be started with (``option_problems``);
    one that only videos with ranges cannot use names those videos."""
    with_ranges = [job.filename for job in jobs if job.snapshot_segments()]
    return [
        t(f"error_{problem.key}", files=", ".join(with_ranges))
        for problem in job_option_problems(settings, has_ranges=bool(with_ranges))
        if problem.option not in SETTINGS_LEFT_OUT
    ]


def validate_gui_start(settings: AppSettings, jobs: list[JobItem], *, ltx_available: bool) -> list[str]:
    errors: list[str] = []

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
