"""In-app updates, kept off the Tk thread."""

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from jasna import updater
from jasna.gui.download_worker import start_download
from jasna.gui.workers import run_in_background

logger = logging.getLogger(__name__)


def start_find_update(version: str, on_done) -> threading.Thread:
    """Calls ``on_done(payload, error)``; a None payload means this install can't update to ``version`` in place."""
    return run_in_background(lambda: updater.find_update(version), on_done, name="update-find")


def start_install_update(
    payload: dict, on_percent: Callable[[int], None], on_done: Callable[[Path | None, str | None], None]
) -> threading.Thread:
    """Download and stage ``payload``. ``on_done(folder, error)`` gets the staging folder on success; the caller
    starts ``updater.start_update_helper`` with it when the app really closes."""
    staged: list[Path] = []

    def install(progress) -> None:
        staged.append(updater.stage_update(payload, progress))

    return start_download(install, on_percent, lambda error: on_done(staged[0] if error is None else None, error))


def start_clean_finished_updates() -> threading.Thread:
    return run_in_background(updater.clean_finished_updates, _log_clean_failure, name="update-clean")


def _log_clean_failure(_result, error) -> None:
    if error is not None:
        logger.warning("Could not remove finished update files: %s", error)
