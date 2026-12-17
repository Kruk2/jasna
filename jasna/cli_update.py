# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The command line's updates: ``--update`` and the notice that a newer version is out."""

import sys
import threading
import time

from jasna import __version__, update_check
from jasna._frozen import is_frozen


def update_notice(settings: dict, current: str) -> str | None:
    """The startup line about a newer release, from the last check's answer only."""
    latest = update_check.remembered_newer_release(settings, current)
    return None if latest is None else f"Jasna {latest} is out. Run jasna --update."


def _report_last_update() -> None:
    """Say when the last update could not be installed, and remove the files of finished updates."""
    from jasna.updater import check_last_update

    failed = check_last_update()
    if failed is not None:
        print(
            f"The update to Jasna {failed} could not be installed. "
            f"Download it from {update_check.release_page_url(failed)}",
            file=sys.stderr,
        )


def show_update_notice() -> None:
    """Print the notice from the remembered answer and refresh that answer in the background for the next run.
    Release builds only; also reports the last update (``_report_last_update``)."""
    if not is_frozen():
        return
    from jasna.user_settings import read_settings

    _report_last_update()
    notice = update_notice(read_settings(), __version__)
    if notice is not None:
        print(notice, file=sys.stderr)
    threading.Thread(target=lambda: update_check.newer_release(time.time()), name="update-check", daemon=True).start()


def run_update() -> None:
    """--update: check now, download and stage the update, and start the helper that applies it after Jasna exits."""
    if not is_frozen():
        sys.exit("Error: Updates need a Jasna release build. Update a source install with git.")
    from jasna import updater

    _report_last_update()
    latest = update_check.fetch_latest_release()
    if latest is None:
        sys.exit("Error: Could not check for a new Jasna version. Check your internet connection.")
    if not update_check.is_newer(latest, __version__):
        print(f"Jasna {__version__} is up to date.")
        return
    page = update_check.release_page_url(latest)
    try:
        payload = updater.find_update(latest)
        if payload is None:
            print(f"Jasna {latest} is out, but this version can't update to it. Download it from {page}")
            return
        from tqdm import tqdm

        with tqdm(total=payload["zip"]["size"], unit="B", unit_scale=True, desc=f"Jasna {latest}") as bar:
            folder = updater.stage_update(payload, lambda done, total: bar.update(done - bar.n))
    except RuntimeError as error:
        sys.exit(f"Error: {error} You can download Jasna {latest} from {page}")
    updater.start_update_helper(folder, relaunch=False)
    print(f"Jasna {latest} is ready. The update finishes a few seconds after Jasna closes.")
