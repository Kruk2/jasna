# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The user's settings.json: GUI state, and the language the CLI also follows."""

import json
import locale
import logging
from pathlib import Path

from jasna import os_utils

logger = logging.getLogger(__name__)


def get_settings_path() -> Path:
    return os_utils.get_user_config_dir("jasna") / "settings.json"


def read_settings() -> dict:
    """settings.json, or {} when it is missing or unreadable."""
    path = get_settings_path()
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
        logger.warning("Could not read settings from %s, rewriting it: %s", path, e)
        return {}
    if not isinstance(data, dict):
        logger.warning("Settings in %s are not an object, rewriting them", path)
        return {}
    return data


def setting(settings: dict, key: str, default):
    """``settings[key]``; ``default`` when it is missing or of another type than ``default`` (a hand edit, null included)."""
    value = settings.get(key, default)
    if isinstance(value, type(default)):
        return value
    logger.warning("Ignoring setting %s=%r in %s: it should be a %s", key, value, get_settings_path(), type(default).__name__)
    return default


def update_settings(**values) -> None:
    """Write only the given keys, so keys changed by other writers survive."""
    path = get_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = read_settings()
    data.update(values)
    try:
        with os_utils.atomic_write(path, "wb") as f:
            f.write(json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
    except OSError as e:
        logger.warning("Could not save settings to %s: %s", path, e)


def user_language() -> str:
    """The language chosen in the GUI; before settings.json exists, the system's when Jasna has it, else "en"."""
    if get_settings_path().exists():
        return setting(read_settings(), "language", "en")
    try:
        system, _ = locale.getdefaultlocale()
    except Exception:
        logger.debug("System locale autodetection failed; using 'en'", exc_info=True)
        return "en"
    return next((lang for lang in ("zh", "ja", "ko", "th") if system and system.startswith(lang)), "en")
