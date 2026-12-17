# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Updates to the next release: a signed manifest plus a zip of the files that changed since the release before it.

Release builds write both files (``update_asset_names``); the app downloads them, checks the signature and every file's
sha256, and swaps the files in after it exits.

The install folder must stay exactly the release tree (leftover files from an older version break it), so everything
is downloaded and staged in ``updates_dir()``. A helper script started just before Jasna exits (``start_update_helper``)
waits for it, moves the files, rolls back on failure and writes ``result`` and ``update.log`` in the staging folder.
Jasna records the attempt in settings.json before it starts the helper; ``check_last_update`` at the next start reports
an attempt that installed nothing (once) and removes finished staging."""

import base64
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from enum import Enum
from pathlib import Path

import certifi
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from jasna import __version__
from jasna._frozen import is_frozen
from jasna.os_utils import install_dir
from jasna.update_check import RELEASE_VERSION, is_newer
from jasna.user_settings import read_settings, update_settings

logger = logging.getLogger(__name__)

UPDATE_PUBLIC_KEY = base64.b64decode("9vWAMgGDJF3S/UI5evG6OPQR5s6FvBb+CceQiRHM+XA=")
MANIFEST_FORMAT = 1
PLATFORMS = ("linux-nvidia", "linux-arm64-nvidia", "linux-amd", "windows-nvidia", "windows-amd")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class UpdateManifestError(ValueError):
    pass


def update_asset_names(platform: str, version: str) -> tuple[str, str]:
    """The (manifest, zip) file names published with release ``version``."""
    return f"jasna-{platform}-{version}-update.json", f"jasna-{platform}-{version}-update.zip"


def manifest_message(payload: dict) -> bytes:
    """The bytes the signature covers."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def is_safe_relative_path(path: str) -> bool:
    """A forward-slash path inside the install folder: no absolute path, drive, backslash, ``..`` or empty part."""
    parts = path.split("/")
    return (
        bool(path)
        and not any(character in path for character in "\\:\0\n\r")
        and all(part not in ("", ".", "..") for part in parts)
    )


def verify_manifest(document: dict, public_key: bytes) -> dict:
    """The signed payload of a manifest document, or ``UpdateManifestError``."""
    try:
        signature = base64.b64decode(document["signature"], validate=True)
        payload = document["payload"]
        Ed25519PublicKey.from_public_bytes(public_key).verify(signature, manifest_message(payload))
    except (KeyError, TypeError, ValueError, InvalidSignature) as error:
        raise UpdateManifestError("The update is not signed by Jasna.") from error
    _check_payload(payload)
    return payload


def _check_payload(payload: dict) -> None:
    zip_entry = payload.get("zip")
    files = payload.get("files")
    delete = payload.get("delete")
    valid = (
        payload.get("format") == MANIFEST_FORMAT
        and payload.get("platform") in PLATFORMS
        and all(isinstance(payload.get(key), str) and RELEASE_VERSION.fullmatch(payload[key]) for key in ("from", "to"))
        and isinstance(zip_entry, dict)
        and zip_entry.get("name") == update_asset_names(payload["platform"], payload["to"])[1]
        and type(zip_entry.get("size")) is int and zip_entry["size"] > 0
        and isinstance(zip_entry.get("sha256"), str) and _SHA256.fullmatch(zip_entry["sha256"])
        and isinstance(files, dict) and files
        and all(
            is_safe_relative_path(path) and isinstance(entry, dict) and set(entry) == {"sha256", "executable"}
            and isinstance(entry["sha256"], str) and _SHA256.fullmatch(entry["sha256"])
            and type(entry["executable"]) is bool
            for path, entry in files.items()
        )
        and isinstance(delete, list)
        and all(isinstance(path, str) and is_safe_relative_path(path) and path not in files for path in delete)
        and len(set(delete)) == len(delete)
    )
    if not valid:
        raise UpdateManifestError("The update manifest is malformed.")


class UpdateError(RuntimeError):
    pass


MAX_MANIFEST_BYTES = 16 << 20
_RESULT = "result"
_LOG = "update.log"
_ATTEMPT_SETTING = "update_attempt"


def install_platform() -> str | None:
    """Select an update only for a matching frozen OS, CPU and GPU build."""
    if not is_frozen():
        return None
    from jasna.accelerator import AcceleratorVendor, vendor_for_device

    vendor = "amd" if vendor_for_device() is AcceleratorVendor.AMD else "nvidia"
    machine = platform.machine().lower()
    if sys.platform == "linux" and machine == "aarch64" and vendor == "nvidia":
        return "linux-arm64-nvidia"
    if machine not in ("amd64", "x86_64"):
        return None
    return f"{'windows' if sys.platform == 'win32' else 'linux'}-{vendor}"


def updates_dir() -> Path:
    from jasna.os_utils import get_user_config_dir

    return get_user_config_dir("jasna") / "updates"


def update_sources(version: str, mirror_first: bool) -> tuple[str, ...]:
    """Where release ``version``'s update files are published, in the order to try them."""
    github = f"https://github.com/Kruk2/jasna/releases/download/v{version}"
    hugging_face = f"https://huggingface.co/Kruk2/jasna-updates/resolve/main/{version}"
    mirror = f"https://hf-mirror.com/Kruk2/jasna-updates/resolve/main/{version}"
    return (mirror, hugging_face, github) if mirror_first else (github, hugging_face, mirror)


def update_applies(payload: dict, platform: str, version: str, current: str) -> bool:
    """Whether a verified update takes this install (``platform``, ``current`` version) to ``version``."""
    return payload["platform"] == platform and payload["from"] == current and payload["to"] == version


def fetch_manifest(version: str, platform: str, sources: tuple[str, ...]) -> dict | None:
    """The verified payload of ``platform``'s update to ``version`` from the first source with a valid one; None when
    no source publishes it. Raises ``UpdateError`` when a source fails or serves a bad manifest and none works."""
    from jasna.downloads import NETWORK_ERRORS

    name = update_asset_names(platform, version)[0]
    context = ssl.create_default_context(cafile=certifi.where())
    problem = None
    for source in sources:
        url = f"{source}/{name}"
        try:
            with urllib.request.urlopen(url, timeout=30, context=context) as response:
                raw = response.read(MAX_MANIFEST_BYTES + 1)
            if len(raw) > MAX_MANIFEST_BYTES:
                raise UpdateManifestError("The update manifest is too large.")
            return verify_manifest(json.loads(raw), UPDATE_PUBLIC_KEY)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                continue
            problem = f"{url}: {error}"
        except (*NETWORK_ERRORS, ValueError) as error:  # UpdateManifestError and bad JSON are ValueErrors
            problem = f"{url}: {error}"
        logger.warning("Could not read the update manifest %s", problem)
    if problem is not None:
        raise UpdateError(f"Could not check the update ({problem}).")
    return None


def find_update(version: str) -> dict | None:
    """The verified update from this install to release ``version``; None when there is none for it (source run,
    another platform or version, nothing published): then the user downloads the full release."""
    from jasna.downloads import mirror_preferred

    platform = install_platform()
    if platform is None:
        return None
    payload = fetch_manifest(version, platform, update_sources(version, mirror_preferred()))
    if payload is None or not update_applies(payload, platform, version, __version__):
        return None
    return payload


def check_writable(root: Path, paths) -> None:
    """Raise ``UpdateError`` unless files can be created in the folders of ``root`` that ``paths`` land in. The probe
    is a nameless temporary file, so nothing is left in the install folder."""
    folders = set()
    for path in paths:
        folder = (root / path).parent
        while not folder.exists():
            folder = folder.parent
        folders.add(folder)
    for folder in sorted(folders):
        try:
            with tempfile.TemporaryFile(dir=folder):
                pass
        except OSError as error:
            raise UpdateError(f"Jasna can't update itself: it can't write to {folder} ({error.strerror}).") from error


def stage_files(archive: Path, folder: Path, payload: dict) -> None:
    """Extract the update ``archive`` into ``folder`` and write the lists the helper reads. Raises ``UpdateError``
    unless the archive holds exactly the manifest's files, each with its sha256."""
    files = payload["files"]
    destination = folder / "files"
    if destination.exists():
        shutil.rmtree(destination)
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)) or set(names) != set(files):
            raise UpdateError("The update does not hold the files its manifest lists.")
        for name in names:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with bundle.open(name) as source, target.open("wb") as out:
                while chunk := source.read(1 << 20):
                    out.write(chunk)
                    digest.update(chunk)
            if digest.hexdigest() != files[name]["sha256"]:
                raise UpdateError(f"{name} in the update is corrupted (checksum mismatch).")
            if os.name == "posix":
                os.chmod(target, 0o755 if files[name]["executable"] else 0o644)
    (folder / "replace.txt").write_text("".join(f"{path}\n" for path in sorted(files)), encoding="utf-8")
    (folder / "delete.txt").write_text("".join(f"{path}\n" for path in payload["delete"]), encoding="utf-8")


def stage_update(payload: dict, progress_callback: Callable[[int, int], None] | None) -> Path:
    """Download and verify ``payload``'s files into a staging folder, which it returns for ``start_update_helper``.
    Raises ``UpdateError`` (or the downloader's ``RuntimeError``) with a message for the user. A bad archive is
    deleted with what it unpacked; the folder stays for the backup an interrupted install may have left in it."""
    from jasna.downloads import DownloadableFile, download_files, mirror_preferred

    check_writable(install_dir(), [*payload["files"], *payload["delete"]])
    folder = updates_dir() / payload["to"]
    entry = payload["zip"]
    archive = folder / entry["name"]
    if not archive.is_file():
        try:
            download_files(
                folder,
                [DownloadableFile(entry["name"], entry["size"], entry["sha256"])],
                progress_callback,
                sources=update_sources(payload["to"], mirror_preferred()),
            )
        except OSError as error:
            raise UpdateError(f"Could not download the update ({error}).") from error
    try:
        stage_files(archive, folder, payload)
    except (UpdateError, zipfile.BadZipFile, OSError) as error:
        archive.unlink()
        if (folder / "files").exists():
            shutil.rmtree(folder / "files")
        if isinstance(error, UpdateError):
            raise
        raise UpdateError(f"Could not unpack the update ({error}).") from error
    return folder


_LINUX_HELPER = r"""#!/bin/sh
# Applies a staged Jasna update once Jasna has exited: apply.sh ROOT STAGING PID [RELAUNCH]
root=${1:?} staging=${2:?} pid=${3:?} relaunch=$4
exec >>"$staging/update.log" 2>&1
while kill -0 "$pid" 2>/dev/null; do sleep 1; done
echo "$(date) updating $root"
move() { mkdir -p "$(dirname "$2")" && mv -f "$1" "$2"; }
apply() {
    for list in replace.txt delete.txt; do
        while IFS= read -r path; do
            if [ -e "$root/$path" ] || [ -L "$root/$path" ]; then
                move "$root/$path" "$staging/backup/$path" || return 1
                printf '%s\n' "$path" >>"$staging/backed-up.txt"
            fi
        done <"$staging/$list"
    done
    while IFS= read -r path; do
        move "$staging/files/$path" "$root/$path" || return 1
        printf '%s\n' "$path" >>"$staging/installed.txt"
    done <"$staging/replace.txt"
}
roll_back() {
    restored=0
    while IFS= read -r path; do
        rm -f -- "${root:?}/${path:?}" || { echo "could not remove $path"; restored=1; }
    done <"$staging/installed.txt"
    while IFS= read -r path; do
        move "$staging/backup/$path" "$root/$path" || { echo "could not restore $path"; restored=1; }
    done <"$staging/backed-up.txt"
    return $restored
}
result=
if [ -s "$staging/backed-up.txt" ] || [ -s "$staging/installed.txt" ]; then
    echo "an earlier update was interrupted; restoring its files first"
    roll_back || result=stopped
fi
if [ -z "$result" ]; then
    rm -rf -- "$staging/backup"
    : >"$staging/backed-up.txt"
    : >"$staging/installed.txt"
    if apply; then
        result=ok
    else
        echo "update failed; restoring the previous files"
        roll_back
        result=failed
    fi
    echo "$result" >"$staging/result"
fi
echo "$(date) $result"
if [ -n "$relaunch" ]; then nohup "$relaunch" >/dev/null 2>&1 & fi
"""

# Keep in step with _LINUX_HELPER.
_WINDOWS_HELPER = r"""param([string]$Root, [string]$Staging, [int]$JasnaPid, [string]$Relaunch = "")
# Applies a staged Jasna update once Jasna has exited; files still locked are retried for a minute.
$ErrorActionPreference = "Stop"
$log = Join-Path $Staging "update.log"
$backup = Join-Path $Staging "backup"
$new = Join-Path $Staging "files"
$backedUpList = Join-Path $Staging "backed-up.txt"
$installedList = Join-Path $Staging "installed.txt"
function Write-Log($text) { Add-Content -LiteralPath $log -Value "$(Get-Date -Format o) $text" -Encoding UTF8 }
function Read-List($path) {
    if (-not [IO.File]::Exists($path)) { return @() }
    @(Get-Content -LiteralPath $path -Encoding UTF8 | Where-Object { $_ })
}
function Move-File($from, $to) {
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($to))
    for ($attempt = 0; ; $attempt++) {
        try { [IO.File]::Move($from, $to); return }
        catch { if ($attempt -ge 120) { throw }; Start-Sleep -Milliseconds 500 }
    }
}
function Undo-Update {
    $restored = $true
    foreach ($path in @(Read-List $installedList)) {
        try { [IO.File]::Delete([IO.Path]::Combine($Root, $path)) }
        catch { Write-Log "could not remove $path ($_)"; $restored = $false }
    }
    foreach ($path in @(Read-List $backedUpList)) {
        try { Move-File ([IO.Path]::Combine($backup, $path)) ([IO.Path]::Combine($Root, $path)) }
        catch { Write-Log "could not restore $path ($_)"; $restored = $false }
    }
    $restored
}
Get-Process -Id $JasnaPid -ErrorAction SilentlyContinue | Wait-Process
Write-Log "updating $Root"
$result = ""
if (@(Read-List $backedUpList).Count -or @(Read-List $installedList).Count) {
    Write-Log "an earlier update was interrupted; restoring its files first"
    if (-not (Undo-Update)) { $result = "stopped" }
}
if (-not $result) {
    if ([IO.Directory]::Exists($backup)) { [IO.Directory]::Delete($backup, $true) }
    [IO.File]::WriteAllText($backedUpList, "")
    [IO.File]::WriteAllText($installedList, "")
    try {
        $replace = @(Read-List (Join-Path $Staging "replace.txt"))
        foreach ($path in $replace + @(Read-List (Join-Path $Staging "delete.txt"))) {
            $target = [IO.Path]::Combine($Root, $path)
            if ([IO.File]::Exists($target)) {
                Move-File $target ([IO.Path]::Combine($backup, $path))
                Add-Content -LiteralPath $backedUpList -Value $path -Encoding UTF8
            }
        }
        foreach ($path in $replace) {
            Move-File ([IO.Path]::Combine($new, $path)) ([IO.Path]::Combine($Root, $path))
            Add-Content -LiteralPath $installedList -Value $path -Encoding UTF8
        }
        $result = "ok"
    } catch {
        Write-Log "update failed ($_); restoring the previous files"
        [void](Undo-Update)
        $result = "failed"
    }
    Set-Content -LiteralPath (Join-Path $Staging "result") -Value $result -Encoding ASCII
}
Write-Log $result
if ($Relaunch) { Start-Process -FilePath $Relaunch }
"""


def helper_command(folder: Path, root: Path, pid: int, relaunch: str | None) -> list[str]:
    """Write the helper script into the staging ``folder``; returns the command that applies the update to ``root``
    once process ``pid`` has exited, then starts ``relaunch`` if given. Paths reach the script only as arguments."""
    arguments = [str(root), str(folder), str(pid), *([relaunch] if relaunch else [])]
    if sys.platform == "win32":
        from jasna.os_utils import windows_powershell

        script = folder / "apply.ps1"
        script.write_text(_WINDOWS_HELPER, encoding="utf-8-sig")  # Windows PowerShell reads BOM-less scripts as ANSI
        return [windows_powershell(), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-WindowStyle", "Hidden", "-File", str(script), *arguments]
    script = folder / "apply.sh"
    script.write_text(_LINUX_HELPER, encoding="utf-8")
    return ["/bin/sh", str(script), *arguments]


def start_update_helper(folder: Path, relaunch: bool) -> None:
    """Start the helper that swaps the staged files in after this process exits; exit soon after calling this.
    ``relaunch`` starts Jasna again afterwards (the GUI). The attempt is recorded first, so the next start can tell
    the user when it installed nothing, also when the helper never ran."""
    from jasna.os_utils import get_application_executable

    executable = get_application_executable()
    command = helper_command(folder, install_dir(), os.getpid(), executable if relaunch else None)
    update_settings(**{_ATTEMPT_SETTING: {"from": __version__, "to": folder.name}})
    start_outliving_jasna(command)


def start_outliving_jasna(command: list[str]) -> subprocess.Popen:
    """Start ``command`` so that it keeps running after this process exits."""
    from jasna.os_utils import host_program_environment, subprocess_no_window_kwargs

    # A hidden console, never DETACHED_PROCESS: PowerShell started without a console exits at once, script not run.
    kwargs = subprocess_no_window_kwargs()

    def start(**creation) -> subprocess.Popen:
        return subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=host_program_environment(),
            start_new_session=sys.platform != "win32",
            **{**kwargs, **creation},
        )

    if sys.platform != "win32":
        return start()
    try:
        # Out of Jasna's job object, so a launcher that ends its job's processes with Jasna leaves the helper.
        return start(creationflags=kwargs["creationflags"] | subprocess.CREATE_BREAKAWAY_FROM_JOB)
    except PermissionError:
        logger.debug("Jasna's job object forbids breaking away; the update helper stays in it")
        return start()


UNFINISHED_UPDATE_SECONDS = 10 * 60


class LastUpdate(Enum):
    SETTLED = "settled"
    RUNNING = "running"
    FAILED = "failed"


def last_update_outcome(attempt: dict, current: str, result: str | None, helper_may_run: bool) -> LastUpdate:
    """How the recorded update ``attempt`` (``from``/``to`` versions) ended, seen by version ``current``: FAILED while
    ``current`` is still the version it updated from and its helper wrote no ``ok``, also when the helper never ran;
    RUNNING while the helper may still be at work; else SETTLED."""
    if attempt["from"] != current or result == "ok":
        return LastUpdate.SETTLED
    if result is None and helper_may_run:
        return LastUpdate.RUNNING
    return LastUpdate.FAILED


def check_last_update() -> str | None:
    """At start: the version the last in-app update did not install, reported once per attempt; then removes the
    staging of finished updates (``clean_finished_updates``)."""
    failed = _take_failed_update()
    clean_finished_updates()
    return failed


def _take_failed_update() -> str | None:
    """Judge the recorded attempt while its staging is still there; forget it unless its helper may still run."""
    attempt = read_settings().get(_ATTEMPT_SETTING)
    if attempt is None:
        return None
    recorded = isinstance(attempt, dict) and all(
        isinstance(attempt.get(key), str) and RELEASE_VERSION.fullmatch(attempt[key]) for key in ("from", "to")
    )
    outcome = LastUpdate.SETTLED
    if recorded:
        folder = updates_dir() / attempt["to"]
        outcome = last_update_outcome(attempt, __version__, _read_result(folder), _helper_may_still_run(folder))
    if outcome is LastUpdate.RUNNING:
        return None
    update_settings(**{_ATTEMPT_SETTING: None})
    return attempt["to"] if outcome is LastUpdate.FAILED else None


def _read_result(folder: Path) -> str | None:
    result_file = folder / _RESULT
    return result_file.read_text(encoding="ascii", errors="replace").strip() if result_file.is_file() else None


def _helper_may_still_run(folder: Path) -> bool:
    """Its log changed in the last ``UNFINISHED_UPDATE_SECONDS``."""
    log = folder / _LOG
    return log.is_file() and time.time() - log.stat().st_mtime <= UNFINISHED_UPDATE_SECONDS


def clean_finished_updates() -> None:
    """Remove the staging of applied or outdated updates. A failed update keeps its log in ``updates_dir()`` and logs
    a warning naming it; an update whose helper started over ``UNFINISHED_UPDATE_SECONDS`` ago and did not finish
    logs a warning too."""
    for folder in updates_dir().glob("*"):
        if not folder.is_dir():
            continue
        result = _read_result(folder)
        if result not in (None, "ok"):
            _keep_failed_update_log(folder)
        if result is None and RELEASE_VERSION.fullmatch(folder.name) and not is_newer(__version__, folder.name):
            # Its helper may still run, or a power loss stopped it and its backup is all that is left (this run
            # may already be the new version).
            log = folder / _LOG
            if log.is_file() and not _helper_may_still_run(folder):
                logger.warning(
                    "The update to Jasna %s did not finish. If Jasna does not work, download the full release. "
                    "Details: %s", folder.name, log,
                )
            continue
        try:
            shutil.rmtree(folder)
        except OSError as error:
            logger.warning("Could not remove the update files in %s: %s", folder, error)


def _keep_failed_update_log(folder: Path) -> None:
    kept_log = folder.with_name(f"update-{folder.name}.log")
    try:
        shutil.copyfile(folder / _LOG, kept_log)
    except OSError as error:
        logger.warning(
            "The update to Jasna %s failed and the previous version was kept (no log: %s)", folder.name, error
        )
        return
    logger.warning(
        "The update to Jasna %s failed and the previous version was kept. Details: %s", folder.name, kept_log
    )
