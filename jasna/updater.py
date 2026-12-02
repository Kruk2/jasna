"""Updates to the next release: a signed manifest plus a zip of the files that changed since the release before it.

Release builds write both files (``update_asset_names``); the app downloads them, checks the signature and every file's
sha256, and swaps the files in after it exits.

The install folder must stay exactly the release tree (leftover files from an older version break it), so everything
is downloaded and staged in ``updates_dir()``. A helper script started just before Jasna exits (``start_update_helper``)
waits for it, moves the files, rolls back on failure and writes ``result`` and ``update.log`` in the staging folder;
``clean_finished_updates`` removes finished staging at the next start."""

import base64
import hashlib
import json
import logging
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

import certifi
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from jasna import __version__
from jasna._frozen import is_frozen
from jasna.update_check import RELEASE_VERSION, is_newer

logger = logging.getLogger(__name__)

UPDATE_PUBLIC_KEY = base64.b64decode("9vWAMgGDJF3S/UI5evG6OPQR5s6FvBb+CceQiRHM+XA=")
MANIFEST_FORMAT = 1
PLATFORMS = ("linux-nvidia", "linux-amd", "windows-nvidia", "windows-amd")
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


def install_platform() -> str | None:
    """This release build's platform; None when Jasna runs from source."""
    if not is_frozen():
        return None
    import torch

    return f"{'windows' if sys.platform == 'win32' else 'linux'}-{'amd' if torch.version.hip else 'nvidia'}"


def install_root() -> Path:
    from jasna.os_utils import get_application_executable

    return Path(get_application_executable()).parent


def updates_dir() -> Path:
    from jasna.os_utils import get_user_config_dir

    return get_user_config_dir("jasna") / "updates"


def update_sources(version: str, mirror_first: bool) -> tuple[str, ...]:
    """Where release ``version``'s update files are published, in the order to try them."""
    github = f"https://github.com/Kruk2/jasna/releases/download/v{version}"
    hugging_face = f"https://huggingface.co/Kruk2/jasna-updates/resolve/main/{version}"
    mirror = f"https://hf-mirror.com/Kruk2/jasna-updates/resolve/main/{version}"
    return (mirror, hugging_face, github) if mirror_first else (github, hugging_face, mirror)


def _mirror_first() -> bool:
    from jasna.user_settings import user_language

    return user_language() == "zh"


def update_applies(payload: dict, platform: str, version: str, current: str) -> bool:
    """Whether a verified update takes this install (``platform``, ``current`` version) to ``version``."""
    return payload["platform"] == platform and payload["from"] == current and payload["to"] == version


def fetch_manifest(version: str, platform: str, sources: tuple[str, ...]) -> dict | None:
    """The verified payload of ``platform``'s update to ``version`` from the first source with a valid one; None when
    no source publishes it. Raises ``UpdateError`` when a source fails or serves a bad manifest and none works."""
    from jasna.ltx.downloads import NETWORK_ERRORS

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
    platform = install_platform()
    if platform is None:
        return None
    payload = fetch_manifest(version, platform, update_sources(version, _mirror_first()))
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
    Raises ``UpdateError`` (or the downloader's ``RuntimeError``) with a message for the user."""
    from jasna.ltx.downloads import download_files
    from jasna.ltx.model_files import DownloadableFile

    check_writable(install_root(), [*payload["files"], *payload["delete"]])
    folder = updates_dir() / payload["to"]
    entry = payload["zip"]
    archive = folder / entry["name"]
    if not archive.is_file():
        download_files(
            folder,
            [DownloadableFile(entry["name"], entry["size"], entry["sha256"])],
            progress_callback,
            sources=update_sources(payload["to"], _mirror_first()),
        )
    try:
        stage_files(archive, folder, payload)
    except (UpdateError, zipfile.BadZipFile):
        shutil.rmtree(folder)
        raise
    return folder


_LINUX_HELPER = r"""#!/bin/sh
# Applies a staged Jasna update once Jasna has exited: apply.sh ROOT STAGING PID [RELAUNCH]
root=${1:?} staging=${2:?} pid=${3:?} relaunch=$4
exec >>"$staging/update.log" 2>&1
while kill -0 "$pid" 2>/dev/null; do sleep 1; done
echo "$(date) updating $root"
: >"$staging/backed-up.txt"
: >"$staging/installed.txt"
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
    while IFS= read -r path; do
        rm -f -- "${root:?}/${path:?}" || echo "could not remove $path"
    done <"$staging/installed.txt"
    while IFS= read -r path; do
        move "$staging/backup/$path" "$root/$path" || echo "could not restore $path"
    done <"$staging/backed-up.txt"
}
if apply; then
    result=ok
else
    echo "update failed; restoring the previous files"
    roll_back
    result=failed
fi
echo "$(date) $result"
echo "$result" >"$staging/result"
if [ -n "$relaunch" ]; then nohup "$relaunch" >/dev/null 2>&1 & fi
"""

# Keep in step with _LINUX_HELPER.
_WINDOWS_HELPER = r"""param([string]$Root, [string]$Staging, [int]$JasnaPid, [string]$Relaunch = "")
# Applies a staged Jasna update once Jasna has exited; files still locked are retried for a minute.
$ErrorActionPreference = "Stop"
$log = Join-Path $Staging "update.log"
function Write-Log($text) { Add-Content -LiteralPath $log -Value "$(Get-Date -Format o) $text" -Encoding UTF8 }
function Read-List($name) { @(Get-Content -LiteralPath (Join-Path $Staging $name) -Encoding UTF8 | Where-Object { $_ }) }
function Move-File($from, $to) {
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($to))
    for ($attempt = 0; ; $attempt++) {
        try { [IO.File]::Move($from, $to); return }
        catch { if ($attempt -ge 120) { throw }; Start-Sleep -Milliseconds 500 }
    }
}
$backup = Join-Path $Staging "backup"
$new = Join-Path $Staging "files"
$backedUp = New-Object System.Collections.Generic.List[string]
$installed = New-Object System.Collections.Generic.List[string]
Get-Process -Id $JasnaPid -ErrorAction SilentlyContinue | Wait-Process
Write-Log "updating $Root"
try {
    $replace = Read-List "replace.txt"
    foreach ($path in $replace + (Read-List "delete.txt")) {
        $target = [IO.Path]::Combine($Root, $path)
        if ([IO.File]::Exists($target)) { Move-File $target ([IO.Path]::Combine($backup, $path)); $backedUp.Add($path) }
    }
    foreach ($path in $replace) {
        Move-File ([IO.Path]::Combine($new, $path)) ([IO.Path]::Combine($Root, $path)); $installed.Add($path)
    }
    $result = "ok"
} catch {
    Write-Log "update failed ($_); restoring the previous files"
    foreach ($path in $installed) {
        try { [IO.File]::Delete([IO.Path]::Combine($Root, $path)) } catch { Write-Log "could not remove $path ($_)" }
    }
    foreach ($path in $backedUp) {
        try { Move-File ([IO.Path]::Combine($backup, $path)) ([IO.Path]::Combine($Root, $path)) }
        catch { Write-Log "could not restore $path ($_)" }
    }
    $result = "failed"
}
Write-Log $result
Set-Content -LiteralPath (Join-Path $Staging "result") -Value $result -Encoding ASCII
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
    ``relaunch`` starts Jasna again afterwards (the GUI)."""
    from jasna.os_utils import get_application_executable, host_program_environment, subprocess_no_window_kwargs

    executable = get_application_executable()
    subprocess.Popen(
        helper_command(folder, install_root(), os.getpid(), executable if relaunch else None),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=host_program_environment(),
        start_new_session=sys.platform != "win32",
        **subprocess_no_window_kwargs(),
    )


def clean_finished_updates() -> None:
    """Remove the staging of applied or outdated updates. A failed update keeps its log in ``updates_dir()`` and logs
    a warning naming it."""
    for folder in updates_dir().glob("*"):
        if not folder.is_dir():
            continue
        result = folder / _RESULT
        finished = result.is_file()
        if finished and result.read_text(encoding="ascii", errors="replace").strip() != "ok":
            kept_log = folder.with_name(f"update-{folder.name}.log")
            shutil.copyfile(folder / _LOG, kept_log)
            logger.warning(
                "The update to Jasna %s failed and the previous version was kept. Details: %s", folder.name, kept_log
            )
        if finished or not RELEASE_VERSION.fullmatch(folder.name) or not is_newer(folder.name, __version__):
            try:
                shutil.rmtree(folder)
            except OSError as error:
                logger.warning("Could not remove the update files in %s: %s", folder, error)
