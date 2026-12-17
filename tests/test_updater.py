# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import base64
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import urllib.error
import urllib.response
import zipfile

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from jasna import updater
from jasna.cli_update import update_notice

KEY = Ed25519PrivateKey.generate()
PUBLIC_KEY = KEY.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def sign(payload: dict, key: Ed25519PrivateKey = KEY) -> dict:
    return {"payload": payload, "signature": base64.b64encode(key.sign(updater.manifest_message(payload))).decode()}


def make_update(directory, files: dict[str, bytes], *, executable=(), delete=(), extra_entries=None):
    """A payload for ``files`` and its zip in ``directory``; ``extra_entries`` replaces what the zip holds."""
    archive = directory / updater.update_asset_names("linux-nvidia", "0.13.1")[1]
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, content in (files if extra_entries is None else extra_entries).items():
            bundle.writestr(name, content)
    data = archive.read_bytes()
    payload = {
        "format": 1,
        "platform": "linux-nvidia",
        "from": "0.13.0",
        "to": "0.13.1",
        "zip": {"name": archive.name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()},
        "files": {
            name: {"sha256": hashlib.sha256(content).hexdigest(), "executable": name in executable}
            for name, content in files.items()
        },
        "delete": list(delete),
    }
    return payload, archive


@pytest.fixture
def payload(tmp_path):
    return make_update(tmp_path, {"jasna": b"binary", "lib/a.so": b"library"})[0]


def test_a_signed_manifest_verifies_and_a_changed_one_does_not(payload):
    document = sign(payload)
    assert updater.verify_manifest(document, PUBLIC_KEY) == payload

    document["payload"] = {**payload, "delete": ["model_weights/x.pth"]}
    with pytest.raises(updater.UpdateManifestError, match="not signed"):
        updater.verify_manifest(document, PUBLIC_KEY)
    with pytest.raises(updater.UpdateManifestError, match="not signed"):
        updater.verify_manifest(sign(payload, Ed25519PrivateKey.generate()), PUBLIC_KEY)
    with pytest.raises(updater.UpdateManifestError, match="not signed"):
        updater.verify_manifest({"payload": payload}, PUBLIC_KEY)


@pytest.mark.parametrize("change", [
    {"format": 2},
    {"platform": "macos-nvidia"},
    {"from": "0.13"},
    {"files": {}},
    {"files": {"../outside": {"sha256": "0" * 64, "executable": False}}},
    {"files": {"C:/jasna.exe": {"sha256": "0" * 64, "executable": False}}},
    {"files": {"jasna": {"sha256": "0" * 64, "executable": 1}}},
    {"files": {"jasna": {"sha256": "ABC", "executable": False}}},
    {"delete": ["jasna"]},
    {"delete": ["a", "a"]},
    {"delete": "a"},
    {"zip": {"name": "other.zip", "size": 1, "sha256": "0" * 64}},
], ids=["format", "platform", "version", "no-files", "dot-dot", "drive", "executable-int", "sha256", "delete-replaced",
        "delete-twice", "delete-string", "zip-name"])
def test_a_signed_but_malformed_manifest_is_refused(payload, change):
    with pytest.raises(updater.UpdateManifestError, match="malformed"):
        updater.verify_manifest(sign({**payload, **change}), PUBLIC_KEY)


@pytest.mark.parametrize(("platform", "version", "current", "applies"), [
    ("linux-nvidia", "0.13.1", "0.13.0", True),
    ("linux-amd", "0.13.1", "0.13.0", False),
    ("linux-arm64-nvidia", "0.13.1", "0.13.0", False),
    ("linux-nvidia", "0.13.1", "0.12.4", False),
    ("linux-nvidia", "0.13.2", "0.13.0", False),
])
def test_an_update_applies_only_to_its_platform_and_versions(payload, platform, version, current, applies):
    assert updater.update_applies(payload, platform, version, current) is applies


def _serve(monkeypatch, answers: dict):
    """urlopen answers each URL with ``answers[url]`` (bytes) or a 404."""

    def open_url(url, **kwargs):
        if url not in answers:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return urllib.response.addinfourl(io.BytesIO(answers[url]), {}, url, code=200)

    monkeypatch.setattr(updater.urllib.request, "urlopen", open_url)
    monkeypatch.setattr(updater, "UPDATE_PUBLIC_KEY", PUBLIC_KEY)


@pytest.mark.parametrize(("machine", "hip", "platform"), [
    ("x86_64", None, "linux-nvidia"), ("AMD64", None, "linux-nvidia"), ("x86_64", "7.15.26333", "linux-amd"),
    ("ARM64", None, None), ("aarch64", None, "linux-arm64-nvidia"), ("aarch64", "7.15.26333", None),
])
def test_linux_update_matches_cpu_and_gpu(monkeypatch, machine, hip, platform):
    import torch

    monkeypatch.setattr(updater, "is_frozen", lambda: True)
    monkeypatch.setattr(updater.sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(updater.platform, "machine", lambda: machine)
    assert updater.install_platform() == platform


def test_a_manifest_missing_everywhere_means_no_update(monkeypatch):
    _serve(monkeypatch, {})
    assert updater.fetch_manifest("0.13.1", "linux-nvidia", updater.update_sources("0.13.1", False)) is None


def test_a_bad_manifest_falls_back_to_the_next_source(monkeypatch, payload):
    first, second, _ = updater.update_sources("0.13.1", True)
    name = updater.update_asset_names("linux-nvidia", "0.13.1")[0]
    tampered = sign(payload)
    tampered["payload"] = {**payload, "delete": ["jasna.exe"]}
    _serve(monkeypatch, {f"{first}/{name}": json.dumps(tampered).encode(),
                         f"{second}/{name}": json.dumps(sign(payload)).encode()})
    assert updater.fetch_manifest("0.13.1", "linux-nvidia", (first, second)) == payload
    with pytest.raises(updater.UpdateError, match="not signed"):
        updater.fetch_manifest("0.13.1", "linux-nvidia", (first,))


def test_staging_extracts_the_verified_files_and_their_lists(tmp_path):
    payload, archive = make_update(tmp_path, {"jasna": b"binary", "lib/a.so": b"library"}, executable=["jasna"],
                                   delete=["old.dll"])
    folder = tmp_path / "staging"
    updater.stage_files(archive, folder, payload)
    assert (folder / "files/jasna").read_bytes() == b"binary"
    assert (folder / "files/lib/a.so").read_bytes() == b"library"
    assert (folder / "replace.txt").read_text() == "jasna\nlib/a.so\n"
    assert (folder / "delete.txt").read_text() == "old.dll\n"
    if os.name == "posix":
        assert os.access(folder / "files/jasna", os.X_OK) and not os.access(folder / "files/lib/a.so", os.X_OK)


@pytest.mark.parametrize(("entries", "message"), [
    ({"jasna": b"tampered", "lib/a.so": b"library"}, "corrupted"),
    ({"jasna": b"binary", "lib/a.so": b"library", "extra.py": b"code"}, "files its manifest lists"),
    ({"jasna": b"binary"}, "files its manifest lists"),
], ids=["tampered", "extra-entry", "missing-entry"])
def test_staging_refuses_an_archive_that_differs_from_its_manifest(tmp_path, entries, message):
    payload, archive = make_update(tmp_path, {"jasna": b"binary", "lib/a.so": b"library"}, extra_entries=entries)
    with pytest.raises(updater.UpdateError, match=message):
        updater.stage_files(archive, tmp_path / "staging", payload)


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs POSIX permissions as a normal user")
def test_an_install_folder_that_cannot_be_written_is_refused_early(tmp_path):
    root = tmp_path / "jasna"
    (root / "lib").mkdir(parents=True)
    updater.check_writable(root, ["jasna", "lib/new/a.so"])
    (root / "lib").chmod(0o555)
    try:
        with pytest.raises(updater.UpdateError, match="can't write to .*lib"):
            updater.check_writable(root, ["jasna", "lib/new/a.so"])
        assert sorted(p.name for p in root.rglob("*")) == ["lib"]
    finally:
        (root / "lib").chmod(0o755)


def _disk_full(*args, **kwargs):
    raise OSError(28, "No space left on device")


@pytest.mark.parametrize(
    ("archive_bytes", "download", "message"),
    [(b"not a zip", None, "unpack"), (None, _disk_full, "download")],
    ids=["bad-zip", "disk-full"],
)
def test_staging_turns_a_broken_archive_or_a_full_disk_into_an_update_error(
    tmp_path, user_config_dir, monkeypatch, payload, archive_bytes, download, message
):
    monkeypatch.setattr(updater, "install_dir", lambda: tmp_path / "install")
    monkeypatch.setattr("jasna.downloads.download_files", download)
    archive = updater.updates_dir() / payload["to"] / payload["zip"]["name"]
    if archive_bytes is not None:
        archive.parent.mkdir(parents=True)
        archive.write_bytes(archive_bytes)
    with pytest.raises(updater.UpdateError, match=f"Could not {message} the update"):
        updater.stage_update(payload, None)
    assert not archive.exists()


def _exited_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", ""])
    process.wait()
    return process.pid


@pytest.fixture
def installed(tmp_path):
    """A release tree and a staged update of it: replaces ``jasna`` and ``lib/a.so``, adds ``lib/new.so``,
    deletes ``old.dll``."""
    root = tmp_path / "install"
    (root / "lib").mkdir(parents=True)
    (root / "jasna").write_bytes(b"old binary")
    (root / "lib/a.so").write_bytes(b"old library")
    (root / "old.dll").write_bytes(b"leftover")
    (root / "kept.txt").write_bytes(b"kept")
    payload, archive = make_update(
        tmp_path, {"jasna": b"new binary", "lib/a.so": b"new library", "lib/new.so": b"added"},
        executable=["jasna"], delete=["old.dll", "never-installed.dll"],
    )
    folder = tmp_path / "staging"
    updater.stage_files(archive, folder, payload)
    return root, folder


def _tree(root) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.mark.skipif(sys.platform == "win32", reason="the Linux helper")
def test_the_helper_swaps_the_files_in_after_jasna_exits(installed):
    root, folder = installed
    subprocess.run(updater.helper_command(folder, root, _exited_pid(), None), check=True, timeout=60)
    assert (folder / "result").read_text() == "ok\n"
    assert _tree(root) == {"jasna": b"new binary", "kept.txt": b"kept", "lib/a.so": b"new library",
                           "lib/new.so": b"added"}
    assert os.access(root / "jasna", os.X_OK) and not os.access(root / "lib/a.so", os.X_OK)
    assert _tree(folder / "backup") == {"jasna": b"old binary", "lib/a.so": b"old library", "old.dll": b"leftover"}


@pytest.mark.skipif(sys.platform == "win32", reason="the Linux helper")
def test_the_helper_restores_the_previous_files_when_a_move_fails(installed):
    root, folder = installed
    before = _tree(root)
    (folder / "files/lib/new.so").unlink()
    subprocess.run(updater.helper_command(folder, root, _exited_pid(), None), check=True, timeout=60)
    assert (folder / "result").read_text() == "failed\n"
    assert _tree(root) == before
    assert "restoring the previous files" in (folder / "update.log").read_text()


@pytest.mark.skipif(sys.platform == "win32", reason="the Linux helper")
def test_a_retry_restores_an_interrupted_update_before_applying_it_again(installed):
    root, folder = installed
    (folder / "backup").mkdir()
    os.replace(root / "jasna", folder / "backup/jasna")
    (folder / "backed-up.txt").write_text("jasna\n")
    (root / "jasna").write_bytes((folder / "files/jasna").read_bytes())
    (folder / "installed.txt").write_text("jasna\n")
    subprocess.run(updater.helper_command(folder, root, _exited_pid(), None), check=True, timeout=60)
    assert (folder / "result").read_text() == "ok\n"
    assert _tree(root) == {"jasna": b"new binary", "kept.txt": b"kept", "lib/a.so": b"new library",
                           "lib/new.so": b"added"}
    assert _tree(folder / "backup") == {"jasna": b"old binary", "lib/a.so": b"old library", "old.dll": b"leftover"}


def test_a_helper_started_to_outlive_jasna_applies_the_update(installed):
    root, folder = installed
    helper = updater.start_outliving_jasna(updater.helper_command(folder, root, _exited_pid(), None))
    assert helper.wait(timeout=60) == 0
    assert (folder / "result").read_text().strip() == "ok"
    assert _tree(root) == {"jasna": b"new binary", "kept.txt": b"kept", "lib/a.so": b"new library",
                           "lib/new.so": b"added"}


@pytest.fixture
def updates(user_config_dir):
    folder = updater.updates_dir()

    def staged(version: str, result: str | None) -> None:
        (folder / version).mkdir(parents=True)
        (folder / version / "update.log").write_text(f"log of {version}")
        if result is not None:
            (folder / version / "result").write_text(result)

    return staged


def test_startup_cleanup_removes_finished_and_older_updates_and_reports_a_failed_one(updates, monkeypatch, caplog):
    monkeypatch.setattr(updater, "__version__", "0.13.0")
    updates("0.13.1", "failed\n")
    updates("0.13.2", "ok\n")
    updates("0.12.9", None)
    updates("0.13.0", None)
    updates("0.14.0", None)
    with caplog.at_level(logging.WARNING, logger=updater.__name__):
        updater.clean_finished_updates()
    folder = updater.updates_dir()
    assert sorted(p.name for p in folder.iterdir()) == ["0.13.0", "0.14.0", "update-0.13.1.log"]
    assert (folder / "update-0.13.1.log").read_text() == "log of 0.13.1"
    assert [record.getMessage() for record in caplog.records] == [
        f"The update to Jasna 0.13.1 failed and the previous version was kept. Details: {folder / 'update-0.13.1.log'}"
    ]


def test_startup_cleanup_warns_about_a_stalled_update_and_a_failed_one_without_a_log(updates, monkeypatch, caplog):
    monkeypatch.setattr(updater, "__version__", "0.13.1")
    folder = updater.updates_dir()
    updates("0.13.1", None)
    os.utime(folder / "0.13.1/update.log", (0, 0))
    updates("0.13.2", "failed\n")
    (folder / "0.13.2/update.log").unlink()
    with caplog.at_level(logging.WARNING, logger=updater.__name__):
        updater.clean_finished_updates()
    assert sorted(p.name for p in folder.iterdir()) == ["0.13.1"]
    stalled, failed = sorted(record.getMessage() for record in caplog.records)
    assert stalled.startswith("The update to Jasna 0.13.1 did not finish.")
    assert failed.startswith("The update to Jasna 0.13.2 failed and the previous version was kept (no log:")


ATTEMPT = {"from": "0.13.0", "to": "0.13.1"}


@pytest.mark.parametrize(("current", "result", "helper_may_run", "outcome"), [
    ("0.13.0", None, False, updater.LastUpdate.FAILED),
    ("0.13.0", "failed", False, updater.LastUpdate.FAILED),
    ("0.13.0", "failed", True, updater.LastUpdate.FAILED),
    ("0.13.0", None, True, updater.LastUpdate.RUNNING),
    ("0.13.0", "ok", False, updater.LastUpdate.SETTLED),
    ("0.13.1", None, False, updater.LastUpdate.SETTLED),
    ("0.13.1", "ok", False, updater.LastUpdate.SETTLED),
], ids=["helper-never-ran", "rolled-back", "rolled-back-just-now", "helper-at-work", "ok-result", "new-version",
        "installed"])
def test_how_the_last_update_ended(current, result, helper_may_run, outcome):
    assert updater.last_update_outcome(ATTEMPT, current, result, helper_may_run) is outcome


def start_a_helper_that_never_runs(monkeypatch, tmp_path) -> None:
    """Jasna 0.13.0 stages 0.13.1 and starts its helper, which never runs."""
    monkeypatch.setattr(updater, "__version__", "0.13.0")
    monkeypatch.setattr(updater, "install_dir", lambda: tmp_path / "install")
    monkeypatch.setattr(updater, "start_outliving_jasna", lambda command: None)
    folder = updater.updates_dir() / "0.13.1"
    folder.mkdir(parents=True)
    updater.start_update_helper(folder, relaunch=False)


def test_an_update_whose_helper_never_ran_is_reported_once_at_the_next_start(user_config_dir, monkeypatch, tmp_path):
    start_a_helper_that_never_runs(monkeypatch, tmp_path)

    assert updater.check_last_update() == "0.13.1"
    assert updater.check_last_update() is None


def test_an_installed_update_is_not_reported(user_config_dir, monkeypatch, tmp_path):
    start_a_helper_that_never_runs(monkeypatch, tmp_path)
    (updater.updates_dir() / "0.13.1/result").write_text("ok\n")

    assert updater.check_last_update() is None
    assert not (updater.updates_dir() / "0.13.1").exists()


def test_the_new_version_does_not_report_the_update_that_installed_it(user_config_dir, monkeypatch, tmp_path):
    start_a_helper_that_never_runs(monkeypatch, tmp_path)
    monkeypatch.setattr(updater, "__version__", "0.13.1")

    assert updater.check_last_update() is None
    monkeypatch.setattr(updater, "__version__", "0.13.0")
    assert updater.check_last_update() is None


def test_an_update_whose_helper_is_still_at_work_is_judged_at_a_later_start(user_config_dir, monkeypatch, tmp_path):
    start_a_helper_that_never_runs(monkeypatch, tmp_path)
    log = updater.updates_dir() / "0.13.1/update.log"
    log.write_text("updating\n")

    assert updater.check_last_update() is None
    os.utime(log, (0, 0))
    assert updater.check_last_update() == "0.13.1"


def test_cli_update_says_when_the_last_update_was_not_installed(user_config_dir, monkeypatch, tmp_path, capsys):
    from jasna import cli_update, update_check

    start_a_helper_that_never_runs(monkeypatch, tmp_path)
    monkeypatch.setattr(cli_update, "is_frozen", lambda: True)
    monkeypatch.setattr(update_check, "fetch_latest_release", lambda: None)

    with pytest.raises(SystemExit):
        cli_update.run_update()

    assert capsys.readouterr().err == (
        f"The update to Jasna 0.13.1 could not be installed. Download it from "
        f"{update_check.release_page_url('0.13.1')}\n"
    )


@pytest.mark.parametrize(("settings", "notice"), [
    ({"latest_release": "0.13.1"}, "Jasna 0.13.1 is out. Run jasna --update."),
    ({"latest_release": "0.13.0"}, None),
    ({"latest_release": "0.12.9"}, None),
    ({"latest_release": "0.13.1", "check_for_updates": False}, None),
    ({"latest_release": "not a version"}, None),
    ({}, None),
], ids=["newer", "same", "older", "check-off", "garbage", "never-checked"])
def test_the_cli_notice_uses_the_remembered_answer(settings, notice):
    assert update_notice(settings, "0.13.0") == notice
