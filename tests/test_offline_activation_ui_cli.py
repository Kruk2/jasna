# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import functools
import signal
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def lease_api(monkeypatch, gui_language):
    """Activation with the License code alone; works offline on PCs with a TPM, otherwise checks online while supporter models run."""
    pytest.importorskip("jasna.protection.license_store")
    from jasna.protection import lease, license_store

    gui_language("en")
    monkeypatch.setattr(license_store, "is_licensed", lambda: False)
    activate = Mock(return_value=lease.Activated(["ltx-2.5-v2"], "missing"))
    monkeypatch.setattr(lease, "activate_license_code", activate)
    return activate


@pytest.fixture
def saved_activation(monkeypatch, lease_api):
    """Set what this PC has saved: an offline grant, an online token, and the devices in use
    (or the error checking them raises)."""
    from jasna.protection import lease, license_store, offline

    def save(*, grant=None, token=None, devices=lease.DeviceUse(2, 3, 1, 1, (), "JT1-1a2b3c4d")):
        def device_count():
            if isinstance(devices, Exception):
                raise devices
            return devices

        monkeypatch.setattr(license_store, "is_licensed", lambda: True)
        monkeypatch.setattr(offline, "saved_grant", lambda: grant)
        monkeypatch.setattr(lease, "load_token", lambda: token)
        monkeypatch.setattr(lease, "device_count", device_count)

    return save


SAVED_ACTIVATIONS = [
    (("JT1-" + "a" * 64, b"", {}), None, "offline", "license_offline_active"),
    (None, {"token": "t", "models": []}, "online", "license_lease_active"),
    (None, None, None, "license_active"),
]


ACTIVATION_MESSAGES = [
    (None, ("license_offline_active",)),
    ("virtual", ("license_lease_active", "license_virtual_online")),
    ("unreachable", ("license_lease_active", "license_offline_unreachable")),
    ("missing", ("license_lease_active", "license_tpm_missing")),
    ("denied", ("license_lease_active", "license_tss_hint")),
    ("uncertified", ("license_lease_active", "license_tpm_uncertified")),
    ("untrusted", ("license_lease_active", "license_tpm_unusable")),
    ("failed", ("license_lease_active", "license_tpm_unusable")),
    ("declined", ("license_lease_active", "license_offline_retry")),
    ("chosen", ("license_lease_active",)),
]


@pytest.mark.parametrize(("online_reason", "messages"), ACTIVATION_MESSAGES)
def test_cli_license_code_activates_says_why_it_works_online_and_exits_before_gpu_setup(monkeypatch, lease_api, capsys,
                                                                                        online_reason, messages):
    from jasna import main
    from jasna.locales import t
    from jasna.protection import lease

    monkeypatch.setattr(sys, "platform", "linux")
    lease_api.return_value = lease.Activated(["ltx-2.5-v2"], online_reason)
    code = "JL1-" + "A" * 43
    monkeypatch.setattr(sys, "argv", ["jasna", "--license-code", code])
    monkeypatch.setattr(main, "_check_system", lambda args: pytest.fail("GPU check ran"))
    monkeypatch.setattr(main, "_configure_runtime", lambda args: pytest.fail("Runtime setup ran"))
    main.main()
    lease_api.assert_called_once_with(code, try_offline=True)
    output = capsys.readouterr()
    assert output.out == "\n".join(t(key) for key in messages) + "\n"
    assert code not in output.out + output.err


@pytest.mark.parametrize(("log_level", "shown"), [("info", ["probe info", "probe warning"]), ("error", ["probe warning"])])
def test_cli_activation_logs_follow_the_log_level_and_always_show_warnings(monkeypatch, lease_api, caplog, request,
                                                                           log_level, shown):
    import logging

    from jasna import main
    from jasna.protection import lease

    request.addfinalizer(functools.partial(logging.getLogger().setLevel, logging.getLogger().level))
    probe = logging.getLogger("jasna.protection.lease.probe")

    def activate(code, try_offline):
        probe.info("probe info")
        probe.warning("probe warning")
        return lease.Activated([], "uncertified")

    lease_api.side_effect = activate
    monkeypatch.setattr(sys, "argv", ["jasna", "--license-code", "JL1-code", "--log-level", log_level])
    main.main()
    assert [record.message for record in caplog.records if record.name == probe.name] == shown


def test_cli_license_code_activates_before_processing(monkeypatch, lease_api, tmp_path):
    from jasna import main

    photo = tmp_path / "photo.png"
    photo.touch()
    monkeypatch.setattr(sys, "argv", ["jasna", "--license-code", "JL1-code", "--input", str(photo), "--output", "out.png"])

    def stop_before_gpu(args):
        lease_api.assert_called_once_with("JL1-code", try_offline=True)
        raise RuntimeError("activated before processing")

    monkeypatch.setattr(main, "_check_system", stop_before_gpu)
    with pytest.raises(RuntimeError, match="activated before processing"):
        main.main()


def test_cli_license_code_failure_is_safe_and_stops_processing(monkeypatch, lease_api, capsys):
    from jasna import main
    from jasna.protection.activation import ActivationServiceError

    lease_api.side_effect = ActivationServiceError("devices_full")
    monkeypatch.setattr(main, "_check_system", lambda args: pytest.fail("GPU check ran"))
    code = "JL1-" + "A" * 43
    monkeypatch.setattr(sys, "argv", ["jasna", "--license-code", code])
    with pytest.raises(SystemExit) as error:
        main.main()
    output = capsys.readouterr()
    assert error.value.code == 1
    assert "already in use on all its devices" in output.err
    assert code not in output.out + output.err


def test_cli_license_refusal_during_a_run_prints_its_message_without_a_traceback(monkeypatch, lease_api, tmp_path,
                                                                                    capsys):
    from jasna import main
    from jasna.protection import lease

    refusal = lease.LeaseError("offline_check")
    photo = tmp_path / "photo.png"
    photo.touch()
    monkeypatch.setattr(sys, "argv", ["jasna", "--input", str(photo), "--output", str(tmp_path / "out.png")])

    def refuse(args):
        raise refusal

    monkeypatch.setattr(main, "_check_system", refuse)
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 1
    assert capsys.readouterr().err == f"{refusal}\n"


def test_activation_worker_runs_io_and_errors_off_the_main_thread(lease_api):
    from jasna.gui.activation_worker import start_lease_activation

    result = []
    error = OSError("config volume unavailable")
    lease_api.side_effect = error
    thread = start_lease_activation("JL1-code", True, lambda value, exc: result.append((value, exc, threading.get_ident())))
    thread.join(timeout=3)
    assert result == [(None, error, thread.ident)]
    assert thread.ident != threading.get_ident()


def test_the_pc_license_refresh_runs_off_the_main_thread_and_only_logs_a_failure(lease_api, monkeypatch, caplog):
    import logging

    from jasna.license_status import start_pc_license_refresh
    from jasna.protection import lease

    ran = []

    def refresh():
        ran.append(threading.get_ident())
        raise OSError("config volume unavailable")

    monkeypatch.setattr(lease, "refresh_pc_grant_quietly", refresh)
    with caplog.at_level(logging.WARNING):
        thread = start_pc_license_refresh()
        thread.join(timeout=3)
    assert ran == [thread.ident] and thread.ident != threading.get_ident()
    assert "config volume unavailable" in caplog.text


def test_cli_processing_refreshes_the_pc_license_in_the_background(monkeypatch, lease_api, tmp_path):
    from jasna import main
    from jasna.protection import lease

    refreshed = threading.Event()
    monkeypatch.setattr(lease, "refresh_pc_grant_quietly", refreshed.set)
    photo = tmp_path / "photo.png"
    photo.touch()
    monkeypatch.setattr(sys, "argv", ["jasna", "--input", str(photo), "--output", str(tmp_path / "out.png")])
    monkeypatch.setattr(main, "_check_system", Mock(side_effect=RuntimeError("stopped before GPU setup")))
    with pytest.raises(RuntimeError, match="stopped before GPU setup"):
        main.main()
    assert refreshed.wait(timeout=10)


def test_gui_activation_keeps_exact_ltx_entitlements(lease_api, monkeypatch, tmp_path):
    from jasna.gui import ltx_models
    from jasna.ltx import model_files
    from jasna.protection import lease, license_store

    for name in model_files.bundle_names("distilled", fast=False):
        (tmp_path / (name + ".enc")).touch()
    monkeypatch.setattr(license_store, "is_licensed", lambda: True)
    monkeypatch.setattr(lease, "saved_models", lambda: ["ltx-2.5-v4"])
    assert model_files.missing_downloads(tmp_path, "distilled", fast=False)
    assert not ltx_models.license_missing(tmp_path, "distilled", False, False, "auto", "auto")
    monkeypatch.setattr(lease, "saved_models", lambda: ["unet-4x"])
    assert ltx_models.license_missing(tmp_path, "distilled", False, False, "auto", "auto")


@pytest.fixture
def controlled_activation_workers(monkeypatch):
    pytest.importorskip("jasna.protection.license_store")
    from jasna.gui import activation_worker

    pending = SimpleNamespace(info=[], activation=[], devices=[])
    monkeypatch.setattr(activation_worker, "start_license_info", lambda done: pending.info.append(done))
    monkeypatch.setattr(activation_worker, "start_device_count", lambda done: pending.devices.append(done))
    monkeypatch.setattr(activation_worker, "start_lease_activation", lambda code, try_offline, done: pending.activation.append((code, done)))
    return pending


def test_dialog_locks_input_while_activating(tk_root, controlled_activation_workers):
    from jasna.gui.license_dialog import LicenseDialog
    from jasna.locales import t
    from jasna.protection.activation import ActivationServiceError

    pending = controlled_activation_workers
    dialog = LicenseDialog(tk_root, on_activated=lambda: pytest.fail("failed activation reported success"))
    assert dialog._activate_button.cget("state") == "disabled"
    pending.info.pop()((False, None), None)
    dialog._main_thread._run_pending()
    dialog._code.insert(0, "JL1-code")
    dialog._activate_button.invoke()
    code, done = pending.activation.pop()
    assert code == "JL1-code"
    assert dialog._code.cget("state") == "disabled"
    dialog._activate_button.invoke()
    assert pending.activation == []
    done(None, ActivationServiceError("slots_full"))
    dialog._main_thread._run_pending()
    assert dialog._activate_button.cget("state") == "normal"
    assert dialog._code.get() == "JL1-code"
    assert dialog._status.cget("text") == t("license_service_slots_full")


@pytest.mark.parametrize("stage", ["info", "activation", "devices"])
def test_dialog_ignores_worker_result_after_close(tk_root, controlled_activation_workers, caplog, stage):
    from jasna.gui.license_dialog import LicenseDialog
    from jasna.protection import lease

    caplog.set_level("DEBUG", logger="jasna.gui.license_dialog")
    pending = controlled_activation_workers
    activated = Mock()
    dialog = LicenseDialog(tk_root, on_activated=activated)
    done = pending.info.pop()
    if stage == "activation":
        done((False, None), None)
        dialog._main_thread._run_pending()
        dialog._activate_button.invoke()
        _, done = pending.activation.pop()
    if stage == "devices":
        done((True, "online"), None)
        dialog._main_thread._run_pending()
        done = pending.devices.pop()
    dialog.destroy()
    done({"info": (False, None), "activation": lease.Activated([], "missing"), "devices": lease.DeviceUse(1, 3, 0, 1, (), "JD1-0a1b2c3d")}[stage], None)
    tk_root.update()
    activated.assert_not_called()
    assert "closed activation dialog" in caplog.text


@pytest.mark.parametrize(("online_reason", "messages"), ACTIVATION_MESSAGES)
def test_lease_dialog_activates_with_the_license_code_only(tk_root, lease_api, settle_activation, monkeypatch, online_reason,
                                                           messages):
    from jasna.gui.license_dialog import LicenseDialog
    from jasna.locales import t
    from jasna.protection import lease

    lease_api.return_value = lease.Activated(["ltx-2.5-v2"], online_reason)

    callback_threads = []
    dialog = LicenseDialog(tk_root, on_activated=lambda: callback_threads.append(threading.get_ident()))
    settle_activation(dialog)
    monkeypatch.setattr(sys, "platform", "linux")
    assert dialog._activate_button.cget("state") == "normal"
    dialog._code.insert(0, "  JL1-code  ")
    dialog._activate_button.invoke()
    settle_activation(dialog)
    lease_api.assert_called_once_with("JL1-code", True)
    assert dialog._status.cget("text") == "\n".join(t(key) for key in messages)
    assert dialog._code.get() == ""
    assert callback_threads == [threading.get_ident()]


def test_cli_online_activates_online_and_needs_a_license_code(monkeypatch, lease_api, capsys):
    from jasna import main

    monkeypatch.setattr(sys, "argv", ["jasna", "--online"])
    with pytest.raises(SystemExit) as exc:
        main.main()
    assert exc.value.code == 2 and "--online needs --license-code" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["jasna", "--license-code", "JL1-code", "--online"])
    main.main()
    lease_api.assert_called_once_with("JL1-code", try_offline=False)


@pytest.mark.parametrize(("arguments", "activated", "activated_with"), [
    (["--online"], False, ("JL1-env", False)),
    ([], False, ("JL1-env", True)),
    ([], True, None),
    (["--online"], True, None),
    (["--license-code", "JL1-flag"], True, ("JL1-flag", True)),
])
def test_cli_license_code_environment_variable_activates_only_a_pc_without_activation(monkeypatch, saved_activation,
                                                                                       lease_api, arguments,
                                                                                       activated, activated_with):
    from jasna import main
    from jasna.protection import lease

    saved_activation()
    monkeypatch.setenv("JASNA_LICENSE_CODE", " JL1-env ")
    monkeypatch.setattr(lease, "activated", lambda: activated)
    monkeypatch.setattr(sys, "argv", ["jasna", *arguments, "--activation-status"])
    main.main()
    if activated_with is None:
        lease_api.assert_not_called()
    else:
        code, try_offline = activated_with
        lease_api.assert_called_once_with(code, try_offline=try_offline)


def test_lease_dialog_activates_online_when_chosen_and_explains_an_offline_pc(tk_root, lease_api, settle_activation):
    from jasna.gui.license_dialog import LicenseDialog
    from jasna.locales import t
    from jasna.protection import lease

    lease_api.side_effect = lease.LeaseError("already_offline")
    dialog = LicenseDialog(tk_root, on_activated=lambda: pytest.fail("refused activation reported success"))
    settle_activation(dialog)
    dialog._code.insert(0, "JL1-code")
    dialog._mode_buttons[1].invoke()
    dialog._activate_button.invoke()
    settle_activation(dialog)
    lease_api.assert_called_once_with("JL1-code", False)
    assert dialog._status.cget("text") == t("license_problem_already_offline")
    assert dialog._code.get() == "JL1-code"


@pytest.mark.parametrize(("code", "message"), [("network_error", "license_lease_network_error"),
                                                ("license_not_found", "license_service_license_not_found")])
def test_lease_dialog_explains_a_failed_activation(tk_root, lease_api, settle_activation, code, message):
    from jasna.gui.license_dialog import LicenseDialog
    from jasna.locales import t
    from jasna.protection.activation import ActivationServiceError

    lease_api.side_effect = ActivationServiceError(code)
    dialog = LicenseDialog(tk_root, on_activated=lambda: pytest.fail("failed activation reported success"))
    settle_activation(dialog)
    dialog._code.insert(0, "JL1-code")
    dialog._activate_button.invoke()
    settle_activation(dialog)
    assert dialog._status.cget("text") == t(message)


@pytest.mark.parametrize(("grant", "token", "mode", "message"), SAVED_ACTIVATIONS)
def test_lease_dialog_names_the_saved_activation_when_reopened(tk_root, saved_activation, settle_activation,
                                                                grant, token, mode, message):
    from jasna import license_status
    from jasna.gui.license_dialog import LicenseDialog
    from jasna.locales import t

    saved_activation(grant=grant, token=token)
    assert license_status.read_license_info() == (True, mode)
    dialog = LicenseDialog(tk_root, on_activated=lambda: None)
    settle_activation(dialog)
    assert dialog._status.cget("text") == t(message)
    assert dialog._devices.cget("text") == t("license_devices_count", used=2, limit=3, offline=1, online=1)
    assert dialog._devices.winfo_manager() == "pack"


def test_device_list_marks_this_pc_and_says_where_to_report_an_activation_error():
    pytest.importorskip("jasna.protection.license_store")
    from datetime import datetime

    from jasna import license_status
    from jasna import locales
    from jasna.protection import lease

    since = int(datetime(2026, 11, 5, 12).timestamp() * 1000)
    use = lease.DeviceUse(3, 3, 2, 1, (
        lease.DeviceSlot("JT1-5e6f7a8b", "offline", since),
        lease.DeviceSlot("JT1-1a2b3c4d", "offline", since),
        lease.DeviceSlot("JD1-0a1b2c3d", "online", since),
    ), "JT1-1a2b3c4d")
    count, older, this_pc, online, hint = license_status.device_use_text(use).split("\n")
    assert "3" in count
    assert older.startswith("JT1-5e6f7a8b") and "2026-11-05" in older
    assert this_pc.startswith("JT1-1a2b3c4d") and this_pc.endswith(locales.t("license_device_this_pc"))
    assert not older.endswith(locales.t("license_device_this_pc")) and not online.endswith(locales.t("license_device_this_pc"))
    assert online.startswith("JD1-0a1b2c3d") and "2026" not in online
    assert hint == locales.t("license_devices_error_hint")


def test_device_count_failure_keeps_the_activation_status(tk_root, saved_activation, settle_activation):
    from jasna.gui.license_dialog import LicenseDialog
    from jasna.locales import t
    from jasna.protection.activation import ActivationServiceError

    saved_activation(token={"token": "t", "models": []}, devices=ActivationServiceError("network_error"))
    dialog = LicenseDialog(tk_root, on_activated=lambda: None)
    settle_activation(dialog)
    assert dialog._devices.cget("text") == t("license_devices_unavailable")
    assert dialog._status.cget("text") == t("license_lease_active")
    assert dialog._activate_button.cget("state") == "normal"


def test_device_count_waits_on_screen_and_a_new_activation_hides_it(tk_root, controlled_activation_workers):
    from jasna.gui.license_dialog import LicenseDialog
    from jasna.locales import t
    from jasna.protection import lease

    pending = controlled_activation_workers
    dialog = LicenseDialog(tk_root, on_activated=lambda: None)
    pending.info.pop()((False, None), None)
    dialog._main_thread._run_pending()
    assert pending.devices == [] and dialog._devices.winfo_manager() == ""
    dialog.destroy()

    dialog = LicenseDialog(tk_root, on_activated=lambda: None)
    pending.info.pop()((True, "online"), None)
    dialog._main_thread._run_pending()
    assert dialog._devices.cget("text") == t("license_devices_checking")
    dialog._code.insert(0, "JL1-code")
    dialog._activate_button.invoke()
    _, activated = pending.activation.pop()
    activated(lease.Activated([], "missing"), None)
    dialog._main_thread._run_pending()
    assert dialog._devices.winfo_manager() == ""


@pytest.mark.parametrize(("grant", "token", "mode", "status"), SAVED_ACTIVATIONS)
def test_cli_activation_status_shows_devices_in_use_and_exits_before_gpu_setup(monkeypatch, saved_activation, capsys,
                                                                              grant, token, mode, status):
    from jasna import main
    from jasna.locales import t

    saved_activation(grant=grant, token=token)
    monkeypatch.setattr(sys, "argv", ["jasna", "--activation-status"])
    monkeypatch.setattr(main, "_check_system", lambda args: pytest.fail("GPU check ran"))
    monkeypatch.setattr(main, "_configure_runtime", lambda args: pytest.fail("Runtime setup ran"))
    main.main()
    assert capsys.readouterr().out == (
        t(status) + "\n" + t("license_devices_count", used=2, limit=3, offline=1, online=1) + "\n"
    )


def test_cli_activation_status_without_activation_fails(monkeypatch, lease_api, capsys):
    from jasna.locales import t
    from jasna.main import main

    monkeypatch.setattr(sys, "argv", ["jasna", "--activation-status"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert capsys.readouterr().err == t("license_problem_no_activation") + "\n"


def test_cli_activation_status_reports_an_unreachable_service_and_succeeds(monkeypatch, saved_activation, capsys):
    from jasna.locales import t
    from jasna.main import main
    from jasna.protection.activation import ActivationServiceError

    error = ActivationServiceError("network_error")
    saved_activation(token={"token": "t", "models": []}, devices=error)
    monkeypatch.setattr(sys, "argv", ["jasna", "--activation-status"])
    main()
    output = capsys.readouterr()
    assert output.out == t("license_lease_active") + "\n"
    assert output.err == f"Could not check devices in use: {error}\n"


@pytest.mark.parametrize(("online_reason", "grant", "token"), [
    (None, ("JT1-" + "a" * 64, b"", {}), None),
    ("missing", None, {"token": "t", "models": []}),
])
def test_cli_activation_status_after_a_new_activation_says_activated_once(monkeypatch, lease_api, saved_activation,
                                                                          capsys, online_reason, grant, token):
    from jasna import main
    from jasna.locales import t
    from jasna.protection import lease

    monkeypatch.setattr(sys, "platform", "linux")
    lease_api.return_value = lease.Activated(["ltx-2.5-v2"], online_reason)
    saved_activation(grant=grant, token=token, devices=lease.DeviceUse(1, 3, 0, 1, (), "JT1-1a2b3c4d"))
    monkeypatch.setattr(sys, "argv", ["jasna", "--license-code", "JL1-code", "--activation-status"])
    main.main()
    assert capsys.readouterr().out == (
        lease.activated_message(online_reason) + "\n"
        + t("license_devices_count", used=1, limit=3, offline=0, online=1) + "\n"
    )


@pytest.mark.parametrize("extra", [["--input", "a.mp4"], ["--stream"], ["--benchmark"]])
def test_cli_activation_status_rejects_processing_options(monkeypatch, capsys, extra):
    from jasna.main import main

    monkeypatch.setattr(sys, "argv", ["jasna", "--activation-status", *extra])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "--activation-status cannot be combined" in capsys.readouterr().err


def test_cli_activation_status_reports_an_unreadable_license_store(monkeypatch, lease_api, capsys):
    from jasna.main import main
    from jasna.protection import license_store

    def unreadable():
        raise PermissionError("license store")

    monkeypatch.setattr(license_store, "is_licensed", unreadable)
    monkeypatch.setattr(sys, "argv", ["jasna", "--activation-status"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert capsys.readouterr().err == "Could not read the activation: license store\n"


@pytest.mark.parametrize(("flags", "warns"), [([], True), (["--online"], False)])
def test_cli_windows_warns_about_the_permission_prompt_only_for_offline_activation(monkeypatch, lease_api, capsys,
                                                                                  flags, warns):
    from jasna import main
    from jasna.protection import lease

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(signal, "SIGBREAK", signal.SIGTERM, raising=False)
    lease_api.return_value = lease.Activated(["ltx-2.5-v2"], None)
    monkeypatch.setattr(sys, "argv", ["jasna", "--license-code", "JL1-code", *flags])
    main.main()
    assert ("Windows may ask for permission once" in capsys.readouterr().out) is warns


@pytest.mark.parametrize(("mode", "status_key"), [(0, "license_offline_permission"), (1, "license_connecting")])
def test_windows_dialog_warns_about_the_permission_prompt_only_for_offline_activation(
        tk_root, controlled_activation_workers, monkeypatch, mode, status_key):
    from jasna.gui.license_dialog import LicenseDialog
    from jasna.locales import t

    pending = controlled_activation_workers
    dialog = LicenseDialog(tk_root, on_activated=lambda: None)
    pending.info.pop()((False, None), None)
    dialog._main_thread._run_pending()
    monkeypatch.setattr(sys, "platform", "win32")
    dialog._code.insert(0, "JL1-code")
    dialog._mode_buttons[mode].invoke()
    dialog._activate_button.invoke()
    assert dialog._status.cget("text") == t(status_key)


PASTED_LICENSE_CODE = "JL1-" + "aB3_x-9Zq" * 4 + "Kp7Ld0w"


def _full_width(text: str) -> str:
    return "".join(chr(ord(character) + 0xFEE0) for character in text)


@pytest.mark.parametrize("typed", [
    PASTED_LICENSE_CODE,
    _full_width(PASTED_LICENSE_CODE),
    f" {PASTED_LICENSE_CODE[:12]} {PASTED_LICENSE_CODE[12:30]}\r\n{PASTED_LICENSE_CODE[30:]}\t",
    f"\ufeff{PASTED_LICENSE_CODE[:8]}\u200b{PASTED_LICENSE_CODE[8:]}\u200d",
    f"{_full_width(PASTED_LICENSE_CODE[:4])}\u3000{PASTED_LICENSE_CODE[4:]}",
], ids=["clean", "full_width", "spaces_and_line_breaks", "zero_width", "ime_space"])
def test_typed_license_code_drops_paste_artifacts(typed):
    from jasna.license_api import typed_license_code

    assert typed_license_code(typed) == PASTED_LICENSE_CODE
