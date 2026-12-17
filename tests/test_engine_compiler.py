# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import io
import logging
import subprocess
import sys
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from jasna.engine_compiler import (
    EngineCompilationRequest,
    _compiler_command,
    _detection_engine_exists,
    compile_missing_engines,
    _unet4x_engine_exists,
    ensure_engines_compiled,
)

pytestmark = pytest.mark.usefixtures("nvidia_vendor")


@pytest.fixture(autouse=True)
def _ada_gpu_and_empty_model_folder(monkeypatch, tmp_path, cuda_capability, cuda_total_memory):
    """A 24 GiB RTX 40 (sm89) and no model_weights engines: a run renames the legacy engines it finds, so
    the developer's own stay out of reach."""
    import torch

    cuda_capability((8, 9))
    cuda_total_memory(24 << 30)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.chdir(tmp_path)


def _mock_proc(lines: list[str], returncode: int = 0) -> MagicMock:
    stdout = MagicMock()
    stdout.__iter__ = MagicMock(return_value=iter(lines))
    proc = MagicMock()
    proc.stdout = stdout
    proc.wait.return_value = returncode
    return proc


@pytest.mark.parametrize("request_fields", [
    dict(
        basicvsrpp=True, basicvsrpp_model_path="/path/to/model.pth",
        detection=True, detection_model_name="rfdetr-v5",
        detection_model_path="/path/to/det.onnx", detection_batch_size=8, unet4x=True,
    ),
    dict(upscale_model="span", upscale_input_sizes=[(1920, 1080), (3840, 2160)]),
], ids=["restoration-engines", "upscale-sizes"])
def test_request_json_roundtrip(request_fields) -> None:
    req = EngineCompilationRequest(device="cuda:0", fp16=True, **request_fields)
    assert EngineCompilationRequest.from_json(req.to_json()) == req


@pytest.mark.parametrize(("request_fields", "use_basicvsrpp_tensorrt"), [
    (dict(basicvsrpp=True, basicvsrpp_model_path="x"), True),
    ({}, False),
    (dict(fp16=False, basicvsrpp=True, basicvsrpp_model_path="x"), False),
    (dict(
        basicvsrpp=True, basicvsrpp_model_path="x",
        detection=True, detection_model_name="rfdetr-v5", detection_model_path="x", unet4x=True,
    ), True),
], ids=["basicvsrpp", "nothing-requested", "basicvsrpp-fp32", "every-engine"])
def test_existing_or_unneeded_engines_start_no_compiler(monkeypatch, request_fields, use_basicvsrpp_tensorrt) -> None:
    monkeypatch.setattr("jasna.engine_compiler.all_basicvsrpp_sub_engines_exist", lambda *_a, **_kw: True)
    monkeypatch.setattr("jasna.engine_compiler._detection_engine_exists", lambda *_a, **_kw: True)
    monkeypatch.setattr("jasna.engine_compiler._unet4x_engine_exists", lambda *_a, **_kw: True)
    monkeypatch.setattr("jasna.engine_compiler.subprocess.Popen", lambda *_a, **_kw: pytest.fail("started the compiler"))
    req = EngineCompilationRequest(**{"device": "cuda:0", "fp16": True, **request_fields})
    assert ensure_engines_compiled(req).use_basicvsrpp_tensorrt is use_basicvsrpp_tensorrt


@pytest.mark.parametrize("request_fields", [
    dict(unet4x=True),
    dict(basicvsrpp=True, basicvsrpp_model_path="model.pth"),
    dict(detection=True, detection_model_name="rfdetr-v6", detection_model_path="rfdetr-v6.pt"),
], ids=["unet4x", "basicvsrpp", "rfdetr"])
@pytest.mark.parametrize("gpu", ["amd", "no-usable-cuda"])
def test_only_an_nvidia_gpu_needs_tensorrt_engines(monkeypatch, gpu, request_fields) -> None:
    import torch

    if gpu == "amd":
        monkeypatch.setattr("jasna.accelerator.is_nvidia_device", lambda _device: False)
    else:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: pytest.fail("initialized CUDA"))
    monkeypatch.setattr(
        "jasna.engine_compiler.all_basicvsrpp_sub_engines_exist", lambda *_a, **_kw: pytest.fail("TensorRT probe")
    )
    monkeypatch.setattr("jasna.engine_compiler.subprocess.Popen", lambda *_args, **_kwargs: pytest.fail("compiled TensorRT"))
    result = ensure_engines_compiled(EngineCompilationRequest(device="cuda:0", fp16=True, **request_fields))
    assert result.use_basicvsrpp_tensorrt is False


@pytest.mark.parametrize(("total_memory", "fp16"), [((4 << 30) - 1, True), (24 << 30, False)], ids=["under-4-gib", "fp32"])
def test_missing_basicvsrpp_engines_start_no_compiler_where_basicvsrpp_runs_on_pytorch(
    monkeypatch, cuda_total_memory, total_memory, fp16
) -> None:
    cuda_total_memory(total_memory)
    monkeypatch.setattr("jasna.engine_compiler.subprocess.Popen", lambda *_a, **_kw: pytest.fail("started the compiler"))
    req = EngineCompilationRequest(device="cuda:0", fp16=fp16, basicvsrpp=True, basicvsrpp_model_path="model.pth")

    assert ensure_engines_compiled(req).use_basicvsrpp_tensorrt is False


def test_ensure_spawns_subprocess_on_missing(monkeypatch) -> None:
    popen_calls = []
    proc = _mock_proc(["Compiling...\n", "Done.\n"])
    monkeypatch.setattr("jasna.engine_compiler.subprocess.Popen", lambda cmd, **kw: (popen_calls.append(cmd), proc)[1])

    call_count = [0]
    def engines_exist_after_compile(*_a, **_kw):
        call_count[0] += 1
        return call_count[0] > 1
    monkeypatch.setattr("jasna.engine_compiler.all_basicvsrpp_sub_engines_exist", engines_exist_after_compile)

    log_messages = []
    req = EngineCompilationRequest(device="cuda:0", fp16=True, basicvsrpp=True, basicvsrpp_model_path="model.pth")
    result = ensure_engines_compiled(req, log_callback=log_messages.append)

    assert len(popen_calls) == 1
    assert result.use_basicvsrpp_tensorrt is True
    assert any("Compiling" in m for m in log_messages)


def test_ensure_subprocess_failure_raises(monkeypatch) -> None:
    monkeypatch.setattr("jasna.engine_compiler.all_basicvsrpp_sub_engines_exist", lambda *_a, **_kw: False)
    monkeypatch.setattr("jasna.engine_compiler.subprocess.Popen", lambda *a, **kw: _mock_proc(["error\n"], returncode=1))

    req = EngineCompilationRequest(device="cuda:0", fp16=True, basicvsrpp=True, basicvsrpp_model_path="x")
    with pytest.raises(RuntimeError, match="exit code 1"):
        ensure_engines_compiled(req)


def test_a_source_run_compiles_with_this_module() -> None:
    req = EngineCompilationRequest(device="cuda:0", fp16=True, basicvsrpp=True, basicvsrpp_model_path="x")
    assert _compiler_command(req, frozen=False) == [sys.executable, "-m", "jasna.engine_compiler", req.to_json()]


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_frozen_engine_compiler_removes_parent_tcl_paths_before_native_startup(monkeypatch, platform) -> None:
    import jasna.engine_compiler as compiler

    pytest.importorskip("jasna.protection.runtime")
    monkeypatch.setattr(compiler, "is_frozen", lambda: True)
    monkeypatch.setattr(compiler.sys, "platform", platform)
    monkeypatch.setattr(compiler, "get_application_executable", lambda: "/app/jasna.bin")
    monkeypatch.setattr(compiler, "subprocess_no_window_kwargs", lambda: {})
    monkeypatch.setattr(compiler, "_missing_engines", lambda *_args, **_kwargs: compiler._MissingEngines(False, True, False))
    for name in ("TCL_LIBRARY", "TK_LIBRARY", "TCLLIBPATH"):
        monkeypatch.setenv(name, "/parent/runtime/tcl")
    monkeypatch.setenv("JASNA_ENGINE_ENV_SENTINEL", "preserved")
    calls = []
    monkeypatch.setattr(compiler.subprocess, "Popen", lambda command, **kwargs: (calls.append(kwargs), _mock_proc([]))[1])

    ensure_engines_compiled(EngineCompilationRequest(device="cpu", fp16=False, detection=True))

    environment = calls[0]["env"]
    assert all(name not in environment for name in ("TCL_LIBRARY", "TK_LIBRARY", "TCLLIBPATH"))
    assert environment["JASNA_ENGINE_ENV_SENTINEL"] == "preserved"


def test_frozen_linux_engine_compiler_uses_the_running_binary(monkeypatch) -> None:
    from jasna import os_utils

    monkeypatch.setattr(os_utils, "is_frozen", lambda: True)
    monkeypatch.setattr(os_utils.sys, "platform", "linux")
    monkeypatch.setattr(os_utils.sys, "executable", "/relocated/app/python")
    monkeypatch.setattr(os_utils.os, "readlink", lambda path: "/relocated/app/jasna.bin")

    command = _compiler_command(EngineCompilationRequest(device="cpu", fp16=False, detection=True), frozen=True)

    assert command[:2] == ["/relocated/app/jasna.bin", "--compile-engines"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native module path API")
def test_frozen_windows_engine_compiler_uses_running_binary_when_python_placeholder_is_missing(monkeypatch) -> None:
    import jasna.engine_compiler as compiler
    from jasna import os_utils

    expected = sys.executable
    monkeypatch.setattr(os_utils, "is_frozen", lambda: True)
    monkeypatch.setattr(compiler.sys, "executable", "C:/relocated/app/python.exe")

    command = _compiler_command(EngineCompilationRequest(device="cpu", fp16=False, detection=True), frozen=True)

    assert command[0].casefold() == expected.casefold()
    assert command[1] == "--compile-engines"


def test_ensure_does_not_print_when_log_callback_given(monkeypatch) -> None:
    # The frozen GUI drops its console (FreeConsole), so stdout is invalid — an
    # unconditional print() would raise WinError 6. With a log_callback (GUI path), the
    # progress message must go to the callback and never to print().
    monkeypatch.setattr("jasna.engine_compiler.all_basicvsrpp_sub_engines_exist", lambda *_a, **_kw: False)
    monkeypatch.setattr("jasna.engine_compiler.subprocess.Popen", lambda *a, **kw: _mock_proc(["Done.\n"]))
    printed: list = []
    monkeypatch.setattr("jasna.engine_compiler.print", lambda *a, **kw: printed.append(a), raising=False)

    log_messages: list = []
    req = EngineCompilationRequest(device="cuda:0", fp16=True, basicvsrpp=True, basicvsrpp_model_path="x")
    ensure_engines_compiled(req, log_callback=log_messages.append)

    assert printed == []
    assert any("Compiling" in m for m in log_messages)


def test_cli_shows_each_compiler_line_once(monkeypatch, capsys, caplog) -> None:
    monkeypatch.setattr("jasna.engine_compiler.all_basicvsrpp_sub_engines_exist", lambda *_a, **_kw: False)
    monkeypatch.setattr(
        "jasna.engine_compiler.subprocess.Popen",
        lambda *a, **kw: _mock_proc(["Compiling BasicVSR++ sub-engines...\n", "BasicVSR++ sub-engines compiled.\n"]),
    )

    req = EngineCompilationRequest(device="cuda:0", fp16=True, basicvsrpp=True, basicvsrpp_model_path="x")
    with caplog.at_level(logging.INFO, logger="jasna.engine_compiler"):
        ensure_engines_compiled(req)

    console = capsys.readouterr().out + "".join(
        record.getMessage() + "\n" for record in caplog.records if record.levelno >= logging.INFO
    )
    assert console.count("Compiling BasicVSR++ sub-engines...") == 1
    assert console.count("BasicVSR++ sub-engines compiled.") == 1


def test_ensure_popen_stdin_is_devnull(monkeypatch) -> None:
    # The detached GUI's stdin handle is invalid; the child must not inherit it.
    monkeypatch.setattr("jasna.engine_compiler.all_basicvsrpp_sub_engines_exist", lambda *_a, **_kw: False)
    popen_kwargs: dict = {}
    monkeypatch.setattr(
        "jasna.engine_compiler.subprocess.Popen",
        lambda cmd, **kw: (popen_kwargs.update(kw), _mock_proc([]))[1],
    )

    req = EngineCompilationRequest(device="cuda:0", fp16=True, basicvsrpp=True, basicvsrpp_model_path="x")
    ensure_engines_compiled(req)
    assert popen_kwargs.get("stdin") == subprocess.DEVNULL


def test_compiler_reports_the_detector_before_exit(monkeypatch, tmp_path: Path) -> None:
    output = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(output, encoding="utf-8"))
    request = EngineCompilationRequest(
        device="cuda:0", fp16=True, detection=True, detection_model_name="rfdetr-v6",
        detection_model_path=str(tmp_path / "missing.onnx"),
    )
    try:
        with warnings.catch_warnings(), pytest.raises(FileNotFoundError, match=r"missing\.onnx"):
            compile_missing_engines(request)
        assert b"rfdetr-v6" in output.getvalue()
    finally:
        logging.disable(logging.NOTSET)


def test_compiling_missing_engines_patches_frozen_torch(monkeypatch) -> None:
    # In the compiled binary the compile subprocess imports torch_tensorrt -> torch._inductor
    # directly; without patch_frozen_torch the source-introspection raises. An empty request
    # compiles nothing, so this only exercises the early import-torch + patch path.
    called = []
    monkeypatch.setattr("jasna._frozen.patch_frozen_torch", lambda: called.append(True))
    try:
        with warnings.catch_warnings():
            compile_missing_engines(EngineCompilationRequest(device="cpu", fp16=False))
    finally:
        logging.disable(logging.NOTSET)
    assert called, "patch_frozen_torch must run before any torch_tensorrt/_inductor import"


def test_detection_engine_exists_rfdetr(tmp_path: Path) -> None:
    onnx_path = tmp_path / "model.onnx"
    onnx_path.write_text("x")
    assert _detection_engine_exists(
        "rfdetr-v5", str(onnx_path), 4, True, "sm89"
    ) is False

    from jasna.trt import get_onnx_tensorrt_engine_path
    engine = get_onnx_tensorrt_engine_path(
        onnx_path,
        gpu="sm89",
        batch_size=4,
        fp16=True,
        dynamic_batch=False,
    )
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_text("x")
    assert _detection_engine_exists(
        "rfdetr-v5", str(onnx_path), 4, True, "sm89"
    ) is True


def test_detection_engine_exists_rfdetr_v6_uses_dynamic_path(
    tmp_path: Path,
) -> None:
    onnx_path = tmp_path / "rfdetr-v6.onnx"
    onnx_path.write_text("x")

    from jasna.trt import get_onnx_tensorrt_engine_path

    engine = get_onnx_tensorrt_engine_path(
        onnx_path,
        gpu="sm89",
        batch_size=8,
        fp16=True,
        dynamic_batch=True,
    )
    engine.write_text("x")
    assert _detection_engine_exists(
        "rfdetr-v6",
        str(onnx_path),
        8,
        True,
        "sm89",
    )


def test_dynamic_batch_engine_path_is_distinct_from_fixed() -> None:
    from jasna.engine_paths import get_onnx_tensorrt_engine_path

    onnx = Path("model_weights/rfdetr-v6.onnx")
    fixed = get_onnx_tensorrt_engine_path(onnx, gpu="sm89", batch_size=4, fp16=True)
    dyn = get_onnx_tensorrt_engine_path(onnx, gpu="sm89", batch_size=4, fp16=True, dynamic_batch=True)
    assert ".bs4." in fixed.name
    assert ".bs1-4." in dyn.name
    assert fixed != dyn


def test_unet4x_engine_exists_plaintext(monkeypatch, tmp_path: Path) -> None:
    onnx_path = tmp_path / "unet-4x.onnx"
    onnx_path.write_bytes(b"onnx")
    monkeypatch.setattr("jasna.engine_paths.UNET4X_ONNX_PATH", onnx_path)
    assert _unet4x_engine_exists(fp16=True, gpu="sm89") is False

    from jasna.engine_paths import get_unet4x_engine_path
    engine = get_unet4x_engine_path(onnx_path, fp16=True, gpu="sm89")
    engine.parent.mkdir(parents=True, exist_ok=True)
    engine.write_text("x")
    assert _unet4x_engine_exists(fp16=True, gpu="sm89") is True


def test_unet4x_engine_exists_encrypted(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("jasna.protection.protected_model")
    onnx_path = tmp_path / "unet-4x.onnx"  # absent → encrypted branch
    monkeypatch.setattr("jasna.engine_paths.UNET4X_ONNX_PATH", onnx_path)
    enc_engine = tmp_path / "unet-4x.fp16.linux.engine.enc"
    monkeypatch.setattr("jasna.engine_paths.get_unet4x_encrypted_engine_path", lambda **_kw: enc_engine)
    monkeypatch.setattr(
        "jasna.protection.protected_model.decrypt_engine_bytes",
        lambda model_id, data: b"decrypted-engine",
    )

    assert _unet4x_engine_exists(fp16=True, gpu="sm89") is False
    enc_engine.write_text("x")
    assert _unet4x_engine_exists(fp16=True, gpu="sm89") is True


def test_a_stale_encrypted_unet4x_engine_counts_as_missing(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("jasna.protection.protected_model")
    from jasna.protection import ProtectionError

    def stale(model_id, data):
        raise ProtectionError("protection core op failed (rc=-8)")

    enc_engine = tmp_path / "unet-4x.fp16.linux.engine.enc"
    enc_engine.write_text("x")
    monkeypatch.setattr("jasna.engine_paths.UNET4X_ONNX_PATH", tmp_path / "unet-4x.onnx")
    monkeypatch.setattr("jasna.engine_paths.get_unet4x_encrypted_engine_path", lambda **_kw: enc_engine)
    monkeypatch.setattr("jasna.protection.protected_model.decrypt_engine_bytes", stale)
    assert _unet4x_engine_exists(fp16=True, gpu="sm89") is False


@pytest.fixture
def unet4x_licensed_in_this_process_only(monkeypatch, tmp_path: Path) -> Path:
    """An encrypted UNet 4x whose license opens it in this process, while a compiler subprocess's own check finds
    every device slot taken (online activation, #762). Returns the encrypted engine path."""
    pytest.importorskip("jasna.protection.protected_model")
    import jasna.trt as trt
    from jasna.protection import license_store, protected_model
    from jasna.protection.lease import LeaseError

    engine_path = tmp_path / "unet-4x.fp16.win.engine.enc"
    for module in ("jasna.engine_paths", "jasna.restorer.unet4x_secondary_restorer"):
        monkeypatch.setattr(f"{module}.UNET4X_ONNX_PATH", tmp_path / "unet-4x.onnx")
        monkeypatch.setattr(f"{module}.get_unet4x_encrypted_engine_path", lambda **_kw: engine_path)
    monkeypatch.setattr(license_store, "is_licensed", lambda: True)
    in_subprocess = []

    def licensed(operation):
        def checked(model_id, data):
            if in_subprocess:
                raise LeaseError("devices_full")
            return operation(data)
        return checked

    monkeypatch.setattr(protected_model, "decrypt_model_bytes", licensed(lambda path: b"onnx"))
    monkeypatch.setattr(protected_model, "encrypt_engine_bytes", licensed(lambda engine: b"sealed " + engine))
    monkeypatch.setattr(protected_model, "decrypt_engine_bytes", licensed(lambda sealed: sealed.removeprefix(b"sealed ")))
    monkeypatch.setattr(trt, "build_engine_bytes", lambda onnx, device, **kwargs: b"engine of " + onnx)
    monkeypatch.setattr("jasna._frozen.patch_frozen_torch", lambda: None)

    started_process = subprocess.Popen

    def compiler_subprocess(command, **kwargs):
        if command[1:3] != ["-m", "jasna.engine_compiler"]:
            return started_process(command, **kwargs)  # imports such as Triton's probe their tools
        in_subprocess.append(True)
        try:
            with warnings.catch_warnings():
                compile_missing_engines(EngineCompilationRequest.from_json(command[-1]))
            returncode = 0
        except LeaseError:
            returncode = 1
        finally:
            in_subprocess.clear()
            logging.disable(logging.NOTSET)
        return _mock_proc([], returncode)

    monkeypatch.setattr("jasna.engine_compiler.subprocess.Popen", compiler_subprocess)
    return engine_path


def test_unet4x_compiles_without_a_second_license_check(unet4x_licensed_in_this_process_only: Path) -> None:
    from jasna.protection import protected_model

    ensure_engines_compiled(EngineCompilationRequest(device="cuda:0", fp16=True, unet4x=True))

    sealed = unet4x_licensed_in_this_process_only.read_bytes()
    assert protected_model.decrypt_engine_bytes("unet-4x", sealed) == b"engine of onnx"


def test_compiling_other_engines_keeps_the_unet4x_license_check_here(
    unet4x_licensed_in_this_process_only: Path, monkeypatch,
) -> None:
    unet4x_licensed_in_this_process_only.write_bytes(b"sealed engine of onnx")
    compiled = []
    monkeypatch.setattr("jasna.engine_compiler.all_basicvsrpp_sub_engines_exist", lambda *_args: bool(compiled))
    monkeypatch.setattr(
        "jasna.restorer.basicvsrpp_sub_engines.compile_basicvsrpp_engines", lambda *args: compiled.append(args),
    )

    result = ensure_engines_compiled(EngineCompilationRequest(
        device="cuda:0", fp16=True, basicvsrpp=True, basicvsrpp_model_path="model.pth", unet4x=True,
    ))

    assert result.use_basicvsrpp_tensorrt is True


def test_an_offline_license_check_keeps_the_encrypted_unet4x_engine(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("jasna.protection.protected_model")
    from jasna.protection.lease import LeaseError
    from jasna.restorer import unet4x_secondary_restorer

    def offline(model_id, data):
        raise LeaseError("offline")

    enc_engine = tmp_path / "unet-4x.fp16.linux.engine.enc"
    enc_engine.write_text("x")
    monkeypatch.setattr("jasna.engine_paths.UNET4X_ONNX_PATH", tmp_path / "unet-4x.onnx")
    monkeypatch.setattr("jasna.engine_paths.get_unet4x_encrypted_engine_path", lambda **_kw: enc_engine)
    monkeypatch.setattr(unet4x_secondary_restorer, "UNET4X_ONNX_PATH", tmp_path / "unet-4x.onnx")
    monkeypatch.setattr(unet4x_secondary_restorer, "get_unet4x_encrypted_engine_path", lambda **_kw: enc_engine)
    monkeypatch.setattr("jasna.protection.protected_model.decrypt_engine_bytes", offline)
    with pytest.raises(LeaseError):
        _unet4x_engine_exists(fp16=True, gpu="sm89")
    with pytest.raises(LeaseError):
        unet4x_secondary_restorer.compile_unet4x_engine("cpu")
    assert enc_engine.exists()


@pytest.mark.parametrize("copied_activation", [False, True], ids=["never-activated", "copied-from-another-pc"])
def test_an_unlicensed_unet4x_stops_before_compiling_and_says_what_to_do(monkeypatch, tmp_path: Path, copied_activation):
    pytest.importorskip("jasna.protection.license_store")
    from jasna.license_api import LicenseCheckStopped
    from jasna.protection import license_store, offline

    monkeypatch.setattr("jasna.engine_paths.UNET4X_ONNX_PATH", tmp_path / "unet-4x.onnx")
    monkeypatch.setattr("jasna.engine_paths.get_unet4x_encrypted_engine_path", lambda **_kw: tmp_path / "missing.enc")
    monkeypatch.setattr(license_store, "is_licensed", lambda: False)
    monkeypatch.setattr(offline, "saved_grant", lambda: ("JT1-" + "a" * 64, b"", {}) if copied_activation else None)
    monkeypatch.setattr("jasna.engine_compiler._run_compiler_subprocess", lambda *args: pytest.fail("compiled"))

    with pytest.raises((LicenseCheckStopped, RuntimeError)) as refused:
        ensure_engines_compiled(EngineCompilationRequest(device="cuda:0", fp16=True, unet4x=True))
    assert isinstance(refused.value, LicenseCheckStopped) is copied_activation
    assert getattr(refused.value, "code", None) == ("offline_check" if copied_activation else None)
