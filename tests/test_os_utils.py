# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import io
import os
import subprocess
import sys
import types
from pathlib import Path, PurePosixPath

import pytest

from jasna import os_utils

pytestmark = pytest.mark.usefixtures("nvidia_vendor")


@pytest.fixture(autouse=True)
def _program_path_not_remembered_between_tests():
    os_utils._running_windows_program.cache_clear()
    yield
    os_utils._running_windows_program.cache_clear()


def test_frozen_linux_application_executable_ignores_the_python_placeholder(monkeypatch) -> None:
    monkeypatch.setattr(os_utils, "is_frozen", lambda: True)
    monkeypatch.setattr(os_utils.sys, "platform", "linux")
    monkeypatch.setattr(os_utils.sys, "executable", "/moved/app/python")
    monkeypatch.setattr(os_utils.os, "readlink", lambda path: "/moved/app/jasna.bin")

    assert os_utils.get_application_executable() == "/moved/app/jasna.bin"


@pytest.mark.parametrize("platform,frozen", [("linux", False), ("win32", False), ("darwin", True)])
def test_other_application_executables_keep_sys_executable(monkeypatch, platform, frozen) -> None:
    monkeypatch.setattr(os_utils, "is_frozen", lambda: frozen)
    monkeypatch.setattr(os_utils.sys, "platform", platform)
    monkeypatch.setattr(os_utils.sys, "executable", "/application/python")

    assert os_utils.get_application_executable() == "/application/python"


@pytest.mark.parametrize("path", ["C:/relocated/app/jasna.exe", "C:/" + "folder/" * 100 + "jasna.exe"])
def test_frozen_windows_application_executable_uses_complete_running_module_path(monkeypatch, path) -> None:
    import ctypes

    def module_path(module, buffer, size):
        buffer.value = path[:size - 1]
        return len(path) if len(path) < size else size
    monkeypatch.setattr(ctypes, "WinDLL", lambda name, **kwargs: types.SimpleNamespace(GetModuleFileNameW=module_path), raising=False)
    monkeypatch.setattr(os_utils, "is_frozen", lambda: True)
    monkeypatch.setattr(os_utils.sys, "platform", "win32")
    monkeypatch.setattr(os_utils.sys, "executable", "C:/relocated/app/python.exe")

    assert os_utils.get_application_executable() == path


def test_frozen_windows_application_executable_loads_the_system_library_once(monkeypatch) -> None:
    import ctypes

    loaded = []

    def module_path(module, buffer, size):
        buffer.value = "C:/app/jasna.exe"
        return len(buffer.value)

    def load(name, **kwargs):
        loaded.append(name)
        return types.SimpleNamespace(GetModuleFileNameW=module_path)
    monkeypatch.setattr(ctypes, "WinDLL", load, raising=False)
    monkeypatch.setattr(os_utils, "is_frozen", lambda: True)
    monkeypatch.setattr(os_utils.sys, "platform", "win32")

    assert [os_utils.get_application_executable() for _ in range(3)] == ["C:/app/jasna.exe"] * 3
    assert loaded == ["kernel32"]


def test_frozen_windows_application_executable_reports_module_lookup_failure(monkeypatch) -> None:
    import ctypes

    def module_path(module, buffer, size):
        return 0
    monkeypatch.setattr(ctypes, "WinDLL", lambda name, **kwargs: types.SimpleNamespace(GetModuleFileNameW=module_path), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(ctypes, "WinError", lambda error: OSError(error, "module path unavailable"), raising=False)
    monkeypatch.setattr(os_utils, "is_frozen", lambda: True)
    monkeypatch.setattr(os_utils.sys, "platform", "win32")
    monkeypatch.setattr(os_utils.sys, "executable", "C:/relocated/app/python.exe")

    with pytest.raises(OSError, match="module path unavailable") as failure:
        os_utils.get_application_executable()
    assert failure.value.errno == 5


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native module path API")
def test_frozen_windows_application_executable_ignores_placeholder_using_native_api(monkeypatch) -> None:
    expected = sys.executable
    monkeypatch.setattr(os_utils, "is_frozen", lambda: True)
    monkeypatch.setattr(os_utils.sys, "executable", "C:/relocated/app/python.exe")

    assert os_utils.get_application_executable().casefold() == expected.casefold()


class _FakeKernel32:
    def __init__(self) -> None:
        self.free = 0

    def FreeConsole(self) -> None:
        self.free += 1

    def SetStdHandle(self, which, handle) -> int:
        return 1


def _fake_windll(monkeypatch) -> _FakeKernel32:
    """Replace ctypes.windll so _redirect_std_streams_to_null's SetStdHandle/FreeConsole
    calls hit a recorder, never the live test process's real OS std handles."""
    import ctypes

    kernel32 = _FakeKernel32()
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=kernel32), raising=False)
    return kernel32


def test_redirect_std_streams_to_null_discards_writes(monkeypatch) -> None:
    # After FreeConsole the console handles are invalid; writes to the real streams raise
    # WinError 6. The redirect must make stray print()/writes no-ops, not crash.
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    monkeypatch.setattr(sys, "stdin", sys.stdin)
    _fake_windll(monkeypatch)

    os_utils._redirect_std_streams_to_null()

    print("discarded")            # must not raise
    sys.stderr.write("discarded")  # must not raise
    assert sys.stdin.read() == ""


@pytest.mark.parametrize(("platform", "frozen", "frees"), [("linux", True, 0), ("win32", False, 0), ("win32", True, 1)])
def test_drop_console_window_detaches_only_a_frozen_windows_app(monkeypatch, platform, frozen, frees) -> None:
    # In dev the console is the developer's terminal and must stay attached.
    monkeypatch.setattr(os_utils.sys, "platform", platform, raising=False)
    monkeypatch.setattr(os_utils, "is_frozen", lambda: frozen)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    monkeypatch.setattr(sys, "stdin", sys.stdin)
    kernel32 = _fake_windll(monkeypatch)

    os_utils.drop_console_window()

    assert kernel32.free == frees


def test_freeconsole_dangling_std_handles_break_subprocess_until_redirect(tmp_path) -> None:
    if sys.platform != "win32":
        pytest.skip("FreeConsole and the dangling-std-handle bug are Windows-only")

    import subprocess

    result_path = tmp_path / "result.txt"
    child = tmp_path / "child.py"
    child.write_text(
        "import ctypes, subprocess, sys\n"
        "from jasna.os_utils import _redirect_std_streams_to_null\n"
        "k = ctypes.windll.kernel32\n"
        "def popen_ok():\n"
        "    try:\n"
        "        p = subprocess.Popen([sys.executable, '-c', 'pass'],\n"
        "                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)\n"
        "        p.communicate()\n"
        "        return True\n"
        "    except OSError:\n"
        "        return False\n"
        "k.FreeConsole(); k.AllocConsole(); k.FreeConsole()\n"  # OS std handles now dangle
        "before = popen_ok()\n"
        "_redirect_std_streams_to_null()\n"
        f"after = popen_ok()\n"
        f"open(r'{result_path}', 'w').write(f'{{before}},{{after}}')\n"
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, str(child)], check=True, env=env)

    before, after = result_path.read_text().split(",")
    assert before == "False"  # bug reproduces: dangling stdin handle breaks Popen(stdin=None)
    assert after == "True"     # fix: NUL OS std handles let the child duplicate them


@pytest.mark.parametrize(
    ("library_path", "expected"),
    [
        ("/opt/jasna/nvvfx/libs:/usr/local/cuda/lib64", "/usr/local/cuda/lib64"),
        ("/home/me/lib:/opt/jasna-other/lib", "/home/me/lib:/opt/jasna-other/lib"),
        # OpenCV's loader adds an unnormalized path and a trailing empty entry.
        ("/opt/jasna/cv2/../../lib64:/opt/jasna/nvvfx/libs:", None),
        (None, None),
    ],
)
def test_library_path_keeps_only_folders_outside_the_app(library_path, expected) -> None:
    environment = {"HOME": "/home/me"}
    if library_path is not None:
        environment["LD_LIBRARY_PATH"] = library_path

    child = os_utils.without_app_library_path(environment, PurePosixPath("/opt/jasna"))

    assert child.get("LD_LIBRARY_PATH") == expected
    assert child["HOME"] == "/home/me"


@pytest.mark.parametrize(
    ("environment", "child_visible"),
    [
        ({}, None),
        ({"CUDA_VISIBLE_DEVICES": "GPU-4090", "JASNA_CUDA_LIMITED_TO": "GPU-4090"}, None),
        ({"CUDA_VISIBLE_DEVICES": "1"}, "1"),
        # The user's "0,1" that Jasna narrowed to its second GPU is not kept anywhere, so the child sees every GPU.
        ({"CUDA_VISIBLE_DEVICES": "1", "JASNA_CUDA_LIMITED_TO": "1"}, None),
    ],
    ids=["neither", "jasna-limit", "user-value", "jasna-limit-inside-user-value"],
)
def test_a_started_program_gets_no_gpu_limit_jasna_set_itself(environment, child_visible) -> None:
    child = os_utils.without_jasna_gpu_limit({"HOME": "/home/me", **environment})

    assert child.get("CUDA_VISIBLE_DEVICES") == child_visible
    assert "JASNA_CUDA_LIMITED_TO" not in child
    assert child["HOME"] == "/home/me"


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_jasna_started_again_after_an_update_picks_its_gpu_itself(monkeypatch, platform) -> None:
    monkeypatch.setattr(os_utils.sys, "platform", platform)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-4090")
    monkeypatch.setenv("JASNA_CUDA_LIMITED_TO", "GPU-4090")

    environment = os_utils.host_program_environment()

    assert "CUDA_VISIBLE_DEVICES" not in environment and "JASNA_CUDA_LIMITED_TO" not in environment


def test_frozen_linux_host_programs_lose_the_bundle_library_folders(monkeypatch) -> None:
    monkeypatch.setattr(os_utils, "is_frozen", lambda: True)
    monkeypatch.setattr(os_utils.sys, "platform", "linux")
    monkeypatch.setattr(os_utils, "get_application_executable", lambda: "/opt/jasna/jasna")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/jasna/nvvfx/libs:/usr/local/cuda/lib64")

    assert os_utils.host_program_environment()["LD_LIBRARY_PATH"] == "/usr/local/cuda/lib64"


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_host_programs_inherit_the_environment_without_the_main_process_marker(monkeypatch, platform) -> None:
    monkeypatch.setattr(os_utils.sys, "platform", platform)
    monkeypatch.setenv("JASNA_MAIN_PID", "12345")
    monkeypatch.setenv("JASNA_TEST_SETTING", "kept")

    environment = os_utils.host_program_environment()

    assert "JASNA_MAIN_PID" not in environment
    assert environment["JASNA_TEST_SETTING"] == "kept"


@pytest.mark.parametrize("platform", ["linux", "win32"])
@pytest.mark.parametrize("frozen", [True, False])
def test_only_a_release_hides_its_tcl_folders_from_host_programs(monkeypatch, platform, frozen) -> None:
    monkeypatch.setattr(os_utils, "is_frozen", lambda: frozen)
    monkeypatch.setattr(os_utils.sys, "platform", platform)
    monkeypatch.setattr(os_utils, "get_application_executable", lambda: "/opt/jasna/jasna")
    for name in ("TCL_LIBRARY", "TK_LIBRARY", "TCLLIBPATH"):
        monkeypatch.setenv(name, "/opt/jasna/tcl")

    environment = os_utils.host_program_environment()

    assert [name in environment for name in ("TCL_LIBRARY", "TK_LIBRARY", "TCLLIBPATH")] == [not frozen] * 3


def test_subprocess_window_options_are_empty_off_windows(monkeypatch) -> None:
    monkeypatch.setattr(os_utils.os, "name", "posix", raising=False)

    assert os_utils.subprocess_no_window_kwargs() == {}
    assert os_utils.get_subprocess_startup_info() is None


def test_subprocess_window_options_hide_the_window_on_windows(monkeypatch) -> None:
    class _StartupInfo:
        def __init__(self) -> None:
            self.dwFlags = 0

    monkeypatch.setattr(os_utils.os, "name", "nt", raising=False)
    monkeypatch.setattr(os_utils.subprocess, "STARTUPINFO", _StartupInfo, raising=False)
    monkeypatch.setattr(os_utils.subprocess, "STARTF_USESHOWWINDOW", 1 << 0, raising=False)
    monkeypatch.setattr(os_utils.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)

    kwargs = os_utils.subprocess_no_window_kwargs()

    assert kwargs["creationflags"] == 0x08000000
    assert kwargs["startupinfo"].dwFlags & (1 << 0)
    assert os_utils.get_subprocess_startup_info().dwFlags & (1 << 0)


@pytest.mark.parametrize("system_ffmpeg", [None, "/usr/bin/ffmpeg"])
def test_frozen_app_uses_its_bundled_executable_even_with_one_on_path(monkeypatch, tmp_path, system_ffmpeg) -> None:
    # A frozen release ships its own ffmpeg; a wrong-version system copy must not win.
    monkeypatch.setattr(os_utils.sys, "frozen", True, raising=False)
    monkeypatch.setattr(os_utils, "get_application_executable", lambda: str(tmp_path / "jasna"))
    monkeypatch.setattr(os_utils.shutil, "which", lambda exe: system_ffmpeg)
    monkeypatch.setattr(os_utils, "_bundled_exe_filename", lambda name: name)
    ffmpeg = tmp_path / "tools" / "ffmpeg"
    ffmpeg.parent.mkdir(parents=True)
    ffmpeg.write_bytes(b"")

    assert os_utils.find_executable("ffmpeg") == str(ffmpeg)


@pytest.mark.parametrize(
    ("on_path", "fallback_exists", "found"),
    [(False, True, "fallback"), (False, False, None), (True, True, "from-path")],
    ids=["common-location", "missing", "path-first"],
)
def test_find_executable_falls_back_to_common_locations(monkeypatch, tmp_path, on_path, fallback_exists, found) -> None:
    (tmp_path / "from-path").write_text("")
    if fallback_exists:
        (tmp_path / "fallback").write_text("")
    monkeypatch.setattr(os_utils.shutil, "which", lambda name: str(tmp_path / "from-path") if on_path else None)
    monkeypatch.setitem(os_utils._COMMON_EXECUTABLE_LOCATIONS, "nvidia-smi", (str(tmp_path / "fallback"),))

    assert os_utils.find_executable("nvidia-smi") == (str(tmp_path / found) if found else None)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows module lookup")
def test_windows_module_loaded_reports_modules_of_this_process() -> None:
    assert os_utils.windows_module_loaded("kernel32.dll") is True
    assert os_utils.windows_module_loaded("jasna-not-a-loaded-module.dll") is False


def test_windows_module_loaded_is_false_off_windows(monkeypatch) -> None:
    monkeypatch.setattr(os_utils.sys, "platform", "linux")

    assert os_utils.windows_module_loaded("kernel32.dll") is False


@pytest.mark.parametrize("platform,library", [("linux", "libamfrt64.so.1"), ("win32", "amfrt64.dll")])
def test_amf_runtime_check_loads_the_platform_library(monkeypatch, platform, library) -> None:
    import ctypes

    loaded = []
    monkeypatch.setattr(os_utils.sys, "platform", platform)
    monkeypatch.setattr(ctypes, "CDLL", loaded.append)

    assert os_utils.check_amd_amf_runtime() == (True, library)
    assert loaded == [library]


@pytest.mark.parametrize('error', [OSError, ImportError])
def test_amf_runtime_check_reports_the_load_error(monkeypatch, error) -> None:
    import ctypes

    def missing(name):
        raise error(f"{name}: cannot open shared object file")

    monkeypatch.setattr(os_utils.sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", missing)

    assert os_utils.check_amd_amf_runtime() == (False, "libamfrt64.so.1: cannot open shared object file")


def test_exit_without_joining_threads_runs_atexit_handlers_and_skips_stuck_threads(tmp_path) -> None:
    marker = tmp_path / "released"
    script = (
        "import atexit, threading, pathlib\n"
        "from jasna import os_utils\n"
        "threading.Thread(target=threading.Event().wait).start()\n"
        f"atexit.register(pathlib.Path({str(marker)!r}).write_text, 'released')\n"
        "os_utils.exit_without_joining_threads()\n"
    )

    result = subprocess.run([sys.executable, "-c", script], timeout=60)

    assert result.returncode == 0
    assert marker.read_text() == "released"


def test_escaped_output_keeps_the_code_page_and_escapes_what_it_cannot_encode() -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", newline="\n")

    os_utils.escape_unencodable_output(stream)
    print("Running post-export command for café ż.mp4", file=stream)
    stream.flush()

    assert raw.getvalue() == b"Running post-export command for caf\xe9 \\u017c.mp4\n"


def test_tvai_setup_problems_name_each_missing_folder_and_ffmpeg(tmp_path, monkeypatch):
    from jasna.os_utils import tvai_setup_problems

    monkeypatch.delenv("TVAI_MODEL_DATA_DIR", raising=False)
    monkeypatch.setenv("TVAI_MODEL_DIR", str(tmp_path / "models"))
    ffmpeg = tmp_path / "ffmpeg.exe"

    assert [(problem.key, problem.path) for problem in tvai_setup_problems(str(ffmpeg))] == [
        ("data_dir_not_set", ""),
        ("model_dir_missing", str(tmp_path / "models")),
        ("ffmpeg_not_found", str(ffmpeg)),
    ]
    (tmp_path / "models").mkdir()
    ffmpeg.touch()
    monkeypatch.setenv("TVAI_MODEL_DATA_DIR", str(tmp_path))
    assert tvai_setup_problems(str(ffmpeg)) == []


def _closed_stdin(prompt):
    raise EOFError


@pytest.mark.parametrize(
    ("isatty", "answer", "expected"),
    [
        (True, lambda prompt: " Yes ", True),
        (True, lambda prompt: "", False),
        (False, lambda prompt: "y", None),
        (True, _closed_stdin, None),
    ],
    ids=["yes", "default-no", "no-terminal", "nul-stdin"],
)
def test_confirm_in_terminal(monkeypatch, isatty, answer, expected):
    monkeypatch.setattr(os_utils.sys.stdin, "isatty", lambda: isatty)
    monkeypatch.setattr("builtins.input", answer)
    assert os_utils.confirm_in_terminal("Continue? [y/N]: ") is expected


def test_scratch_folder_is_removed_after_its_body_and_when_the_body_raises(tmp_path):
    with os_utils.scratch_folder(tmp_path, ".ltx-") as folder:
        (folder / "latents.npy").write_bytes(b"x")
        assert folder.parent == tmp_path and folder.name.startswith(".ltx-")
    with pytest.raises(RuntimeError, match="crashed"):
        with os_utils.scratch_folder(tmp_path, ".ltx-"):
            raise RuntimeError("crashed")

    assert list(tmp_path.iterdir()) == []


def test_scratch_folder_removes_leftovers_with_its_prefix_only(tmp_path):
    (tmp_path / ".ltx-crashed").mkdir()
    (tmp_path / ".ltx-crashed" / "plans.npz").write_bytes(b"x")
    (tmp_path / ".jasna-seeds-other").mkdir()
    (tmp_path / "video.ltx-notes.txt").write_text("keep")

    folder = os_utils.make_scratch_folder(tmp_path, ".ltx-")

    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        [folder.name, ".jasna-seeds-other", "video.ltx-notes.txt"]
    )


def test_a_leftover_that_cannot_be_removed_logs_a_warning_and_a_folder_is_still_made(monkeypatch, tmp_path, caplog):
    (tmp_path / ".ltx-locked").mkdir()

    def locked(path):
        raise PermissionError(f"in use: {path}")

    monkeypatch.setattr(os_utils.shutil, "rmtree", locked)

    folder = os_utils.make_scratch_folder(tmp_path, ".ltx-")

    assert folder.is_dir() and (tmp_path / ".ltx-locked").is_dir()
    assert any(record.levelname == "WARNING" and ".ltx-locked" in record.getMessage() for record in caplog.records)


def _dacl_is_protected(path: Path) -> bool:
    import ctypes
    from ctypes import wintypes

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPCWSTR, ctypes.c_int, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
    ]
    advapi32.GetNamedSecurityInfoW.restype = wintypes.DWORD
    advapi32.GetSecurityDescriptorControl.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(wintypes.WORD), ctypes.POINTER(wintypes.DWORD),
    ]
    file_object, dacl_information, dacl_protected = 1, 4, 0x1000
    descriptor = ctypes.c_void_p()
    assert advapi32.GetNamedSecurityInfoW(
        str(path), file_object, dacl_information, None, None, None, None, ctypes.byref(descriptor)
    ) == 0
    control, revision = wintypes.WORD(), wintypes.DWORD()
    try:
        assert advapi32.GetSecurityDescriptorControl(descriptor, ctypes.byref(control), ctypes.byref(revision))
    finally:
        ctypes.windll.kernel32.LocalFree(descriptor)
    return bool(control.value & dacl_protected)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows folder permissions")
def test_scratch_folder_inherits_the_parent_permissions_on_windows(tmp_path):
    with os_utils.scratch_folder(tmp_path, ".ltx-") as folder:
        assert not _dacl_is_protected(folder)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX folder modes")
def test_scratch_folder_has_the_default_folder_mode(tmp_path):
    (tmp_path / "plain").mkdir()
    with os_utils.scratch_folder(tmp_path, ".ltx-") as folder:
        assert folder.stat().st_mode == (tmp_path / "plain").stat().st_mode


@pytest.mark.parametrize(("platform", "busy_renames", "committed"), [("win32", 3, True), ("linux", 1, False)])
def test_commit_file_waits_for_another_program_only_on_windows(monkeypatch, tmp_path, platform, busy_renames, committed):
    partial, target = tmp_path / "latent.pt.part", tmp_path / "latent.pt"
    partial.write_bytes(b"new")
    real_replace = Path.replace
    busy = iter(range(busy_renames))

    def replace_while_busy(self, destination):
        if next(busy, None) is not None:
            raise PermissionError(13, "The file is being used by another process")
        return real_replace(self, destination)

    monkeypatch.setattr(os_utils.sys, "platform", platform)
    monkeypatch.setattr(os_utils.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(Path, "replace", replace_while_busy)
    if committed:
        os_utils.commit_file(partial, target)
        assert target.read_bytes() == b"new"
    else:
        with pytest.raises(PermissionError):
            os_utils.commit_file(partial, target)
        assert not target.exists()


def _windows_slows_this_process_without_focus(slowed: bool | None = None) -> tuple[bool, bool]:
    """(the process decided it, it is slowed) as Windows reports it; ``slowed`` sets it first."""
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control_mask", wintypes.ULONG), ("state_mask", wintypes.ULONG)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    for function in (kernel32.GetProcessInformation, kernel32.SetProcessInformation):
        function.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = PowerThrottling(1, 0x1, int(bool(slowed)))
    if slowed is not None and not kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())
    state = PowerThrottling(1, 0, 0)
    if not kernel32.GetProcessInformation(kernel32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())
    return bool(state.control_mask & 0x1), bool(state.state_mask & 0x1)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows slows processes without focus")
def test_a_process_windows_would_slow_without_focus_keeps_full_speed() -> None:
    assert _windows_slows_this_process_without_focus(slowed=True) == (True, True)

    assert os_utils.keep_full_speed_without_focus() is True

    assert _windows_slows_this_process_without_focus() == (True, False)


def _system_requests_of_this_program() -> int:
    """How many "keep the system awake" requests ``powercfg /requests`` lists for this program."""
    import psutil

    listing = subprocess.run(["powercfg", "/requests"], capture_output=True, text=True)
    if listing.returncode != 0:
        pytest.skip("powercfg /requests needs an administrator")
    program = os.path.splitdrive(psutil.Process().exe())[1].lower()
    section = listing.stdout.split("SYSTEM:", 1)[1].split("\n\n", 1)[0]
    return sum(line.lower().endswith(program) for line in section.splitlines() if line.startswith("[PROCESS]"))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows power requests")
def test_windows_stays_awake_only_while_kept_awake() -> None:
    before = _system_requests_of_this_program()

    with os_utils.keep_system_awake():
        assert _system_requests_of_this_program() == before + 1

    assert _system_requests_of_this_program() == before


def test_there_is_no_speed_to_keep_outside_windows(monkeypatch) -> None:
    monkeypatch.setattr(os_utils.sys, "platform", "linux")

    assert os_utils.keep_full_speed_without_focus() is False


def test_linux_memory_obeys_tightest_ancestor_and_allows_file_cache(tmp_path):
    parent = tmp_path / "jobs"
    worker = parent / "worker"
    worker.mkdir(parents=True)
    (parent / "memory.max").write_text("1000")
    (parent / "memory.current").write_text("900")
    (parent / "memory.stat").write_text("anon 650\ninactive_file 120\n")
    (worker / "memory.max").write_text("max")
    assert os_utils.linux_available_memory(2000, tmp_path, "0::/jobs/worker") == 220
    assert os_utils.linux_available_memory(70, tmp_path, "0::/jobs/worker") == 70
    (worker / "memory.max").write_text("180")
    (worker / "memory.current").write_text("200")
    assert os_utils.linux_available_memory(2000, tmp_path, "0::/jobs/worker") == 0


def test_linux_memory_checks_the_container_root_and_handles_missing_controllers(tmp_path):
    assert os_utils.linux_available_memory(80, tmp_path, "0::/") == 80
    (tmp_path / "memory.max").write_text("120")
    (tmp_path / "memory.current").write_text("90")
    assert os_utils.linux_available_memory(80, tmp_path, "0::/") == 30


def test_linux_memory_uses_v1_limit_on_a_hybrid_container_host(tmp_path):
    memory = tmp_path / "memory"
    memory.mkdir()
    membership = "8:memory:/docker/box\n0::/docker/box"
    (memory / "memory.limit_in_bytes").write_text("1000")
    (memory / "memory.usage_in_bytes").write_text("800")
    (memory / "memory.stat").write_text("inactive_file 10\ntotal_inactive_file 50\n")
    assert os_utils.linux_available_memory(2000, tmp_path, membership) == 250
    assert os_utils.linux_available_memory(90, tmp_path, membership) == 90
