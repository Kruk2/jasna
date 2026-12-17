# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import atexit
import functools
import logging
import os
import secrets
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import NamedTuple, TypeVar

from jasna._frozen import is_frozen

logger = logging.getLogger(__name__)
T = TypeVar("T")

# A100, H100, B200. TensorRT builds engines only with its builder resource for the GPU's own SM,
# and releases may leave these out.
DATACENTER_NVIDIA_COMPUTE = frozenset({(8, 0), (9, 0), (10, 0)})


def get_application_executable() -> str:
    """Return the running application for subprocess launches."""
    if sys.platform == "linux" and is_frozen():
        # Without Nuitka's multiprocessing plugin, sys.executable names a
        # CPython placeholder in the distribution rather than the compiled app.
        return os.readlink("/proc/self/exe")
    if sys.platform == "win32" and is_frozen():
        return _running_windows_program()
    return sys.executable


@functools.cache
def _running_windows_program() -> str:
    """Path of this process's .exe. Asked once: it cannot change, and every ask loaded kernel32 again."""
    import ctypes
    from ctypes import wintypes

    module_path = ctypes.WinDLL("kernel32", use_last_error=True).GetModuleFileNameW
    module_path.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    module_path.restype = wintypes.DWORD
    size = 260
    while True:
        buffer = ctypes.create_unicode_buffer(size)
        length = module_path(None, buffer, size)
        if not length:
            raise ctypes.WinError(ctypes.get_last_error())
        if length < size:
            return buffer.value
        size *= 2


def install_dir() -> Path:
    """The folder of the running application: in a release, its install folder."""
    return Path(get_application_executable()).parent


def _bundled_exe_filename(name: str) -> str:
    if os.name == "nt" and not name.lower().endswith(".exe"):
        return f"{name}.exe"
    return name


def _find_bundled_executable(name: str) -> Path | None:
    if not is_frozen():
        return None

    exe = _bundled_exe_filename(name)
    # Nuitka standalone has no _internal/ (a PyInstaller-ism); bundled tools sit at the
    # dist root next to the binary, alongside model_weights/ and assets/.
    base = install_dir()

    if name in {"ffmpeg", "ffprobe"}:
        p = base / "tools" / exe
        return p if p.is_file() else None

    return None


_COMMON_EXECUTABLE_LOCATIONS: dict[str, tuple[str, ...]] = {
    "nvidia-smi": (
        # Windows
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        # Linux / WSL
        "/usr/bin/nvidia-smi",
        "/usr/local/bin/nvidia-smi",
        "/usr/local/nvidia/bin/nvidia-smi",
        "/usr/lib/wsl/lib/nvidia-smi",
    ),
}


def _find_in_common_locations(name: str) -> str | None:
    for candidate in _COMMON_EXECUTABLE_LOCATIONS.get(name, ()):
        if os.path.isfile(candidate):
            return candidate
    return None


def find_executable(name: str) -> str | None:
    bundled = _find_bundled_executable(name)
    if bundled is not None:
        return str(bundled)
    found = shutil.which(name)
    if found is not None:
        return found
    return _find_in_common_locations(name)


def resolve_executable(name: str) -> str:
    found = find_executable(name)
    return found if found is not None else name



def get_subprocess_startup_info():
    if os.name != "nt":
        return None
    startup_info = subprocess.STARTUPINFO()
    startup_info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    return startup_info


STD_INPUT_HANDLE = -10
STD_OUTPUT_HANDLE = -11
STD_ERROR_HANDLE = -12


def _redirect_std_streams_to_null() -> None:
    """Point sys.stdout/stderr/stdin AND the process's OS-level standard handles at NUL.

    After FreeConsole the inherited console handles are dead, and two things break.
    First, a stray `print()` or a logging StreamHandler writing to the real stream raises
    `OSError: [WinError 6] The handle is invalid` — repointing sys.* at NUL discards those
    writes. Second — and this is what randomly fails the system check and later crashes
    ffprobe — `subprocess.Popen` calls `GetStdHandle()` for every stream the
    caller left as None (our tools run with stdout/stderr=PIPE but stdin unset), then
    `DuplicateHandle`s that dangling handle and dies with `[WinError 6]`/`[WinError 50]`.
    Repointing the OS std handles at NUL gives each child a valid, inheritable handle to
    duplicate; fixing sys.* alone does not."""
    null_r = open(os.devnull, "r")
    null_w = open(os.devnull, "w")
    sys.stdin = null_r
    sys.stdout = null_w
    sys.stderr = null_w
    set_os_std_handle(STD_INPUT_HANDLE, null_r.fileno())
    set_os_std_handle(STD_OUTPUT_HANDLE, null_w.fileno())
    set_os_std_handle(STD_ERROR_HANDLE, null_w.fileno())


def set_os_std_handle(which: int, fd: int) -> None:
    """Point the Windows standard handle ``which`` (``STD_*_HANDLE``) at file descriptor ``fd``.
    Children started without that stream set, and native code, use this handle, not fd 0-2.
    Nothing to do elsewhere: there the file descriptors are the standard streams."""
    if os.name != "nt":
        return
    import ctypes
    import msvcrt

    ctypes.windll.kernel32.SetStdHandle(which, ctypes.c_void_p(msvcrt.get_osfhandle(fd)))


def drop_console_window() -> None:
    """Detach the console on a frozen GUI launch (Windows). The frozen binary is built
    console-subsystem (`--windows-console-mode=force`) so the CLI blocks cmd and stdout/stderr
    work; for a GUI/double-click launch we don't want that console window, so release it.
    No-op off Windows and in dev, where the console is the developer's own terminal."""
    if sys.platform != "win32" or not is_frozen():
        return
    import ctypes

    ctypes.windll.kernel32.FreeConsole()
    _redirect_std_streams_to_null()


def keep_full_speed_without_focus() -> bool:
    """Tell Windows to run this process at full speed also while none of its windows has the focus.
    Left alone, Windows slows such a process to save power (on a CPU with fast and slow cores it runs
    on the slow ones), and a restoration job is mostly a process nobody looks at. Each process sets
    it for itself; children do not inherit it. ``False`` where there is nothing to set."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control_mask", wintypes.ULONG), ("state_mask", wintypes.ULONG)]

    process_power_throttling = 4
    execution_speed = 0x1
    decided_here_never_slowed = PowerThrottling(version=1, control_mask=execution_speed, state_mask=0)
    kernel32 = ctypes.windll.kernel32
    return bool(
        kernel32.SetProcessInformation(
            wintypes.HANDLE(kernel32.GetCurrentProcess()),
            process_power_throttling,
            ctypes.byref(decided_here_never_slowed),
            ctypes.sizeof(decided_here_never_slowed),
        )
    )


@contextmanager
def keep_system_awake():
    """While inside, Windows does not put the PC to sleep for being idle (a running restoration
    looks idle to it: nobody touches the mouse or keyboard). A power request, not
    SetThreadExecutionState, because it belongs to the process, not to the thread that asked,
    and a GUI job runs across threads. It shows in ``powercfg /requests``. Sleep the user picks
    and shutdown still happen. Nothing to do outside Windows."""
    if sys.platform != "win32":
        yield
        return
    import ctypes
    from ctypes import wintypes

    class DetailedReason(ctypes.Structure):
        _fields_ = [("localized_reason_module", wintypes.HMODULE), ("localized_reason_id", wintypes.ULONG),
                    ("reason_string_count", wintypes.ULONG), ("reason_strings", ctypes.POINTER(wintypes.LPWSTR))]

    class Reason(ctypes.Union):
        _fields_ = [("detailed", DetailedReason), ("simple_reason_string", wintypes.LPWSTR)]

    class ReasonContext(ctypes.Structure):
        _fields_ = [("version", wintypes.ULONG), ("flags", wintypes.DWORD), ("reason", Reason)]

    context_version = 0
    simple_string = 0x1
    context = ReasonContext(context_version, simple_string)
    context.reason.simple_reason_string = "Jasna is restoring a video"

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.PowerCreateRequest.argtypes = [ctypes.POINTER(ReasonContext)]
    kernel32.PowerCreateRequest.restype = wintypes.HANDLE
    kernel32.PowerSetRequest.argtypes = [wintypes.HANDLE, ctypes.c_int]
    kernel32.PowerSetRequest.restype = wintypes.BOOL
    kernel32.PowerClearRequest.argtypes = [wintypes.HANDLE, ctypes.c_int]
    kernel32.PowerClearRequest.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    request = kernel32.PowerCreateRequest(ctypes.byref(context))
    if request == wintypes.HANDLE(-1).value:
        logger.warning("Windows may sleep during the job: no power request (%s)", ctypes.WinError(ctypes.get_last_error()))
        yield
        return
    system_required = 1
    held = kernel32.PowerSetRequest(request, system_required)
    if not held:
        logger.warning("Windows may sleep during the job: power request refused (%s)", ctypes.WinError(ctypes.get_last_error()))
    try:
        yield
    finally:
        if held:
            kernel32.PowerClearRequest(request, system_required)
        kernel32.CloseHandle(request)


def escape_unencodable_output(*streams) -> None:
    """Keep each stream's encoding but write characters it cannot encode as escapes. A Windows
    pipe uses the locale code page (e.g. cp1252), so printing a non-ASCII filename would crash."""
    for stream in streams:
        if stream is not None:
            stream.reconfigure(errors="backslashreplace")


def confirm_in_terminal(prompt: str) -> bool | None:
    """``True`` for a y/yes answer, ``None`` when there is no terminal to ask in (scheduled or
    scripted runs). Windows reports a NUL stdin as a terminal; reading it ends at once."""
    if not sys.stdin.isatty():
        return None
    try:
        answer = input(prompt)
    except EOFError:
        return None
    return answer.strip().lower() in ("y", "yes")


def exit_without_joining_threads() -> None:
    """End the process without waiting for non-daemon threads that CUDA/TensorRT may leave running, after the atexit
    handlers a normal exit runs (freeing the online license slot, stopping LTX workers, removing code caches)."""
    atexit._run_exitfuncs()
    os._exit(0)


def subprocess_no_window_kwargs() -> dict:
    """Popen/run kwargs that suppress a child's console window on Windows.

    The GUI drops its own console (FreeConsole), so a console-subsystem child like
    ffmpeg/ffprobe would otherwise pop its own cmd window. We capture their output
    via pipes, so they never need an inherited console. No-op (empty) off Windows."""
    if os.name != "nt":
        return {}
    return {
        "startupinfo": get_subprocess_startup_info(),
        "creationflags": subprocess.CREATE_NO_WINDOW,
    }


def without_app_library_path(environment: Mapping[str, str], app_dir: PurePosixPath) -> dict[str, str]:
    """``environment`` without the empty ``LD_LIBRARY_PATH`` entries and those written as paths
    inside ``app_dir``.

    Bundled packages add them when imported: NVIDIA VFX its library folder, OpenCV a folder next to
    the app plus an empty entry, which means the working directory, often the app folder. A system
    program started with them loads Jasna's copies, e.g. systemctl fails on the bundled libcrypto."""
    child = dict(environment)
    user_entries = [
        entry
        for entry in child.get("LD_LIBRARY_PATH", "").split(":")
        if entry and not PurePosixPath(entry).is_relative_to(app_dir)
    ]
    if user_entries:
        child["LD_LIBRARY_PATH"] = ":".join(user_entries)
    else:
        child.pop("LD_LIBRARY_PATH", None)
    return child


def without_jasna_gpu_limit(environment: Mapping[str, str]) -> dict[str, str]:
    """``environment`` without the GPU limit this Jasna set at its start (``nvidia_gpus.limit_cuda_to``, which marks
    it with ``LIMITED_TO_ENV``), so the program, or the Jasna an update starts again, picks its card itself. A
    ``CUDA_VISIBLE_DEVICES`` the user set stays. When Jasna narrowed the user's own list, that list is kept nowhere,
    so the program sees every GPU."""
    from jasna.nvidia_gpus import LIMITED_TO_ENV

    child = dict(environment)
    if child.pop(LIMITED_TO_ENV, None) is not None:
        child.pop("CUDA_VISIBLE_DEVICES", None)
    return child


def host_program_environment() -> dict[str, str]:
    """Environment for programs of the user's system that Jasna starts (shutdown, the user's own
    commands, the file manager, the update helper and the Jasna it starts again): without Jasna's
    main-process marker, which makes a Jasna started from it exit at once, without the GPU limit
    Jasna set itself, without the Tcl folders a release points at its own copy, which no other
    program may load and a release refuses to start with, and on Linux without the app's library
    folders."""
    own = {"JASNA_MAIN_PID", *(("TCL_LIBRARY", "TK_LIBRARY", "TCLLIBPATH") if is_frozen() else ())}
    environment = without_jasna_gpu_limit({name: value for name, value in os.environ.items() if name not in own})
    if sys.platform != "linux":
        return environment
    app_dir = PurePosixPath(install_dir()) if is_frozen() else PurePosixPath(sys.prefix)
    return without_app_library_path(environment, app_dir)


def windows_module_loaded(name: str) -> bool:
    if sys.platform != "win32":
        return False
    import ctypes

    get_module_handle = ctypes.WinDLL("kernel32", use_last_error=True).GetModuleHandleW
    get_module_handle.argtypes = [ctypes.c_wchar_p]
    get_module_handle.restype = ctypes.c_void_p
    return bool(get_module_handle(name))


def windows_powershell() -> str:
    return str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe")


def check_amd_amf_runtime() -> tuple[bool, str]:
    """AMD decode/encode needs AMD's AMF runtime: the Windows driver ships it, Linux needs AMD's AMF installer."""
    import ctypes

    library = "amfrt64.dll" if sys.platform == "win32" else "libamfrt64.so.1"
    try:
        ctypes.CDLL(library)
    except (OSError, ImportError) as e:
        return False, str(e)
    return True, library


class TvaiSetupProblem(NamedTuple):
    key: str
    """data_dir_not_set, data_dir_missing, model_dir_not_set, model_dir_missing or ffmpeg_not_found"""
    message: str
    path: str


def tvai_setup_problems(ffmpeg_path: str) -> list[TvaiSetupProblem]:
    """What stops Topaz Video from running: its model folder variables and its ffmpeg."""
    problems = []
    for variable, name in (("TVAI_MODEL_DATA_DIR", "data_dir"), ("TVAI_MODEL_DIR", "model_dir")):
        directory = os.environ.get(variable)
        if not directory:
            problems.append(TvaiSetupProblem(f"{name}_not_set", f"{variable} environment variable is not set", ""))
        elif not Path(directory).is_dir():
            problems.append(TvaiSetupProblem(f"{name}_missing", f"{variable} is not a directory: {directory}", directory))
    if not Path(ffmpeg_path).is_file():
        problems.append(TvaiSetupProblem("ffmpeg_not_found", f"TVAI ffmpeg not found: {ffmpeg_path}", ffmpeg_path))
    return problems


def linux_available_memory(available: int, root: Path, membership: str) -> int:
    """Bound host MemAvailable by each visible memory controller limit, allowing reclaimable file cache."""
    group = "/"
    limit_file, usage_file = "memory.max", "memory.current"
    for line in membership.splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3 or not fields[2].startswith("/"):
            continue
        hierarchy, controllers, path = fields
        if hierarchy == "0" and not controllers:
            group = path
        # A hybrid host can report a unified group but still enforce RAM limits through v1.
        if "memory" in controllers.split(","):
            root = root / "memory"
            group = path
            limit_file, usage_file = "memory.limit_in_bytes", "memory.usage_in_bytes"
            break
    directory = root / os.path.normpath(group).lstrip(os.sep)
    while True:
        try:
            limit = (directory / limit_file).read_text().strip()
            if limit != "max":
                used = int((directory / usage_file).read_text())
                try:
                    stats = dict(line.split() for line in (directory / "memory.stat").read_text().splitlines())
                except OSError:
                    stats = {}
                reclaimable = int(stats.get("total_inactive_file", stats.get("inactive_file", 0)))
                available = min(available, max(0, int(limit) - max(0, used - reclaimable)))
        except (OSError, ValueError):
            # The controller can be absent below a limited ancestor.
            pass
        if directory == root:
            return available
        directory = directory.parent


def committable_bytes() -> int:
    """Memory this process can still take before the system runs out: on Windows the commit
    left (RAM plus page file, which page-locked RAM also counts against), elsewhere the
    available RAM."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                        ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                        ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                        ("ullAvailExtendedVirtual", ctypes.c_uint64)]

        status = MemoryStatus(dwLength=ctypes.sizeof(MemoryStatus))
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        return status.ullAvailPageFile
    import psutil

    available = psutil.virtual_memory().available
    if sys.platform != "linux":
        return available
    try:
        membership = Path("/proc/self/cgroup").read_text()
    except OSError:
        membership = ""
    return linux_available_memory(available, Path("/sys/fs/cgroup"), membership)


def get_user_config_dir(app_name: str) -> Path:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / app_name
        return Path.home() / app_name

    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / app_name
    return Path.home() / ".config" / app_name


def make_scratch_folder(parent: Path, prefix: str) -> Path:
    """Make a new ``prefix…`` folder in ``parent`` after removing the ones crashed runs left there.
    A plain mkdir inherits the parent's permissions; tempfile's owner-only folders cannot be
    deleted from Explorer on Windows."""
    for leftover in parent.glob(f"{prefix}*"):
        if leftover.is_dir():
            try:
                shutil.rmtree(leftover)
            except OSError as error:
                logger.warning("Could not remove leftover folder %s: %s", leftover, error)
    folder = parent / f"{prefix}{secrets.token_hex(4)}"
    folder.mkdir()
    return folder


@contextmanager
def scratch_folder(parent: Path, prefix: str):
    folder = make_scratch_folder(parent, prefix)
    try:
        yield folder
    finally:
        shutil.rmtree(folder)


@contextmanager
def atomic_write(path: Path, mode: str):
    """Write ``path`` through a temporary file renamed over it, so a reader or a crash never
    leaves a partial ``path``."""
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        with partial.open(mode) as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    commit_file(partial, path)


_BUSY_FILE_ATTEMPTS = 40
_BUSY_FILE_RETRY_SECONDS = 0.25


def retry_while_file_busy(action: Callable[[], T]) -> T:
    """On Windows, retry for up to 10 s while another program has the file open."""
    attempts = _BUSY_FILE_ATTEMPTS if sys.platform == "win32" else 1
    for _ in range(attempts - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(_BUSY_FILE_RETRY_SECONDS)
    return action()


def flush_file(path: Path) -> None:
    """Make sure the written bytes of ``path``, a file just closed, are on the disk."""

    def flush() -> None:
        with path.open("r+b") as stream:
            os.fsync(stream.fileno())

    retry_while_file_busy(flush)


def commit_file(partial: Path, path: Path) -> None:
    retry_while_file_busy(lambda: partial.replace(path))
    if os.name == "posix":
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
