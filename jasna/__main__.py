# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import logging
import os
import sys
from pathlib import Path, PureWindowsPath

logger = logging.getLogger(__name__)

from jasna import startup_timing  # first: captures PROCESS_START near process start
from jasna._frozen import is_frozen

if __name__ == "__main__":
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    from jasna.os_utils import keep_full_speed_without_focus

    keep_full_speed_without_focus()

def _wants_cli(argv: list[str]) -> bool:
    if sys.platform == "win32":
        exe_stem = PureWindowsPath(argv[0]).stem.lower()
        if exe_stem in ("jasna-cli", "jasna-gui"):
            return exe_stem == "jasna-cli"
    return len(argv) > 1


_HELPER_LAUNCHES = ("--ltx-worker", "--tpm-activate", "--compile-engines", "--multiprocessing-fork")

if __name__ == "__main__" and not set(sys.argv[1:2]) & set(_HELPER_LAUNCHES):
    from jasna.gpu_choice import limit_cuda_at_launch

    limit_cuda_at_launch(sys.argv, cli=_wants_cli(sys.argv))

def _restores_with_ltx(argv: list[str]) -> bool:
    """A CLI job whose arguments choose LTX: its worker starts with the app (``initialize_runtime``)."""
    if not _wants_cli(argv) or set(argv[1:2]) & set(_HELPER_LAUNCHES) or {"-h", "--help"} & set(argv):
        return False
    from jasna.cli_parser import CLI_RESTORATION_MODELS

    for position, argument in enumerate(argv):
        if argument == "--restoration-model-name" and position + 1 < len(argv):
            return CLI_RESTORATION_MODELS.get(argv[position + 1], ("none",))[0] == "ltx"
        if argument.startswith("--restoration-model-name="):
            return CLI_RESTORATION_MODELS.get(argument.partition("=")[2], ("none",))[0] == "ltx"
    return False


if __name__ == "__main__" and sys.platform in ("linux", "win32") and is_frozen():
    from jasna.protection import initialize_runtime
    try:
        initialize_runtime(prelaunch_ltx_worker=_restores_with_ltx(sys.argv))
        startup_timing.mark_startup_checked()
    except Exception as error:
        if sys.argv[1:2] == ["--ltx-worker"]:
            from jasna.protection.ltx_worker import report_startup_failure
            report_startup_failure(error)
        raise

import multiprocessing

# Wire CUDA/TensorRT/native-lib DLL search before any torch/native import. The Nuitka
# build has no PyInstaller runtime hook, so this is the only place it runs; without it
# torch's CUDA init depends on ambient PATH and randomly fails the system check.
from jasna.packaging.windows_dll_paths import configure_windows_dll_search_paths

configure_windows_dll_search_paths()

from jasna.rocm_bootstrap import configure_rocm_devices

configure_rocm_devices()

if sys.argv[1:2] == ["--ltx-worker"]:
    expected_args = 6 if is_frozen() else 2
    if len(sys.argv) != expected_args or any(not value.isascii() or not value.isdecimal() for value in sys.argv[2:]):
        raise SystemExit("Invalid LTX worker launch.")
    from jasna.protection.ltx_worker import worker_main

    worker_main()
    raise SystemExit(0)

if sys.argv[1:2] == ["--tpm-activate"]:
    from jasna.protection.offline import elevated_main

    raise SystemExit(elevated_main(sys.argv[2:]))

if len(sys.argv) >= 3 and sys.argv[1] == "--compile-engines":
    from jasna.engine_compiler import EngineCompilationRequest, compile_missing_engines
    compile_missing_engines(EngineCompilationRequest.from_json(sys.argv[2]))
    sys.exit(0)

_JASNA_MAIN_PID = os.environ.get("JASNA_MAIN_PID")
if _JASNA_MAIN_PID and str(os.getpid()) != _JASNA_MAIN_PID:
    import psutil

    # A finished main's marker comes from Jasna started again by an update helper (0.13.0 passes it on).
    if (len(sys.argv) < 2 or sys.argv[1] != "--multiprocessing-fork") and psutil.pid_exists(int(_JASNA_MAIN_PID)):
        sys.exit(0)
if multiprocessing.parent_process() is not None:
    sys.exit(0)
os.environ["JASNA_MAIN_PID"] = str(os.getpid())

from jasna.bootstrap import sanitize_sys_path_for_local_dev
from jasna.os_utils import drop_console_window

if not is_frozen():
    sanitize_sys_path_for_local_dev(Path(__file__).resolve().parent)


def _preload_native_libs():
    """Import native media libraries before tkinter on Linux.

    On Linux, loading Tcl/Tk (via customtkinter) first can introduce shared
    library conflicts that prevent PyAV's bundled libav from initializing.
    Importing it before tkinter avoids this.
    """
    if sys.platform != "linux":
        return
    try:
        import av  # noqa: F401
    except Exception:
        logger.warning("Native preload of av failed", exc_info=True)


if __name__ == "__main__":
    if not (sys.platform in ("linux", "win32") and is_frozen()):
        multiprocessing.freeze_support()

if multiprocessing.parent_process() is None:
    if _wants_cli(sys.argv):
        if len(sys.argv) == 1:
            from jasna.cli_parser import build_parser

            build_parser().print_help()
            raise SystemExit(0)

        from jasna.main import main

        main()
    else:
        if os.environ.get("JASNA_GUI_FONT_PROBE") != "1":
            drop_console_window()
        _preload_native_libs()
        from jasna.gui import run_gui

        run_gui()
