# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Load NVIDIA TensorRT DLLs first when the active environment provides them."""
import gc
import hashlib
import logging
import os
import sys
import time
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import pytest

_HAS_TENSORRT = find_spec("tensorrt") is not None

if _HAS_TENSORRT and find_spec("tensorrt_libs") is not None:
    import tensorrt_libs  # noqa: F401

import torch

collect_ignore = [] if _HAS_TENSORRT else [
    "test_rtx_superres_restorer.py",
    "test_trt_utils.py",
]
if find_spec("triton") is None:
    collect_ignore.append("test_na_triton.py")


def pytest_configure(config):
    """Turn off CustomTkinter's per-monitor DPI detection on Windows, as ``run_gui()`` does.

    Otherwise every CTk window multiplies its sizes by the test machine's display scaling,
    so GUI tests would pass or fail depending on the monitor. With it off, the only scaling
    is the factor a test sets (see ``hidpi``), exactly as on Linux.
    """
    if sys.platform == "win32":
        import customtkinter as ctk

        ctk.deactivate_automatic_dpi_awareness()
        _open_tcl_standard_channels_on_nul()


def _open_tcl_standard_channels_on_nul() -> None:
    """Create Tcl's standard channels on a NUL handle that stays open for the whole run.

    Tcl makes its stdin/stdout/stderr channels once per thread from the standard handles of
    that moment, and finds file channels by handle value. pytest's output capture swaps and
    closes those handles between tests; when Windows reuses a closed one's value for a file
    Tk opens later, Tcl refuses that file and the window fails to start ("couldn't read file
    ...tk8.6...: no such file or directory"). Tcl's own background errors now go to NUL.
    """
    import ctypes
    import msvcrt
    import os
    import tkinter
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel32.GetStdHandle.restype = wintypes.HANDLE
    kernel32.SetStdHandle.argtypes = [wintypes.DWORD, wintypes.HANDLE]
    standard_handles = (0xFFFFFFF6, 0xFFFFFFF5, 0xFFFFFFF4)  # STD_INPUT, STD_OUTPUT, STD_ERROR
    nul = msvcrt.get_osfhandle(os.open(os.devnull, os.O_RDWR))  # never closed: Tcl keeps using it
    previous = [kernel32.GetStdHandle(kind) for kind in standard_handles]
    for kind in standard_handles:
        kernel32.SetStdHandle(kind, nul)
    try:
        tkinter.Tcl().call("fconfigure", "stderr")
    finally:
        for kind, handle in zip(standard_handles, previous):
            kernel32.SetStdHandle(kind, handle)


@pytest.fixture(autouse=True)
def restored_environment():
    """Undo what a test's real entry point writes to os.environ: a CUDA_VISIBLE_DEVICES left by
    ``--device`` or the GUI's GPU choice hides the GPU from later tests' subprocesses."""
    with patch.dict(os.environ):
        yield


@pytest.fixture(autouse=True)
def tk_file_dialogs(monkeypatch):
    """Tests get Tk's file dialogs: the desktop's own opens a real window and waits for a person."""
    monkeypatch.delenv("XDG_CURRENT_DESKTOP", raising=False)


@pytest.fixture(autouse=True)
def restored_root_log_level():
    """Undo the root logger level a test's real CLI entry point sets (``--log-level``, default
    error): later tests would log no warning for ``caplog`` to see."""
    root = logging.getLogger()
    level = root.level
    yield
    root.setLevel(level)


@pytest.fixture(scope="session", autouse=True)
def rocm_cuda_initialized():
    """Initialize ROCm torch before a test fakes ``torch.version.cuda``: torch's lazy CUDA
    capability check would then parse gfx architecture names as CUDA ones and fail."""
    import torch

    if torch.version.hip and torch.cuda.is_available():
        torch.cuda.init()


@pytest.fixture
def torch_config():
    """Set torch config values for one test through the config's own ``patch``: pytest 9.2's
    ``monkeypatch.setattr`` deletes them on undo, which hides them for the rest of the run."""
    from contextlib import ExitStack

    with ExitStack() as stack:
        yield lambda config, **values: stack.enter_context(config.patch(**values))


@pytest.fixture
def rocm_probe(monkeypatch, tmp_path):
    """Set up a frozen AMD startup with a native GPU probe result."""
    import subprocess

    from jasna import os_utils, rocm_bootstrap

    monkeypatch.setattr(rocm_bootstrap, "is_frozen", lambda: True)
    monkeypatch.setattr(rocm_bootstrap.sys, "argv", ["jasna"])
    monkeypatch.setattr(rocm_bootstrap.sys, "executable", str(tmp_path / "jasna"))
    monkeypatch.setattr(os_utils, "get_application_executable", lambda: str(tmp_path / "jasna"))
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    for name in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        # setenv records the original state, so the selection the probe writes is undone too.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)

    def configure(output, platform, kernel_packs=("gfx1030", "gfx1036", "gfx1100", "gfx1151", "gfx1200", "gfx1201")):
        monkeypatch.setattr(rocm_bootstrap.sys, "platform", platform)
        packs = tmp_path / "torch" / ".kpack"
        packs.mkdir(parents=True, exist_ok=True)
        for architecture in kernel_packs:
            (packs / f"torch_{architecture}.kpack").touch()
        relative = "lib/llvm/bin/offload-arch.exe" if platform == "win32" else "bin/rocminfo"
        tool = tmp_path / "_rocm_sdk_core" / relative
        tool.parent.mkdir(parents=True, exist_ok=True)
        tool.touch()

        def probe(*args, **kwargs):
            if isinstance(output, Exception):
                raise output
            stdout, returncode = output if isinstance(output, tuple) else (output, 0)
            result = subprocess.CompletedProcess(args[0], returncode, stdout)
            if kwargs.get("check"):
                result.check_returncode()
            return result

        monkeypatch.setattr(subprocess, "run", probe)

    return configure


@pytest.fixture
def tk_root():
    """A CTk root window, destroyed after the test; skips when there is no display.

    Teardown also frees the window's CTk widgets, which live in reference cycles: a garbage
    collection on a later test's worker thread would otherwise finalize their fonts there, and
    each Tk call off the main thread waits a second for a main loop that tests never run, so a
    few thousand leftovers stall a test that joins such a thread for minutes.
    """
    from tkinter import TclError

    import customtkinter as ctk

    try:
        root = ctk.CTk()
    except TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    yield root
    root.destroy()
    gc.collect()


@pytest.fixture
def user_config_dir(monkeypatch, tmp_path):
    """Jasna's per-user config folder (settings.json) under ``tmp_path / "config"``, on every
    platform: Windows keeps it in %APPDATA%, the others in $XDG_CONFIG_HOME."""
    home = tmp_path / "config"
    monkeypatch.setenv("APPDATA", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    return home / "jasna"


@pytest.fixture
def make_jasna_app(monkeypatch, tmp_path, user_config_dir):
    """Build real main windows after their startup work, on a machine reporting a Blackwell
    NVIDIA GPU and an SSD install, with settings under ``tmp_path / "config"`` and restoration
    models (LTX included) under ``tmp_path / "models"``. The release service does not answer
    the update check. Windows the test left open are destroyed afterwards."""
    import threading
    from tkinter import TclError

    from jasna import engine_paths, os_utils, system_requirements, update_check
    from jasna.accelerator import AcceleratorVendor
    from jasna.gui import app as app_module, system_checks, system_stats

    monkeypatch.setattr(system_checks, "warm_up_cuda", lambda: (AcceleratorVendor.NVIDIA, True, True, True))
    # The real reading runs nvidia-smi: its thread would outlive the window, and a garbage
    # collection on it then waits forever for the closed window to free a Tk image.
    idle = system_stats.SystemStats(gpu_util=0, vram_util=0, ram_util=0, cpu_util=0, nvidia_gpus=())
    monkeypatch.setattr(system_stats, "read_system_stats", lambda: idle)
    monkeypatch.setattr(update_check, "fetch_latest_release", lambda: None)
    monkeypatch.setattr(system_requirements, "install_on_hard_disk", lambda: False)
    monkeypatch.setattr(os_utils, "windows_module_loaded", lambda _name: False)
    monkeypatch.setattr(engine_paths, "default_restoration_model_path", lambda name: tmp_path / "models" / name)
    apps = []

    def make():
        from jasna import __version__
        from jasna.gui.models import PresetManager

        PresetManager().set_system_check_passed_version(__version__)
        try:
            app = app_module.JasnaApp()
        except TclError as exc:
            pytest.skip(f"Tk display unavailable: {exc}")
        apps.append(app)
        app.update_idletasks()
        for thread in threading.enumerate():
            if thread.name == "cuda-warmup":
                thread.join()
        app._main_thread._run_pending()
        return app

    yield make
    for app in apps:
        if app.children:  # empty once the test has closed the window
            app._stop_system_stats_poller()
            app._main_thread.close()
            app.destroy()
    gc.collect()  # see tk_root


@pytest.fixture
def jasna_app(make_jasna_app):
    """The real main window after its startup work (see ``make_jasna_app``)."""
    return make_jasna_app()


@pytest.fixture
def gui_language(user_config_dir):
    """Switch the GUI language for one test; the choice is saved under ``tmp_path``."""
    from jasna.locales import get_locale

    locale = get_locale()
    original = locale.current_language
    yield locale.set_language
    locale.set_language(original)


@pytest.fixture
def settle_activation(monkeypatch):
    """Return ``settle(window)``: finish every activation and update worker thread, then run what
    the workers posted to ``window``'s main-thread queue, until no worker is left."""
    from jasna.gui import activation_worker, download_worker, update_worker

    threads = []
    start = activation_worker.run_in_background

    def tracked(*args, **kwargs):
        threads.append(start(*args, **kwargs))
        return threads[-1]

    for module in (activation_worker, download_worker, update_worker):
        monkeypatch.setattr(module, "run_in_background", tracked)

    def settle(window) -> None:
        while threads:
            threads.pop(0).join()
            window._main_thread._run_pending()

    return settle


@pytest.fixture
def show_window():
    """Process Tk events until a window is viewable, so its widgets have real sizes.

    On Windows CustomTkinter withdraws every new window to recolor its title bar and maps
    it again from an ``after`` callback; until then Tk reports 1x1 geometry, and a single
    ``update()`` may run before that callback.
    """

    def show(window) -> None:
        deadline = time.monotonic() + 2.0
        window.update()
        while not window.winfo_viewable() and time.monotonic() < deadline:
            window.update()
        assert window.winfo_viewable()

    return show


@pytest.fixture
def hidpi(request):
    """Reproduce Windows display scaling on a platform whose DPI factor is always 1.

    CustomTkinter multiplies its detected per-monitor DPI factor by these process-global
    factors, so setting them makes geometry()/minsize() and CTk widget sizes behave exactly
    as on a scaled Windows monitor while winfo_* keeps reporting physical pixels - the
    asymmetry behind issue #241. They are class attributes on ScalingTracker and leak into
    every later test unless reset.
    """
    import customtkinter as ctk

    factor = request.param
    ctk.set_widget_scaling(factor)
    ctk.set_window_scaling(factor)
    try:
        yield factor
    finally:
        ctk.set_widget_scaling(1.0)
        ctk.set_window_scaling(1.0)


requires_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
requires_nvidia = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="needs an NVIDIA GPU"
)
requires_amd = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None, reason="needs an AMD GPU")


@pytest.fixture
def nvidia_vendor(monkeypatch):
    """Report a CUDA build of torch, so tests of NVIDIA behavior run the same on a ROCm host."""
    import torch

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "cuda", "13.0")


@pytest.fixture
def cuda_capability(monkeypatch, nvidia_vendor):
    """Report an NVIDIA GPU of the given compute capability, e.g. ``use((12, 0))``."""
    import torch

    def use(capability: tuple[int, int]) -> None:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)

    return use


@pytest.fixture
def cuda_total_memory(monkeypatch):
    """Report a GPU with the given bytes of VRAM, e.g. ``use(24 << 30)``."""
    import torch

    # Initialize with real properties before tests simulate CUDA availability.
    if torch.cuda.is_available():
        torch.cuda.init()

    def use(total_bytes: int) -> None:
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda device=None: SimpleNamespace(total_memory=total_bytes)
        )

    return use


@pytest.fixture
def linux_bundled_library_path(monkeypatch) -> str:
    """Linux, with a bundled package's library folder put ahead of the user's own
    ``LD_LIBRARY_PATH``; returns the user's own value."""
    import sys

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "prefix", "/opt/jasna")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/jasna/nvvfx/libs:/usr/local/cuda/lib64")
    return "/usr/local/cuda/lib64"


@pytest.fixture
def stub_processor_gpu(monkeypatch):
    """Keep simulated queue jobs from initializing CUDA during the encoder probe or cleanup."""
    monkeypatch.setattr("jasna.media.video_encoder.gpu_encoder_failure", lambda device, codec: None)
    monkeypatch.setattr("jasna.gui.processor.release_session_memory", lambda device: None)


@pytest.fixture
def fake_job_pipelines(monkeypatch, tmp_path, stub_processor_gpu, user_config_dir):
    """Run the real GUI ``Processor`` without models, in ``tmp_path`` (which holds the default
    detection weights and the job history). Video jobs run a ``factories.FakeJobPipeline``; set ``restore`` on the
    returned ``FakeJobPipelines`` to act inside each run. Image jobs write the input image back."""
    from unittest.mock import MagicMock

    import torch

    from factories import FakeJobPipelines
    from jasna.mosaic.detection_registry import DEFAULT_DETECTION_MODEL_NAME, detection_model_weights_path
    from jasna.session_factory import ImageSession

    monkeypatch.chdir(tmp_path)
    weights = detection_model_weights_path(DEFAULT_DETECTION_MODEL_NAME)
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.touch()
    pipelines = FakeJobPipelines()
    monkeypatch.setattr("jasna.gui.processor.build_job_pipeline", pipelines.build)
    monkeypatch.setattr("jasna.gui.processor.build_video_session", lambda *_a, **_k: MagicMock(device=torch.device("cpu")))
    monkeypatch.setattr("jasna.engine_compiler.ensure_engines_compiled", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "jasna.gui.processor.build_image_session",
        lambda *_a, **_k: ImageSession(MagicMock(), MagicMock(), torch.device("cpu"), fp16=False),
    )
    monkeypatch.setattr("jasna.image_restore.restore_image", lambda image, *_a, num_variants, **_k: [image] * num_variants)
    return pipelines


@pytest.fixture
def amd_gpu(monkeypatch):
    """Report a ROCm build of torch whose GPU is the given gfx architecture."""
    import torch

    def use(architecture: str = "gfx1201") -> None:
        monkeypatch.setattr(torch.version, "hip", "7.15.26333")
        monkeypatch.setattr(
            torch.cuda, "get_device_properties",
            lambda _device: SimpleNamespace(gcnArchName=f"{architecture}:sramecc-:xnack-"),
        )

    return use


@pytest.fixture
def amd_driver_environment(monkeypatch, amd_gpu):
    import torch

    amd_gpu()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


@pytest.fixture
def sparse_ltx_downloads(monkeypatch):
    """A sparse file of a published LTX size counts as that current download."""
    from jasna.ltx import model_files

    zeros = hashlib.sha256(bytes(1 << 20)).hexdigest()
    monkeypatch.setattr(model_files, "LTX_DOWNLOAD_HEADS", dict.fromkeys(model_files.LTX_DOWNLOAD_HEADS, zeros))


@pytest.fixture
def whole_box_blend_mask(monkeypatch):
    """Blend all of every restored box, without the feathered edge, so blended pixels are predictable."""
    import torch

    def whole_box(mask_lr, bbox_xyxy, frame_shape):
        x1, y1, x2, y2 = bbox_xyxy
        return torch.ones((y2 - y1, x2 - x1), dtype=torch.float32)

    monkeypatch.setattr("jasna.blend_buffer.create_bbox_blend_mask", whole_box)


@pytest.fixture
def exact_crops(monkeypatch):
    """Crop exactly the detected box, without the border restoration normally adds around it."""
    from jasna import crop_buffer

    monkeypatch.setattr(crop_buffer, "BORDER_RATIO", 0.0)
    monkeypatch.setattr(crop_buffer, "MIN_BORDER", 0)
    monkeypatch.setattr(crop_buffer, "MAX_EXPANSION_FACTOR", 0.0)


@pytest.fixture
def ltx_model_fakes(monkeypatch, tmp_path):
    """The LTX restore passes with fake models, on frames that carry their own marks: a non-zero
    first red value is a frame with one mosaic (``factories.ltx_test_mosaic``), and a composited
    frame gets the number of restored tracks as its first blue value. Every budget's speed profile
    in ``tmp_path / "speed.json"`` has a rate, so no run on it starts with a speed test. Returns
    the VRAM budget of every window decode and the stage bars."""
    from factories import (
        LTX_TEST_VAES, FakeLtxTransformer, MarkedFrameDetector, NullProgressBar, gpu_reading, ltx_test_mosaic,
    )
    from jasna.ltx import compose_pass, encode_pass, inference, restore, speed, vram_budget
    from jasna.ltx import progress as ltx_progress
    from jasna.ltx.camera import WINDOW_FRAMES

    for budget in ("segment", "free VRAM"):
        speed.save_rates(
            tmp_path / "speed.json", speed.profile_key("Test GPU", "t", LTX_TEST_VAES, budget), {"denoise/window512": 4.0}
        )
    budgets = []
    bars = []
    mosaic = ltx_test_mosaic()

    def decode(decoder, latent, free_bytes, generator, limit_cache):
        budgets.append(free_bytes)
        return torch.zeros(1, 3, WINDOW_FRAMES, 2, 2)

    def composite(source, candidates, *, feather, projector):
        out = source.clone()
        out[2, 0, 0] = len(candidates)
        return out

    def bar(self, name, total, unit="frame", marks=None):
        bars.append(NullProgressBar(total))
        return bars[-1]

    monkeypatch.setattr(
        restore, "regions_per_frame", lambda frames, h, w: [[mosaic] if int(f[0, 0, 0]) else [] for f in frames]
    )
    monkeypatch.setattr(restore, "_SpeedTestMosaics", MarkedFrameDetector)
    monkeypatch.setattr(encode_pass, "crop_to_canvas", lambda frame, crop, projector: torch.zeros(1))
    monkeypatch.setattr(encode_pass, "vae_pixels", lambda canvases, device: torch.zeros(1))
    monkeypatch.setattr(inference, "load_video_encoder", lambda path, device, encoder: lambda pixels: torch.zeros(1))
    monkeypatch.setattr(inference, "load_video_decoder", lambda vae, tuned, device: object())
    monkeypatch.setattr(inference, "TransformerSource", lambda path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(inference, "LtxTransformer", FakeLtxTransformer)
    monkeypatch.setattr(inference, "decode_latent", decode)
    monkeypatch.setattr(compose_pass, "composite_frame", composite)
    monkeypatch.setattr(ltx_progress.Progress, "bar", bar)
    monkeypatch.setattr(vram_budget, "read_gpu_memory", lambda device: gpu_reading((3 << 30) + (123 << 20)))
    monkeypatch.setattr(encode_pass, "read_gpu_memory", lambda device: gpu_reading((3 << 30) + (123 << 20)))
    monkeypatch.setattr(inference, "read_gpu_memory", lambda device: gpu_reading((3 << 30) + (123 << 20)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "Test GPU")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 5 << 20)
    FakeLtxTransformer.seeds = []
    return budgets, bars


@pytest.fixture
def cpu_gpu_memory(monkeypatch):
    """A pipeline on the CPU, which has no GPU memory for the job to sample and no GPU name."""
    from factories import gpu_reading

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device: "Test GPU")
    monkeypatch.setattr("jasna.pipeline.device_used_bytes", lambda _device: 0)
    monkeypatch.setattr("jasna.pipeline.device_free_bytes", lambda _device: 0)
    monkeypatch.setattr("jasna.ltx_job.read_gpu_memory", lambda _device: gpu_reading(0))
    monkeypatch.setattr("jasna.pipeline.read_gpu_memory", lambda _device: gpu_reading(0))


@pytest.fixture
def memory_records(caplog):
    """The memory records called ``name`` logged during the test, at any level."""
    from factories import logged_memory_records
    from jasna.gpu_memory import logger

    caplog.set_level("DEBUG", logger=logger.name)
    return lambda name: logged_memory_records(caplog, name)
