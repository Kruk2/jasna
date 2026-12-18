# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Main Jasna GUI application window."""

import customtkinter as ctk
import logging
import os
from pathlib import Path
import sys
import threading
import time
import tkinter as tk

from tkinterdnd2 import TkinterDnD

from jasna import __version__
from jasna import license_status, os_utils, startup_timing, system_requirements, update_check
from jasna.accelerator import AcceleratorVendor
from jasna.gui.branding import install_window_icon
from jasna.gui import scaling, system_checks, system_stats
from jasna import nvidia_gpus, updater
from jasna.gpu_choice import limit_cuda_to_chosen_gpu
from jasna.gui import activation_worker, update_worker
from jasna.gui.update_dialog import UpdateDialog
from jasna.gui.theme import Colors, Sizing, apply_ui_fonts
from jasna.gui.components import (
    XianyuQrDialog,
    Toast,
    ShutdownCountdownDialog,
    CloseWhileProcessingDialog,
    OptionsDialog,
)
from jasna.gui.header_bar import HeaderBar
from jasna.gui.queue_panel import QueuePanel
from jasna.gui.settings_panel import SettingsPanel
from jasna.gui.control_bar import ControlBar
from jasna.gui.log_panel import LogPanel
from jasna.gui.gui_logging import install_gui_logging
from jasna.gui.processor import Processor, ProgressUpdate
from jasna.user_settings import read_settings, setting
from jasna.gui.queues import MainThreadCalls
from jasna.gui import job_history, saved_queue, tray
from jasna.gui.history_dialog import HistoryDialog
from jasna.gui.gpu_support import GpuSupport, fit_to_gpu
from jasna.gui.job_queue import queue_position
from jasna.gui.models import AppSettings, JobItem, JobStatus, PresetManager, job_settings
from jasna.gui.start_flow import (
    StartBlock,
    StartBlocked,
    jobs_by_preset,
    ltx_worker_starts_ahead,
    read_ltx_license,
    start_blocker,
)
from jasna.gui.validation import any_job_uses_ltx, job_is_resumable, output_errors, valid_output_pattern
from jasna.locales import get_locale, t
from jasna.media.media_files import IMAGE_EXTENSIONS, file_dialog_patterns
from jasna.gui.font_backend import (
    GuiFontBackendError,
    font_backend_error,
    font_backend_problem,
    font_backend_status_json,
    inspect_font_backend,
)
from jasna._frozen import is_frozen

logger = logging.getLogger(__name__)

_DEFAULT_WINDOW_SIZE = (1320, 960)
_MIN_WINDOW_SIZE = (900, 580)
_WINDHAWK_MODULE = "windhawk.dll"


class JasnaApp(ctk.CTk, TkinterDnD.DnDWrapper):
    """Main application window for Jasna GUI."""
    
    def __init__(self):
        super().__init__()
        self._main_thread = MainThreadCalls(self, 50)
        font_status = inspect_font_backend(self)
        font_problem = font_backend_problem(font_status)
        if font_problem is not None:
            from tkinter import messagebox

            message = font_backend_error(font_status, frozen=is_frozen())
            self.withdraw()
            messagebox.showerror("Jasna GUI font error", message, parent=self)
            self.destroy()
            raise GuiFontBackendError(message)
        self._t_init_start = startup_timing.elapsed_ms()
        try:
            self.TkdndVersion = TkinterDnD._require(self)
        except RuntimeError:
            # tkdnd native lib may fail to load (e.g. uv-managed python bundles
            # Tcl/Tk 9 while tkinterdnd2 ships a Tcl 8.x binary) - run without drag&drop
            self.TkdndVersion = None
        
        self.title("Jasna GUI")
        self._window_icon = install_window_icon(self)
        self.configure(fg_color=Colors.BG_MAIN)

        self._size_and_center()

        # Set appearance
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        apply_ui_fonts(sys.platform, get_locale().current_language)
        
        self._logs_visible = False
        self._processor: Processor | None = None
        self._processing_start_time: float = 0.0
        self._last_job_ending: JobStatus | None = None
        self._gpu_support: GpuSupport | None = None  # None until the CUDA warm-up reports the GPU
        self._preview_gpu_owners: set[object] = set()
        self._video_player_dialog = None
        self._segment_editor = None
        self._closing_after_player = False
        self._queue_restored = False
        self._saved_queue_lock = saved_queue.claim_saved_queue()
        self._preset_manager = PresetManager()
        self._staged_update = None
        self._run_settings: AppSettings | None = None
        self._run_presets: dict[str, AppSettings] = {}  # read by the processor thread during a run
        self._tray = tray.TrayIcon(
            on_open=lambda: self._main_thread.post(self._show_from_tray),
            on_quit=lambda: self._main_thread.post(self._quit_from_tray),
        )

        self._build_ui()
        self._t_ui_built = startup_timing.elapsed_ms()
        self._setup_processor()
        self._system_stats_stop = threading.Event()
        self._nvidia_gpus: tuple[nvidia_gpus.NvidiaGpu, ...] = ()
        self._system_stats_thread = system_stats.start_poller(
            self._system_stats_stop,
            lambda stats: self._main_thread.post(lambda: self._show_system_stats(stats)),
        )

        self.protocol("WM_DELETE_WINDOW", self._on_close_requested)
        self.bind("<Unmap>", self._on_unmap, add="+")

        self.after_idle(self._restore_saved_queue)
        self.after_idle(self._log_startup_timing)
        self.after_idle(self._start_cuda_warmup)
        self.after_idle(self._warn_if_windhawk_loaded)
        self.after_idle(self._warn_if_installed_on_hard_disk)
        self.after_idle(self._warn_if_older_version_files_left)
        self.after_idle(self._start_update_check)
        self.after_idle(self._start_check_last_update)
        self.after_idle(license_status.start_pc_license_refresh)
        self.after_idle(self._start_ltx_worker_ahead)

        if self._preset_manager.get_system_check_passed_version() != __version__:
            self.after(100, lambda: self._show_system_check(quit_when_blocked=True))
            
    def _size_and_center(self):
        self.update_idletasks()
        rect = scaling.screen_rect(self)
        width, height = scaling.fit_size(
            scaling.to_physical(self, *_DEFAULT_WINDOW_SIZE),
            rect[2:],
            scaling.to_physical(self, *scaling.SCREEN_MARGIN),
        )
        x = rect[0] + (rect[2] - width) // 2
        y = rect[1] + max(0, (rect[3] - height) // 2 - int(rect[3] * 0.15 / 2))
        scaling.apply_geometry(self, width, height, x, y)
        scaling.apply_minsize(self, *_MIN_WINDOW_SIZE)

    def _build_ui(self):
        # Footer before the body: the packer starves its last slaves when the window is
        # shorter than the requested layout, and the control bar must never be the casualty.
        self._header_bar = HeaderBar(
            self,
            self._main_thread,
            on_options=self._show_options,
            on_open_player=self._open_video_player,
            on_system_check=lambda: self._show_system_check(quit_when_blocked=False),
            on_update=self._show_update,
        )
        self._header_bar.pack(fill="x")
        self._build_footer()
        self._build_main_body()
        
    def _build_main_body(self):
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True)

        # Not sashcursor: Tk applies it to the whole panedwindow window, and the
        # cursorless panes inherit it, showing resize arrows everywhere. The
        # widget cursor covers only the exposed sash strip, and the panes mask
        # inheritance with an explicit "arrow".
        self._workspace = tk.PanedWindow(
            body,
            orient=tk.HORIZONTAL,
            background=Colors.BORDER,
            borderwidth=0,
            cursor="sb_h_double_arrow",
            opaqueresize=True,
            sashpad=0,
            sashrelief=tk.FLAT,
            sashwidth=scaling.raw_tk_size(body, 4),
        )
        self._workspace.pack(fill="both", expand=True)

        self._queue_panel = QueuePanel(self._workspace)
        self._queue_panel.configure(cursor="arrow")
        self._queue_panel.set_on_jobs_changed(self._on_jobs_changed)

        from jasna.engine_paths import default_restoration_model_path
        from jasna.gui.dlss5_runtime import Dlss5Runtime
        from jasna.gui.ltx_models import LtxModels

        self._ltx_models = LtxModels(
            default_restoration_model_path("ltx"), self._main_thread, self._on_ltx_models_changed
        )
        self._dlss5_runtime = Dlss5Runtime(self._main_thread, self._update_start_button_state)
        self._settings_panel = SettingsPanel(self._workspace, self._preset_manager, ltx_models=self._ltx_models)
        self._settings_panel.configure(cursor="arrow")
        self._settings_panel.set_on_interactive_image_restore(self._open_interactive_image_restore)
        self._settings_panel.set_on_presets_changed(self._offer_presets)
        self._offer_presets()

        self._workspace.add(
            self._queue_panel,
            minsize=scaling.raw_tk_size(self._workspace, Sizing.QUEUE_PANEL_MIN_WIDTH),
            stretch="never",
            width=scaling.raw_tk_size(self._workspace, Sizing.QUEUE_PANEL_WIDTH),
        )
        self._workspace.add(
            self._settings_panel,
            minsize=scaling.raw_tk_size(self._workspace, Sizing.SETTINGS_PANEL_MIN_WIDTH),
            stretch="always",
        )
        
        self._queue_panel.set_on_edit_segments(self._edit_segments)
        self._queue_panel.set_initial_output(
            self._preset_manager.get_last_output_folder(),
            self._preset_manager.get_last_output_pattern(),
        )
        self._queue_panel.set_on_output_changed(self._on_output_changed)
        self._queue_panel.set_on_play(self._open_video_player)
        self._queue_panel.set_on_show_history(self._show_history)
        self._queue_panel.set_preset_check(self._preset_usable_now)
        if self.TkdndVersion is not None:
            self._queue_panel.enable_file_drop()
        
    def _build_footer(self):
        # Log panel (bottom, collapsible) - hidden by default
        self._log_panel = LogPanel(self)
        # Don't pack initially - logs are hidden by default
        
        # Separator
        sep = ctk.CTkFrame(self, fg_color=Colors.BORDER, height=1)
        sep.pack(fill="x", side="bottom")
        
        # Control bar
        self._control_bar = ControlBar(self)
        self._control_bar.pack(fill="x", side="bottom")
        self._control_bar.set_callbacks(
            on_start=self._on_start,
            on_stop=self._on_stop,
            on_toggle_logs=self._toggle_logs,
        )
        self.after(0, self._update_start_button_state)
        
    def _setup_processor(self):
        self._processor = Processor(
            on_progress=self._on_processor_progress,
            on_log=self._on_processor_log,
            on_complete=self._on_processor_complete,
            on_resume_conflict=self._confirm_resume_restart,
            on_segments_found=lambda job, segments: self._main_thread.post(
                lambda: self._queue_panel.on_segments_saved(job, segments)
            ),
        )

    def _confirm_resume_restart(self, directory):
        from concurrent.futures import Future
        from tkinter import messagebox

        answer = Future()

        def ask():
            if not answer.set_running_or_notify_cancel():
                return
            self._show_from_tray()
            answer.set_result(messagebox.askyesno(
                t("resume_restart_title"), t("resume_restart_confirm"), parent=self,
            ))

        self._main_thread.post(ask)
        return answer

    def _log_startup_timing(self):
        logger.info(
            "startup: first paint %.0f ms (pre-window %.0f ms, ui build %.0f ms)",
            startup_timing.elapsed_ms(),
            self._t_init_start,
            self._t_ui_built - self._t_init_start,
        )

    def _warn_if_windhawk_loaded(self):
        if not os_utils.windows_module_loaded(_WINDHAWK_MODULE):
            return
        from tkinter import messagebox

        message = t("windhawk_warning_body")
        self._log_panel.warning(message)
        messagebox.showwarning(t("windhawk_warning_title"), message, parent=self)

    def _warn_if_installed_on_hard_disk(self):
        if system_requirements.install_on_hard_disk():
            self._log_panel.warning(t("hard_disk_warning"))

    def _warn_if_older_version_files_left(self):
        leftover = system_requirements.leftover_install_dll()
        if leftover is None:
            return
        from tkinter import messagebox

        message = t("old_files_warning_body", file=leftover)
        self._log_panel.warning(message)
        messagebox.showwarning(t("old_files_warning_title"), message, parent=self)

    def _start_cuda_warmup(self):
        system_checks.start_cuda_warmup(
            lambda vendor, blackwell, frame_generation, runs_ltx: self._main_thread.post(
                lambda: self._set_gpu_support(vendor, blackwell, frame_generation, runs_ltx)
            )
        )

    def _set_gpu_support(
        self, vendor: AcceleratorVendor, blackwell: bool, frame_generation: bool, runs_ltx: bool
    ) -> None:
        self._gpu_support = GpuSupport(vendor, blackwell, frame_generation)
        self._ltx_models.gpu_runs_ltx = runs_ltx
        self._settings_panel.set_gpu_support(vendor=vendor, blackwell=blackwell, frame_generation=frame_generation)
        self._warn_if_nvidia_card_unused(runs_ltx)

    def _warn_if_nvidia_card_unused(self, gpu_runs_ltx: bool) -> None:
        card = system_requirements.unused_nvidia_card(gpu_runs_ltx=gpu_runs_ltx)
        if card is None:
            return
        from tkinter import messagebox

        message = t("wrong_build_warning_body", gpu=card)
        self._log_panel.warning(message)
        messagebox.showwarning(t("wrong_build_warning_title"), message, parent=self)

    def _presets_for_this_gpu(self) -> dict[str, AppSettings]:
        """Every preset as saved, with what this GPU cannot use set back like the settings panel does."""
        factory, user = self._preset_manager.get_all_preset_names()
        presets = {name: self._preset_manager.get_preset(name) for name in factory + user}
        if self._gpu_support is None:
            return presets
        return {name: fit_to_gpu(preset, self._gpu_support) for name, preset in presets.items()}

    def _show_system_stats(self, stats: system_stats.SystemStats) -> None:
        self._nvidia_gpus = stats.nvidia_gpus
        self._control_bar.set_system_stats(stats)

    def _stop_system_stats_poller(self):
        self._system_stats_stop.set()
        if self._system_stats_thread:
            self._system_stats_thread.join(timeout=1.0)
            self._system_stats_thread = None

    def _on_ltx_models_changed(self):
        self._settings_panel.refresh_ltx_models()
        self._update_start_button_state()

    def _on_close_requested(self):
        if setting(read_settings(), "close_to_tray", False) and self._hide_to_tray(needs_menu=True):
            return
        self._request_quit()

    def _request_quit(self) -> bool:
        """False when Jasna stays open for now: a job runs and the user is asked first, or something was kept open."""
        if self._processor and self._processor.is_running():
            CloseWhileProcessingDialog(self, on_minimize=self.iconify, on_quit=self._on_close)
            return False
        return self._on_close()

    def _on_close(self) -> bool:
        """Close Jasna; False when it stays open for now (the user kept a download or the Segment Editor
        open, or it closes once the video player has)."""
        if self._ltx_models.downloading or self._dlss5_runtime.downloading:
            from tkinter import messagebox

            title = t("dlss5_download_title") if self._dlss5_runtime.downloading else t("ltx_download_title")
            if not messagebox.askyesno(title, t("ltx_download_close_confirm")):
                return False
        if self._video_player_dialog is not None:
            self._closing_after_player = True
            self._video_player_dialog.request_close()
            return False
        if not self._close_segment_editor():
            return False
        try:
            if self._processor:
                self._processor.stop()
                self._processor.join(timeout=5.0)
            self._save_queue()
        finally:
            if self._saved_queue_lock is not None:
                os.close(self._saved_queue_lock)
            self._tray.hide()
            self._stop_system_stats_poller()
            self._main_thread.close()
            if self._staged_update is not None:
                try:
                    updater.start_update_helper(self._staged_update, relaunch=True)
                except OSError:
                    logger.warning("Could not start the update to %s", self._staged_update, exc_info=True)
            self.destroy()
        return True

    def _show_options(self):
        OptionsDialog(
            self, tray.tray_support(), self._on_update_check_changed, self._nvidia_gpus,
            system_stats.working_gpu_uuid(),
        )

    def _start_update_check(self):
        activation_worker.start_update_check(
            lambda version, error: self._main_thread.post(lambda: self._update_check_ready(version, error))
        )

    def _update_check_ready(self, version, error):
        if error is not None:
            logger.warning("Could not check for a new version: %s", error)
        self._header_bar.show_update(version if setting(read_settings(), update_check.ENABLED_SETTING, True) else None)

    def _show_update(self, version: str):
        UpdateDialog(
            self,
            version,
            self._main_thread,
            is_processing=lambda: self._processor is not None and self._processor.is_running(),
            on_installed=self._close_for_update,
        )

    def _start_check_last_update(self):
        update_worker.start_check_last_update(
            lambda version: self._main_thread.post(lambda: self._report_update_not_installed(version))
        )

    def _report_update_not_installed(self, version: str):
        import webbrowser
        from tkinter import messagebox

        message = t("update_not_installed", version=version)
        self._log_panel.warning(message)
        if messagebox.askyesno(
            t("update_not_installed_title"), f"{message}\n\n{t('update_open_release_page')}", icon="warning", parent=self
        ):
            webbrowser.open(update_check.release_page_url(version))

    def _close_for_update(self, folder: Path) -> bool:
        """Install the staged update when Jasna closes, and close it now; False when it stays open for now."""
        self._staged_update = folder
        return self._request_quit()

    def _on_update_check_changed(self, enabled: bool):
        if enabled:
            self._start_update_check()
        else:
            self._header_bar.show_update(None)

    def _on_unmap(self, event):
        if event.widget is self and self.state() == "iconic" and setting(read_settings(), "minimize_to_tray", False):
            self.after_idle(self._hide_to_tray)

    def _hide_to_tray(self, needs_menu: bool = False) -> bool:
        """Hide the window behind a tray icon; False (window untouched) when there is no tray."""
        support = tray.tray_support()
        if not support.available or (needs_menu and not support.has_menu):
            return False
        try:
            self._tray.show()
        except Exception:
            logger.warning("Could not show the tray icon; keeping the window open", exc_info=True)
            return False
        self.withdraw()
        return True

    def _show_from_tray(self):
        if not self._tray.shown:
            return
        self._tray.hide()
        self.deiconify()
        self.lift()
        self.focus_force()

    def _quit_from_tray(self):
        self._show_from_tray()
        self._request_quit()

    def _show_system_check(self, quit_when_blocked: bool):
        from jasna.gui.wizard import FirstRunWizard
        FirstRunWizard(
            self,
            on_complete=lambda can_continue, all_passed: self._on_system_check_complete(
                can_continue, all_passed, quit_when_blocked
            ),
        )

    def _on_system_check_complete(self, can_continue: bool, all_passed: bool, quit_when_blocked: bool):
        """Dismissing the first-run check quits the app; dismissing a re-run only closes the dialog."""
        if not can_continue:
            if quit_when_blocked:
                self._log_panel.error(t("wizard_log_blocked"))
                self._on_close()
            return
        if all_passed:
            self._preset_manager.set_system_check_passed_version(__version__)
            self._log_panel.info(t("wizard_log_ready"))
        else:
            self._log_panel.warning(t("wizard_warnings_only"))
            
    def _on_jobs_changed(self):
        self._show_queue_position(self._queue_panel.get_jobs())
        self._update_start_button_state()
        self._save_queue()

    def _restore_saved_queue(self):
        """Runs once the log panel shows logs, before anything may save over the saved queue."""
        if self._saved_queue_lock is None:
            logger.info("Another Jasna window keeps the saved queue; this window starts with an empty queue")
            return
        self._queue_restored = True
        self._queue_panel.add_jobs(saved_queue.load_queue())

    def _offer_presets(self):
        factory, user = self._preset_manager.get_all_preset_names()
        patterns = {name: self._preset_manager.get_preset(name).output_pattern for name in factory + user}
        self._queue_panel.set_presets(patterns, self._settings_panel.get_settings().output_pattern)

    def _save_queue(self):
        if self._queue_restored:
            saved_queue.save_queue(self._queue_panel.get_jobs())

    def _show_history(self):
        HistoryDialog(
            self,
            job_history.load_history(),
            on_queue_again=lambda entry: bool(self._queue_panel.add_jobs([saved_queue.job_from_dict(entry.job)])),
            on_clear=job_history.clear_history,
        )

    def _on_output_changed(self, folder: str, pattern: str):
        self._preset_manager.set_last_output_folder(folder)
        self._preset_manager.set_last_output_pattern(pattern)

    def _open_interactive_image_restore(self):
        if self._preview_gpu_busy or (
            self._processor is not None and self._processor.is_running()
        ):
            return
        from tkinter import messagebox

        from jasna.gui.file_dialogs import ask_open_files

        settings = self._settings_panel.get_settings()
        if not valid_output_pattern(settings.output_pattern):
            messagebox.showerror(t("preset_output_pattern"), t("error_preset_output_pattern"), parent=self)
            return
        if not valid_output_pattern(self._queue_panel.get_output_pattern()):
            messagebox.showerror(t("output_pattern"), t("error_queue_output_pattern"), parent=self)
            return

        files = ask_open_files(
            parent=self,
            title=t("interactive_select_images"),
            filetypes=[
                (t("file_type_image"), file_dialog_patterns(IMAGE_EXTENSIONS)),
                (t("file_type_all"), "*.*"),
            ],
        )
        if not files:
            return

        from jasna.gui.interactive_image_restore import InteractiveImageRestoreDialog

        self._set_preview_gpu_busy(InteractiveImageRestoreDialog, True)
        try:
            InteractiveImageRestoreDialog(
                self,
                [Path(f) for f in files],
                settings,
                self._queue_panel.get_output_folder(),
                self._queue_panel.get_output_pattern(),
                on_log=lambda level, message: self._log_panel.add_log(level, message),
                on_stopped=lambda: self._set_preview_gpu_busy(InteractiveImageRestoreDialog, False),
            )
        except Exception:
            self._set_preview_gpu_busy(InteractiveImageRestoreDialog, False)
            raise

    def _open_video_player(self, path: Path | None = None):
        if self._preview_gpu_busy or (
            self._processor is not None and self._processor.is_running()
        ):
            return
        from jasna.gui.video_player import VideoPlayerDialog

        self._set_preview_gpu_busy(VideoPlayerDialog, True)
        try:
            self._video_player_dialog = VideoPlayerDialog(
                self,
                self._settings_panel.get_settings(),
                initial_path=path,
                on_closed=self._video_player_closed,
            )
        except Exception:
            self._video_player_dialog = None
            self._set_preview_gpu_busy(VideoPlayerDialog, False)
            raise

    def _edit_segments(self, job) -> None:
        if self._segment_editor is not None and self._segment_editor.winfo_exists():
            self._segment_editor.lift()
            self._segment_editor.focus_force()
            return
        self._segment_editor = None
        try:
            from jasna.gui.segment_editor import SegmentEditor

            self._segment_editor = SegmentEditor(
                self,
                job,
                self._settings_panel.get_settings,
                lambda: self._processor is not None and self._processor.is_running(),
                self._set_preview_gpu_busy,
                self._settings_panel.ltx_unavailable_reason(),
                lambda segments: self._queue_panel.on_segments_saved(job, segments),
                self._segment_editor_closed,
            )
        except Exception as exc:
            from tkinter import messagebox

            self._segment_editor = None
            logger.warning("Failed to open segment editor", exc_info=True)
            messagebox.showerror(t("segments_title"), str(exc), parent=self)

    def _segment_editor_closed(self) -> None:
        self._segment_editor = None

    def _close_segment_editor(self) -> bool:
        """Closes the open segment editor the way its own Close does and waits for its GPU
        workers to stop; False when the user keeps the editor open."""
        editor = self._segment_editor
        if editor is None:
            return True
        editor.request_close()
        if self._segment_editor is not None:
            return False
        editor.join_workers(timeout=10.0)
        return True

    def _video_player_closed(self):
        from jasna.gui.video_player import VideoPlayerDialog

        self._video_player_dialog = None
        self._set_preview_gpu_busy(VideoPlayerDialog, False)
        if self._closing_after_player:
            self._closing_after_player = False
            self.after(0, self._on_close)
        
    def _update_start_button_state(self):
        jobs = self._queue_panel.get_jobs()
        downloading = self._ltx_models.downloading or self._dlss5_runtime.downloading
        can_start = bool(jobs) and not self._preview_gpu_busy and not downloading
        if can_start:
            self._control_bar.set_start_enabled(True)
        elif self._dlss5_runtime.downloading:
            self._control_bar.set_start_enabled(False, t("dlss5_downloading", percent=self._dlss5_runtime.percent))
        elif downloading:
            self._control_bar.set_start_enabled(False, t("ltx_downloading_short"))
        elif self._preview_gpu_busy:
            self._control_bar.set_start_enabled(False, t("segments_restore_restoring"))
        else:
            self._control_bar.set_start_enabled(False, t("toast_no_files"))
        self._update_video_player_button_state()

    def _update_video_player_button_state(self) -> None:
        processing = self._processor is not None and self._processor.is_running()
        disabled = self._preview_gpu_busy or processing
        self._header_bar.set_player_enabled(not disabled)

    @property
    def _preview_gpu_busy(self) -> bool:
        return bool(self._preview_gpu_owners)

    def _set_preview_gpu_busy(self, owner: object, busy: bool) -> None:
        """Record that ``owner`` (a preview, scan or player, called from any thread) holds or gave
        back the GPU; it stays busy while any owner holds it."""
        if busy:
            self._preview_gpu_owners.add(owner)
        else:
            self._preview_gpu_owners.discard(owner)
        self._main_thread.post(self._update_start_button_state)
        
    def _on_start(self):
        if self._preview_gpu_busy or (
            self._processor is not None and self._processor.is_running()
        ):
            return
        jobs = self._queue_panel.get_jobs()
        continuing = self._processor is not None and self._processor.was_stopped and any(
            job.status is JobStatus.PENDING for job in jobs
        )
        if continuing:
            jobs = [job for job in jobs if job.status is JobStatus.PENDING]
        if not jobs:
            self._log_panel.warning(t("toast_no_files"))
            return
            
        output_folder = self._queue_panel.get_output_folder()
        output_pattern = self._queue_panel.get_output_pattern()
        settings = self._settings_panel.get_settings()
        presets = self._presets_for_this_gpu()
        runs = jobs_by_preset(settings, jobs, presets.get)
        errors = output_errors(runs, output_folder, output_pattern)
        if errors:
            self._resolve_start_block(StartBlocked(StartBlock.INVALID, tuple(errors)), settings)
            return

        for preset, run_settings, run_jobs in runs:
            blocked = self._run_blocker(preset, run_settings, run_jobs)
            if blocked is not None:
                self._resolve_start_block(blocked, run_settings)
                return

        try:
            from jasna.gui.engine_preflight import first_run_warning, run_engine_preflight

            missing = list(dict.fromkeys(
                requirement.key for _preset, run_settings, run_jobs in runs
                for requirement in run_engine_preflight(run_settings, run_jobs).missing
            ))
            if missing:
                from tkinter import messagebox

                msg = first_run_warning(missing)
                messagebox.showinfo(t("engine_first_run_title"), msg)
                self._log_panel.warning(msg)
        except Exception as e:
            self._log_panel.warning(f"Engine preflight warning failed: {e}")

        trial = any(
            run_settings.ltx_trial and any_job_uses_ltx(run_jobs, run_settings) for _preset, run_settings, run_jobs in runs
        )
        if trial:
            Toast.show(self, t("toast_ltx_trial"), "warning", rely=0.9)
            self._log_panel.warning(t("toast_ltx_trial"))
        self._control_bar.set_trial(trial)
        if not continuing:
            self._queue_panel.reset_jobs_for_run()
        
        self._header_bar.set_status("PROCESSING", Colors.STATUS_PROCESSING)
        self._control_bar.set_resumable(any(
            job_is_resumable(job, run_settings) for _preset, run_settings, run_jobs in runs for job in run_jobs
        ))
        self._control_bar.set_running(True)
        
        # Disable settings and output controls while running
        self._settings_panel.set_enabled(False)
        self._queue_panel.set_output_enabled(False)
        self._queue_panel.set_running(True)
        
        self._log_panel.info("Processing started by user")
        self._log_panel.info(f"Output folder: {output_folder}")
        self._log_panel.info(f"Default output pattern: {output_pattern}")
        self._log_panel.info(f"Files queued: {len(jobs)}")

        self._processing_start_time = time.time()
        self._last_job_ending = None
        self._run_settings, self._run_presets = settings, presets
        self._processor.start(
            self._queue_panel.job_queue,
            settings,
            output_folder,
            output_pattern,
            presets=presets,
        )
        self._update_video_player_button_state()
                
    def _run_blocker(self, preset: str | None, run_settings: AppSettings, run_jobs: list) -> StartBlocked | None:
        """What stops ``run_jobs`` from running with ``preset`` (None: the settings panel's), see ``start_blocker``."""
        blocked = start_blocker(
            run_settings,
            run_jobs,
            ltx_ready=self._settings_panel.ltx_unavailable_reason_for(run_settings) is None,
            ltx_runs_on_this_pc=self._settings_panel.ltx_runs_on_this_pc(),
            ltx_downloadable=self._ltx_models.state.downloadable,
            dlss5_installed=self._dlss5_runtime.installed,
            ltx_license=lambda: read_ltx_license(self._ltx_models.directory, run_settings),
        )
        if blocked is not None and preset is not None and blocked.block is StartBlock.OFFER_LTX_TRIAL:
            # The trial switch belongs to the settings panel; a saved preset cannot take the offer.
            blocked = StartBlocked(StartBlock.INVALID, (t("error_preset_needs_ltx_license", preset=preset),))
        return blocked

    def _preset_usable_now(self, jobs: list, preset: str | None) -> bool:
        """While the queue runs, waiting videos take ``preset`` only when it passes the Start checks; a refusal is
        shown. A preset made after Start is frozen for the run here."""
        if self._processor is None or not self._processor.is_running():
            return True
        if preset is not None and preset not in self._run_presets:
            fitted = self._presets_for_this_gpu().get(preset)
            if fitted is not None:
                self._run_presets[preset] = fitted
        preset, run_settings = job_settings(self._run_settings, preset, self._run_presets.get)
        blocked = self._run_blocker(preset, run_settings, jobs)
        if blocked is None:
            return True
        from tkinter import messagebox

        match blocked.block:
            case StartBlock.INVALID:
                reasons = blocked.errors
            case StartBlock.LTX_LOCKED:
                reasons = (t("ltx_blocked_text"),)
            case _:
                reasons = (t("error_preset_needs_stop"),)
        message = "\n".join(reasons)
        self._log_panel.error(message)
        messagebox.showerror(t("queue_preset"), message, parent=self)
        return False

    def _resolve_start_block(self, blocked: StartBlocked, settings: AppSettings) -> None:
        from tkinter import messagebox

        match blocked.block:
            case StartBlock.DOWNLOAD_LTX:
                self._ltx_models.ensure(settings, on_ready=self._on_start)
            case StartBlock.DOWNLOAD_DLSS5:
                self._dlss5_runtime.ensure(on_ready=self._on_start)
            case StartBlock.LTX_LOCKED:
                messagebox.showwarning(t("ltx_blocked_title"), t("ltx_blocked_text"))
            case StartBlock.OFFER_LTX_TRIAL:
                if messagebox.askyesno(t("ltx_license_trial_title"), t("ltx_license_trial_confirm")):
                    self._settings_panel.set_ltx_trial(True)
                    self._on_start()
            case StartBlock.INVALID:
                msg = t("error_cannot_start") + "\n\n" + "\n".join(f"- {e}" for e in blocked.errors)
                self._log_panel.error(msg)
                messagebox.showerror(t("error_start_title"), msg)

    def _on_stop(self):
        if self._processor is None or not self._processor.is_running():
            return
        self._processor.stop()
        self._log_panel.info("Processing stopped by user")

        self._header_bar.set_status("IDLE", Colors.STATUS_PENDING)
        self._control_bar.reset()
        # Start stays disabled until the worker thread has finished unwinding;
        # _handle_complete re-enables it.
        self._control_bar.set_start_enabled(False)
        self._enable_run_settings()

    def _enable_run_settings(self):
        self._settings_panel.set_enabled(True)
        self._queue_panel.set_output_enabled(True)

    def _toggle_logs(self):
        self._logs_visible = not self._logs_visible
        if self._logs_visible:
            self._log_panel.pack(fill="x", side="bottom")
        else:
            self._log_panel.pack_forget()
            
    def _on_processor_progress(self, update: ProgressUpdate):
        self._main_thread.post(lambda: self._handle_progress(update))
        
    def _handle_progress(self, update: ProgressUpdate):
        if update.license_problem:
            self._show_from_tray()
        if update.license_problem == "unofficial_key":
            XianyuQrDialog(self, unofficial_notice=True)
        elif update.license_problem:
            from tkinter import messagebox

            messagebox.showerror(t("license_problem_title"), update.message, parent=self)
        jobs = self._queue_panel.get_jobs()
        job_id = update.job_id
        position = self._show_queue_position(jobs)  # the processor set the job's status before posting

        if update.status == JobStatus.PROCESSING:
            if update.resumable is not None:
                self._control_bar.set_resumable(update.resumable)
            job = next((job for job in jobs if job.id == job_id), None)
            self._control_bar.update_progress(
                filename=job.filename if job else "",
                has_ranges=bool(job and job.snapshot_segments()),
                percent=update.progress,
                fps=update.fps,
                eta_seconds=update.eta_seconds,
                stage=update.stage,
            )
            self._tray.set_title(f"Jasna - {update.progress:.0f}% ({position}/{len(jobs)})")
            self._queue_panel.set_running(True, processing_job_id=job_id)
        self._queue_panel.update_job_status(
            job_id,
            update.status,
            update.progress / 100.0,
            update.fps,
            update.eta_seconds,
            stage=update.stage,
        )
        if update.status is not JobStatus.PROCESSING:
            self._last_job_ending = update.status
            if update.status in (JobStatus.SKIPPED, JobStatus.ERROR):
                self._control_bar.set_job_ended(t("job_skipped" if update.status is JobStatus.SKIPPED else "job_error"))
            self._save_queue()

    def _show_queue_position(self, jobs: list[JobItem]) -> int:
        position = queue_position(jobs)
        self._control_bar.set_queue_position(position, len(jobs))
        return position
            
    def _on_processor_log(self, level: str, message: str):
        self._main_thread.post(lambda: self._log_panel.add_log(level, message))
        
    def _on_processor_complete(self, queue_finished: bool):
        self._main_thread.post(lambda: self._handle_complete(queue_finished))

    def _handle_complete(self, queue_finished: bool):
        self._header_bar.set_status("IDLE", Colors.STATUS_PENDING)
        self._tray.set_title("Jasna")
        if not queue_finished:
            self._control_bar.reset()
        elif self._last_job_ending is JobStatus.COMPLETED:
            elapsed_seconds = time.time() - self._processing_start_time if self._processing_start_time else 0.0
            self._control_bar.set_completed(elapsed_seconds)
            self._log_panel.info("All jobs completed")
        else:
            self._control_bar.set_running(False)  # the bar keeps showing how the last job ended
            self._log_panel.info("All jobs completed")
        self._update_start_button_state()
        self._enable_run_settings()
        self._queue_panel.set_running(False)
        self._start_ltx_worker_ahead()
        if queue_finished:
            self._run_post_export_action()

    def _start_ltx_worker_ahead(self):
        """While the app is idle and the settings panel restores with a licensed LTX model, start
        the LTX worker of a release build, so the first job or preview finds it running. It holds
        no GPU memory until then; a job without LTX stops it (``LtxJob.open``)."""
        # shortcut: checked at app start and after a queue, not when the model is switched to LTX
        # in between; hook the settings change if that first job's wait gets reported.
        if not is_frozen():
            return
        settings = self._settings_panel.get_settings()
        if ltx_worker_starts_ahead(
            settings,
            ltx_ready=self._settings_panel.ltx_unavailable_reason_for(settings) is None,
            ltx_license=lambda: read_ltx_license(self._ltx_models.directory, settings),
        ):
            from jasna.protection import start_ltx_worker_ahead

            start_ltx_worker_ahead()

    def _run_post_export_action(self):
        from jasna.post_export_action import (
            POST_EXPORT_ACTION_NONE,
            POST_EXPORT_ACTION_SHUTDOWN,
            SHUTDOWN_COUNTDOWN_SECONDS,
            run_post_export_action_safely,
        )

        settings = self._settings_panel.get_settings()
        action = settings.post_export_action
        if action == POST_EXPORT_ACTION_NONE:
            return
        if action == POST_EXPORT_ACTION_SHUTDOWN:
            self._log_panel.info(f"Shutting down in {SHUTDOWN_COUNTDOWN_SECONDS} seconds")
            self._show_from_tray()
            ShutdownCountdownDialog(
                self,
                SHUTDOWN_COUNTDOWN_SECONDS,
                on_expired=lambda: run_post_export_action_safely(action, "", self._log_panel.error),
                on_cancelled=lambda: self._log_panel.info("Shutdown cancelled by user"),
            )
            return
        self._log_panel.info(f"Running post-export action: {action}")
        run_post_export_action_safely(action, settings.post_export_command, self._log_panel.error)


def run_gui():
    """Entry point to run the GUI application."""
    from jasna.bootstrap import configure_process
    configure_process()
    unusable_gpu = limit_cuda_to_chosen_gpu()

    # Set up basic logging - will be connected to GUI after app creation
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[logging.StreamHandler()]  # Temporary console output
    )
    from jasna.media.ffmpeg_log import log_ffmpeg_errors
    log_ffmpeg_errors()

    scaling.activate_static_dpi(_MIN_WINDOW_SIZE)

    if os.environ.get("JASNA_GUI_FONT_PROBE") == "1":
        root = ctk.CTk()
        try:
            status = inspect_font_backend(root)
            print(font_backend_status_json(status), flush=True)
            raise SystemExit(0 if font_backend_problem(status) is None else 1)
        finally:
            root.destroy()

    try:
        app = JasnaApp()
    except GuiFontBackendError as error:
        print(error, file=sys.stderr)
        return
    
    install_gui_logging(app._main_thread, app._log_panel)
    if unusable_gpu is not None:
        logger.warning("The graphics card picked in Options can't be used (%s); Jasna picks one itself", unusable_gpu)

    app.mainloop()

    os_utils.exit_without_joining_threads()
