# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Which LTX models the GUI can run, and the one download that fetches a missing model."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from jasna import system_requirements
from jasna.accelerator import AcceleratorVendor
from jasna.gui.download_worker import start_download
from jasna.license_status import read_license_info
from jasna.locales import t
from jasna.gui.models import AppSettings
from jasna.gui.queues import MainThreadCalls
from jasna import downloads
from jasna.downloads import DownloadableFile
from jasna.ltx import model_files
from jasna.ltx.downloads import ltx_sources
from jasna.ltx.model_files import LTX_MODELS, MODELS_WITH_PREVIOUS_RELEASE
from jasna.license_api import ltx_driver_mismatch, protection_available
from jasna.session_config import LTX_DEFAULT_MODEL, LTX_TIME_VS_DEFAULT, LtxModelName, LtxVaeName, ltx_speed_ratio

Variant = tuple[LtxModelName, bool]

_V1_SUFFIX = "_v1"
_GOOD_QUALITY_MODEL: LtxModelName = "distilled4"


def ltx_entry(model: LtxModelName, previous: bool) -> str:
    """The LTX model menu entry of ``model`` and its release: ``<model>_v1`` for the previous release
    of a model that has a newer one; a model with only one release is its own entry."""
    return f"{model}{_V1_SUFFIX}" if previous and model in MODELS_WITH_PREVIOUS_RELEASE else model


def ltx_entry_choice(entry: str) -> tuple[LtxModelName, bool]:
    """(model, previous release) of an LTX model menu entry."""
    model = entry.removesuffix(_V1_SUFFIX)
    return model, model != entry


def ltx_is_v1(model: LtxModelName, previous: bool) -> bool:
    return previous or model not in MODELS_WITH_PREVIOUS_RELEASE


def _ltx_display_name(model: LtxModelName, previous: bool) -> str:
    """The model's name, with "v1" for an older model, e.g. "Basic Quality v1"."""
    name = t("ltx_model_quality", name=t(f"ltx_model_{model}"))
    return t("ltx_model_v1", name=name) if ltx_is_v1(model, previous) else name


def ltx_model_name(model: LtxModelName, previous: bool) -> str:
    """The model as the segment editor and download prompts name it, e.g. "LTX (Basic Quality v1)"."""
    return t("model_ltx_variant", name=_ltx_display_name(model, previous))


def ltx_model_columns(model: LtxModelName, previous: bool) -> tuple[str, str]:
    """Short model name and speed relative to the recommended model."""
    version = "v1" if ltx_is_v1(model, previous) else "v2"
    quality = t(f"ltx_model_{model}")
    name = f"{version}   {quality}"
    if model == LTX_DEFAULT_MODEL:
        return name, t("ltx_speed_same" if previous else "ltx_model_recommended")
    direction = "faster" if LTX_TIME_VS_DEFAULT[model] < 1 else "slower"
    return name, t(f"ltx_speed_{direction}", ratio=ltx_speed_ratio(model))


def ltx_model_option(model: LtxModelName, previous: bool) -> str:
    return "  ·  ".join(ltx_model_columns(model, previous))


def ltx_model_tooltip(model: LtxModelName, previous: bool) -> str:
    return t(
        f"tip_model_ltx_{ltx_entry(model, previous)}",
        name=_ltx_display_name(model, previous),
        standard=_ltx_display_name(LTX_DEFAULT_MODEL, False),
        good=_ltx_display_name(_GOOD_QUALITY_MODEL, False),
        ratio=ltx_speed_ratio(model),
    )


@dataclass(frozen=True)
class LtxInstallState:
    """The files each (model, fast) variant still needs with the chosen VAE and model release, and
    whether they can be downloaded."""

    missing: Mapping[Variant, tuple[DownloadableFile, ...]]
    downloadable: bool

    def installed(self, model: LtxModelName, fast: bool) -> bool:
        return not self.missing[(model, fast)]

    def usable(self, model: LtxModelName, fast: bool) -> bool:
        return self.downloadable or self.installed(model, fast)


def read_install_state(
    directory: Path, encoder: LtxVaeName, decoder: LtxVaeName, previous: bool
) -> LtxInstallState:
    variants = [(model, fast) for model in LTX_MODELS for fast in (False, True)]
    return LtxInstallState(
        {
            (model, fast): tuple(
                model_files.missing_downloads(
                    directory, model, fast=fast, previous=previous, encoder=encoder, decoder=decoder
                )
            )
            for model, fast in variants
        },
        protection_available(),
    )


def settings_install_state(directory: Path, settings: AppSettings) -> LtxInstallState:
    """The install state with the VAE choice and model release of ``settings``: a queued video's
    preset may choose other files than the settings panel shows."""
    return read_install_state(
        directory, settings.ltx_vae_encoder, settings.ltx_vae_decoder, settings.ltx_previous_models
    )


def card_unavailable_reason(vendor: AcceleratorVendor | None, *, gpu_runs_ltx: bool) -> str | None:
    """Locale key saying why the LTX card cannot be picked; ``vendor`` is None until the GPU is known.
    ``gpu_runs_ltx``: what ``session_factory.ltx_unavailable_reason`` said of the GPU.
    Without model files LTX still runs as a trial."""
    if vendor is AcceleratorVendor.CPU:
        return "model_ltx_needs_nvidia"
    if not gpu_runs_ltx:
        return "model_ltx_needs_newer_amd" if vendor is AcceleratorVendor.AMD else "model_ltx_needs_nvidia"
    if system_requirements.old_linux_kernel_for_ltx() is not None:
        return "model_ltx_needs_newer_linux"
    return None


def reason_text(reason: str) -> str:
    """The text of a locale key saying why LTX cannot run; the kernel note quotes ``LTX_MIN_LINUX_KERNEL``."""
    return t(reason, kernel=".".join(map(str, system_requirements.LTX_MIN_LINUX_KERNEL)))


def trial_only(state: LtxInstallState) -> bool:
    """No LTX model can run here, so only a trial run is possible."""
    return not any(state.usable(model, fast) for model in LTX_MODELS for fast in (False, True))


def run_unavailable_reason(
    state: LtxInstallState,
    model: LtxModelName,
    fast: bool,
    vendor: AcceleratorVendor | None,
    *,
    trial: bool,
    gpu_runs_ltx: bool,
) -> str | None:
    """Locale key saying why LTX cannot restore right now with this variant."""
    if (reason := card_unavailable_reason(vendor, gpu_runs_ltx=gpu_runs_ltx)) is not None:
        return reason
    if trial:
        return None
    if state.installed(model, fast):
        return None
    return "model_ltx_not_downloaded" if state.downloadable else "model_ltx_not_installed"


def license_blocked() -> bool:
    """Whether the activation service locked LTX on this License code because a modified Jasna ran with it."""
    if not protection_available():
        return False
    from jasna.protection.license_store import ltx_blocked

    return ltx_blocked()


def license_missing(
    directory: Path, model: LtxModelName, fast: bool, previous: bool, encoder: LtxVaeName, decoder: LtxVaeName
) -> bool:
    """Whether the installed ``model`` needs a license this PC lacks. Verifies the stored
    license only; reads no model data."""
    if not protection_available():
        names = model_files.bundle_names(model, fast=fast, previous=previous, encoder=encoder, decoder=decoder)
        return not all((directory / name).is_file() for name in names)
    from jasna.protection import ProtectionError

    try:
        if model_files.needs_license(
            directory, model, fast=fast, previous=previous, encoder=encoder, decoder=decoder
        ):
            if not read_license_info()[0]:
                return True
            from jasna.protection.protected_tensors import check_saved_ltx_license

            check_saved_ltx_license()
    except ProtectionError:
        return True
    return False


class LtxModels:
    """The install state plus the single running download. UI glue: it asks with a message
    box and runs the download on a worker thread, reporting back on the main thread."""

    def __init__(self, directory: Path, main_thread: MainThreadCalls, on_change: Callable[[], None]) -> None:
        self.directory = directory
        self._main_thread = main_thread
        self._on_change = on_change
        self._file_choice: tuple[LtxVaeName, LtxVaeName, bool] = ("auto", "auto", False)
        self.state = read_install_state(directory, *self._file_choice)
        self.percent: int | None = None
        self.gpu_runs_ltx = True  # until the CUDA warm-up reports the GPU

    @property
    def downloading(self) -> bool:
        return self.percent is not None

    def set_file_choice(self, encoder: LtxVaeName, decoder: LtxVaeName, previous: bool) -> None:
        """Check the files of this VAE choice and model release from now on."""
        if (encoder, decoder, previous) != self._file_choice:
            self._file_choice = (encoder, decoder, previous)
            self.state = read_install_state(self.directory, encoder, decoder, previous)

    def ensure(self, settings: AppSettings, *, on_ready: Callable[[], None]) -> bool:
        """True when the LTX files ``settings`` choose are installed, or the user agreed to
        download them and the download started (``on_ready`` runs after it succeeds); False otherwise."""
        from tkinter import messagebox

        state = settings_install_state(self.directory, settings)
        model = settings.ltx_model
        files = state.missing[(model, settings.ltx_fast)]
        if not files:
            return True
        if self.downloading or not state.downloadable:
            return False
        mismatch = ltx_driver_mismatch()
        if mismatch is not None:
            messagebox.showerror(t("ltx_download_title"), t(
                "ltx_driver_mismatch", path=mismatch.path, library=mismatch.library_version,
                driver=mismatch.driver_version))
            return False
        name = ltx_model_name(model, settings.ltx_previous_models)
        confirm_key = (
            "ltx_update_confirm" if any((self.directory / file.name).is_file() for file in files)
            else "ltx_download_confirm"
        )
        if not messagebox.askyesno(
            t("ltx_download_title"), t(confirm_key, model=name, size=downloads.download_size_text(list(files)))
        ):
            return False
        self.percent = 0
        self._on_change()
        sources = ltx_sources(downloads.mirror_preferred())
        start_download(
            lambda progress: downloads.download_files(self.directory, list(files), progress, sources=sources),
            lambda percent: self._main_thread.post(lambda: self._set_percent(percent)),
            lambda error: self._main_thread.post(lambda: self._finish(error, on_ready)),
        )
        return True

    def _set_percent(self, percent: int) -> None:
        self.percent = percent
        self._on_change()

    def _finish(self, error: str | None, on_ready: Callable[[], None]) -> None:
        from tkinter import messagebox

        self.percent = None
        self.state = read_install_state(self.directory, *self._file_choice)
        self._on_change()
        if error:
            messagebox.showerror(t("ltx_download_title"), t("ltx_download_failed", message=error))
        else:
            on_ready()
