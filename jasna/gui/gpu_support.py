# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""What this PC's GPU can run, and fitting saved settings to it."""

import sys
from dataclasses import dataclass, replace

from jasna.accelerator import AcceleratorVendor
from jasna.gui.models import AppSettings
from jasna.media.video_decoder import decode_backends
from jasna.session_config import DecodeBackendName
from jasna.session_factory import secondary_restorations_for, upscale_models_for


def offered_decode_backends(vendor: AcceleratorVendor | None) -> tuple[DecodeBackendName, ...]:
    """The decoders the GUI offers: those that work, without "pyav-hw" off NVIDIA, where Auto
    already uses the FFmpeg hardware decoder."""
    if vendor in (None, AcceleratorVendor.NVIDIA):
        return decode_backends(vendor)
    return tuple(backend for backend in decode_backends(vendor) if backend != "pyav-hw")


@dataclass(frozen=True)
class GpuSupport:
    vendor: AcceleratorVendor
    blackwell: bool
    frame_generation: bool


def fit_to_gpu(settings: AppSettings, gpu: GpuSupport) -> AppSettings:
    """``settings`` (a saved preset) with each choice this GPU cannot use set back to its default:
    LTX fast mode, the video decoder, the whole-video upscaler, the secondary restorer and frame
    generation."""
    return replace(
        settings,
        ltx_fast=settings.ltx_fast and gpu.blackwell,
        decode_backend=settings.decode_backend if settings.decode_backend in offered_decode_backends(gpu.vendor) else "auto",
        upscale_model=(
            settings.upscale_model if settings.upscale_model in upscale_models_for(gpu.vendor, sys.platform) else "none"
        ),
        secondary_restoration=(
            settings.secondary_restoration
            if settings.secondary_restoration in secondary_restorations_for(gpu.vendor)
            else "none"
        ),
        frame_generation=settings.frame_generation if gpu.frame_generation else "none",
    )
