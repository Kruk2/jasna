# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The NVIDIA GPU a launch runs on: the GUI's Options pick or the CLI's ``--device cuda:N``."""
from __future__ import annotations

import argparse
import logging
from jasna import nvidia_gpus
from jasna.rocm_bootstrap import is_rocm_build
from jasna.user_settings import read_settings, setting

logger = logging.getLogger(__name__)

GPU_SETTING = "gpu"
AUTOMATIC_GPU = ""


def limit_cuda_to_chosen_gpu() -> str | None:
    """Show CUDA only the graphics card picked in Options, so everything Jasna runs uses it as cuda:0.
    Must run before CUDA starts. Returns why that card can't be used (gone, or left out of the user's
    ``CUDA_VISIBLE_DEVICES``), with CUDA left as it is."""
    chosen = setting(read_settings(), GPU_SETTING, AUTOMATIC_GPU)
    if chosen == AUTOMATIC_GPU:
        return None
    try:
        nvidia_gpus.limit_cuda_to(chosen)
    except nvidia_gpus.MissingGpuError as error:
        return str(error)
    return None


def cli_device_index(argv: list[str]) -> int | None:
    """The GPU an explicit ``--device cuda[:N]`` in ``argv`` asks for; None without one or for another device."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--device")
    device = parser.parse_known_args(argv)[0].device
    if device is None:
        return None
    kind, _, index = device.partition(":")
    if kind != "cuda" or not (index == "" or index.isdecimal()):
        return None
    return int(index or 0)


def limit_cuda_at_launch(argv: list[str], *, cli: bool) -> None:
    """Apply the launch's GPU choice before anything starts CUDA: release builds start it while their runtime
    initializes, before the GUI or CLI set it up. The GUI and CLI apply it again later (a no-op then) and report a
    card that can't be used. AMD builds pick their adapters in ``rocm_bootstrap``."""
    if is_rocm_build():
        return
    if cli:
        index = cli_device_index(argv[1:])
        if index is not None:
            _limit_quietly(index)
    else:
        limit_cuda_to_chosen_gpu()


def _limit_quietly(gpu: int) -> None:
    try:
        nvidia_gpus.limit_cuda_to(gpu)
    except nvidia_gpus.MissingGpuError as error:
        logger.debug("GPU %s left for the CLI to refuse: %s", gpu, error)
