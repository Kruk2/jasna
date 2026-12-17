# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from jasna.gui.models import AppSettings, JobItem
from jasna.gui.video_session import GUI_DEVICE

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import torch

    from jasna.engine_compiler import EngineCompilationRequest


@dataclass(frozen=True)
class EngineRequirement:
    key: str
    paths: tuple[Path, ...]
    exists: bool


@dataclass(frozen=True)
class EnginePreflightResult:
    requirements: tuple[EngineRequirement, ...]

    @property
    def missing(self) -> tuple[EngineRequirement, ...]:
        return tuple(r for r in self.requirements if not r.exists)


def first_run_warning(missing_keys: Sequence[str]) -> str:
    """The note shown before a run that first has to build the engines named by ``missing_keys``."""
    from jasna.locales import t

    missing_lines = "\n".join(f"- {t(f'engine_name_{key}')}" for key in missing_keys)
    return f"{t('engine_first_run_body')}\n\n{t('engine_first_run_missing')}\n{missing_lines}"


def _engine_on_disk(path: Path, gpu: str) -> bool:
    """Whether the engine at ``path`` exists, or its legacy file the run renames to it."""
    from jasna.engine_paths import legacy_engine_path

    return path.is_file() or legacy_engine_path(path, gpu).is_file()


def _requested_engine_files(request: EngineCompilationRequest, device: torch.device, gpu: str) -> dict[str, tuple[Path, ...]]:
    """The engine files of ``request`` by their ``engine_name_*`` key."""
    from jasna.engine_paths import (
        basicvsrpp_tensorrt_on_device,
        expected_unet4x_engine_path,
        get_basicvsrpp_sub_engine_paths,
    )
    from jasna.mosaic.detection_registry import detection_engine_path, is_rfdetr_model
    from jasna.upscale.network import UPSCALE_NETWORKS, network_engine_path

    files = {}
    if request.detection:
        files["rfdetr" if is_rfdetr_model(request.detection_model_name) else "yolo"] = (detection_engine_path(
            request.detection_model_name, Path(request.detection_model_path), request.detection_batch_size,
            fp16=request.fp16, gpu=gpu,
        ),)
    if basicvsrpp_tensorrt_on_device(device, requested=request.basicvsrpp, fp16=request.fp16):
        files["basicvsrpp"] = tuple(
            Path(path) for path in get_basicvsrpp_sub_engine_paths(request.basicvsrpp_model_path, request.fp16, gpu).values()
        )
    if request.unet4x:
        files["unet_4x"] = (expected_unet4x_engine_path(fp16=request.fp16, gpu=gpu),)
    if request.upscale_model:
        network = UPSCALE_NETWORKS[request.upscale_model]
        files[request.upscale_model] = tuple(
            network_engine_path(network, size, fp16=request.fp16, gpu=gpu) for size in request.upscale_input_sizes
        )
    return files


def run_engine_preflight(settings: AppSettings, jobs: Sequence[JobItem]) -> EnginePreflightResult:
    """The TensorRT engines the run of ``jobs`` with ``settings`` compiles, and whether each exists."""
    import torch

    from jasna.accelerator import cuda_arch_name, is_nvidia_device
    from jasna.gui.processor import job_config
    from jasna.media.media_files import is_image
    from jasna.media.probe import get_video_meta_data
    from jasna.segments import job_models
    from jasna.session_factory import engine_requests
    from jasna.upscale.network import UPSCALE_NETWORKS

    device = torch.device(GUI_DEVICE)
    if not is_nvidia_device(device) or not torch.cuda.is_available():
        # Only NVIDIA GPUs run TensorRT engines; AMD runs every model through PyTorch.
        return EnginePreflightResult(requirements=())
    gpu = cuda_arch_name(device)
    config = job_config(settings)
    files: dict[str, dict[Path, None]] = {}
    for job in jobs:
        source_size = None
        if not is_image(job.path) and config.upscale_model in UPSCALE_NETWORKS:
            try:
                metadata = get_video_meta_data(str(job.path))
            except Exception as error:  # an unreadable video reports itself when its job runs
                logger.warning("Engine check skipped the upscaler of %s: %s", job.path.name, error)
            else:
                source_size = (int(metadata.video_width), int(metadata.video_height))
        models = job_models(settings.restoration_model, job.snapshot_segments())
        for request in engine_requests(config, models, source_size):
            for key, paths in _requested_engine_files(request, device, gpu).items():
                files.setdefault(key, {}).update(dict.fromkeys(paths))
    return EnginePreflightResult(requirements=tuple(
        EngineRequirement(key=key, paths=tuple(paths), exists=all(_engine_on_disk(path, gpu) for path in paths))
        for key, paths in files.items()
    ))
