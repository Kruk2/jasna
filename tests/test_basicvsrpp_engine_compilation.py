# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import jasna.restorer.basicvsrpp_sub_engines as sub
from jasna.engine_paths import (
    basicvsrpp_runs_on_tensorrt,
    basicvsrpp_tensorrt_on_device,
    get_basicvsrpp_sub_engine_paths,
)

GiB = 1024**3


def _model_path(tmp_path: Path) -> str:
    (tmp_path / "model_weights").mkdir(parents=True, exist_ok=True)
    return str(tmp_path / "model_weights" / "model.pth")


@pytest.mark.parametrize(
    ("facts", "tensorrt"),
    [
        ({}, True),
        ({"requested": False}, False),
        ({"nvidia": False}, False),
        ({"fp16": False}, False),
        ({"total_vram_bytes": 4 * GiB - 1}, False),
    ],
    ids=["4-gib-nvidia-fp16", "not-requested", "off-nvidia", "fp32", "under-4-gib"],
)
def test_basicvsrpp_runs_on_tensorrt_only_when_asked_on_a_4_gib_nvidia_gpu_in_fp16(facts, tensorrt) -> None:
    facts = {"requested": True, "nvidia": True, "fp16": True, "total_vram_bytes": 4 * GiB, **facts}

    assert basicvsrpp_runs_on_tensorrt(**facts) is tensorrt


@pytest.mark.parametrize(
    ("hip", "cuda", "total_memory", "fp16", "tensorrt"),
    [
        (None, "13.0", 24 << 30, True, True),
        ("7.15.26333", None, 24 << 30, True, False),
        (None, "13.0", (4 << 30) - 1, True, False),
        (None, "13.0", 24 << 30, False, False),
    ],
    ids=["nvidia", "amd", "under-4-gib", "fp32"],
)
def test_basicvsrpp_runs_on_tensorrt_only_on_a_device_it_fits(
    monkeypatch, cuda_total_memory, hip, cuda, total_memory, fp16, tensorrt
) -> None:
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cuda_total_memory(total_memory)

    assert basicvsrpp_tensorrt_on_device("cuda:0", requested=True, fp16=fp16) is tensorrt


def test_compile_skips_when_all_sub_engines_exist(
    monkeypatch, tmp_path: Path, cuda_capability, cuda_total_memory
) -> None:
    cuda_capability((8, 9))
    cuda_total_memory(24 * GiB)
    monkeypatch.setattr(sub.torch.cuda, "is_available", lambda: True)
    monkeypatch.chdir(tmp_path)
    model_path = _model_path(tmp_path)
    for p in get_basicvsrpp_sub_engine_paths(model_path, True, "sm89").values():
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        Path(p).write_text("engine", encoding="utf-8")

    assert sub.compile_basicvsrpp_engines(model_path, torch.device("cuda:0"), True) is True


@pytest.mark.parametrize(
    ("device", "vram_gb", "fp16", "hip"),
    [
        ("cuda:0", 3.0, True, None),
        ("cuda:0", 32.0, False, None),
        ("cpu", 32.0, True, None),
        ("cuda:0", 32.0, True, "7.1"),
    ],
    ids=["low-vram", "fp32", "off-cuda", "amd"],
)
def test_compile_skips(
    monkeypatch, tmp_path: Path, cuda_capability, cuda_total_memory, device, vram_gb, fp16, hip
) -> None:
    cuda_capability((8, 9))
    cuda_total_memory(int(vram_gb * GiB))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sub.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr("jasna.models.basicvsrpp.inference.load_model", lambda *_args: pytest.fail("loaded the model"))

    assert sub.compile_basicvsrpp_engines(_model_path(tmp_path), torch.device(device), fp16) is False
