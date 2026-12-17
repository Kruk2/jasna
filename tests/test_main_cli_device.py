# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import os
import sys
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from factories import cli_args, cli_environment
from jasna.nvidia_gpus import parse_nvidia_smi

TWO_GPUS = "GPU-5080, NVIDIA GeForce RTX 5080, 0, 0, 16303\nGPU-3060, NVIDIA GeForce RTX 3060, 0, 0, 12288\n"


def test_cli_shows_cuda_only_the_chosen_device_and_runs_on_it_as_cuda_0(tmp_path, nvidia_vendor, monkeypatch) -> None:
    from jasna.main import main

    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    devices = []
    checked = []

    def record_device(device):
        devices.append(torch.device(device))
        return nullcontext()

    def check_gpu(device):
        checked.append((device, os.environ["CUDA_VISIBLE_DEVICES"]))
        return True, "Fake GPU"

    with (
        cli_environment() as pipeline_cls,
        patch("jasna.main.check_supported_gpu", side_effect=check_gpu),
        patch("jasna.nvidia_gpus.read_nvidia_gpus", return_value=parse_nvidia_smi(TWO_GPUS)),
        patch("jasna.accelerator.device_context", side_effect=record_device),
        patch("torch.cuda.Stream"),
        patch.object(sys, "argv", ["jasna", *cli_args(tmp_path, "--device", "cuda:1")]),
    ):
        main()

    assert checked == [("cuda:0", "1")]
    assert torch.device("cuda:0") in devices
    assert pipeline_cls.call_args.kwargs["session"].device == torch.device("cuda:0")


def test_cli_refuses_a_device_this_pc_does_not_have(tmp_path, nvidia_vendor, monkeypatch) -> None:
    from jasna.main import main

    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    one_gpu = parse_nvidia_smi(TWO_GPUS.splitlines()[0])
    with (
        cli_environment() as pipeline_cls,
        patch("jasna.nvidia_gpus.read_nvidia_gpus", return_value=one_gpu),
        patch.object(sys, "argv", ["jasna", *cli_args(tmp_path, "--device", "cuda:1")]),
        pytest.raises(SystemExit, match="--device cuda:1: this PC has no such GPU; its GPUs: NVIDIA GeForce RTX 5080$"),
    ):
        main()

    assert not pipeline_cls.called
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
