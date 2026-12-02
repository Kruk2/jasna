import os
import sys
from contextlib import nullcontext
from unittest.mock import patch

import torch

from factories import cli_args, cli_environment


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
        patch("jasna.accelerator.device_context", side_effect=record_device),
        patch("torch.cuda.Stream"),
        patch.object(sys, "argv", ["jasna", *cli_args(tmp_path, "--device", "cuda:1")]),
    ):
        main()

    assert checked == [("cuda:0", "1")]
    assert torch.device("cuda:0") in devices
    assert pipeline_cls.call_args.kwargs["session"].device == torch.device("cuda:0")
