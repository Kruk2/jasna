# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import os

import pytest

from jasna import nvidia_gpus, rocm_bootstrap
from jasna.gpu_choice import cli_device_index, limit_cuda_at_launch, limit_cuda_to_chosen_gpu
from jasna.nvidia_gpus import limit_cuda_to, parse_nvidia_smi
from jasna.user_settings import update_settings

SMI = "GPU-5090, NVIDIA GeForce RTX 5090, 3, 10, 32607\nGPU-4090, NVIDIA GeForce RTX 4090, 0, 2, 24564\n"


@pytest.fixture
def two_nvidia_gpus(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setattr(nvidia_gpus, "read_nvidia_gpus", lambda timeout: parse_nvidia_smi(SMI))


@pytest.mark.parametrize(
    ("argv", "index"),
    [
        (["--input", "a.mp4", "--device", "cuda:1"], 1),
        (["--device=cuda:2"], 2),
        (["--device", "cuda"], 0),
        (["--input", "a.mp4"], None),
        (["--device", "cpu"], None),
        (["--device", "cuda:x"], None),
        (["--dev", "cuda:1"], None),
    ],
    ids=["index", "equals", "no-index", "absent", "cpu", "bad-index", "abbreviated"],
)
def test_cli_device_index_reads_an_explicit_cuda_device(argv, index):
    assert cli_device_index(argv) == index


def test_cli_launch_limit_survives_the_cli_setup_limiting_again(two_nvidia_gpus):
    limit_cuda_at_launch(["jasna", "--input", "a.mp4", "--device", "cuda:1"], cli=True)
    limit_cuda_to(1)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"


def test_gui_launch_limit_survives_the_gui_setup_limiting_again(two_nvidia_gpus, user_config_dir):
    update_settings(gpu="GPU-4090")

    limit_cuda_at_launch(["jasna"], cli=False)

    assert limit_cuda_to_chosen_gpu() is None
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-4090"


def test_cli_launch_leaves_a_missing_gpu_for_the_cli_to_refuse(two_nvidia_gpus):
    limit_cuda_at_launch(["jasna", "--device", "cuda:5"], cli=True)

    assert "CUDA_VISIBLE_DEVICES" not in os.environ
    with pytest.raises(nvidia_gpus.MissingGpuError, match="no such GPU"):
        limit_cuda_to(5)


def test_amd_build_leaves_adapter_choice_to_rocm_bootstrap(two_nvidia_gpus, monkeypatch, user_config_dir):
    update_settings(gpu="GPU-4090")
    monkeypatch.setattr(rocm_bootstrap, "find_spec", lambda name: object() if name == "_rocm_sdk_core" else None)

    limit_cuda_at_launch(["jasna"], cli=False)
    limit_cuda_at_launch(["jasna", "--device", "cuda:1"], cli=True)

    assert "CUDA_VISIBLE_DEVICES" not in os.environ


@pytest.mark.parametrize("value", [None, ["GPU-4090"]], ids=["null", "list"])
def test_hand_edited_gpu_setting_runs_on_the_automatic_gpu(two_nvidia_gpus, user_config_dir, value):
    update_settings(gpu=value)

    assert limit_cuda_to_chosen_gpu() is None
    assert "CUDA_VISIBLE_DEVICES" not in os.environ
