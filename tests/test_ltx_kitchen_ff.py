"""The INT8 feed-forward on comfy-kitchen's ConvRot int8 linear (``jasna.ltx.kitchen_ff``)."""

from __future__ import annotations

import pytest
import torch

from jasna.ltx import kernel_policy, kitchen_ff


@pytest.mark.parametrize("value, opted_out", [(None, False), ("1", False), ("0", True)])
def test_the_environment_switch_opts_out_only_on_zero(monkeypatch, value, opted_out):
    if value is None:
        monkeypatch.delenv(kitchen_ff.ENVIRONMENT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(kitchen_ff.ENVIRONMENT_VARIABLE, value)
    assert kitchen_ff.opted_out() is opted_out


@pytest.mark.parametrize("architecture, triton, expected", [((8, 0), (3, 7), True), ((8, 0), (3, 9), True), ((8, 6), (3, 7), False), ((8, 6), (3, 9), True), ((8, 9), (3, 7), False), ((8, 9), (3, 9), True), ((12, 0), (3, 9), False), ("gfx1201", (3, 9), False)])
def test_only_listed_gpus_take_the_kitchen_feed_forward(monkeypatch, architecture, triton, expected):
    monkeypatch.setattr(kernel_policy, "gpu_architecture", lambda device: architecture)
    monkeypatch.setattr(kernel_policy, "triton_version", lambda: triton)
    assert kitchen_ff.supports(torch.device("cuda")) is expected
    assert kitchen_ff.supports(torch.device("cpu")) is False


@pytest.mark.parametrize("value, enabled", [(None, True), ("0", False)])
def test_a_supported_gpu_runs_it_unless_opted_out(monkeypatch, value, enabled):
    monkeypatch.setattr(kernel_policy, "gpu_architecture", lambda device: (8, 0))
    if value is None:
        monkeypatch.delenv(kitchen_ff.ENVIRONMENT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(kitchen_ff.ENVIRONMENT_VARIABLE, value)
    assert kitchen_ff.enabled(torch.device("cuda")) is enabled
