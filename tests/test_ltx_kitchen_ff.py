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


class _RecordingKitchen:
    """comfy-kitchen's two calls the feed-forward makes, as row-wise stand-ins that record their shapes."""

    def __init__(self):
        self.norms, self.ups, self.downs = [], [], []

    def rms_adaln(self, x, scale, shift, eps):
        self.norms.append((x.shape[1], float(scale.flatten()[0]), float(shift.flatten()[0])))
        return x + scale + shift

    def int8_linear(self, x, qdata, scales, bias, *, convrot, convrot_groupsize, input_act=None, residual=None, residual_scale=None):
        assert convrot and convrot_groupsize == kitchen_ff.ROT_SIZE
        if input_act is None:
            self.ups.append(tuple(x.shape))
            return x.repeat(1, 4)
        self.downs.append((tuple(x.shape), tuple(residual.shape), float(residual_scale[0])))
        return residual + residual_scale * x[:, : residual.shape[1]]


@pytest.mark.parametrize("half, chunk_rows", [(10, 4), (8, 4), (3, 4), (10, 100)])
def test_the_feed_forward_runs_each_half_in_row_chunks_with_that_halfs_modulation_and_gate(half, chunk_rows):
    width = 8
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(2 * half, width, generator=generator)
    shift, scale, gate = torch.tensor([[1.0], [2.0]]).expand(2, width), torch.tensor([[3.0], [4.0]]).expand(2, width), torch.tensor([[5.0], [6.0]]).expand(2, width)
    kitchen = _RecordingKitchen()
    out = kitchen_ff._feed_forward_chunks(kitchen, x, shift, scale, gate, None, None, None, None, None, None, chunk_rows)

    sizes = [min(chunk_rows, half - start) for start in range(0, half, chunk_rows)]
    assert [rows for rows, _, _ in kitchen.norms] == sizes * 2
    assert [shape[0] for shape in kitchen.ups] == sizes * 2
    assert [rows[0] for rows, _, _ in kitchen.downs] == sizes * 2
    assert max(shape[0] for shape in kitchen.ups) <= chunk_rows  # the hidden activation never spans more than a chunk
    assert [(s, h) for _, s, h in kitchen.norms] == [(3.0, 1.0)] * len(sizes) + [(4.0, 2.0)] * len(sizes)
    assert [g for _, _, g in kitchen.downs] == [5.0] * len(sizes) + [6.0] * len(sizes)
    for index, (target, reference) in enumerate([(5.0, 3.0 + 1.0), (6.0, 4.0 + 2.0)]):
        rows = slice(index * half, (index + 1) * half)
        torch.testing.assert_close(out[rows], x[rows] + target * (x[rows] + reference))


def test_the_feed_forward_refuses_rows_that_do_not_split_into_two_equal_halves():
    kitchen = _RecordingKitchen()
    shift = scale = gate = torch.zeros(2, 8)

    with pytest.raises(ValueError, match="equal rows"):
        kitchen_ff._feed_forward_chunks(kitchen, torch.zeros(7, 8), shift, scale, gate, None, None, None, None, None, None, 4)

    assert kitchen.norms == []
