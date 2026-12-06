import sys
import types

import pytest
import torch

from jasna.ltx import int4, kernel_policy


@pytest.mark.parametrize("value, requested", [(None, False), ("0", False), ("", False), ("1", True)])
def test_only_the_value_one_requests_int4(monkeypatch, value, requested):
    if value is None:
        monkeypatch.delenv(int4.ENVIRONMENT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(int4.ENVIRONMENT_VARIABLE, value)
    assert int4.requested() is requested


@pytest.mark.parametrize("value, enabled", [(None, False), ("0", False), ("1", True)])
def test_a_supported_gpu_runs_int4_only_when_requested(monkeypatch, value, enabled):
    monkeypatch.setattr(kernel_policy, "gpu_architecture", lambda device: (8, 0))
    if value is None:
        monkeypatch.delenv(int4.ENVIRONMENT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(int4.ENVIRONMENT_VARIABLE, value)
    assert int4.enabled(torch.device("cuda")) is enabled


@pytest.mark.parametrize("architecture, triton, expected", [((8, 0), (3, 7), True), ((8, 0), (3, 9), True), ((8, 6), (3, 7), False), ((8, 6), (3, 9), True), ((8, 9), (3, 7), False), ((8, 9), (3, 9), True), ((12, 0), (3, 9), False), ("gfx1201", (3, 9), False)])
def test_only_listed_gpus_take_the_int4_path(monkeypatch, architecture, triton, expected):
    monkeypatch.setattr(kernel_policy, "gpu_architecture", lambda device: architecture)
    monkeypatch.setattr(kernel_policy, "triton_version", lambda: triton)
    assert int4.supports(torch.device("cuda")) is expected
    assert int4.supports(torch.device("cpu")) is False


def test_convert_block_replaces_the_int8_linears_but_keeps_gate_logits_and_other_tensors(monkeypatch):
    calls = []

    def quantize(weight, rot, group):
        calls.append((tuple(weight.shape), rot, group))
        return torch.zeros(weight.shape[0], weight.shape[1] // 2, dtype=torch.uint8), torch.ones(weight.shape[0])

    monkeypatch.setitem(sys.modules, "comfy_kitchen", types.SimpleNamespace(quantize_convrot_w4a4_weight=quantize))
    from jasna.ltx.transformer import LINEAR_NAMES

    weights = {"norm.weight": torch.ones(4)}
    for name in LINEAR_NAMES:
        weights[f"{name}.qdata"] = torch.randint(-127, 128, (8, 256), dtype=torch.int8)
        weights[f"{name}.scales"] = torch.rand(8)
    converted = int4.convert_block(weights)
    narrow = [name for name in LINEAR_NAMES if name.endswith("to_gate_logits")]
    wide = [name for name in LINEAR_NAMES if name not in narrow]
    for name in wide:
        assert f"{name}.qdata" not in converted and f"{name}.scales" not in converted
        assert converted[f"{name}.qdata4"].shape == (8, 128) and converted[f"{name}.scales4"].shape == (8,)
    for name in narrow:
        assert converted[f"{name}.qdata"] is weights[f"{name}.qdata"]
        assert f"{name}.qdata4" not in converted
    assert converted["norm.weight"] is weights["norm.weight"]
    assert calls == [((8, 256), int4.ROT_SIZE, int4.QUANT_GROUP)] * len(wide)
    assert "ff.net.2.qdata" not in converted  # block_forward then leaves the fused int8 feed-forward


def test_converted_weights_are_the_original_weights_rotated_back(monkeypatch):
    from jasna.ltx.transformer import rotate

    seen = []
    monkeypatch.setitem(
        sys.modules,
        "comfy_kitchen",
        types.SimpleNamespace(
            quantize_convrot_w4a4_weight=lambda weight, rot, group: (
                seen.append(weight) or (torch.zeros(weight.shape[0], weight.shape[1] // 2, dtype=torch.uint8), torch.ones(weight.shape[0]))
            )
        ),
    )
    original = torch.randn(8, 512, generator=torch.Generator().manual_seed(0))
    rotated = rotate(original)
    scales = rotated.abs().amax(dim=1) / 127
    codes = torch.round(rotated / scales[:, None]).clamp(-127, 127).to(torch.int8)
    int4.convert_block({"attn1.to_q.qdata": codes, "attn1.to_q.scales": scales})
    # Rotating back is orthonormal, so the rounding error of at most half a code per rotated value carries over in norm.
    assert float((seen[0].float() - original).norm()) <= 0.5 * float(scales.max()) * original.numel() ** 0.5


class _Blocks:
    def __init__(self):
        self.converted = []

    def convert_resident(self, convert):
        self.converted.append(convert)
        return True


@pytest.mark.parametrize("value", [None, "0"])
def test_the_sampler_keeps_int8_linears_unless_int4_is_requested(monkeypatch, value):
    from jasna.ltx import sampler

    monkeypatch.setattr(kernel_policy, "gpu_architecture", lambda device: (8, 0))
    if value is None:
        monkeypatch.delenv(int4.ENVIRONMENT_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(int4.ENVIRONMENT_VARIABLE, value)
    blocks = _Blocks()
    owner = types.SimpleNamespace(device=torch.device("cuda"), blocks=blocks)
    assert sampler.LtxTransformer._convert_to_int4(owner) is False
    assert blocks.converted == []


def test_the_sampler_warns_and_keeps_int8_when_int4_is_requested_without_the_path(monkeypatch, caplog):
    from jasna.ltx import sampler

    monkeypatch.setattr(kernel_policy, "gpu_architecture", lambda device: (12, 0))
    monkeypatch.setenv(int4.ENVIRONMENT_VARIABLE, "1")
    blocks = _Blocks()
    owner = types.SimpleNamespace(device=torch.device("cuda"), blocks=blocks)
    with caplog.at_level("WARNING", logger=sampler.logger.name):
        assert sampler.LtxTransformer._convert_to_int4(owner) is False
    assert blocks.converted == []
    assert "JASNA_LTX_INT4=1 ignored" in caplog.text


class _Resident(_Blocks):
    """Runs ``convert`` on each of its blocks' weights, as ``BlockStore.convert_resident`` does."""

    def __init__(self, blocks):
        super().__init__()
        self.weights = blocks

    def convert_resident(self, convert):
        self.converted = [convert(weights) for weights in self.weights]
        return True


@pytest.mark.parametrize(
    "weights, converts",
    [
        ({"attn1.to_q.qdata": torch.zeros(8, 256, dtype=torch.int8), "attn1.to_q.scales": torch.ones(8)}, True),
        ({"attn1.to_q.weight": torch.zeros(8, 128, dtype=torch.uint8), "attn1.to_q.weight_scale": torch.ones(8)}, False),
        ({"attn1.to_q.weight": torch.zeros(8, 256, dtype=torch.bfloat16)}, False),
    ],
    ids=["int8", "nvfp4", "bf16"],
)
def test_the_sampler_reports_int4_only_when_a_linear_was_requantized(monkeypatch, caplog, weights, converts):
    from jasna.ltx import sampler

    monkeypatch.setattr(kernel_policy, "gpu_architecture", lambda device: (8, 0))
    monkeypatch.setenv(int4.ENVIRONMENT_VARIABLE, "1")
    monkeypatch.setattr(sampler, "BlockStore", _Resident)
    monkeypatch.setitem(
        sys.modules,
        "comfy_kitchen",
        types.SimpleNamespace(
            quantize_convrot_w4a4_weight=lambda weight, rot, group: (
                torch.zeros(weight.shape[0], weight.shape[1] // 2, dtype=torch.uint8), torch.ones(weight.shape[0])
            )
        ),
    )
    owner = types.SimpleNamespace(device=torch.device("cuda"), blocks=_Resident([weights, dict(weights)]))
    with caplog.at_level("INFO", logger=sampler.logger.name):
        assert sampler.LtxTransformer._convert_to_int4(owner) is converts
    assert ("LTX linears: ConvRot int4" in caplog.text) is converts
    assert ("hold no int8 linears" in caplog.text) is not converts
