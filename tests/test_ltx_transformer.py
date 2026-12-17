# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import os
import sys
import types
from pathlib import Path

import pytest
import torch

from factories import ltx_block_inputs, ltx_block_weights
from jasna.ltx import kernel_policy
from jasna.ltx import transformer as T
from jasna.ltx.windows import WINDOW_HOP, shared_latents, window_hop
from jasna.ltx.sampler import fuse_overlaps, patchify, unpatchify, window_groups
from jasna.memory_costs import denoise_window_state, denoise_window_workspace


def test_rotation_is_its_own_inverse():
    x = torch.randn(4, 512, dtype=torch.float32)
    assert torch.allclose(T.rotate(T.rotate(x)), x, atol=1e-5)



def test_compiled_rotation_emits_no_cache_warning():
    import warnings

    torch._dynamo.reset()
    x = torch.randn(4, 512, dtype=torch.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rotated = torch.compile(T.rotate, backend="eager")(x)
    assert torch.equal(rotated, T.rotate(x))
    assert not [w for w in caught if "lru_cache" in str(w.message)]

def test_quantize_rows_pads_and_bounds():
    x = torch.randn(40, 64) * 3
    codes, scales = T.quantize_rows(x)
    assert codes.shape == (64, 64) and scales.shape == (64,)
    assert codes.abs().max() == T.ACT_QMAX
    assert torch.allclose(codes[:40].float() * scales[:40, None], x, atol=float(scales.max()))


def test_block_matches_across_token_chunking(monkeypatch):
    generator = torch.Generator().manual_seed(0)
    dim, heads = 64, 4
    weights = ltx_block_weights(dim, heads, generator)
    x, cond, context, rope = ltx_block_inputs(dim, heads, generator)
    prompt = T.prompt_key_value(weights, cond, context, heads=heads)
    whole = T.block_forward(weights, x, cond, prompt, rope, heads=heads)
    monkeypatch.setattr(T, "CHUNK_ROWS", 5)
    chunked = T.block_forward(weights, x, cond, prompt, rope, heads=heads)
    assert torch.equal(whole, chunked)
    skipped = T.block_forward(weights, x, cond, prompt, rope, heads=heads, skip_self_attention=True)
    assert not torch.equal(whole, skipped)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_prompt_attention_dtype_keeps_the_block_in_bf16(dtype):
    generator = torch.Generator().manual_seed(0)
    dim, heads = 64, 4
    weights = ltx_block_weights(dim, heads, generator)
    x, cond, context, rope = ltx_block_inputs(dim, heads, generator)
    prompt = T.prompt_key_value(weights, cond, context, heads=heads)
    bf16 = T.block_forward(weights, x, cond, prompt, rope, heads=heads)
    other = T.block_forward(weights, x, cond, tuple(t.to(dtype) for t in prompt), rope, heads=heads)
    assert other.dtype == torch.bfloat16
    torch.testing.assert_close(other, bf16, atol=2e-2, rtol=2e-2)


def test_latent_positions_are_causal_seconds():
    positions = T.latent_positions(3, 1, 1)
    assert positions[0].tolist() == pytest.approx([0.5 / 24, 5 / 24, 13 / 24])
    assert positions[1].tolist() == [16.0, 16.0, 16.0]


def test_patchify_round_trip():
    latent = torch.randn(1, 128, 16, 2, 3)
    assert torch.equal(unpatchify(patchify(latent), 16, 2, 3), latent)


def test_fuse_overlaps_writes_the_same_mean_to_both_windows():
    tokens_per_frame = 2
    left = torch.randn(1, 16 * tokens_per_frame, 4)
    right = torch.randn(1, 16 * tokens_per_frame, 4)
    right_before = right.clone()
    shared = shared_latents(WINDOW_HOP)
    fuse_overlaps([left, right], tokens_per_frame, shared, [0.0, 0.0, 0.0, 0.0])
    assert torch.equal(right[:, 2:10], left[:, 24:32])
    assert torch.equal(right[:, 10:], right_before[:, 10:])
    fuse_overlaps([left, right], tokens_per_frame, shared, shared.ramp)
    assert torch.equal(right[:, 2:10], left[:, 24:32])


def test_less_overlap_fuses_two_latent_frames():
    tokens_per_frame = 2
    left = torch.randn(1, 16 * tokens_per_frame, 4)
    right = torch.randn(1, 16 * tokens_per_frame, 4)
    left_before, right_before = left.clone(), right.clone()
    shared = shared_latents(window_hop(17))
    fuse_overlaps([left, right], tokens_per_frame, shared, shared.ramp)
    assert torch.equal(right[:, 2:6], left[:, 28:32])
    assert torch.equal(right[:, 6:], right_before[:, 6:])
    assert torch.equal(left[:, :28], left_before[:, :28])


def test_fp4_codes_round_half_to_even_and_saturate():
    values = torch.tensor([0.0, 0.25, 0.3, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.5, 9.0, -0.5, -6.0])
    expected = [0, 0, 1, 2, 2, 4, 4, 6, 6, 7, 7, 8 | 1, 8 | 7]
    assert T.fp4_codes(values).tolist() == expected


def test_block_scale_swizzle_matches_cublas_tile_addresses():
    rows, cols = 200, 6
    scales = torch.arange(rows * cols, dtype=torch.float32).remainder(200).view(rows, cols).to(torch.float8_e4m3fn)
    tiled = T.swizzle_block_scales(scales).view(torch.uint8).flatten()
    padded_cols = 8
    for row in (0, 31, 32, 127, 128, 199):
        for col in range(cols):
            tile = (row // 128) * (padded_cols // 4) + col // 4
            offset = tile * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + col % 4
            assert tiled[offset] == scales[row, col].view(torch.uint8)


def test_quantize_fp4_reconstructs_within_fp4_error():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(130, 64, generator=generator)
    tensor_scale = T.fp4_tensor_scale(x)
    packed, tiled = T.quantize_fp4(x, tensor_scale)
    assert packed.shape == (130, 32) and packed.dtype == torch.uint8
    assert tiled.shape == (256, 4) and tiled.dtype == torch.float8_e4m3fn
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.stack([packed >> 4, packed & 15], dim=-1).flatten(1).long()
    values = table[codes & 7] * (1 - 2 * (codes >> 3)).float()
    blocks = x.view(130, 4, 16)
    scales = (blocks.abs().amax(-1) / T.FP4_MAX / tensor_scale).clamp(max=T.FP8_E4M3_MAX)
    scales = scales.to(torch.float8_e4m3fn).float()
    rebuilt = values.view(130, 4, 16) * scales.unsqueeze(-1) * tensor_scale
    assert (rebuilt - blocks).norm() / blocks.norm() < 0.15


def test_public_block_forward_runs_on_plain_tensors_without_the_protection_module(monkeypatch):
    generator = torch.Generator().manual_seed(0)
    dim, heads = 256, 2
    weights = ltx_block_weights(dim, heads, generator)
    for name in T.LINEAR_NAMES:
        weight = weights.pop(f"{name}.weight").float()
        codes, scales = T.quantize_rows(T.rotate(weight))
        weights[f"{name}.qdata"] = codes[: weight.shape[0]]
        weights[f"{name}.scales"] = scales[: weight.shape[0]]
    x, cond, context, rope = ltx_block_inputs(dim, heads, generator)
    monkeypatch.setitem(sys.modules, "jasna.protection", None)
    out = T.block_forward(weights, x, cond, T.prompt_key_value(weights, cond, context, heads=heads), rope, heads=heads)
    assert out.shape == x.shape and torch.isfinite(out.float()).all()
    assert not torch.equal(out, x)


def test_self_attention_falls_back_to_sdpa_off_gpu():
    generator = torch.Generator().manual_seed(0)
    q, k, v = torch.randn(3, 1, 2, 8, 16, generator=generator).unbind(0)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(T.self_attention(q, k, v), expected)


@pytest.mark.parametrize("package", ["triton", "comfy_kitchen"])
def test_ltx_refuses_to_run_without_its_kernels(package, monkeypatch):
    import importlib.util

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(T, "has_triton", lambda: package != "triton")
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == package else real_find_spec(name))
    with pytest.raises(RuntimeError, match=package):
        T.require_kernels(torch.device("cuda"))


def test_ltx_refuses_a_device_without_int8_attention():
    pytest.importorskip("comfy_kitchen")
    with pytest.raises(RuntimeError, match="INT8 attention"):
        T.require_kernels(torch.device("cpu"))


def test_ltx_names_why_the_int8_attention_extension_did_not_load(monkeypatch):
    """#510: a Linux container refused LTX without saying why comfy-kitchen's _C failed to load."""
    comfy_kitchen = pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.backends import cuda as kitchen_cuda

    monkeypatch.setattr(comfy_kitchen, "int8_attention_is_available", lambda device: False)
    monkeypatch.setattr(kitchen_cuda, "_EXT_ERROR", "unverified runtime extension")
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match=r"^LTX can't run on this GPU: .* did not load \(unverified runtime extension\)\.$"):
        T.require_kernels(torch.device("cuda"))


def test_ltx_names_the_amd_gpu_and_why_kitchens_hip_extension_did_not_load(monkeypatch):
    comfy_kitchen = pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.backends import hip as kitchen_hip

    monkeypatch.setattr(comfy_kitchen, "int8_attention_is_available", lambda device: False)
    monkeypatch.setattr(kitchen_hip, "_EXT_ERROR", "HIP extension not built")
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(T, "amd_gpu_architecture", lambda device: "gfx1030")
    with pytest.raises(RuntimeError, match=r"^LTX can't run on this GPU \(gfx1030\): .* did not load \(HIP extension not built\)\.$"):
        T.require_kernels(torch.device("cuda"))


def test_ltx_names_every_visible_amd_gpu_when_kitchen_refuses_the_mix(monkeypatch):
    """#668: an R9700 refused LTX without a reason because another AMD adapter was visible."""
    comfy_kitchen = pytest.importorskip("comfy_kitchen")
    from comfy_kitchen.backends import hip as kitchen_hip

    monkeypatch.setattr(comfy_kitchen, "int8_attention_is_available", lambda device: False)
    monkeypatch.setattr(kitchen_hip, "_EXT_ERROR", None)
    monkeypatch.setattr(kitchen_hip, "_visible_gfx_arches", lambda: ("gfx1201", None))
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(T, "amd_gpu_architecture", lambda device: "gfx1201")
    with pytest.raises(RuntimeError, match=r"\(visible AMD GPUs: gfx1201, unknown; set HIP_VISIBLE_DEVICES"):
        T.require_kernels(torch.device("cuda"))


def test_sampler_settings_come_from_the_model_file():
    from jasna.ltx.sampler import sampler_settings

    sigmas, stg = sampler_settings({"sigmas": "[1.0, 0.4, 0.0]", "stg_scale": "0.0"})
    assert sigmas.tolist() == pytest.approx([1.0, 0.4, 0.0]) and stg == 0.0
    with pytest.raises(KeyError):
        sampler_settings({"format": "jasna-ltx-restore"})


def test_window_state_halves_without_stg():
    assert denoise_window_state(100, stg=True).bytes == 2 * denoise_window_state(100, stg=False).bytes


def test_an_unwritable_compile_cache_is_a_warning(tmp_path, monkeypatch, caplog):
    import os

    from jasna.engine_paths import configure_torch_compile_cache

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(os, "access", lambda path, mode: path != tmp_path)
    with caplog.at_level("WARNING", logger="jasna.engine_paths"):
        configure_torch_compile_cache()
    assert "is not writable" in caplog.text


def test_compile_cache_lives_in_model_weights_unless_set(monkeypatch, tmp_path):
    from jasna import engine_paths

    monkeypatch.setattr(engine_paths, "model_weights_dir", lambda: tmp_path / "model_weights")
    # setenv first: delenv on an unset variable records nothing, so the value set below would outlive the test
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/recorded-for-restore")
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR")
    engine_paths.configure_torch_compile_cache()
    assert Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).is_relative_to(tmp_path / "model_weights")

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/elsewhere")
    engine_paths.configure_torch_compile_cache()
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == "/elsewhere"


def _without_triton(monkeypatch, hip):
    monkeypatch.setattr(T, "has_triton", lambda: False)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(T, "_quant_kernels", None)
    monkeypatch.setattr(T, "_kitchen_int8_linear", None)


def _install_comfy_kitchen(monkeypatch, int8_linear):
    kitchen = types.ModuleType("comfy_kitchen")
    kitchen.int8_linear = int8_linear
    monkeypatch.setitem(sys.modules, "comfy_kitchen", kitchen)


def test_amd_without_triton_runs_the_int8_linears_on_comfy_kitchen(monkeypatch):
    """Windows ROCm ships no Triton: the ConvRot INT8 linears run on comfy-kitchen instead of torch."""
    calls = []
    _install_comfy_kitchen(monkeypatch, lambda x, qdata, scales, bias, **options: calls.append(options) or x)
    _without_triton(monkeypatch, "7.0")
    assert T.enable_quant_kernels(torch.device("cuda")) == "comfy-kitchen"
    x = torch.zeros(1, 4, 256)
    weights = {"proj.qdata": torch.zeros(256, 256, dtype=torch.int8), "proj.scales": torch.ones(256)}
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert T.linear(weights, "proj", x) is x
    assert calls == [{"convrot": True, "convrot_groupsize": T.ROT_SIZE}]


def test_packaged_amd_runs_the_int8_linears_on_comfy_kitchen_without_importing_triton(monkeypatch, amd_gpu):
    """A release ships Triton only for UNet 4x; LTX runs on prebuilt kernels without importing it."""
    from jasna import accelerator

    _install_comfy_kitchen(monkeypatch, lambda x, *args, **options: x)
    _without_triton(monkeypatch, "7.0")
    amd_gpu()
    monkeypatch.setattr(accelerator, "is_frozen", lambda: True)
    for module in (accelerator, T):
        monkeypatch.setattr(module, "has_triton", lambda: pytest.fail("a packaged AMD LTX run imported Triton"))
    assert T.enable_quant_kernels(torch.device("cuda")) == "comfy-kitchen"


def test_nvidia_without_triton_kernels_keeps_the_torch_linears(monkeypatch, cuda_capability):
    _without_triton(monkeypatch, None)
    cuda_capability((8, 9))
    assert T.enable_quant_kernels(torch.device("cuda")) is None


@pytest.mark.parametrize("architecture, expected", [("gfx1201", True), ((12, 0), True), ((8, 9), False), ((7, 5), False)])
def test_int8_cross_attention_runs_on_amd_and_blackwell(architecture, expected):
    assert kernel_policy.int8_cross_attention(architecture) is expected


@pytest.mark.parametrize("half, fast_fp16, expected", [
    (torch.bfloat16, True, torch.bfloat16),
    (torch.float16, True, torch.float16),
    (torch.float16, False, torch.float32),
])
def test_prompt_attention_runs_in_fp32_only_where_fp16_is_slow(monkeypatch, half, fast_fp16, expected):
    monkeypatch.setattr(T, "half_dtype", lambda device: half)
    monkeypatch.setattr(T, "has_fast_fp16", lambda device: fast_fp16)
    assert T.prompt_attention_dtype(torch.device("cuda")) == expected


@pytest.mark.parametrize("attention, int8_cross, dtype, expected", [
    (T.cross_attention, True, torch.bfloat16, "int8"),
    (T.cross_attention, False, torch.bfloat16, "sdpa"),
    (T.cross_attention, True, torch.float32, "sdpa"),
    (T.self_attention, False, torch.bfloat16, "int8"),
    (T.self_attention, False, torch.float32, "sdpa"),
])
def test_attention_runs_int8_where_enabled_on_16_bit_inputs(monkeypatch, attention, int8_cross, dtype, expected):
    q, k, v = (torch.randn(1, 2, tokens, 64, dtype=dtype) for tokens in (8, 4, 4))
    monkeypatch.setattr(T, "_int8_attention", lambda q, k, v: "int8")
    monkeypatch.setattr(T, "_int8_cross_attention", int8_cross)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(T.F, "scaled_dot_product_attention", lambda q, k, v: "sdpa")
    assert attention(q, k, v) == expected


def test_amd_runs_ltx_without_triton(monkeypatch):
    """Windows ROCm ships no Triton; its LTX runs comfy-kitchen and prebuilt kernels instead."""
    comfy_kitchen = pytest.importorskip("comfy_kitchen")
    monkeypatch.setattr(T, "has_triton", lambda: False)
    monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(comfy_kitchen, "int8_attention_is_available", lambda device: True)
    T.require_kernels(torch.device("cuda"))


def test_windows_are_grouped_by_what_fits_in_the_free_memory():
    full, short = 8192, 1024
    room_for = lambda tokens: (
        sum(denoise_window_state(t, stg=False).bytes for t in tokens)
        + denoise_window_workspace(max(tokens), feed_forward_chunk_rows=T.CHUNK_ROWS).bytes
    )
    assert window_groups([full] * 5, room_for([full] * 2), stg=False) == [range(0, 2), range(2, 4), range(4, 5)]
    assert window_groups([full, short, short, full], room_for([full, short, short]), stg=False) == [range(0, 3), range(3, 4)]
    assert window_groups([full, full], 0, stg=False) == [range(0, 1), range(1, 2)]
    assert window_groups([full] * 2, room_for([full] * 2), stg=True) == [range(0, 1), range(1, 2)]


def test_windows_of_mixed_lengths_share_a_group():
    assert window_groups([8192, 8192, 1024, 1024, 8192], 1 << 40, stg=False) == [range(0, 5)]
