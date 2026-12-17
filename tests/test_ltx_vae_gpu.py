# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The DiffVAE decoder's CUDA paths (Triton ``na3d``, compiled stage-5 slab, MLP and context inject)
against the eager torch reference. Needs an NVIDIA GPU and Triton."""

import importlib.util

import pytest
import torch

from jasna.models.ltx_vae import conv_triton, na_triton, video_encoder
from jasna.models.ltx_vae import transformer as T
from jasna.models.ltx_vae.eager_na import na3d
from jasna.models.ltx_vae.loader import encoder_kwargs
from jasna.tensor_utils import compile_static

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or importlib.util.find_spec("triton") is None,
    reason="needs an NVIDIA GPU and Triton",
)


def _qkv(shape: tuple[int, ...]) -> list[torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(0)
    return [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.5 for _ in range(3)
    ]


@pytest.mark.parametrize("kernel", [na_triton.na3d, T._fp16_eager_na3d], ids=["triton", "fp16 eager"])
@pytest.mark.parametrize("kernel_size", [(3, 5, 5), (11, 11, 11)])
@pytest.mark.parametrize("query_w", [(0, 14), (5, 4)])
def test_cuda_na3d_matches_the_eager_windows(kernel, kernel_size, query_w):
    attn = T.NeighborhoodAttention3D(128, kernel_size, head_dim=64)
    attn.kernels = T.DecoderKernels(na3d=kernel)
    q, k, v = _qkv((1, 12, 13, 14, 2, 64))
    w_start, w_len = query_w

    fused = T.neighborhood_attention(attn, q[:, :, :, w_start : w_start + w_len].contiguous(), k, v, w_start)
    reference = na3d(q.float(), k.float(), v.float(), kernel_size, 0)[:, :, :, w_start : w_start + w_len]

    torch.testing.assert_close(fused.float(), reference, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("kernel_size", [(3, 5, 5), (9, 9, 9)])
def test_the_triton_na3d_on_fp16_inputs_is_as_close_to_fp32_windows_as_on_bf16(kernel_size):
    q, k, v = _qkv((1, 12, 13, 14, 2, 64))
    reference = na3d(q.float(), k.float(), v.float(), kernel_size, 0)

    def distance(dtype):
        out = na_triton.na3d(q.to(dtype), k.to(dtype), v.to(dtype), list(kernel_size), 0)
        return (out.float() - reference).abs().mean().item()

    assert distance(torch.float16) <= distance(torch.bfloat16)


@pytest.mark.parametrize("name, capability, kernel", [
    ("NVIDIA GeForce RTX 2080 Ti", (7, 5), T._fp16_eager_na3d),
    ("NVIDIA GeForce GTX 1660 Ti", (7, 5), T._fp32_eager_na3d),
    ("NVIDIA GeForce RTX 3090", (8, 6), na_triton.na3d),
])
def test_gpus_without_triton_tensor_core_dots_use_the_eager_na3d_of_their_fast_dtype(
        name, capability, kernel, cuda_capability, monkeypatch):
    cuda_capability(capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: name)
    assert T.decoder_kernels(torch.device("cuda")).na3d is kernel


@pytest.mark.parametrize("kernel, breaks", [(na_triton.na3d, 0), (T._fp16_eager_na3d, 1), (T._fp32_eager_na3d, 1)],
                         ids=["triton", "fp16 eager", "fp32 eager"])
def test_na3d_compiles_into_the_slab_with_at_most_one_graph_break(kernel, breaks):
    torch.manual_seed(0)
    attn = T.NeighborhoodAttention3D(128, (3, 5, 5), head_dim=64).cuda().bfloat16().eval()
    attn.kernels = T.DecoderKernels(na3d=kernel)
    norm = torch.nn.RMSNorm(128).cuda().bfloat16()
    x = torch.randn(1, 4, 8, 16, 128, device="cuda", dtype=torch.bfloat16)
    scale, shift = torch.randn(2, 1, 1, 1, 1, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    left_halo = torch.randn(1, 4, 8, 2, 128, device="cuda", dtype=torch.bfloat16)
    columns = torch.arange(2, 16, device="cuda")
    w_pos = torch.arange(16, device="cuda", dtype=torch.float32)

    torch._dynamo.reset()
    with torch.inference_mode():
        slab = (attn, norm, left_halo, x, columns, w_pos, scale, shift, 12, True)
        explanation = torch._dynamo.explain(T._attn_on_w_slab)(*slab)

    assert explanation.graph_count == breaks + 1
    assert explanation.graph_break_count == breaks


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_compiled_diffusion_block_matches_eager(dtype, monkeypatch):
    monkeypatch.setattr(T, "_slab_attention", T._attn_on_w_slab)
    monkeypatch.setattr(T, "_mlp_chunk", T.modulated_swiglu)
    monkeypatch.setattr(T, "_add_context", T.add_folded_context)
    torch.manual_seed(0)
    dim = T.DIFFUSION_DIM
    block = T.ChunkedDiffusionNABlock(dim, (3, 5, 5), context_channels=dim, head_dim=T.DIFFUSION_HEAD_DIM)
    block = block.cuda().to(dtype).eval()
    upsample = T.LinearPixelShuffleUpsample(T.DIFFUSION_CONTEXT_DIM, T.DIFFUSION_CONTEXT_STRIDE, 2).cuda().to(dtype).eval()
    x = torch.randn(1, 7, 16, 16, dim, device="cuda", dtype=dtype)
    stage4 = torch.randn(1, 4, 8, 8, T.DIFFUSION_CONTEXT_DIM, device="cuda", dtype=dtype)
    modulation = tuple(torch.randn(1, 1, 1, 1, dim, device="cuda", dtype=dtype) * 0.1 for _ in range(7))

    def run() -> torch.Tensor:
        with torch.inference_mode():
            return block(x.clone(), stage4, modulation, upsample, drop_leading_frame=True)

    eager = run()
    T.use_kernels(block, T.decoder_kernels(torch.device("cuda")))
    T.compile_diffusion_blocks(torch.device("cuda"), dtype)
    compiled = run()

    torch.testing.assert_close(compiled.float(), eager.float(), atol=5e-2, rtol=5e-2)


SMALL_ENCODER_CONFIG = {"encoder": {
    "in_channels": 3, "out_channels": 8, "patch_size": 4, "dims": 3, "norm_layer": "pixel_norm",
    "latent_log_var": "constant", "spatial_padding_mode": "zeros",
    "blocks": [["res_x", {"num_layers": 1}], ["compress_space_res", {"multiplier": 2}],
               ["compress_time_res", {"multiplier": 2}], ["compress_all_res", {"multiplier": 2}],
               ["res_x", {"num_layers": 1}]],
}}


def test_compiled_channels_last_encoder_matches_eager(monkeypatch):
    torch.manual_seed(0)
    encoder = video_encoder.VideoEncoder(**encoder_kwargs(SMALL_ENCODER_CONFIG)).cuda().bfloat16().eval()
    pixels = torch.rand(1, 3, 17, 64, 96, device="cuda", dtype=torch.bfloat16) * 2 - 1
    monkeypatch.setattr(video_encoder, "_encode_cropped", video_encoder.encode_cropped)
    with torch.inference_mode():
        eager = encoder(pixels)
        encoder.to(memory_format=torch.channels_last_3d)
        monkeypatch.setattr(video_encoder, "_encode_cropped",
                            compile_static(video_encoder.encode_cropped, mode="default", device=torch.device("cuda"),
                                           dtype=torch.bfloat16))
        compiled = encoder(pixels)

    torch.testing.assert_close(compiled.float(), eager.float(), atol=5e-2, rtol=5e-2)


def test_compiled_fp16_encoder_with_float32_tail_survives_large_activations(monkeypatch):
    torch.manual_seed(0)
    encoder = video_encoder.VideoEncoder(**encoder_kwargs(SMALL_ENCODER_CONFIG)).cuda().eval()
    with torch.no_grad():
        encoder.conv_in.conv.weight.mul_(300)
    pixels = torch.rand(1, 3, 17, 64, 96, device="cuda") * 2 - 1
    monkeypatch.setattr(video_encoder, "_encode_cropped", video_encoder.encode_cropped)
    with torch.inference_mode():
        reference = encoder(pixels)
        encoder.to_fp16_with_float32_tail()
        monkeypatch.setattr(video_encoder, "_encode_cropped",
                            compile_static(video_encoder.encode_cropped, mode="default", device=torch.device("cuda"),
                                           dtype=torch.float16))
        compiled = encoder(pixels.half())

    assert compiled.dtype == torch.bfloat16
    torch.testing.assert_close(compiled.float(), reference.float(), atol=5e-2, rtol=5e-2)


WIDE_ENCODER_CONFIG = {"encoder": {
    **SMALL_ENCODER_CONFIG["encoder"], "out_channels": 128,
    "blocks": [["res_x", {"num_layers": 2}], *SMALL_ENCODER_CONFIG["encoder"]["blocks"][1:]],
}}


def test_compiled_fp16_tail_encoder_keeps_no_float32_copy_of_block_outputs(monkeypatch):
    torch.manual_seed(0)
    encoder = video_encoder.VideoEncoder(**encoder_kwargs(WIDE_ENCODER_CONFIG)).cuda().eval()
    encoder.to_fp16_with_float32_tail().to(memory_format=torch.channels_last_3d)
    pixels = (torch.rand(1, 3, 17, 512, 512, device="cuda") * 2 - 1).half()
    monkeypatch.setattr(video_encoder, "_encode_cropped", video_encoder.encode_cropped)
    with torch.inference_mode():
        eager = encoder(pixels)
        monkeypatch.setattr(video_encoder, "_encode_cropped",
                            compile_static(video_encoder.encode_cropped, mode="default", device=torch.device("cuda"),
                                           dtype=torch.float16))
        encoder(pixels)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        compiled = encoder(pixels)
        activation_peak = torch.cuda.max_memory_allocated() - before

    torch.testing.assert_close(compiled.float(), eager.float(), atol=5e-2, rtol=5e-2)
    # With a float32 copy of each block output carried into the next block the peak is ~5.1x, else ~3.1x.
    # Frames this large keep the convolution workspace of a big card below the difference.
    first_stage_fp16_bytes = 128 * 17 * 128 * 128 * 2
    assert activation_peak < 4 * first_stage_fp16_bytes


@pytest.mark.skipif(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8,
                    reason="the Triton conv3d runs only in the encoder heads of SM 8.6 and newer")
@pytest.mark.parametrize(("batch", "frames", "residual"), [(1, 5, False), (1, 5, True), (2, 3, True)])
@pytest.mark.parametrize(("channels", "out_channels", "launch"), [
    (64, 64, video_encoder.ConvLaunch(64, 64, 32, 4, 2, 1)),
    (128, 32, video_encoder.ConvLaunch(128, 32, 64, 4, 3, 8)),
    (64, 128, video_encoder.ConvLaunch(128, 128, 32, 4, 4, 8)),
    (128, 64, video_encoder.ConvLaunch(64, 64, 32, 4, 3, 8, promoted=True)),
])
def test_triton_causal_conv3d_matches_the_torch_conv(batch, frames, residual, channels, out_channels, launch):
    torch.manual_seed(0)
    conv = video_encoder.CausalConv3d(channels, out_channels).cuda().to(memory_format=torch.channels_last_3d)
    x = torch.randn(batch, channels, frames, 9, 11, device="cuda").half().contiguous(memory_format=torch.channels_last_3d)
    skip = torch.randn(batch, out_channels, frames, 9, 11, device="cuda").half().contiguous(
        memory_format=torch.channels_last_3d) if residual else None
    with torch.inference_mode():
        reference = conv(x.float()) + (skip.float() if residual else 0)
        conv.half()
        out = conv_triton.causal_conv3d(x, conv.conv.weight, conv.conv.bias, skip, launch.arguments())

    assert out.dtype == torch.float16 and out.is_contiguous(memory_format=torch.channels_last_3d)
    torch.testing.assert_close(out.float(), reference, atol=2e-2, rtol=2e-2)


def test_compiled_encoder_with_a_triton_fp16_head_matches_float32(monkeypatch):
    # every head conv but conv_in has 64 channels in and out, so conv_triton takes them; conv_in stays on kitchen
    pytest.importorskip("comfy_kitchen")
    config = {"encoder": {"in_channels": 3, "out_channels": 64, "patch_size": 4, "dims": 3, "norm_layer": "pixel_norm",
                          "latent_log_var": "constant", "spatial_padding_mode": "zeros",
                          "blocks": [["res_x", {"num_layers": 2}], ["res_x", {"num_layers": 1}],
                                     ["compress_all_res", {"multiplier": 2}], ["res_x", {"num_layers": 1}]]}}
    torch.manual_seed(0)
    encoder = video_encoder.VideoEncoder(**encoder_kwargs(config)).cuda().eval()
    pixels = torch.rand(1, 3, 17, 64, 96, device="cuda") * 2 - 1
    monkeypatch.setattr(video_encoder, "_encode_cropped", video_encoder.encode_cropped)
    with torch.inference_mode():
        reference = encoder(pixels)
        encoder.bfloat16().to_fp16_head(2).run_fp16_convs_on_kitchen()
        encoder.run_fp16_convs_on_triton({(64, 64): video_encoder.ConvLaunch(64, 64, 32, 4, 2, 1)})
        encoder.to(memory_format=torch.channels_last_3d)
        monkeypatch.setattr(video_encoder, "_encode_cropped",
                            compile_static(video_encoder.encode_cropped, mode="default", device=torch.device("cuda"),
                                           dtype=torch.bfloat16))
        compiled = encoder(pixels.bfloat16())

    assert [conv.triton_launch is not None for conv in encoder.modules()
            if isinstance(conv, video_encoder.CausalConv3d)] == [False] + [True] * 6 + [False] * 4
    assert compiled.dtype == torch.bfloat16
    torch.testing.assert_close(compiled.float(), reference.float(), atol=5e-2, rtol=5e-2)


def test_compiled_encoder_with_a_kitchen_fp16_head_matches_float32(monkeypatch):
    pytest.importorskip("comfy_kitchen")
    # every conv has a multiple of 8 channels, so kitchen's CUDA kernel takes them all
    config = {"encoder": {"in_channels": 3, "out_channels": 16, "patch_size": 4, "dims": 3, "norm_layer": "pixel_norm",
                          "latent_log_var": "constant", "spatial_padding_mode": "zeros",
                          "blocks": [["res_x", {"num_layers": 1}], ["compress_space_res", {"multiplier": 2}],
                                     ["compress_time_res", {"multiplier": 2}], ["compress_all_res", {"multiplier": 2}],
                                     ["res_x", {"num_layers": 1}]]}}
    torch.manual_seed(0)
    encoder = video_encoder.VideoEncoder(**encoder_kwargs(config)).cuda().eval()
    pixels = torch.rand(1, 3, 17, 64, 96, device="cuda") * 2 - 1
    monkeypatch.setattr(video_encoder, "_encode_cropped", video_encoder.encode_cropped)
    with torch.inference_mode():
        reference = encoder(pixels)
        encoder.bfloat16().to_fp16_head(3).run_fp16_convs_on_kitchen()  # an fp16 head before a bf16 tail
        encoder.to(memory_format=torch.channels_last_3d)
        monkeypatch.setattr(video_encoder, "_encode_cropped",
                            compile_static(video_encoder.encode_cropped, mode="default", device=torch.device("cuda"),
                                           dtype=torch.bfloat16))
        compiled = encoder(pixels.bfloat16())

    assert compiled.dtype == torch.bfloat16
    torch.testing.assert_close(compiled.float(), reference.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("dtype, atol", [(torch.float32, 1e-5), (torch.float16, 4e-3)])
def test_the_cuda_eager_na3d_tiles_give_the_cpu_tiles_result(dtype, atol):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 9, 10, 14, 2, 32) * 0.3 for _ in range(3))
    expected = na3d(q, k, v, (3, 5, 5), 0)

    result = na3d(*(x.cuda().to(dtype) for x in (q, k, v)), (3, 5, 5), 0)

    torch.testing.assert_close(result.float().cpu(), expected, atol=atol, rtol=0)
