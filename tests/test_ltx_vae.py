# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import gc
import json
import weakref
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from conftest import requires_gpu
from factories import GPU_REFUSALS, ReadObserver, gpu_reading, illegal_memory_access
from jasna.accelerator import KernelBackend
from jasna.gpu_memory import MIB
from jasna.ltx import vram_budget
from jasna.ltx.camera import WINDOW_FRAMES
from jasna.ltx.compose_pass import GPU_DECODE_AHEAD
from jasna.ltx.inference import decoded_frames
from jasna.memory_costs import DECODE_TILE_SAFETY, GIB, GPU_WINDOWS_MIN_FREE
from jasna.models.ltx_vae import diffusion_tiling, load_video_encoder, loader, video_encoder
from jasna.models.ltx_vae import transformer as T
from jasna.models.ltx_vae.diffusion_video_decoder import DiffusionVideoDecoder
from jasna.models.ltx_vae.eager_na import na3d
from jasna.models.ltx_vae.loader import decoder_kwargs, decoder_state_dict, encoder_kwargs, encoder_state_dict
from jasna.models.ltx_vae.tiling import DimensionSizeConfig, TileSizeConfig, scale_by_masks_1d
from jasna.models.ltx_vae.video_encoder import VideoEncoder

TINY_ENCODER_CONFIG = {
    "_class_name": "Encoder",
    "dims": 3,
    "in_channels": 3,
    "out_channels": 8,
    "blocks": [
        ["res_x", {"num_layers": 1}],
        ["compress_space_res", {"multiplier": 2}],
        ["compress_time_res", {"multiplier": 2}],
        ["compress_all_res", {"multiplier": 2}],
        ["compress_all_res", {"multiplier": 1}],
    ],
    "patch_size": 4,
    "latent_log_var": "constant",
    "norm_layer": "pixel_norm",
    "spatial_padding_mode": "zeros",
}

LTX25_DECODER_CONFIG = {
    "_class_name": "NADiffusionDecoder",
    "in_channels": 128,
    "out_channels": 3,
    "patch_size": 4,
    "head_dim": 64,
    "stage_channels": [2048, 1024, 512, 512, 256],
    "stage_depths": [4, 6, 4, 2, 8],
    "stage_kernels": [[3, 7, 7], [3, 7, 7], [3, 5, 5], [3, 5, 5], [11, 11, 11]],
    "upsamples": [[[1, 2, 2], 2], [[2, 1, 1], 2], [[2, 2, 2], 1], [[2, 2, 2], 2]],
    "spatial_padding_mode": "zeros",
    "resampler_kind": "linear",
    "stage5_kernel": [11, 11, 11],
    "timestep_scale_multiplier": 1000.0,
    "default_num_inference_steps": 1,
}


def _vae_config(encoder: dict, decoder: dict) -> dict:
    return {"_class_name": "CausalDiffusionVAE", "encoder": encoder, "decoder": decoder, "model_output_type": "x0"}


def _meta_ltx25_decoder(config=LTX25_DECODER_CONFIG) -> DiffusionVideoDecoder:
    with torch.device("meta"):
        decoder = DiffusionVideoDecoder(**decoder_kwargs(_vae_config(TINY_ENCODER_CONFIG, config)))
    return decoder.to(torch.bfloat16)


@pytest.fixture
def eager_encoder(monkeypatch):
    """Keep the eager encode a loaded encoder would replace with its compiled one for the whole process."""
    monkeypatch.setattr(video_encoder, "_encode_cropped", video_encoder.encode_cropped)


def _encoder_checkpoint(tmp_path, config=TINY_ENCODER_CONFIG):
    source = VideoEncoder(**encoder_kwargs(_vae_config(config, LTX25_DECODER_CONFIG)))
    path = tmp_path / "vae.safetensors"
    save_file({f"encoder.{k}" if not k.startswith("per_channel") else k: v.bfloat16()
               for k, v in source.state_dict().items()},
              str(path), metadata={"config": json.dumps({"vae": _vae_config(config, {})})})
    return path, source


def test_the_decoder_runs_stage5_at_the_shipped_window_whatever_the_checkpoint_says():
    assert _meta_ltx25_decoder().stage5_kernel == loader.STAGE5_KERNEL != tuple(LTX25_DECODER_CONFIG["stage5_kernel"])


def test_decoder_state_dict_renames_splits_and_drops():
    qkv_weight = torch.arange(12.0).reshape(6, 2)
    qkv_bias = torch.arange(6.0)
    checkpoint = {
        "decoder.t_embedder.mlp.0.weight": torch.zeros(1),
        "decoder.t_embedder.mlp.2.bias": torch.zeros(1),
        "decoder.det_stages.0.0.attn.qkv.weight": qkv_weight,
        "decoder.diff_blocks.1.attn.qkv.bias": qkv_bias,
        "decoder.diff_blocks.1.attn.proj.weight": torch.ones(2, 2),
        "decoder.coarse_head.weight": torch.zeros(1),
        "decoder.type_emb": torch.zeros(1),
        "per_channel_statistics.mean-of-means": torch.zeros(1),
        "encoder.conv_in.conv.weight": torch.zeros(1),
    }

    state = decoder_state_dict(checkpoint)

    assert set(state) == {
        "t_embedder.timestep_embedder.linear_1.weight",
        "t_embedder.timestep_embedder.linear_2.bias",
        "det_stages.0.0.attn.qkv.to_q.weight",
        "det_stages.0.0.attn.qkv.to_k.weight",
        "det_stages.0.0.attn.qkv.to_v.weight",
        "diff_blocks.1.attn.qkv.to_q.bias",
        "diff_blocks.1.attn.qkv.to_k.bias",
        "diff_blocks.1.attn.qkv.to_v.bias",
        "diff_blocks.1.attn.proj.weight",
        "per_channel_statistics.mean-of-means",
    }
    assert torch.equal(state["det_stages.0.0.attn.qkv.to_k.weight"], qkv_weight[2:4])
    assert torch.equal(state["diff_blocks.1.attn.qkv.to_v.bias"], qkv_bias[4:])
    module_keys = set(_meta_ltx25_decoder().state_dict())
    assert {key for key in state if not key.startswith("per_channel_statistics.")} <= module_keys


def test_decoder_state_dict_rejects_gated_checkpoints():
    with pytest.raises(ValueError, match="gated"):
        decoder_state_dict({"decoder.diff_blocks.0.gate_msa": torch.zeros(1)})


@pytest.mark.parametrize("failure", ("gated", "incomplete-qkv"))
def test_decoder_state_dict_failure_clears_discarded_qkv_clones(monkeypatch, failure):
    source = torch.arange(12.0).reshape(6, 2)
    checkpoint = {"decoder.first.qkv.weight": source}
    checkpoint["decoder.second.gate_msa" if failure == "gated" else "decoder.second.qkv.weight"] = torch.ones(1)
    clones = []
    original_clone = torch.Tensor.clone

    def clone(tensor, *args, **kwargs):
        result = original_clone(tensor, *args, **kwargs)
        clones.append(result)
        return result

    monkeypatch.setattr(torch.Tensor, "clone", clone)
    with pytest.raises(ValueError):
        decoder_state_dict(checkpoint)
    assert clones
    assert all(torch.count_nonzero(tensor).item() == 0 for tensor in clones)
    assert torch.equal(source, torch.arange(12.0).reshape(6, 2))


def test_encoder_state_dict_strips_prefix():
    state = encoder_state_dict(
        {
            "encoder.conv_in.conv.weight": torch.zeros(1),
            "per_channel_statistics.std-of-means": torch.ones(1),
            "decoder.conv_in.weight": torch.zeros(1),
        }
    )
    assert set(state) == {"conv_in.conv.weight", "per_channel_statistics.std-of-means"}


def test_unported_configs_are_rejected():
    with pytest.raises(ValueError, match="norm_layer"):
        encoder_kwargs(_vae_config({**TINY_ENCODER_CONFIG, "norm_layer": "group_norm"}, LTX25_DECODER_CONFIG))
    with pytest.raises(ValueError, match="model_output_type"):
        decoder_kwargs({**_vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG), "model_output_type": "v"})
    with pytest.raises(ValueError, match="default_num_inference_steps"):
        decoder_kwargs(
            _vae_config(TINY_ENCODER_CONFIG, {**LTX25_DECODER_CONFIG, "default_num_inference_steps": 2})
        )


def test_tiny_encoder_output_shape_and_frame_crop():
    torch.manual_seed(0)
    encoder = VideoEncoder(**encoder_kwargs(_vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG))).eval()
    with torch.inference_mode():
        latent = encoder(torch.rand(1, 3, 18, 64, 96) * 2 - 1)
    assert latent.shape == (1, 8, 3, 2, 3)


def test_load_video_encoder_from_checkpoint(tmp_path, monkeypatch, eager_encoder):
    torch.manual_seed(0)
    source = VideoEncoder(**encoder_kwargs(_vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG)))
    tensors = {f"encoder.{k}": v for k, v in source.state_dict().items() if not k.startswith("per_channel")}
    tensors["per_channel_statistics.std-of-means"] = torch.full((8,), 2.0)
    tensors["per_channel_statistics.mean-of-means"] = torch.full((8,), 0.5)
    path = tmp_path / "vae.safetensors"
    save_file(tensors, str(path), metadata={"config": json.dumps({"vae": _vae_config(TINY_ENCODER_CONFIG, {})})})

    opened = []
    open_tensors = loader.open_tensors

    @contextmanager
    def record_open(source):
        opened.append(source)
        with open_tensors(source) as reader:
            yield reader

    monkeypatch.setattr(loader, "open_tensors", record_open)

    encoder = load_video_encoder(path, torch.device("cpu"))

    assert all(p.dtype == torch.bfloat16 and not p.requires_grad for p in encoder.parameters())
    assert torch.equal(encoder.conv_in.conv.weight, source.conv_in.conv.weight.bfloat16())
    assert torch.equal(encoder.per_channel_statistics.get_buffer("std-of-means"), torch.full((8,), 2.0).bfloat16())
    assert encoder.conv_in.conv.weight.is_contiguous(memory_format=torch.channels_last_3d)
    assert opened == [path]


def test_a_distilled_encoder_file_sets_the_res_stage_depths_and_replaces_the_vaes_encoder(tmp_path, eager_encoder):
    def tiny(res_layers: int) -> tuple[dict, VideoEncoder]:
        config = {**TINY_ENCODER_CONFIG, "blocks": [["res_x", {"num_layers": res_layers}],
                                                    *TINY_ENCODER_CONFIG["blocks"][1:]]}
        return config, VideoEncoder(**encoder_kwargs(_vae_config(config, LTX25_DECODER_CONFIG)))

    def tensors(encoder: VideoEncoder) -> dict:
        return {k if k.startswith("per_channel") else f"encoder.{k}": v.bfloat16()
                for k, v in encoder.state_dict().items()}

    config, full = tiny(3)
    _, distilled = tiny(1)
    vae, encoder_file = tmp_path / "vae.safetensors", tmp_path / "vae-encoder-max.safetensors"
    save_file(tensors(full), str(vae), metadata={"config": json.dumps({"vae": _vae_config(config, {})})})
    save_file(tensors(distilled), str(encoder_file))

    encoder = load_video_encoder(vae, torch.device("cpu"), encoder_file)

    assert len(encoder.down_blocks[0].res_blocks) == 1
    assert all(torch.equal(encoder.state_dict()[k], v.bfloat16()) for k, v in distilled.state_dict().items())


def test_load_video_encoder_before_sm80_runs_fp16_with_a_float32_tail(tmp_path, monkeypatch, eager_encoder):
    path, source = _encoder_checkpoint(tmp_path)
    monkeypatch.setattr(loader, "half_dtype", lambda device: torch.float16)
    monkeypatch.setattr(video_encoder, "compile_static", lambda fn, mode, device, dtype: fn)

    encoder = load_video_encoder(path, torch.device("cpu"))

    assert encoder.conv_in.conv.weight.dtype == torch.float16
    assert torch.equal(encoder.conv_in.conv.weight, source.conv_in.conv.weight.bfloat16().half())
    assert encoder.conv_out.conv.weight.dtype == torch.float32
    assert encoder.conv_in.conv.weight.is_contiguous(memory_format=torch.channels_last_3d)


def test_a_gpu_without_fast_fp16_encodes_in_fp32_chunks_as_a_whole_fp32_window(tmp_path, monkeypatch, eager_encoder):
    torch.manual_seed(0)
    path, source = _encoder_checkpoint(tmp_path)
    reference = VideoEncoder(**encoder_kwargs(_vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG))).eval()
    reference.load_state_dict({k: v.bfloat16().float() for k, v in source.state_dict().items()})
    monkeypatch.setattr(loader, "has_fast_fp16", lambda device: False)
    monkeypatch.setattr(video_encoder, "compile_static", lambda fn, mode, device, dtype: fn)
    pixels = torch.rand(1, 3, 41, 64, 96) * 2 - 1

    encoder = load_video_encoder(path, torch.device("cpu"))
    with torch.inference_mode():
        latent, whole = encoder(pixels), reference(pixels)

    assert all(p.dtype == torch.float32 for p in encoder.parameters())
    assert encoder.conv_in.conv.weight.is_contiguous()
    torch.testing.assert_close(latent.float(), whole.float(), atol=1e-6, rtol=2**-7)  # one bf16 rounding step


@pytest.mark.parametrize(
    ("device", "fast_fp16", "compiled", "expected"),
    [
        pytest.param("cuda", True, True, True, id="compiled whole-window encoder"),
        pytest.param("cuda", False, True, False, id="fp32 chunks run eagerly"),
        pytest.param("cuda", True, False, False, id="no compiler for the GPU"),
        pytest.param("cpu", True, True, False, id="the CPU encodes eagerly"),
    ],
)
def test_only_a_compiled_gpu_encoder_has_a_graph_per_window_length(monkeypatch, device, fast_fp16, compiled, expected):
    monkeypatch.setattr(loader, "has_fast_fp16", lambda device: fast_fp16)
    monkeypatch.setattr(loader, "half_dtype", lambda device: torch.bfloat16)
    monkeypatch.setattr(loader, "compiles", lambda device, dtype: compiled)

    assert loader.encoder_has_a_graph_per_window_length(torch.device(device)) is expected


@pytest.mark.parametrize("triton", (True, False))
def test_an_eager_amd_encoder_keeps_only_the_kitchen_head_channels_last(tmp_path, monkeypatch, eager_encoder, triton):
    path, _ = _encoder_checkpoint(tmp_path)
    backend = KernelBackend.AMD_TRITON if triton else KernelBackend.AMD_PREBUILT
    monkeypatch.setattr(loader, "kernel_backend", lambda device: backend)
    monkeypatch.setattr(loader, "gpu_architecture", lambda device: "gfx1201")

    encoder = load_video_encoder(path, torch.device("cpu"))

    head = video_encoder.AMD_KITCHEN_DOWN_BLOCKS
    def channels_last(layer):
        return next(layer.parameters()).is_contiguous(memory_format=torch.channels_last_3d)
    assert [channels_last(layer) for layer in (encoder.conv_in, *encoder.down_blocks, encoder.conv_out)] == (
        [True] * (1 + head) + [triton] * (len(encoder.down_blocks) - head + 1))
    tail = encoder.down_blocks[head]
    sample = torch.randn(1, 3, 2, 4, 4, dtype=torch.float16).contiguous(memory_format=torch.channels_last_3d)
    converted = video_encoder._layer_input(sample, tail)
    tail_format = torch.channels_last_3d if triton else torch.contiguous_format
    assert converted.dtype == torch.bfloat16 and converted.is_contiguous(memory_format=tail_format)
    assert encoder.releases_cache_between_stages is not triton


def _reserved_peak_of_a_larger_window_after_a_smaller_one(encoder: VideoEncoder) -> int:
    generator = torch.Generator(device="cuda").manual_seed(0)
    small, large = (torch.rand(1, 3, 17, size, size, device="cuda", generator=generator).bfloat16() * 2 - 1
                    for size in (256, 512))
    torch.cuda.empty_cache()
    with torch.inference_mode():
        video_encoder.encode_cropped(encoder, small)
        torch.cuda.reset_peak_memory_stats()
        video_encoder.encode_cropped(encoder, large)
    return torch.cuda.max_memory_reserved()


@requires_gpu
def test_releasing_the_cache_between_stages_lowers_the_reserved_peak():
    torch.manual_seed(0)
    encoder = VideoEncoder(**encoder_kwargs(_vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG))).cuda().bfloat16()
    keeping = _reserved_peak_of_a_larger_window_after_a_smaller_one(encoder.eval())
    encoder.release_cache_between_stages()
    releasing = _reserved_peak_of_a_larger_window_after_a_smaller_one(encoder)

    assert releasing < keeping


def _load_head_encoder(tmp_path, monkeypatch, backend, architecture, head_blocks):
    config = {**TINY_ENCODER_CONFIG, "blocks": [["res_x", {"num_layers": 1}]] * (head_blocks + 2)}
    path, _ = _encoder_checkpoint(tmp_path, config)
    monkeypatch.setattr(loader, "kernel_backend", lambda device: backend)
    monkeypatch.setattr(loader, "gpu_architecture", lambda device: architecture)
    monkeypatch.setattr(video_encoder, "compile_static", lambda fn, mode, device, dtype: fn)

    encoder = load_video_encoder(path, torch.device("cpu"))

    assert [next(block.parameters()).dtype for block in encoder.down_blocks] == (
        [torch.float16] * head_blocks + [torch.bfloat16] * 2)
    assert encoder.conv_in.conv.weight.dtype == torch.float16
    assert encoder.conv_out.conv.weight.dtype == torch.bfloat16
    return encoder


def test_load_video_encoder_runs_the_amd_high_resolution_head_on_kitchen(tmp_path, monkeypatch, eager_encoder):
    encoder = _load_head_encoder(tmp_path, monkeypatch, KernelBackend.AMD_TRITON, "gfx1201",
                                 video_encoder.AMD_KITCHEN_DOWN_BLOCKS)

    convs = [conv for conv in encoder.modules() if isinstance(conv, video_encoder.CausalConv3d)]
    assert all(conv.kitchen and conv.triton_launch is None for conv in convs)


def test_load_video_encoder_runs_the_listed_nvidia_head_convs_on_triton_and_the_rest_on_kitchen(
    tmp_path, monkeypatch, eager_encoder
):
    pytest.importorskip("triton")
    launch = video_encoder.ConvLaunch(64, 8, 8, 4, 2, 1)
    monkeypatch.setitem(video_encoder.ENCODER_HEADS, (9, 9), video_encoder.EncoderHead(3, {(8, 8): launch}))
    encoder = _load_head_encoder(tmp_path, monkeypatch, KernelBackend.NVIDIA, (9, 9), 3)

    fp16_convs = [conv for conv in (encoder.conv_in, *encoder.down_blocks[:3].modules())
                  if isinstance(conv, video_encoder.CausalConv3d)]
    bf16_convs = [conv for conv in encoder.down_blocks[3:].modules() if isinstance(conv, video_encoder.CausalConv3d)]
    assert encoder.conv_in.triton_launch is None and encoder.conv_in.kitchen
    assert all(conv.triton_launch == launch for conv in fp16_convs if conv is not encoder.conv_in)
    assert all(conv.triton_launch is None for conv in bf16_convs)


def test_an_nvidia_gpu_without_a_measured_kitchen_head_keeps_the_bf16_encoder(tmp_path, monkeypatch, eager_encoder):
    path, _ = _encoder_checkpoint(tmp_path)
    monkeypatch.setattr(loader, "kernel_backend", lambda device: KernelBackend.NVIDIA)
    monkeypatch.setattr(loader, "gpu_architecture", lambda device: (8, 0))

    encoder = load_video_encoder(path, torch.device("cpu"))

    assert all(p.dtype == torch.bfloat16 for p in encoder.parameters())
    assert all(p.is_contiguous(memory_format=torch.channels_last_3d) for p in encoder.parameters() if p.dim() == 5)


def test_every_encoder_head_stays_within_the_fp16_safe_blocks():
    heads = [video_encoder.encoder_head(architecture) for architecture in video_encoder.ENCODER_HEADS]

    assert heads and all(0 < head.down_blocks <= video_encoder.FP16_DOWN_BLOCKS for head in heads)
    assert video_encoder.encoder_head((8, 0)) is None


def test_every_triton_conv_launch_tiles_its_channels_exactly():
    launches = [(channels, launch) for head in video_encoder.ENCODER_HEADS.values()
                for channels, launch in head.triton_convs.items()]

    assert launches and all(inputs % launch.block_in == 0 and outputs % launch.block_out == 0
                            for (inputs, outputs), launch in launches)


@pytest.mark.parametrize("device", (
    "cpu", pytest.param("cuda", marks=requires_gpu)))
def test_kitchen_conv3d_matches_the_causal_conv_and_fuses_the_residual(device):
    pytest.importorskip("comfy_kitchen")
    torch.manual_seed(0)
    block = video_encoder.ResnetBlock3D(16).half().to(device)
    x = torch.randn(1, 16, 5, 6, 7).half().to(device)
    with torch.inference_mode():
        reference = block(x).float()
        for conv in (block.conv1, block.conv2):
            conv.kitchen = True
        out = block(x)

    assert out.dtype == torch.float16
    assert out.is_contiguous(memory_format=torch.channels_last_3d)
    torch.testing.assert_close(out.float(), reference, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("memory_format", (torch.contiguous_format, torch.channels_last_3d))
def test_causal_frames_repeat_the_first_frame_in_the_input_memory_format(memory_format):
    conv = video_encoder.CausalConv3d(4, 8)
    x = torch.randn(1, 4, 3, 5, 6).contiguous(memory_format=memory_format)

    padded = conv._causal_frames(x)

    assert torch.equal(padded, torch.cat((x[:, :, :1].repeat(1, 1, 2, 1, 1), x), dim=2))
    assert padded.is_contiguous(memory_format=memory_format)


@pytest.mark.parametrize(("route", "setting"), [
    ("kitchen", True), ("triton_launch", video_encoder.ConvLaunch(64, 8, 4, 4, 2, 1))])
def test_fp16_conv3d_routes_leave_non_fp16_layers_on_the_torch_conv(monkeypatch, route, setting):
    torch.manual_seed(0)
    conv = video_encoder.CausalConv3d(4, 8).bfloat16()
    x = torch.randn(1, 4, 3, 5, 5).bfloat16()
    reference = conv(x)
    monkeypatch.setattr(torch.ops.comfy_kitchen, "fp16_conv3d", None, raising=False)
    setattr(conv, route, setting)

    assert torch.equal(conv(x), reference)


def test_fp16_with_float32_tail_splits_at_the_fp16_safe_blocks():
    config = {**TINY_ENCODER_CONFIG, "blocks": [["res_x", {"num_layers": 1}]] * (video_encoder.FP16_DOWN_BLOCKS + 2)}
    encoder = VideoEncoder(**encoder_kwargs(_vae_config(config, {}))).to_fp16_with_float32_tail()

    dtypes = [next(block.parameters()).dtype for block in encoder.down_blocks]

    assert dtypes == [torch.float16] * video_encoder.FP16_DOWN_BLOCKS + [torch.float32] * 2
    assert encoder.conv_in.conv.weight.dtype == torch.float16
    assert encoder.conv_out.conv.weight.dtype == torch.float32
    assert encoder.get_buffer("per_channel_statistics.std-of-means").dtype == torch.float32


@pytest.mark.parametrize("frames", [8, 16, 40])
def test_an_encode_in_chunks_gives_the_latents_of_a_whole_window_encode(frames):
    torch.manual_seed(0)
    encoder = VideoEncoder(**encoder_kwargs(_vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG))).eval().double()
    pixels = torch.rand(1, 3, 41, 64, 96, dtype=torch.float64) * 2 - 1
    with torch.inference_mode():
        whole = encoder(pixels)
        encoder.encode_in_chunks(frames)
        chunked = [encoder(pixels), encoder(pixels)]

    assert all(torch.equal(latent, whole) for latent in chunked)


@pytest.mark.parametrize("frames", [9, 25])
def test_a_window_padded_with_its_last_frame_encodes_to_the_latent_frames_of_its_own_encode(frames):
    torch.manual_seed(0)
    encoder = VideoEncoder(**encoder_kwargs(_vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG))).eval().double()
    window = torch.rand(1, 3, frames, 64, 96, dtype=torch.float64) * 2 - 1
    padded = torch.cat([window, window[:, :, -1:].expand(-1, -1, 41 - frames, -1, -1)], dim=2)
    with torch.inference_mode():
        own = encoder(window)
        through_longer = encoder(padded)

    assert torch.equal(through_longer[:, :, : own.shape[2]], own)


def test_encode_chunks_must_line_up_with_the_latent_frames():
    encoder = VideoEncoder(**encoder_kwargs(_vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG)))
    with pytest.raises(ValueError, match="latent frames"):
        encoder.encode_in_chunks(12)


def test_fp16_with_float32_tail_encodes_close_to_float32_and_returns_bf16():
    torch.manual_seed(0)
    encoder = VideoEncoder(**encoder_kwargs(_vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG))).eval()
    pixels = torch.rand(1, 3, 17, 64, 96) * 2 - 1
    with torch.inference_mode():
        reference = encoder(pixels)
        latent = encoder.to_fp16_with_float32_tail()(pixels.half())

    assert latent.dtype == torch.bfloat16
    torch.testing.assert_close(latent.float(), reference.float(), atol=3e-2, rtol=3e-2)


def test_pixel_norm_fp16_survives_squares_past_fp16_range():
    x = torch.tensor([300.0, -400.0, 0.5, 2e3]).view(1, 4, 1, 1, 1)

    normed = video_encoder.PixelNorm()(x.half())

    assert normed.dtype == torch.float16
    torch.testing.assert_close(normed.float(), video_encoder.PixelNorm()(x), atol=2e-3, rtol=2e-3)


def test_pixel_norm_fp16_keeps_eps_for_all_zero_locations():
    assert torch.equal(video_encoder.PixelNorm()(torch.zeros(1, 4, 1, 1, 1, dtype=torch.float16)),
                       torch.zeros(1, 4, 1, 1, 1, dtype=torch.float16))


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_weight_state_cleanup_preserves_the_returned_cpu_model(dtype):
    source = torch.ones(2, 2, dtype=dtype)
    model = loader._build(lambda: torch.nn.Linear(2, 2, bias=False), {"weight": source}, torch.device("cpu"), torch.bfloat16)
    assert torch.equal(model.weight, torch.ones(2, 2, dtype=torch.bfloat16))
    if dtype == torch.bfloat16:
        assert source.untyped_storage().data_ptr() == model.weight.untyped_storage().data_ptr()
        assert torch.count_nonzero(source).item() == 4
    else:
        assert torch.count_nonzero(source).item() == 0


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_weight_state_failure_clears_sources_and_partially_assigned_parameters(dtype):
    sources = {"weight": torch.ones(2, 2, dtype=dtype), "unexpected": torch.ones(1, dtype=dtype)}
    constructed = []

    def factory():
        model = torch.nn.Linear(2, 2, bias=False)
        constructed.append(model)
        return model

    with pytest.raises(RuntimeError, match="Unexpected key"):
        loader._build(factory, sources, torch.device("cpu"), torch.bfloat16)
    assert all(torch.count_nonzero(tensor).item() == 0 for tensor in sources.values())
    assert torch.count_nonzero(constructed[0].weight).item() == 0


@pytest.mark.parametrize("failure", ("stream", "unknown"))
def test_decoder_load_failure_clears_the_already_built_base_and_owned_sources(tmp_path, monkeypatch, failure):
    base = {"decoder.weight": torch.ones(2, 2, dtype=torch.bfloat16)}
    tuned = {"unexpected": torch.ones(1, dtype=torch.bfloat16)}
    base_path, tuned_path = tmp_path / "base", tmp_path / "tuned"
    save_file(base, str(base_path))
    save_file(tuned, str(tuned_path))
    constructed = []
    loaded = []
    read_tensors = loader._read_tensors

    def decoder(**kwargs):
        model = torch.nn.Linear(2, 2, bias=False)
        constructed.append(model)
        return model

    def tensors(reader, prefixes):
        if loaded and failure == "stream":
            raise ValueError("synthetic tuned final-check failure")
        result = read_tensors(reader, prefixes)
        loaded.append(result)
        return result

    monkeypatch.setattr(loader, "DiffusionVideoDecoder", decoder)
    monkeypatch.setattr(loader, "read_vae_config", lambda path: _vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG))
    monkeypatch.setattr(loader, "_read_tensors", tensors)
    exception, message = (ValueError, "final-check") if failure == "stream" else (KeyError, "not in the decoder")
    with pytest.raises(exception, match=message):
        loader.load_video_decoder(base_path, tuned_path, torch.device("cpu"))
    assert torch.count_nonzero(loaded[0]["decoder.weight"]).item() == 0
    if failure == "unknown":
        assert torch.count_nonzero(constructed[0].weight).item() == 0
        assert torch.count_nonzero(loaded[1]["unexpected"]).item() == 0


def test_decoder_load_success_preserves_cpu_weights_and_clears_overlay_sources(tmp_path, monkeypatch):
    base = {"decoder.weight": torch.ones(2, 2, dtype=torch.bfloat16)}
    tuned = {"weight": torch.full((2, 2), 2, dtype=torch.bfloat16)}
    base_path, tuned_path = tmp_path / "base", tmp_path / "tuned"
    save_file(base, str(base_path))
    save_file(tuned, str(tuned_path))
    loaded = []
    read_tensors = loader._read_tensors

    def tensors(reader, prefixes):
        result = read_tensors(reader, prefixes)
        loaded.append(result)
        return result
    monkeypatch.setattr(loader, "DiffusionVideoDecoder", lambda **kwargs: torch.nn.Linear(2, 2, bias=False))
    monkeypatch.setattr(loader, "read_vae_config", lambda path: _vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG))
    monkeypatch.setattr(loader, "_read_tensors", tensors)
    model = loader.load_video_decoder(base_path, tuned_path, torch.device("cpu"))
    assert torch.equal(model.weight, torch.full((2, 2), 2, dtype=torch.bfloat16))
    assert loaded[0]["decoder.weight"].untyped_storage().data_ptr() == model.weight.untyped_storage().data_ptr()
    assert torch.count_nonzero(loaded[1]["weight"]).item() == 0


def _ltx25_layout(decoder: DiffusionVideoDecoder, canvas: int, free_bytes: int) -> TileSizeConfig:
    return decoder.recommended_tiling_config(height=canvas, width=canvas, num_frames=WINDOW_FRAMES, free_bytes=free_bytes)


def test_ltx25_tiling_needs_minimum_budget(memory_records):
    """Under the least budget no tile fits; the least budget gets the smallest tiles, a roomy one a single tile."""
    decoder = _meta_ltx25_decoder()
    least = _least_budget_with_a_tile_plan(decoder, frames=WINDOW_FRAMES, height=512, width=512)
    with pytest.raises(ValueError, match="Cannot fit"):
        _ltx25_layout(decoder, 512, least - 1)
    assert _ltx25_layout(decoder, 512, least) == decoder.smallest_tiling_config()
    roomy = _ltx25_layout(decoder, 512, 24 << 30)
    assert (roomy.frames.tile_size >= WINDOW_FRAMES, roomy.height.tile_size, roomy.width.tile_size) == (True, 512, 512)
    logged = memory_records("decode tiles")[-3:]
    window = f"{WINDOW_FRAMES}x512x512"
    assert [(dict(record.inputs)["window"], dict(record.inputs)["budget"]) for record in logged] == [
        (window, (least - 1) // MIB * MIB), (window, least // MIB * MIB), (window, 24 << 30)
    ]
    assert logged[0].outcome == "none fits"
    assert logged[2].outcome == f"1 x {roomy.frames.tile_size}x512x512 tiles"


@pytest.mark.parametrize("canvas", [512, 768])
def test_the_threshold_for_holding_windows_on_the_gpu_leaves_a_one_tile_decode_beside_them(canvas):
    """Decoded windows wait on the GPU only from ``GPU_WINDOWS_MIN_FREE`` of budget on; with every window decoded
    ahead held there, a later decode still gets the single tile of unlimited memory, so no tile layout changes."""
    decoder = _meta_ltx25_decoder()
    held = GPU_DECODE_AHEAD * 3 * WINDOW_FRAMES * canvas * canvas
    beside_held = _ltx25_layout(decoder, canvas, GPU_WINDOWS_MIN_FREE.bytes - held)
    assert beside_held == _ltx25_layout(decoder, canvas, 1 << 50)
    assert (beside_held.height.tile_size, beside_held.width.tile_size) == (canvas, canvas)


@pytest.mark.parametrize("canvas", [512, 768])
def test_a_free_vram_decode_budget_never_rounds_a_fitting_reading_under_the_smallest_tiles(monkeypatch, canvas):
    least = _least_budget_with_a_tile_plan(_meta_ltx25_decoder(), frames=WINDOW_FRAMES, height=canvas, width=canvas)
    free = {"now": 0}
    monkeypatch.setattr(vram_budget, "read_gpu_memory", lambda device: gpu_reading(free["now"]))
    budget = vram_budget.free_vram_budget(torch.device("cuda"), 1 << 50)

    def budget_at(reading):
        free["now"] = reading
        return budget(canvas)

    assert min(budget_at(reading) for reading in range(least, least + (3 << 30), 61 * MIB + 1)) >= least


def test_ltx25_tiling_fits_when_free_bytes_already_excludes_the_resident_decoder():
    """An 8 GB card's free VRAM once the decoder loaded (RTX 3070 Ti) decodes a 512 px window in full-size tiles."""
    config = _ltx25_layout(_meta_ltx25_decoder(), 512, 3_465_125_888)
    assert (config.height.tile_size, config.width.tile_size) == (512, 512)


@pytest.mark.parametrize("budget_mib", [5632, 1336])
def test_basic_plans_short_windows_for_the_padded_decode(budget_mib, memory_records):
    """#1035: Basic pads nine frames to seventeen. A 16-frame tile splits even a roomy decode in two."""
    decoder = _meta_ltx25_decoder({**LTX25_DECODER_CONFIG, "stage_depths": [4, 6, 4, 2, 2]})

    def plan(frames):
        return decoder.recommended_tiling_config(height=512, width=512, num_frames=frames, free_bytes=budget_mib * MIB)

    assert plan(9) == plan(17)
    short, padded = [dict(record.inputs) for record in memory_records("decode tiles")]
    assert short["window"] == "9x512x512"
    assert short["stage4"] == padded["stage4"]


def test_ltx25_tile_schedule_masks_partition_unity():
    decoder = _meta_ltx25_decoder()
    frames, height, width = 121, 512, 768
    config = TileSizeConfig(
        frames=DimensionSizeConfig(tile_size=80, overlap=40),
        height=DimensionSizeConfig(tile_size=320, overlap=160),
        width=DimensionSizeConfig(tile_size=384, overlap=160),
    )
    strides = [tuple(u.stride) for u in decoder.upsamples]
    s4 = diffusion_tiling.stage4_thw_from_latent(strides, 16, 16, 24, drop_leading_frame=True)
    tiles = diffusion_tiling.prepare_tile_schedule(
        torch.Size([1, 128, *s4]),
        config,
        upsample3_stride=strides[3],
        patch_size=decoder.patch_size,
        min_tile_size=decoder.tile_min_sizes,
    )

    assert len({t.out_coords[2] for t in tiles}) > 1
    assert len({t.out_coords[3] for t in tiles}) > 1
    coverage = torch.zeros(1, 1, frames, height, width)
    for tile in tiles:
        region = torch.ones(1, 1, *(s.stop - s.start for s in tile.out_coords[2:]))
        coverage[tile.out_coords] += scale_by_masks_1d(region, tile.masks_1d)
    torch.testing.assert_close(coverage, torch.ones_like(coverage))


def _tiny_decoder(stage5_depth: int = 1) -> DiffusionVideoDecoder:
    torch.manual_seed(0)
    return DiffusionVideoDecoder(
        in_channels=8,
        out_channels=3,
        patch_size=4,
        head_dim=16,
        stage_channels=(128, 64, 32, 32, 16),
        stage_depths=(1, 1, 1, 1, stage5_depth),
        stage_kernels=((3, 3, 3),) * 5,
        upsamples=(((1, 2, 2), 2), ((2, 1, 1), 2), ((2, 2, 2), 1), ((2, 2, 2), 2)),
        stage5_kernel=(3, 3, 3),
        stage5_channels=16,
        t_emb_dim=32,
        timestep_scale_multiplier=1000.0,
    ).eval()


def _tiny_decoder_checkpoint(tmp_path, stage5_depth: int = 1) -> tuple[DiffusionVideoDecoder, Path]:
    """``_tiny_decoder`` and the VAE file holding it as the base decoder."""
    source = _tiny_decoder(stage5_depth)
    config = {**LTX25_DECODER_CONFIG, "in_channels": 8, "head_dim": 16, "stage_channels": [128, 64, 32, 32, 16],
              "stage_depths": [1, 1, 1, 1, stage5_depth], "stage_kernels": [[3, 3, 3]] * 5, "stage5_kernel": [3, 3, 3],
              "stage5_channels": 16, "t_emb_dim": 32}
    base = tmp_path / "base.safetensors"
    save_file({f"decoder.{name}": tensor for name, tensor in source.state_dict().items()}, str(base),
              metadata={"config": json.dumps({"vae": _vae_config(TINY_ENCODER_CONFIG, config)})})
    return source, base


def test_load_video_decoder_opens_base_once(tmp_path, monkeypatch):
    source, base = _tiny_decoder_checkpoint(tmp_path)
    tuned = tmp_path / "tuned.safetensors"
    name, tensor = next(iter(source.state_dict().items()))
    overlay = torch.full_like(tensor, 2)
    save_file({name: overlay}, str(tuned))
    opened = []
    open_tensors = loader.open_tensors

    @contextmanager
    def record_open(path):
        opened.append(path)
        with open_tensors(path) as reader:
            yield reader

    monkeypatch.setattr(loader, "open_tensors", record_open)
    decoder = loader.load_video_decoder(base, tuned, torch.device("cpu"))
    assert torch.equal(decoder.state_dict()[name], overlay.bfloat16())
    assert opened == [base, tuned]


def test_a_tuned_decoder_with_fewer_diffusion_blocks_sets_and_replaces_stage5(tmp_path):
    source, base = _tiny_decoder_checkpoint(tmp_path, stage5_depth=3)
    tuned = tmp_path / "tuned.safetensors"
    student = {name: torch.full_like(tensor, index + 2.0) for name, tensor in source.state_dict().items()
               for index in (0, 1) if name.startswith(f"diff_blocks.{index}.")}
    save_file(student, str(tuned))

    decoder = loader.load_video_decoder(base, tuned, torch.device("cpu"))

    assert len(decoder.diff_blocks) == 2
    assert all(torch.equal(decoder.state_dict()[name], tensor.bfloat16()) for name, tensor in student.items())


def test_load_video_decoder_builds_in_the_devices_half_dtype(tmp_path, monkeypatch):
    source, base = _tiny_decoder_checkpoint(tmp_path)
    tuned = tmp_path / "tuned.safetensors"
    name, tensor = next(iter(source.state_dict().items()))
    save_file({name: tensor.bfloat16()}, str(tuned))
    monkeypatch.setattr(loader, "half_dtype", lambda device: torch.float16)
    monkeypatch.setattr(loader, "compile_diffusion_blocks", lambda device, dtype: None)

    decoder = loader.load_video_decoder(base, tuned, torch.device("cpu"))

    assert {p.dtype for p in decoder.parameters()} == {torch.float16}


@pytest.mark.parametrize(("damage", "reason"), [
    ("input", "non-finite decoder input"),
    ("weight", "non-finite decoder weights"),
    ("overflow", "input and weights are finite"),
])
def test_invalid_pixels_identify_what_was_non_finite_at_decode(damage, reason):
    decoder = _tiny_decoder()
    latent = torch.randn(1, 8, 2, 2, 2)
    with torch.inference_mode():
        if damage == "input":
            latent.flatten()[0] = float("nan")
        else:
            decoder.conv_in.weight.flatten()[0] = float("nan") if damage == "weight" else 3e38
        next_step = "Start the same video again to continue from the saved work"
        with pytest.raises(RuntimeError, match=f"LTX decoder produced non-finite pixels.*{reason}.*{next_step}"):
            decoded_frames(decoder, latent, 7, 4 << 30, latent.device, limit_cache=False)


def test_decode_latent_computes_in_the_decoder_dtype_and_returns_the_latent_dtype(monkeypatch):
    decoder = _tiny_decoder()
    tiled_decode = decoder.tiled_decode
    seen = []
    monkeypatch.setattr(decoder, "tiled_decode",
                        lambda latent, tiling, generator: seen.append(latent.dtype) or tiled_decode(latent, tiling, generator))
    latent = torch.randn(1, 8, 3, 3, 4).bfloat16()

    video = loader.decode_latent(decoder, latent, 4 << 30, torch.Generator().manual_seed(1), limit_cache=False)
    reference = loader.decode_latent(decoder, latent.float(), 4 << 30, torch.Generator().manual_seed(1), limit_cache=False)

    assert seen == [torch.float32, torch.float32]
    assert video.dtype == torch.bfloat16
    assert torch.equal(video, reference.bfloat16())


def _refuse_tiled_decodes(monkeypatch, decoder: DiffusionVideoDecoder, refusals: int,
                          failure=GPU_REFUSALS["allocator"]) -> None:
    """The first ``refusals`` decodes draw noise and then fail with ``failure()``, as a GPU that runs out of memory
    can mid-way."""
    tiled_decode = decoder.tiled_decode
    left = [refusals]

    def refusing(latent, tiling, generator):
        if left[0]:
            left[0] -= 1
            torch.randn(4, generator=generator)
            raise failure()
        return tiled_decode(latent, tiling, generator)

    monkeypatch.setattr(decoder, "tiled_decode", refusing)


@pytest.mark.parametrize("refusal", GPU_REFUSALS.values(), ids=GPU_REFUSALS.keys())
def test_a_decode_the_gpu_refuses_runs_again_with_a_smaller_budget_and_the_same_noise(monkeypatch, refusal):
    decoder = _tiny_decoder()
    latent = torch.randn(1, 8, 3, 3, 4)
    reference = loader.decode_latent(decoder, latent, 8 << 30, torch.Generator().manual_seed(1), limit_cache=False)
    _refuse_tiled_decodes(monkeypatch, decoder, refusals=1, failure=refusal)

    video = loader.decode_latent(decoder, latent, 8 << 30, torch.Generator().manual_seed(1), limit_cache=False)

    assert torch.equal(video, reference)


def test_a_gpu_fault_during_a_decode_is_raised_without_decoding_again(monkeypatch):
    decoder = _tiny_decoder()
    _refuse_tiled_decodes(monkeypatch, decoder, refusals=1, failure=illegal_memory_access)

    with pytest.raises(torch.AcceleratorError, match="illegal memory access"):
        loader.decode_latent(decoder, torch.randn(1, 8, 3, 3, 4), 8 << 30, torch.Generator().manual_seed(1), limit_cache=False)


_SQUEEZE_RECOVERY = [27 / 64] * 4 + [9 / 16] * 4 + [3 / 4] * 4 + [1.0]
_RAISES_REFUSED_AGAIN = [3 / 4] * 4 + [1.0] + [3 / 4] * 8 + [1.0, 3 / 4]


@pytest.mark.parametrize(("refusals", "shares"), [
    ([0] * 5, [1.0] * 5),
    ([3] + [0] * 12, _SQUEEZE_RECOVERY),
    ([1, 0, 0, 0, 0, 1] + [0] * 8 + [1], _RAISES_REFUSED_AGAIN),
], ids=("never_refused", "one_time_squeeze", "refused_at_every_raise"))
def test_the_decode_share_comes_back_a_step_after_clean_windows_and_waits_longer_after_each_refused_one(
    refusals, shares
):
    share = diffusion_tiling.DecodeShare()
    after = []
    for refused in refusals:
        share = diffusion_tiling.decode_share_after(share, refused)
        after.append(share.fraction)

    assert after == shares


def test_repeated_refusals_never_leave_the_decoder_waiting_hundreds_of_windows_to_recover():
    share = diffusion_tiling.DecodeShare(lowered=2, refused_windows=8)
    for expected in (0.75, 1.0):
        before = share.fraction
        for _ in range(15):
            share = diffusion_tiling.decode_share_after(share, 0)
        assert share.fraction == before
        share = diffusion_tiling.decode_share_after(share, 0)
        assert share.fraction == expected


@pytest.mark.parametrize(("refused_side", "other_side"), [(4, 3), (3, 4)])
def test_a_refusal_and_recovery_only_affect_windows_on_the_same_canvas(monkeypatch, refused_side, other_side):
    decoder = _tiny_decoder()
    refused = torch.randn(1, 8, 3, refused_side, refused_side)
    other = torch.randn(1, 8, 3, other_side, other_side)
    monkeypatch.setattr(loader, "reserving_at_most", lambda device, budget: nullcontext())

    def decode(latent):
        return loader.decode_latent(decoder, latent, 1280 * MIB, torch.Generator().manual_seed(1), limit_cache=True)

    full, other_full = decode(refused), decode(other)
    _refuse_tiled_decodes(monkeypatch, decoder, refusals=1)
    smaller = decode(refused)
    assert not torch.equal(smaller, full)
    for _ in range(4):
        assert torch.equal(decode(other), other_full)
    assert torch.equal(decode(refused), smaller)


@pytest.mark.parametrize(("refuses", "first_budgets_gib", "logged_shares"), [
    (lambda window, budget: window == 0 and budget > 6 << 30, [8, 6, 6, 6, 6, 8], ["0.75", "1.00"]),
    (lambda window, budget: budget > 6 << 30, [8, 6, 6, 6, 6, 8, 6, 6, 6, 6, 6, 6, 6, 6, 8],
     ["0.75", "1.00", "0.75", "1.00", "0.75"]),
], ids=("one_time_squeeze", "gpu_needs_more_than_the_estimate"))
def test_a_refused_decode_lowers_the_later_windows_budgets_until_clean_windows_raise_them_again(
    monkeypatch, memory_records, refuses, first_budgets_gib, logged_shares
):
    decoder = _tiny_decoder()
    planned: list[list[int]] = []
    choose = loader._decode_tiling
    monkeypatch.setattr(loader, "_decode_tiling", lambda d, pixels, free: planned[-1].append(free) or choose(d, pixels, free))
    tiled_decode = decoder.tiled_decode

    def gpu(latent, tiling, generator):
        if refuses(len(planned) - 1, planned[-1][-1]):
            raise torch.OutOfMemoryError("CUDA out of memory")
        return tiled_decode(latent, tiling, generator)

    monkeypatch.setattr(decoder, "tiled_decode", gpu)
    latent = torch.randn(1, 8, 3, 3, 4)

    for _ in first_budgets_gib:
        planned.append([])
        loader.decode_latent(decoder, latent, 8 << 30, torch.Generator().manual_seed(1), limit_cache=False)

    assert [budgets[0] >> 30 for budgets in planned] == first_budgets_gib
    assert [record.outcome for record in memory_records("decode share")] == logged_shares


@pytest.mark.parametrize(("lowered", "after"), [(0, 3), (3, 3)], ids=("large_tile_refused", "share_below_minimum"))
def test_smallest_tiles_keep_the_window_limit_until_it_refuses_them(monkeypatch, lowered, after):
    """#1021: the full budget fits a whole window. A lowered share can fall below even the smallest tiles.
    Only the final uncapped decode succeeds, with the original noise. The share falls a step per quarter taken
    off the tile budget, so the next window starts in the tiles this one reached; the uncapped try, which no
    share avoids, leaves it alone."""
    decoder = _tiny_decoder()
    latent = torch.randn(1, 8, 3, 3, 4)
    reference = loader.decode_latent(decoder, latent, GIB, torch.Generator().manual_seed(1), limit_cache=False)
    if lowered:
        decoder.budget_shares[96, 128] = diffusion_tiling.DecodeShare(lowered=lowered, refused_windows=1)

    @contextmanager
    def refuse_under_limit(device, budget):
        with monkeypatch.context() as limited:
            _refuse_tiled_decodes(limited, decoder, refusals=1)
            yield

    monkeypatch.setattr(loader, "reserving_at_most", refuse_under_limit)
    video = loader.decode_latent(decoder, latent, 2 * GIB, torch.Generator().manual_seed(1), limit_cache=True)

    assert torch.equal(video, reference)
    assert decoder.budget_shares[96, 128].lowered == after


@pytest.mark.parametrize(("free_bytes", "limit_cache", "refusals"), [
    (8 * GIB, False, 100), (GIB, True, 1), (2 * GIB, True, 3),
], ids=("in_process", "no_tile_fits", "large_then_small_then_uncapped"))
def test_a_decode_refused_down_to_the_smallest_tile_raises_out_of_memory(monkeypatch, free_bytes, limit_cache, refusals):
    decoder = _tiny_decoder()
    monkeypatch.setattr(loader, "reserving_at_most", lambda device, budget: nullcontext())
    _refuse_tiled_decodes(monkeypatch, decoder, refusals=refusals)

    with pytest.raises(torch.OutOfMemoryError):
        loader.decode_latent(decoder, torch.randn(1, 8, 3, 3, 4), free_bytes, torch.Generator().manual_seed(1),
                             limit_cache=limit_cache)


@requires_gpu
@pytest.mark.parametrize(("limit_cache", "budget", "capped"), [
    (True, "roomy", True), (True, "no_tile_fits", False), (True, "smallest_tiles_refused", False),
    (False, "roomy", False),
], ids=("beside_another_process", "no_tile_fits", "smallest_tiles_refused", "in_this_process"))
def test_a_decode_caches_at_most_its_budget_less_the_safety_beside_another_process(
    monkeypatch, limit_cache, budget, capped
):
    """A decode that frees a block and then needs a slightly bigger one grows the cache past both, unless
    it is held to the budget less ``DECODE_TILE_SAFETY``; a window no tile fits keeps the whole GPU (#973), and
    so does one in the smallest tiles once the limit refused them, with no smaller tiles to decode in (#1021)."""
    device = torch.device("cuda:0")
    decoder = _tiny_decoder()
    free_bytes = {
        "roomy": DECODE_TILE_SAFETY.bytes + GIB,
        "no_tile_fits": DECODE_TILE_SAFETY.bytes,
        "smallest_tiles_refused": _least_budget_with_a_tile_plan(decoder, 17, 96, 128),
    }[budget]

    def fragmenting_decode(decoder, latent, pixels, tiling, generator):
        torch.empty(600 << 20, dtype=torch.uint8, device=device)
        torch.empty(700 << 20, dtype=torch.uint8, device=device)
        return torch.zeros(1, 3, *pixels)

    monkeypatch.setattr(loader, "_decode_in_tiles", fragmenting_decode)
    torch.empty(1, device=device)
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)

    loader.decode_latent(decoder, torch.randn(1, 8, 3, 3, 4, device=device), free_bytes, None, limit_cache=limit_cache)

    assert (torch.cuda.max_memory_reserved(device) - reserved <= GIB) == capped
    torch.empty(3 * GIB, dtype=torch.uint8, device=device)


@requires_gpu
def test_a_lowered_decode_share_keeps_the_cache_limit_of_the_whole_budget(monkeypatch):
    """#1021: tiles planned for a lowered share still decode beside the memory the GPU has. A cache limit that
    shrinks with the share refuses a decode the GPU has room for, and each such refusal lowers the share again."""
    device = torch.device("cuda:0")
    decoder = _tiny_decoder()
    decoder.budget_shares[96, 128] = diffusion_tiling.DecodeShare(lowered=2, refused_windows=1)

    def decode_over_the_tile_estimate(decoder, latent, pixels, tiling, generator):
        torch.empty(2 * GIB, dtype=torch.uint8, device=device)
        return torch.zeros(1, 3, *pixels)

    monkeypatch.setattr(loader, "_decode_in_tiles", decode_over_the_tile_estimate)
    torch.empty(1, device=device)
    torch.cuda.empty_cache()

    loader.decode_latent(decoder, torch.randn(1, 8, 3, 3, 4, device=device), DECODE_TILE_SAFETY.bytes + 3 * GIB, None,
                         limit_cache=True)

    assert decoder.budget_shares[96, 128].lowered == 2


def _least_budget_with_a_tile_plan(decoder: DiffusionVideoDecoder, frames: int, height: int, width: int) -> int:
    low, high = 0, 8 << 30
    while high - low > 1:
        middle = (low + high) // 2
        try:
            decoder.recommended_tiling_config(height=height, width=width, num_frames=frames, free_bytes=middle)
            high = middle
        except ValueError:
            low = middle
    return high


def test_a_budget_no_tile_fits_decodes_in_the_smallest_tiles_and_warns_once(monkeypatch, caplog):
    decoder = _tiny_decoder()
    monkeypatch.setattr(loader, "_over_budget_layouts", set())
    latent = torch.randn(1, 8, 3, 3, 4)
    least_budget = _least_budget_with_a_tile_plan(decoder, frames=17, height=96, width=128)
    reference = loader.decode_latent(decoder, latent, least_budget, torch.Generator().manual_seed(1), limit_cache=False)

    with caplog.at_level("WARNING", logger=loader.__name__):
        videos = [loader.decode_latent(decoder, latent, 1 << 30, torch.Generator().manual_seed(1), limit_cache=False) for _ in range(2)]

    assert decoder.recommended_tiling_config(
        height=96, width=128, num_frames=17, free_bytes=least_budget
    ) == decoder.smallest_tiling_config()
    assert all(torch.equal(video, reference) for video in videos)
    assert [r.getMessage() for r in caplog.records] == [
        "Not enough free GPU memory to decode 17 frames x 96x128 px with LTX; decoding in the smallest tiles "
        "(16 frames x 64x64 px), which can be much slower"
    ]


@pytest.mark.parametrize("stage", ("encoder", "decoder"))
def test_vae_reader_close_failure_clears_loaded_weights(tmp_path, monkeypatch, stage):
    path = tmp_path / "vae.safetensors"
    config = _vae_config(TINY_ENCODER_CONFIG, LTX25_DECODER_CONFIG)
    save_file({f"{stage}.weight": torch.ones(2)}, str(path), metadata={"config": json.dumps({"vae": config})})
    reads = []
    open_tensors = loader.open_tensors

    @contextmanager
    def fail_on_close(source):
        with open_tensors(source) as reader:
            reads.append(ReadObserver(reader))
            yield reader
        raise ValueError("synthetic reader-close failure")

    monkeypatch.setattr(loader, "open_tensors", fail_on_close)
    with pytest.raises(ValueError, match="reader-close failure"):
        if stage == "encoder":
            loader.load_video_encoder(path, torch.device("cpu"))
        else:
            loader.load_video_decoder(path, tmp_path / "unused", torch.device("cpu"))
    (retained,) = reads[0].destinations
    assert torch.count_nonzero(retained).item() == 0


def test_tiny_decoder_multi_tile_decode_is_seeded_and_shaped():
    decoder = _tiny_decoder()
    latent = torch.randn(1, 8, 3, 3, 4)
    config = TileSizeConfig(
        frames=DimensionSizeConfig(tile_size=16, overlap=8),
        height=DimensionSizeConfig(tile_size=64, overlap=32),
        width=DimensionSizeConfig(tile_size=64, overlap=32),
    )

    def decode(seed: int) -> list[torch.Tensor]:
        with torch.inference_mode():
            return list(decoder.tiled_decode(latent, config, torch.Generator().manual_seed(seed)))

    chunks = decode(1)
    pixels = torch.cat(chunks, dim=2)
    assert len(chunks) > 1
    assert pixels.shape == (1, 3, 17, 96, 128)
    assert torch.isfinite(pixels).all()
    assert torch.equal(pixels, torch.cat(decode(1), dim=2))
    assert not torch.equal(pixels, torch.cat(decode(2), dim=2))


def test_spatial_tiles_hold_only_one_stage_4_result_at_a_time(monkeypatch):
    decoder = _tiny_decoder()
    stage_4 = decoder.forward_stage_4
    live = weakref.WeakSet()
    peak = 0

    def track_live_tiles(*args, **kwargs):
        nonlocal peak
        tile = stage_4(*args, **kwargs)
        live.add(tile)
        peak = max(peak, len(live))
        return tile

    monkeypatch.setattr(decoder, "forward_stage_4", track_live_tiles)
    loader.decode_latent(decoder, torch.randn(1, 8, 3, 3, 4), GIB, torch.Generator().manual_seed(1), limit_cache=False)
    assert peak == 1


def test_decode_latent_frees_activations_left_in_reference_cycles(monkeypatch):
    """torch.compile keeps a call that compiled a new tile shape in reference cycles; the next
    window's budget must not count those activations as used."""
    decoder = _tiny_decoder()
    tiled_decode = decoder.tiled_decode
    left_behind = []

    def tiled_decode_leaving_a_cycle(latent, tiling, generator):
        cycle = {"activation": torch.ones(64)}
        cycle["self"] = cycle
        left_behind.append(weakref.ref(cycle["activation"]))
        return tiled_decode(latent, tiling, generator)

    monkeypatch.setattr(decoder, "tiled_decode", tiled_decode_leaving_a_cycle)
    monkeypatch.setattr(loader, "_decoded_layouts", set())
    gc.collect()
    gc.disable()
    try:
        loader.decode_latent(decoder, torch.randn(1, 8, 3, 3, 4), 4 << 30, torch.Generator().manual_seed(1), limit_cache=False)
        assert left_behind[0]() is None
    finally:
        gc.enable()


def test_modulating_mlp_chunks_match_one_unchunked_pass(monkeypatch):
    monkeypatch.setattr(T, "SWIGLU_TILE_TOKENS", 7)
    torch.manual_seed(0)
    mlp = T.SwiGLU(16, 32)
    norm = torch.nn.RMSNorm(16)
    x = torch.randn(1, 2, 3, 4, 16)
    scale = torch.randn(1, 1, 1, 1, 16)
    shift = torch.randn(1, 1, 1, 1, 16)

    with torch.inference_mode():
        y = torch.nn.functional.rms_norm(x, (16,), norm.weight, 1e-6) * (1 + scale) + shift
        expected = x + mlp.w_down(torch.nn.functional.silu(mlp.w_gate(y)) * mlp.w_up(y))
        actual = T.residual_modulating_mlp(x.clone(), mlp, norm, scale, shift)

    torch.testing.assert_close(actual, expected)


def test_decoder_blocks_compile_once_with_static_shapes(monkeypatch):
    monkeypatch.setattr(T, "_slab_attention", T._attn_on_w_slab)
    monkeypatch.setattr(T, "_mlp_chunk", T.modulated_swiglu)
    monkeypatch.setattr(T, "_add_context", T.add_folded_context)
    calls = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: calls.append((fn, kwargs)) or (lambda *a: fn(*a)))

    T.compile_diffusion_blocks(torch.device("cpu"), torch.bfloat16)
    compiled = list(calls)
    T.compile_diffusion_blocks(torch.device("cpu"), torch.bfloat16)
    assert compiled and calls == compiled


def test_slab_attention_of_core_columns_matches_full_slab_attention():
    torch.manual_seed(0)
    attn = T.NeighborhoodAttention3D(32, (3, 5, 5), head_dim=16)
    norm = torch.nn.RMSNorm(32)
    x = torch.randn(1, 4, 6, 12, 32)
    scale, shift = torch.randn(2, 1, 1, 1, 1, 32) * 0.1
    w_pos = torch.arange(12, dtype=torch.float32) + 7
    halo, core_len = 2, 7

    with torch.inference_mode():
        y = torch.nn.functional.rms_norm(x, (32,), norm.weight, 1e-6) * (1 + scale) + shift
        q, k, v = attn.project_qkv(y)
        q = T.apply_abs_rope_slab(attn.q_norm(q) * attn.scale, attn, w_pos)
        k = T.apply_abs_rope_slab(attn.k_norm(k), attn, w_pos)
        full = na3d(q, k, v, attn.kernel_size, 0).reshape(1, 4, 6, 12, 32)
        expected = attn.proj(full)[:, :, :, halo : halo + core_len]
        columns = torch.arange(halo, 12)
        actual = T._attn_on_w_slab(attn, norm, x[:, :, :, :halo], x, columns, w_pos, scale, shift, core_len, True)

    torch.testing.assert_close(actual, expected)


def test_decode_latent_logs_and_collects_compile_garbage_only_on_a_layouts_first_decode(monkeypatch, caplog):
    """A full gc.collect costs ~90 ms per window with a job's heap; only a new layout compiles."""
    decoder = _tiny_decoder()
    collections = []
    monkeypatch.setattr(loader, "_decoded_layouts", set())
    monkeypatch.setattr(loader, "_free_compile_garbage", lambda: collections.append(True))

    with caplog.at_level("INFO", logger=loader.__name__):
        for _ in range(3):
            loader.decode_latent(decoder, torch.randn(1, 8, 3, 3, 4), 4 << 30, torch.Generator().manual_seed(1), limit_cache=False)
        assert len(collections) == 1
        loader.decode_latent(decoder, torch.randn(1, 8, 3, 4, 4), 4 << 30, torch.Generator().manual_seed(1), limit_cache=False)

    assert len(collections) == 2
    assert [r.getMessage() for r in caplog.records] == [
        "LTX decode: 17 frames x 96x128 px in tiles of 24 frames x 96x128 px",
        "LTX decode: 17 frames x 128x128 px in tiles of 24 frames x 128x128 px",
    ]


@pytest.mark.parametrize("drop_leading_frame", (True, False))
def test_folded_context_matches_upsample_then_context_proj(drop_leading_frame):
    torch.manual_seed(0)
    upsample = T.LinearPixelShuffleUpsample(8, (2, 2, 2), 2)
    context_proj = torch.nn.Linear(4, 16)
    stage4 = torch.randn(1, 3, 4, 9, 8)
    frames = 5 if drop_leading_frame else 6
    x = torch.randn(1, frames, 8, 17, 16)

    with torch.inference_mode():
        context = context_proj(upsample(stage4, drop_leading_frame=drop_leading_frame))
        expected = x + context[:, :, :, :17]
        actual = T.inject_deferred_context(
            x.clone(), stage4, upsample, context_proj, None, drop_leading_frame=drop_leading_frame
        )

    torch.testing.assert_close(actual, expected)


def test_w_chunked_attention_equals_one_slab_with_edge_replicated_halos():
    torch.manual_seed(0)
    attn = T.NeighborhoodAttention3D(32, (3, 5, 5), head_dim=16).double()
    norm = torch.nn.RMSNorm(32).double()
    x = torch.randn(1, 4, 6, 16, 32, dtype=torch.float64)
    scale, shift = torch.randn(2, 1, 1, 1, 1, 32, dtype=torch.float64) * 0.1
    halo = 2

    with torch.inference_mode():
        left, right = x[:, :, :, :1], x[:, :, :, -1:]
        padded = torch.cat([left.expand(-1, -1, -1, halo, -1), x, right.expand(-1, -1, -1, halo, -1)], dim=3)
        w_pos = torch.arange(16 + 2 * halo, dtype=torch.float32) - halo
        columns = torch.arange(halo, 16 + 2 * halo)
        expected = x + T._attn_on_w_slab(attn, norm, padded[:, :, :, :halo], padded, columns, w_pos, scale, shift, 16, True)
        actual = T.w_chunked_attention_residual(x.clone(), attn, norm, scale, shift)

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("compiling", (True, False))
def test_abs_rope_rotates_each_pair_by_its_axis_position(compiling, monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    attn = T.NeighborhoodAttention3D(64, (3, 3, 3), head_dim=32)
    x = torch.randn(1, 5, 3, 4, 2, 32)
    w_pos = torch.arange(4, dtype=torch.float32) + 9

    d_t, d_h, d_w = attn.rope_dim_split
    positions = torch.stack(torch.meshgrid(torch.arange(5.0), torch.arange(3.0), w_pos, indexing="ij"), -1)
    axis = torch.tensor([0] * (d_t // 2) + [1] * (d_h // 2) + [2] * (d_w // 2))
    angles = positions[..., axis] * torch.cat([attn.rope_inv_t, attn.rope_inv_h, attn.rope_inv_w])
    pairs = torch.view_as_complex(x.reshape(1, 5, 3, 4, 2, 16, 2).contiguous())
    expected = torch.view_as_real(pairs * torch.polar(torch.ones_like(angles), angles)[:, :, :, None]).reshape(x.shape)

    torch.testing.assert_close(T.apply_abs_rope_slab(x, attn, w_pos), expected)


def test_cublas_fp16_sums_restore_the_previous_setting_after_an_error():
    matmul = torch.backends.cuda.matmul
    assert matmul.allow_fp16_accumulation is False
    with pytest.raises(RuntimeError, match="decode failed"), loader.cublas_fp16_sums(True):
        assert matmul.allow_fp16_accumulation is True
        raise RuntimeError("decode failed")
    assert matmul.allow_fp16_accumulation is False


def _linear(x, w):
    return F.linear(x, w)


def _mm_into_buffer(x, w):
    out = torch.empty(x.shape[0], w.shape[0], dtype=x.dtype)
    torch.mm(x, w.t(), out=out)
    return out


def _fp16_operands() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return tuple((torch.randn(rows, 256, generator=generator) * 8).half() for rows in (64, 128))


@pytest.mark.parametrize("op", [_linear, _mm_into_buffer])
def test_fp32_math_computes_fp16_products_in_fp32_and_keeps_fp16_results(op):
    x, w = _fp16_operands()

    with loader.fp32_math(True):
        result = op(x, w)

    assert result.dtype == torch.float16
    assert torch.equal(result, op(x.float(), w.float()).half())

