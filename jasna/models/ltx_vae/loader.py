"""Build the encoder / decoder from a ``CausalDiffusionVAE`` checkpoint (its metadata config + weights)."""

from __future__ import annotations

import contextlib
import gc
import json
import logging
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TypeVar

import torch
import torch.nn.functional as F
from torch import nn
from torch.overrides import TorchFunctionMode

from jasna.accelerator import KernelBackend, has_fast_fp16, is_geforce_rtx_20, kernel_backend
from jasna.gpu_memory import gpu_refused_allocation, log_memory_decision, reserving_at_most
from jasna.ltx.host_tensors import read_host_tensors, zero_tensors
from jasna.ltx.kernel_policy import gpu_architecture
from jasna.ltx.model_files import open_tensors
from jasna.memory_costs import DECODE_TILE_SAFETY, REFUSAL_RETRY_SHARE
from jasna.models.ltx_vae.diffusion_tiling import decode_share_after
from jasna.models.ltx_vae.diffusion_video_decoder import DiffusionVideoDecoder
from jasna.models.ltx_vae.tiling import TileSizeConfig
from jasna.models.ltx_vae.transformer import compile_diffusion_blocks, decoder_kernels, use_kernels
from jasna.models.ltx_vae.video_encoder import (
    AMD_KITCHEN_DOWN_BLOCKS,
    FP32_ENCODE_CHUNK_FRAMES,
    VideoEncoder,
    compile_video_encoder,
    encoder_head,
)
from jasna.tensor_utils import compiles, half_dtype

_VAE_CLASS_NAME = "CausalDiffusionVAE"
_DECODER_CLASS_NAME = "NADiffusionDecoder"
STAGE5_KERNEL = (9, 9, 9)
"""Stage-5 neighborhood-attention window, in place of the checkpoint's 11x11x11 (the weights do not depend on
it): 13 % faster decode, the same in a human A/B on four real clips (benchmarks/2026-10-26_ltx_decoder_na9.md)."""
_GATE_SUFFIXES = (".gate_msa", ".gate_mlp", ".gate_ctx")
_QKV_LEAVES = ("weight", "bias")
_UNUSED_DECODER_KEYS = frozenset({"type_emb"})

_Model = TypeVar("_Model", bound=nn.Module)

logger = logging.getLogger(__name__)


def read_vae_config(reader) -> dict:
    config = json.loads(reader.metadata()["config"])["vae"]
    if config.get("_class_name") != _VAE_CLASS_NAME:
        raise ValueError(f"VAE class {config.get('_class_name')!r} is not supported")
    return config


def _require(config: dict, key: str, expected: object, section: str) -> None:
    if config.get(key) != expected:
        raise ValueError(f"VAE {section} config {key}={config.get(key)!r} is not supported (expected {expected!r})")


def encoder_kwargs(config: dict) -> dict:
    """``VideoEncoder`` kwargs from a ``CausalDiffusionVAE`` config; rejects unported variants."""
    encoder = config["encoder"]
    _require(encoder, "dims", 3, "encoder")
    _require(encoder, "norm_layer", "pixel_norm", "encoder")
    _require(encoder, "latent_log_var", "constant", "encoder")
    _require(encoder, "spatial_padding_mode", "zeros", "encoder")
    return {
        "in_channels": encoder["in_channels"],
        "out_channels": encoder["out_channels"],
        "encoder_blocks": encoder["blocks"],
        "patch_size": encoder["patch_size"],
    }


def decoder_kwargs(config: dict) -> dict:
    """``DiffusionVideoDecoder`` kwargs from a ``CausalDiffusionVAE`` config; rejects unported variants."""
    decoder = config["decoder"]
    _require(decoder, "_class_name", _DECODER_CLASS_NAME, "decoder")
    _require(config, "model_output_type", "x0", "top-level")
    _require(decoder, "default_num_inference_steps", 1, "decoder")
    _require(decoder, "resampler_kind", "linear", "decoder")
    _require(decoder, "spatial_padding_mode", "zeros", "decoder")
    stage_channels = tuple(decoder["stage_channels"])
    return {
        "in_channels": decoder["in_channels"],
        "out_channels": decoder["out_channels"],
        "patch_size": decoder["patch_size"],
        "head_dim": decoder["head_dim"],
        "stage_channels": stage_channels,
        "stage_depths": tuple(decoder["stage_depths"]),
        "stage_kernels": tuple(tuple(kernel) for kernel in decoder["stage_kernels"]),
        "upsamples": tuple((tuple(stride), reduction) for stride, reduction in decoder["upsamples"]),
        "stage5_kernel": STAGE5_KERNEL,
        "stage5_channels": decoder.get("stage5_channels", stage_channels[-1]),
        "t_emb_dim": decoder.get("t_emb_dim", 384),
        "timestep_scale_multiplier": decoder["timestep_scale_multiplier"],
    }


def _read_tensors(reader, prefixes: tuple[str, ...]) -> dict[str, torch.Tensor]:
    specs = reader.tensor_specs()
    return read_host_tensors(reader, [name for name in specs if name.startswith(prefixes)], specs)


def encoder_state_dict(checkpoint: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Checkpoint ``encoder.*`` / ``per_channel_statistics.*`` tensors -> ``VideoEncoder`` keys."""
    return {
        key.removeprefix("encoder."): value
        for key, value in checkpoint.items()
        if key.startswith(("encoder.", "per_channel_statistics."))
    }


def decoder_state_dict(checkpoint: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Checkpoint ``decoder.*`` / ``per_channel_statistics.*`` tensors -> ``DiffusionVideoDecoder`` keys.

    Strips ``decoder.``, renames ``t_embedder.mlp.{0,2}`` to ``t_embedder.timestep_embedder.linear_{1,2}``,
    splits fused ``qkv`` into ``to_q`` / ``to_k`` / ``to_v`` and drops the ``coarse_*`` preview head
    and the unused ``type_emb``.
    """
    out: dict[str, torch.Tensor] = {}
    copies = []
    try:
        for key, value in checkpoint.items():
            if key.startswith("per_channel_statistics."):
                out[key] = value
                continue
            if not key.startswith("decoder."):
                continue
            key = key.removeprefix("decoder.")
            if key.startswith("coarse_") or key in _UNUSED_DECODER_KEYS:
                continue
            if key.endswith(_GATE_SUFFIXES):
                raise ValueError(f"gated decoder checkpoints are not supported (found {key!r})")
            key = key.replace("t_embedder.mlp.0.", "t_embedder.timestep_embedder.linear_1.")
            key = key.replace("t_embedder.mlp.2.", "t_embedder.timestep_embedder.linear_2.")
            leaf = key.rsplit(".", 1)[-1]
            if key.endswith(".qkv." + leaf) and leaf in _QKV_LEAVES:
                prefix = key[: -len(leaf)]
                for name, part in zip(("to_q", "to_k", "to_v"), value.chunk(3), strict=True):
                    copy = part.clone()
                    copies.append(copy)
                    out[f"{prefix}{name}.{leaf}"] = copy
                continue
            out[key] = value
        return out
    except BaseException:
        zero_tensors(copies)
        raise


def _build(
    factory: Callable[[], _Model], state: dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype
) -> _Model:
    model, result = None, None
    converted = {}
    try:
        with torch.device("meta"):
            model = factory()
        for name, tensor in state.items():
            converted[name] = tensor.to(dtype)
        model.load_state_dict(converted, strict=True, assign=True)
        result = model.to(device).eval().requires_grad_(False)
        return result
    finally:
        tensors = [*state.values(), *converted.values()]
        if result is None and model is not None:
            tensors.extend(model.state_dict().values())
        zero_tensors(tensors, result)


def _with_res_layers(blocks: list, state: Iterable[str]) -> list:
    """``blocks`` with each ``res_x`` stage as deep as ``state`` has residual blocks for it (a distilled
    encoder keeps fewer than the checkpoint)."""
    depths: dict[int, set[str]] = {}
    for name in state:
        parts = name.split(".")
        if parts[0] == "down_blocks" and parts[2] == "res_blocks":
            depths.setdefault(int(parts[1]), set()).add(parts[3])
    return [[kind, {**params, "num_layers": len(depths[index])} if kind == "res_x" else params]
            for index, (kind, params) in enumerate(blocks)]


def encoder_has_a_graph_per_window_length(device: torch.device) -> bool:
    """Whether ``load_video_encoder``'s encoder on ``device`` runs compiled, one graph per window
    length; else it runs eagerly (on the CPU, in fp32 chunks, without Triton)."""
    return device.type == "cuda" and has_fast_fp16(device) and compiles(device, half_dtype(device))


def load_video_encoder(vae_path: Path, device: torch.device, encoder_path: Path | None = None) -> VideoEncoder:
    """Eval ``VideoEncoder`` in ``half_dtype(device)`` (before SM 8.0 fp16 with an fp32 tail; on
    AMD and the NVIDIA GPUs in ``ENCODER_HEADS`` a head in fp16 on comfy-kitchen's and
    ``conv_triton``'s conv3d), on GPUs without fast fp16 in fp32 chunks of ``FP32_ENCODE_CHUNK_FRAMES``;
    call it on ``(B, 3, 1+8k, H, W)`` pixels in [-1, 1] for bf16 latents. ``encoder_path`` holds a distilled
    encoder's tensors in place of the VAE's own; its residual blocks set each stage's depth."""
    checkpoint, encoder = {}, None
    try:
        with open_tensors(vae_path) as reader:
            kwargs = encoder_kwargs(read_vae_config(reader))
            if encoder_path is None:
                checkpoint = _read_tensors(reader, ("encoder.", "per_channel_statistics."))
        if encoder_path is not None:
            with open_tensors(encoder_path) as reader:
                checkpoint = _read_tensors(reader, ("encoder.", "per_channel_statistics."))
        state = encoder_state_dict(checkpoint)
        kwargs["encoder_blocks"] = _with_res_layers(kwargs["encoder_blocks"], state)
        encoder = _build(lambda: VideoEncoder(**kwargs), state, device, torch.bfloat16)
        dtype = half_dtype(device)
        backend = kernel_backend(device)
        bf16_contiguous_weights = list(encoder.state_dict().values())
        fp32_chunks = not has_fast_fp16(device)
        if fp32_chunks:
            encoder.float().encode_in_chunks(FP32_ENCODE_CHUNK_FRAMES)
        elif dtype == torch.float16:
            encoder.to_fp16_with_float32_tail()
        elif (backend.is_amd or backend is KernelBackend.NVIDIA) and (
            head := encoder_head(gpu_architecture(device))
        ) is not None:
            encoder.to_fp16_head(head.down_blocks)
            encoder.run_fp16_convs_on_kitchen()
            if head.triton_convs:
                encoder.run_fp16_convs_on_triton(head.triton_convs)
        # Without Triton the encoder runs eagerly: there MIOpen and ROCm's copies run the tail faster
        # in NCDHW (1.39 -> 1.28 s per 512 window on an R9700); kitchen's head needs channels-last.
        # The fp32 chunks run faster and lighter in NCDHW (GTX 1660 Ti, 512 window in 32-frame chunks: 17.6 s and
        # 1.9 GiB against 19.0 s and 2.4 GiB channels-last).
        eager_amd = backend is KernelBackend.AMD_PREBUILT
        if fp32_chunks:
            channels_last = ()
        elif eager_amd:
            channels_last = (encoder.conv_in, *encoder.down_blocks[:AMD_KITCHEN_DOWN_BLOCKS])
        else:
            channels_last = (encoder,)
        for layer in channels_last:
            layer.to(memory_format=torch.channels_last_3d)
        if eager_amd:
            encoder.release_cache_between_stages()
        zero_tensors(bf16_contiguous_weights, encoder)
        compile_video_encoder(device, dtype)
        return encoder
    finally:
        zero_tensors(checkpoint.values(), encoder)


def _diffusion_block_count(tensors: Iterable[str]) -> int:
    return len({name.split(".")[1] for name in tensors if name.startswith("diff_blocks.")})


def load_video_decoder(vae_path: Path, tuned_decoder_path: Path, device: torch.device) -> DiffusionVideoDecoder:
    """Eval ``DiffusionVideoDecoder`` in ``half_dtype(device)`` (fp16 before SM 8.0) with the
    fine-tuned decoder tensors overlaid. A fine-tune that carries stage-5 diffusion blocks sets how many
    there are (a distilled decoder keeps fewer than the checkpoint), and replaces them all."""
    decoder, complete = None, False
    checkpoint, tuned, overlay = {}, {}, {}
    try:
        with open_tensors(vae_path) as reader:
            kwargs = decoder_kwargs(read_vae_config(reader))
            checkpoint = _read_tensors(reader, ("decoder.", "per_channel_statistics."))
        with open_tensors(tuned_decoder_path) as reader:
            tuned = _read_tensors(reader, ("",))
        depth = _diffusion_block_count(tuned) or kwargs["stage_depths"][-1]
        kwargs["stage_depths"] = (*kwargs["stage_depths"][:-1], depth)
        state = decoder_state_dict(checkpoint)
        zero_tensors([state.pop(name) for name in list(state)
                      if name.startswith("diff_blocks.") and int(name.split(".")[1]) >= depth])
        dtype = half_dtype(device)
        decoder = _build(lambda: DiffusionVideoDecoder(**kwargs), state, device, dtype)
        own = decoder.state_dict()
        unknown = sorted(set(tuned) - set(own))
        if unknown:
            raise KeyError(f"{tuned_decoder_path}: {len(unknown)} tensors not in the decoder, e.g. {unknown[:3]}")
        for name, tensor in tuned.items():
            overlay[name] = tensor.to(own[name].dtype)
        decoder.load_state_dict(overlay, strict=False)
        use_kernels(decoder, decoder_kernels(device))
        compile_diffusion_blocks(device, dtype)
        complete = True
        return decoder
    except BaseException:
        if decoder is not None:
            zero_tensors(decoder.state_dict().values())
        raise
    finally:
        zero_tensors([*checkpoint.values(), *tuned.values(), *overlay.values()], decoder if complete else None)


_decoded_layouts: set[tuple[int, int, int, TileSizeConfig]] = set()
"""Tile shapes are static per layout, so only a layout's first decode can compile."""

_over_budget_layouts: set[tuple[int, int, int, TileSizeConfig]] = set()
"""Layouts already warned about decoding in the smallest tiles over budget."""


@torch.inference_mode()
def decode_latent(
    decoder: DiffusionVideoDecoder,
    latent: torch.Tensor,
    free_bytes: int,
    generator: torch.Generator | None,
    *,
    limit_cache: bool,
) -> torch.Tensor:
    """Tiled decode of a normalized ``(B, 128, T, h, w)`` latent to ``(B, 3, F, H, W)`` pixels in ~[-1, 1].

    The decoder computes in its own dtype; the pixels come back in ``latent``'s. The tile layout
    is chosen from ``free_bytes`` (activation budget); when even the minimum tile does not fit,
    the window decodes in the smallest tiles anyway (#973: on Windows the driver can lend system
    memory, slowly). After an allocation failure, restore the generator state and reduce the tile
    budget in steps of a quarter (#839). Each step lowers the share used to plan later windows
    on this canvas until clean decodes on the same canvas raise it again (``decode_share_after``, #997).

    With ``limit_cache`` the allocator leaves ``DECODE_TILE_SAFETY`` for the other process whenever
    the smallest tiles fit the full window budget, even if they exceed the lowered share. If the
    limit refuses those tiles too, try them once without it (#1021); no share avoids that try, so
    it lowers none.
    """
    _b, _c, frames, height, width = latent.shape
    scale = decoder.video_downscale_factors
    pixels = (frames - 1) * scale.time + 1, height * scale.height, width * scale.width
    noise = generator.get_state() if generator is not None else None
    cache_limit = free_bytes - DECODE_TILE_SAFETY.bytes
    canvas = pixels[1:]
    share = decoder.budget_shares[canvas]
    tile_budget = int(free_bytes * share.fraction)
    tiling = _decode_tiling(decoder, pixels, tile_budget)
    if (limit_cache and tiling is None and tile_budget < free_bytes
            and _decode_tiling(decoder, pixels, free_bytes) is not None):
        tiling = decoder.smallest_tiling_config()
    limited = limit_cache and tiling is not None
    tiling = tiling or _over_budget_tiling(decoder, pixels)
    fp16_sums = latent.is_cuda and is_geforce_rtx_20(
        torch.cuda.get_device_name(latent.device), torch.cuda.get_device_capability(latent.device))
    fp32 = not has_fast_fp16(latent.device)
    budget_steps = 0
    while True:
        cache = reserving_at_most(latent.device, cache_limit) if limited else contextlib.nullcontext()
        try:
            with cublas_fp16_sums(fp16_sums), fp32_math(fp32), cache:
                video = _decode_in_tiles(decoder, latent, pixels, tiling, generator)
            break
        except (torch.OutOfMemoryError, torch.AcceleratorError) as refused:
            if not gpu_refused_allocation(refused):
                raise
            smallest = decoder.smallest_tiling_config()
            if tiling == smallest:
                if not limited:
                    raise refused from None
                limited = False
                logger.warning("LTX could not allocate the smallest tiles. Retrying once without the cache limit.")
            else:
                # The same tiles under the same limit can hit the same allocation failure.
                while True:
                    budget_steps += 1
                    tile_budget = REFUSAL_RETRY_SHARE.of(tile_budget)
                    planned = _decode_tiling(decoder, pixels, tile_budget)
                    if not limited or planned != tiling:
                        break
                tiling = planned or smallest
                logger.warning("LTX could not allocate GPU memory. Retrying with a smaller tile budget.")
        _free_compile_garbage()
        if noise is not None:
            generator.set_state(noise)
    updated = decode_share_after(share, budget_steps)
    if updated.lowered != share.lowered:
        log_memory_decision("decode share", f"{updated.fraction:.2f}", canvas=f"{canvas[0]}x{canvas[1]}",
                            budget_steps=str(budget_steps), refused_windows=str(updated.refused_windows))
    decoder.budget_shares[canvas] = updated
    return video


@contextlib.contextmanager
def cublas_fp16_sums(enabled: bool) -> Iterator[None]:
    """cuBLAS sums fp16 GEMMs in fp16 inside the block when ``enabled`` (the decoder's linears on a GeForce RTX 20;
    its convs and SDPA attention keep fp32 sums). The switch is process-wide: no other fp16 GEMM runs beside a
    decode (the LTX worker serves one request at a time, the compose thread works in fp32)."""
    if not enabled:
        yield
        return
    matmul = torch.backends.cuda.matmul
    previous = matmul.allow_fp16_accumulation
    matmul.allow_fp16_accumulation = True
    try:
        yield
    finally:
        matmul.allow_fp16_accumulation = previous


_FP32_MATH = frozenset({F.linear, torch.mm})


class _Fp32Math(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func not in _FP32_MATH or args[0].dtype != torch.float16:
            return func(*args, **kwargs)
        out = kwargs.pop("out", None)
        result = func(*map(_fp32, args), **{name: _fp32(value) for name, value in kwargs.items()})
        return result.half() if out is None else out.copy_(result)


def _fp32(value):
    return value.float() if isinstance(value, torch.Tensor) and value.dtype == torch.float16 else value


@contextlib.contextmanager
def fp32_math(enabled: bool) -> Iterator[None]:
    """Every fp16 linear and matrix product inside the block computes in fp32 and rounds its result to fp16 when
    ``enabled``. GPUs without fast fp16 (GTX 16) run them 5x faster that way, and the decoder's weights and
    activations keep fp16's size: fp32 ones leave a 6 GB card too little room for the decode tiles."""
    if not enabled:
        yield
        return
    with _Fp32Math():
        yield


def _decode_tiling(
    decoder: DiffusionVideoDecoder, pixels: tuple[int, int, int], free_bytes: int
) -> TileSizeConfig | None:
    """The tile layout that fits ``free_bytes``, or ``None`` when no tile does."""
    frames, height, width = pixels
    try:
        return decoder.recommended_tiling_config(height=height, width=width, num_frames=frames, free_bytes=free_bytes)
    except ValueError:
        return None


def _over_budget_tiling(decoder: DiffusionVideoDecoder, pixels: tuple[int, int, int]) -> TileSizeConfig:
    tiling = decoder.smallest_tiling_config()
    layout = (*pixels, tiling)
    if layout not in _over_budget_layouts:
        _over_budget_layouts.add(layout)
        frames, height, width = pixels
        logger.warning(
            "Not enough free GPU memory to decode %d frames x %dx%d px with LTX; decoding in the smallest tiles "
            "(%d frames x %dx%d px), which can be much slower",
            frames,
            height,
            width,
            tiling.frames.tile_size,
            tiling.height.tile_size,
            tiling.width.tile_size,
        )
    return tiling


def _decode_in_tiles(
    decoder: DiffusionVideoDecoder,
    latent: torch.Tensor,
    pixels: tuple[int, int, int],
    tiling: TileSizeConfig,
    generator: torch.Generator | None,
) -> torch.Tensor:
    layout = (*pixels, tiling)
    first_of_layout = layout not in _decoded_layouts
    if first_of_layout:
        _log_tiling(*layout)
    chunks = decoder.tiled_decode(latent.to(decoder.conv_in.weight.dtype), tiling, generator)
    video = torch.cat(list(chunks), dim=2).to(latent.dtype)
    if first_of_layout:
        _decoded_layouts.add(layout)
        _free_compile_garbage()
    return video


def _free_compile_garbage() -> None:
    """A call that compiled a new tile shape stays referenced from torch.compile's frames in
    reference cycles, activations included (GiBs at 768 px); collect them so the next window's
    decode budget sees that memory free. A full collection costs ~90 ms with a job's heap."""
    gc.collect()
    torch.cuda.empty_cache()


def _log_tiling(frames: int, height: int, width: int, tiling: TileSizeConfig) -> None:
    """A window decoded in several tiles is noticeably slower."""
    logger.info(
        "LTX decode: %d frames x %dx%d px in tiles of %d frames x %dx%d px",
        frames,
        height,
        width,
        tiling.frames.tile_size,
        tiling.height.tile_size,
        tiling.width.tile_size,
    )
