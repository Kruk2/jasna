# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The LTX restoration transformer and its fused-chain sampler.

A track's windows are denoised in lockstep: every step runs all windows through each
block before the next block is fetched, so a streamed block crosses PCIe once per step
per window group. After each step the windows' shared latent frames are replaced by a
ramp-weighted mean (MultiDiffusion-style overlap fusion). Sampler: Euler over the model
file's sigma schedule, CFG 1, and the file's STG scale on one block, whose perturbed pass
reuses the conditional pass's hidden state up to that block (skipped at scale 0).
"""

from __future__ import annotations

import json
import logging
import math
import sys
from collections.abc import Callable, Collection, Sequence
from contextlib import ExitStack, closing
from pathlib import Path

import psutil
import torch

from jasna._frozen import is_frozen
from jasna.gpu_memory import (
    GpuReading, allocatable_bytes, gpu_refused_allocation, log_memory_decision, log_per_track_memory_decision,
    warn_over_windows_budget,
)
from jasna.ltx import transformer as T
from jasna.ltx.blocks import BlockStore, OpaqueBlockStore, gpu_refused_resident_blocks
from jasna.ltx.host_tensors import read_host_tensors, zero_tensors
from jasna.ltx.model_files import PlaceholderHandle, PlaceholderTensors, open_tensors
from jasna.ltx.windows import LATENT_FRAMES, SharedLatents, shared_latents
from jasna.memory_costs import (
    DENOISE_ACTIVATION_RESERVE, REFUSAL_RETRY_SHARE, denoise_window_state, denoise_window_workspace, stream_budget,
)
from jasna.os_utils import committable_bytes
from jasna.tensor_utils import compile_static

logger = logging.getLogger(__name__)

STG_BLOCK = 28
PINNED_CHUNK_BYTES = 64 << 20
_ADALN_PREFIXES = ("adaln_single.", "prompt_adaln_single.")


def resident_block_count(sizes: list[int], usable_vram: Callable[[int], int]) -> int:
    """How many leading blocks stay in VRAM; ``usable_vram(limit)`` checks at most ``limit`` bytes."""
    reserve = DENOISE_ACTIVATION_RESERVE.bytes + 2 * max(sizes)
    # Probe only what all-resident needs, so the GUI preview/decoder/encoder keep their VRAM.
    budget = usable_vram(sum(sizes) + reserve) - reserve
    resident, used = 0, 0
    for size in sizes:
        if used + size > budget:
            break
        used += size
        resident += 1
    return resident


def fewest_resident_blocks(sizes: list[int], host_bytes: int) -> int:
    """Fewest leading blocks that must stay in VRAM so the streamed rest fits in ``host_bytes`` of RAM."""
    streamed = 0
    for index in range(len(sizes) - 1, -1, -1):
        if streamed + sizes[index] > host_bytes:
            return index + 1
        streamed += sizes[index]
    return 0


def host_bytes_needed(sizes: list[int], resident: int, platform: str) -> int:
    """What loading the blocks with ``resident`` of them on the GPU takes from the RAM the system can
    still give: the streamed ones, and on Windows the resident ones too, since Windows counts GPU
    memory against its commit (#1038)."""
    return sum(sizes) if platform == "win32" else sum(sizes[resident:])


def resident_after_refusal(refused: int, fits_now: int) -> int:
    """Resident blocks to try after the GPU refused ``refused`` of them: what a fresh VRAM check
    says fits, but at most ``REFUSAL_RETRY_SHARE`` of them, since that check already overstated it once."""
    return min(fits_now, REFUSAL_RETRY_SHARE.of(refused))


def patchify(latent: torch.Tensor) -> torch.Tensor:
    """``[1, C, F, H, W]`` -> ``[1, F*H*W, C]``."""
    return latent.flatten(2).transpose(1, 2)


def unpatchify(tokens: torch.Tensor, frames: int, height: int, width: int) -> torch.Tensor:
    return tokens.transpose(1, 2).reshape(1, -1, frames, height, width)


def fuse_overlaps(
    latents: Sequence[torch.Tensor], tokens_per_frame: int, shared: SharedLatents, right_weights: Sequence[float]
) -> None:
    """Write the weighted mean of each consecutive pair's shared latent frames into both,
    in place. All-zero weights copy the earlier window into the later one."""
    weight = torch.tensor(right_weights, dtype=torch.float32).repeat_interleave(tokens_per_frame).view(1, -1, 1)
    weight = weight.to(latents[0].device, non_blocking=True)
    for left, right in zip(latents, latents[1:]):
        a = left[:, shared.left.start * tokens_per_frame : shared.left.stop * tokens_per_frame]
        b = right[:, shared.right.start * tokens_per_frame : shared.right.stop * tokens_per_frame]
        fused = (a.float() * (1.0 - weight) + b.float() * weight).to(a.dtype)
        a.copy_(fused)
        b.copy_(fused)


def sampler_settings(metadata: dict[str, str]) -> tuple[torch.Tensor, float]:
    """The model file's sigma schedule and STG scale (0 for a distilled student)."""
    return torch.tensor(json.loads(metadata["sigmas"]), dtype=torch.float32), float(json.loads(metadata["stg_scale"]))


def _to_device(tensors: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """``tensors`` on ``device``; the host copies left behind are zeroed, also when a copy fails."""
    result = {}
    try:
        for name, tensor in tensors.items():
            result[name] = tensor.to(device)
        return result
    except BaseException:
        zero_tensors(result.values())
        raise
    finally:
        zero_tensors(tensor for name, tensor in tensors.items() if result.get(name) is not tensor)


class TransformerSource:
    """A transformer file held open, with its sampler settings and its non-block tensors read into
    host memory. Opening it uses no GPU memory, so the worker can do it while the encoder still
    runs; ``LtxTransformer`` takes it over and closes it."""

    def __init__(self, path: Path | PlaceholderTensors) -> None:
        self._file = ExitStack()
        self.top: dict[str, torch.Tensor] = {}
        try:
            self.handle = self._file.enter_context(open_tensors(path))
            self.sigmas, self.stg_scale = sampler_settings(self.handle.metadata())
            self.specs = self.handle.tensor_specs()
            self.top = read_host_tensors(
                self.handle, [name for name in self.specs if not name.startswith("blocks.")], self.specs
            )
        except BaseException:
            self._file.close()
            raise

    def close(self) -> None:
        zero_tensors(self.top.values())
        self.top = {}
        self._file.close()


def _opaque_blocks(reader) -> bool:
    """Whether the blocks go to the native opaque store: licensed files in frozen releases.
    Trial placeholders are plain random tensors and always use ``BlockStore``."""
    return is_frozen() and not isinstance(reader, PlaceholderHandle)


class NotEnoughRamError(RuntimeError):
    pass


def _load_blocks(reader, names: list[dict[str, str]], device: torch.device, sizes: list[int],
                 resident_that_fits: Callable[[], int]) -> BlockStore | OpaqueBlockStore:
    """The transformer blocks with as many on the GPU as ``resident_that_fits()`` says and the rest
    streamed from RAM; fewer on the GPU while it refuses them, but never more in RAM than the
    system can still commit."""
    store = OpaqueBlockStore if _opaque_blocks(reader) else BlockStore
    resident = resident_that_fits()
    paging_warned = False
    while True:
        ram_left = committable_bytes()
        budget = stream_budget(ram_left, sys.platform)
        fewest = fewest_resident_blocks(sizes, budget)
        log_memory_decision("streamed blocks ram", f"at least {fewest}/{len(sizes)} resident", ram_left=ram_left,
                            budget=budget, blocks=sum(sizes))
        missing = host_bytes_needed(sizes, resident, sys.platform) - budget
        if missing > 0:
            page_file = ", increase the Windows page file," if sys.platform == "win32" else ""
            raise NotEnoughRamError(
                f"LTX needs {math.ceil(missing / 2**30 * 10) / 10:.1f} GB more free RAM to load the model. "
                f"Close other programs{page_file} or free GPU memory and try again")
        streamed, ram_free = sum(sizes[resident:]), psutil.virtual_memory().available
        if streamed > ram_free and not paging_warned:
            # The commit check above passes on a page file alone; blocks that land there take minutes to load.
            paging_warned = True
            logger.warning(
                "LTX keeps %.1f GB of the model in RAM but only %.1f GB of RAM is free: this step will be very "
                "slow. Close other programs", streamed / 2**30, ram_free / 2**30)
        try:
            return store.from_reader(reader, names, device, resident=resident)
        except Exception as error:
            if not resident or not gpu_refused_resident_blocks(error):
                raise
            refused, resident = resident, resident_after_refusal(resident, resident_that_fits())
            logger.warning(
                "LTX: the GPU did not have room for %d transformer blocks after all (%s); loading again with %d "
                "on the GPU, the rest stream from RAM (slower)", refused, error, resident,
            )


def _block_functions(
    device: torch.device, block_specs: dict[str, tuple[torch.dtype, tuple[int, ...]]]
) -> tuple[Callable, Callable, str]:
    """(block forward, prompt key/value, backend name) for plain-tensor blocks: the native block
    when it can run here, with eager prompt keys/values (once per block and step), else both
    compiled."""
    from jasna.ltx import native

    native_forward = native.load(device, block_specs)
    if native_forward is not None:
        return native_forward, T.prompt_key_value, "native"
    T.enable_int8_attention(device)
    return (
        compiled_block_forward(device),
        compile_static(T.prompt_key_value, mode="max-autotune-no-cudagraphs", device=device, dtype=torch.bfloat16),
        "torch.compile",
    )


class LtxTransformer:
    """The restoration transformer loaded from a jasna LTX model file; ``free_vram(device)``
    reads the GPU's memory, whose free VRAM sizes the resident blocks and window groups."""

    def __init__(
        self, source: TransformerSource, device: torch.device, free_vram: Callable[[torch.device], GpuReading],
        *, low_memory: bool = False,
    ) -> None:
        self.device = device
        self._free_vram = free_vram
        self._low_memory = low_memory
        self.top: dict[str, torch.Tensor] = {}
        self.conditions: list[T.StepConditioning] = []
        self.context: torch.Tensor | None = None
        self.blocks: BlockStore | OpaqueBlockStore | None = None
        self.block_backend = "native opaque store"
        self._over_budget_warned = False
        self._ropes: dict[tuple[int, int], T.Rope] = {}
        try:
            with closing(source):
                T.require_kernels(device)
                handle, specs = source.handle, source.specs
                self.sigmas, self.stg_scale = source.sigmas, source.stg_scale
                top, source.top = source.top, {}
                self.top = _to_device(top, device)
                self.context = self.top.pop("prompt_context")
                for sigma in self.sigmas[:-1]:
                    self.conditions.append(T.step_conditioning(self.top, float(sigma), device))
                zero_tensors([self.top.pop(name) for name in list(self.top) if name.startswith(_ADALN_PREFIXES)])
                names = [{k.split(".", 2)[2]: k for k in specs if k.startswith(f"blocks.{index}.")}
                         for index in range(T.NUM_BLOCKS)]
                sizes = [sum(math.prod(specs[name][1]) * specs[name][0].itemsize for name in block.values())
                         for block in names]
                block_specs = {name: specs[source] for name, source in names[0].items()}
                self.blocks = _load_blocks(handle, names, device, sizes, lambda: self._resident_blocks(sizes))
            logger.info("LTX quantized linears: %s", T.enable_quant_kernels(device) or "torch")
            if isinstance(self.blocks, OpaqueBlockStore):
                T.enable_int8_attention(device)
            else:
                self._block_forward, self._prompt_key_value, self.block_backend = _block_functions(device, block_specs)
        except BaseException as primary:
            try:
                self.close()
            except BaseException as cleanup:
                raise primary from cleanup
            raise

    def _resident_blocks(self, sizes: list[int]) -> int:
        # the free reading counts this process's cached VRAM as used
        torch.cuda.empty_cache()
        reading = self._free_vram(self.device)
        free = reading.usable
        probed = []

        def allocatable(limit: int) -> int:
            probed.append(allocatable_bytes(self.device, min(free, limit)) if self.device.type == "cuda" else free)
            return probed[-1]

        resident = resident_block_count(sizes, allocatable)
        if self._low_memory:
            # Leave more room for one window only to the extent that RAM can hold the extra weights.
            fewest = fewest_resident_blocks(sizes, stream_budget(committable_bytes(), sys.platform))
            resident = min(resident, max(fewest, REFUSAL_RETRY_SHARE.of(resident)))
        log_memory_decision("resident blocks", f"{resident}/{len(sizes)} resident", **reading.figures(),
                            allocatable=probed[0], reserve=DENOISE_ACTIVATION_RESERVE.bytes, slots=2 * max(sizes),
                            blocks=sum(sizes))
        return resident

    def native_vram_bytes(self) -> int:
        return self.blocks.native_vram_bytes() if self.blocks is not None else 0

    def close(self) -> None:
        if self.blocks is not None:
            self.blocks.close()
            self.blocks = None
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        tensors = list(self.top.values())
        for condition in self.conditions:
            tensors.extend((condition.block_rows, condition.output_rows, condition.prompt_rows))
        if self.context is not None:
            tensors.append(self.context)
        zero_tensors(tensors)
        self.top.clear()
        self.conditions.clear()
        self.context = None
        self._ropes.clear()

    def _rope(self, frames: int, height: int, width: int) -> T.Rope:
        # Positions start at zero for every window. Each shorter table is a view of the full one.
        key = (height, width)
        if key not in self._ropes:
            dim = self.top["patchify_proj.weight"].shape[0]
            self._ropes[key] = T.build_rope(LATENT_FRAMES, height, width, dim=dim, heads=T.HEADS, device=self.device)
        table = self._ropes[key]
        tokens = frames * height * width
        return T.Rope(table.cos[:, :, :tokens], table.sin[:, :, :tokens])

    def _groups(self, tokens: Sequence[int]) -> list[range]:
        """The windows (latent plus reference ``tokens`` of each, in order) cut into the runs that
        are denoised on the GPU together: as many as its free memory holds, of any lengths."""
        reading = self._free_vram(self.device)
        cached = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        budget = 0 if self._low_memory else reading.usable + cached
        groups = window_groups(tokens, budget, stg=bool(self.stg_scale))
        log_per_track_memory_decision(
            "window groups", "+".join(str(len(group)) for group in groups), limited=len(groups) > 1,
            **reading.figures(), cached=cached, stg=bool(self.stg_scale), windows=str(len(tokens)),
            tokens=str(max(tokens)),
        )
        return groups

    @torch.inference_mode()
    def denoise_chain(
        self,
        references: Sequence[torch.Tensor],
        seeds: Sequence[int],
        window_hop: int,
        advance: Callable[[int], None],
        chain_starts: Collection[int] = (0,),
    ) -> list[torch.Tensor]:
        """Final latents ``[1, 128, F, H, W]`` (on the CPU) of the windows of one or more tracks of
        one canvas, given each window's reference latent (the encoded mosaic crop), noise seed
        and the frames between window starts. A window shares its overlap with the window
        before it unless its index is in ``chain_starts`` (a track's first window).
        ``advance(n)`` reports the next n windows done with a step."""
        height, width = references[0].shape[3:]
        tokens_per_frame = height * width

        def denoise(inputs: list[torch.Tensor], step: int) -> list[torch.Tensor]:
            ropes = [self._rope(x.shape[1] // 2 // tokens_per_frame, height, width) for x in inputs]
            return self._denoise(inputs, self.conditions[step], ropes, tokens_per_frame, self.sigmas[step])

        latents = denoise_windows(
            references,
            seeds,
            self.sigmas,
            window_hop=window_hop,
            steps=len(self.conditions),
            groups=self._groups([2 * reference.shape[2] * tokens_per_frame for reference in references]),
            denoise=denoise,
            advance=advance,
            device=self.device,
            chain_starts=chain_starts,
        )
        # the allocator still holds the chain's peak, so this reads it; once per transformer
        if not self._over_budget_warned:
            self._over_budget_warned = warn_over_windows_budget(self.device)
        return latents

    def _denoise(
        self,
        inputs: list[torch.Tensor],
        cond: T.StepConditioning,
        ropes: Sequence[T.Rope],
        tokens_per_frame: int,
        sigma: torch.Tensor,
    ) -> list[torch.Tensor]:
        latents = [x[:, : x.shape[1] // 2] for x in inputs]
        xs = [T.embed_tokens(self.top, x, tokens_per_frame) for x in inputs]
        perturbed: list[torch.Tensor | None] = [None] * len(xs)
        if isinstance(self.blocks, OpaqueBlockStore):
            self.blocks.begin_step([x.shape[1] for x in xs], bool(self.stg_scale))
            for index in range(T.NUM_BLOCKS):
                self.blocks.activate(index)
                for j in range(len(xs)):
                    if self.stg_scale and index >= STG_BLOCK:
                        source = xs[j] if index == STG_BLOCK else perturbed[j]
                        perturbed[j] = self.blocks.block_forward(
                            source, cond, self.context, ropes[j], stg_branch=True,
                        )
                    xs[j] = self.blocks.block_forward(xs[j], cond, self.context, ropes[j])
        else:
            for index in range(T.NUM_BLOCKS):
                weights = self.blocks.acquire(index)
                prompt = self._prompt_key_value(weights, cond, self.context)
                for j in range(len(xs)):
                    if self.stg_scale and index >= STG_BLOCK:
                        source = xs[j] if index == STG_BLOCK else perturbed[j]
                        perturbed[j] = self._block_forward(
                            weights, source, cond, prompt, ropes[j], skip_self_attention=index == STG_BLOCK
                        )
                    xs[j] = self._block_forward(weights, xs[j], cond, prompt, ropes[j])
                self.blocks.release(index)
        out = []
        for lat, x, xp in zip(latents, xs, perturbed):
            denoised = (lat.float() - T.velocity(self.top, x, cond).float() * sigma).to(lat.dtype)
            if self.stg_scale:
                weak = (lat.float() - T.velocity(self.top, xp, cond).float() * sigma).to(lat.dtype)
                denoised = (denoised.float() + self.stg_scale * (denoised.float() - weak.float())).to(lat.dtype)
            out.append(denoised)
        return out


def window_groups(tokens: Sequence[int], free_bytes: int, *, stg: bool) -> list[range]:
    """Consecutive windows (the latent plus reference ``tokens`` of each) in the runs whose
    hidden states fit in ``free_bytes`` beside the workspace of the largest; a window that fits
    nowhere runs alone."""
    groups = []
    start = 0
    while start < len(tokens):
        stop, state, largest = start + 1, denoise_window_state(tokens[start], stg=stg).bytes, tokens[start]
        while stop < len(tokens):
            grown = state + denoise_window_state(tokens[stop], stg=stg).bytes
            workspace = denoise_window_workspace(max(largest, tokens[stop]), feed_forward_chunk_rows=T.CHUNK_ROWS)
            if grown + workspace.bytes > free_bytes:
                break
            stop, state, largest = stop + 1, grown, max(largest, tokens[stop])
        groups.append(range(start, stop))
        start = stop
    return groups


def _host_windows(tokens: Sequence[int], channels: int) -> list[torch.Tensor]:
    """Pack equal lengths in chunks. The pinned allocator rounds allocations up to powers of two."""
    windows: list[torch.Tensor] = [None] * len(tokens)
    pin = True
    for count in set(tokens):
        same = [index for index, n in enumerate(tokens) if n == count]
        shape = (1, 2 * count, channels)
        window_bytes = math.prod(shape) * torch.bfloat16.itemsize
        per_chunk = max(1, PINNED_CHUNK_BYTES // window_bytes)
        for start in range(0, len(same), per_chunk):
            indices = same[start:start + per_chunk]
            size = (len(indices), *shape)
            try:
                chunk = torch.empty(size, dtype=torch.bfloat16, pin_memory=pin)
            except RuntimeError as error:
                if not pin or not gpu_refused_allocation(error):
                    raise
                # A refusal applies to the whole batch, including later windows of other lengths.
                pin = False
                log_memory_decision("denoise host", "pageable RAM", refused=f"{len(indices) * window_bytes // 1024}KiB")
                chunk = torch.empty(size, dtype=torch.bfloat16)
            for index, window in zip(indices, chunk.unbind(0)):
                windows[index] = window
    return windows


class _FusedChain:
    """Windows' latents pushed in order: each is fused on the GPU with the one before it unless
    it starts a chain, and the one before it then goes back to its host window."""

    def __init__(
        self, host: list[torch.Tensor], tokens_per_frame: int, shared: SharedLatents, chain_starts: Collection[int]
    ) -> None:
        self._host = host
        self._shared = shared
        self._tokens_per_frame = tokens_per_frame
        self._chain_starts = chain_starts
        self._held: tuple[int, torch.Tensor] | None = None

    def push(self, index: int, latent: torch.Tensor, right_weights: Sequence[float]) -> None:
        if self._held is not None:
            if index not in self._chain_starts:
                fuse_overlaps([self._held[1], latent], self._tokens_per_frame, self._shared, right_weights)
            self._store(*self._held)
        self._held = (index, latent)

    def flush(self) -> None:
        self._store(*self._held)
        self._held = None

    def _store(self, index: int, latent: torch.Tensor) -> None:
        window = self._host[index]
        # Pageable copies must finish before the next step stages the same window for upload.
        window[:, : latent.shape[1]].copy_(latent, non_blocking=window.is_pinned())


def denoise_windows(
    references: Sequence[torch.Tensor],
    seeds: Sequence[int],
    sigmas: torch.Tensor,
    *,
    window_hop: int,
    steps: int,
    groups: Sequence[range],
    denoise: Callable[[list[torch.Tensor], int], list[torch.Tensor]],
    advance: Callable[[int], None],
    device: torch.device,
    chain_starts: Collection[int] = (0,),
) -> list[torch.Tensor]:
    """Final latents of chains of overlapping windows of one canvas; a window may have fewer
    frames than the one before it. Each window waits in host memory as ``[1, 2T, C]``
    latent-then-reference tokens; only the windows of one of ``groups`` are on the GPU at a
    time, so a long take needs no more VRAM than a short one. A window is fused with the one
    before it unless its index is in ``chain_starts``.
    ``denoise(inputs, step)`` returns the denoised latents of a group's GPU inputs."""
    height, width = references[0].shape[3:]
    tokens_per_frame = height * width
    tokens = [reference.shape[2] * tokens_per_frame for reference in references]
    host = _host_windows(tokens, references[0].shape[1])
    for window, reference, count in zip(host, references, tokens):
        window[:, count:].copy_(patchify(reference))
    shared = shared_latents(window_hop)
    chain = _FusedChain(host, tokens_per_frame, shared, chain_starts)
    for index, (seed, count) in enumerate(zip(seeds, tokens)):
        generator = torch.Generator(device=device).manual_seed(int(seed))
        noise = torch.randn(1, 2 * count, host[0].shape[-1], device=device, dtype=torch.bfloat16, generator=generator)
        chain.push(index, noise[:, :count].clone(), [0.0] * len(shared.ramp))
    chain.flush()
    for step in range(steps):
        for members in groups:
            try:
                inputs = [host[i].to(device, non_blocking=True) for i in members]
                denoised = denoise(inputs, step)
            except Exception as error:
                if gpu_refused_allocation(error):
                    log_memory_decision("denoise refusal", "out of memory", step=str(step + 1),
                                        first=str(members.start), windows=str(len(members)),
                                        allocated=torch.cuda.memory_allocated(device),
                                        reserved=torch.cuda.memory_reserved(device), ram_left=committable_bytes())
                raise
            for i, x, value in zip(members, inputs, denoised):
                chain.push(i, _euler(x[:, : tokens[i]], value, sigmas, step), shared.ramp)
            del inputs, denoised, x, value
            advance(len(members))
        chain.flush()
    torch.cuda.current_stream(device).synchronize()
    return [
        unpatchify(window[:, :count], count // tokens_per_frame, height, width) for window, count in zip(host, tokens)
    ]


def compiled_block_forward(device: torch.device):
    """``transformer.block_forward`` compiled with static shapes when Triton is available
    (one graph per canvas and per STG variant, shared by all blocks), else eager. Kernels
    are autotuned on the first compile and the picks kept in the compile cache
    (``engine_paths.configure_torch_compile_cache``), so later runs reuse them and a seed
    keeps its pixels. No CUDA graphs: every block passes its own weight tensors."""
    return compile_static(T.block_forward, mode="max-autotune-no-cudagraphs", device=device, dtype=torch.bfloat16)


def _euler(sample: torch.Tensor, denoised: torch.Tensor, sigmas: torch.Tensor, step: int) -> torch.Tensor:
    """One Euler step; ``sigmas`` stays on the CPU so its scalars reach the kernels without a device sync."""
    sigma = sigmas[step]
    velocity = ((sample.float() - denoised.float()) / sigma.item()).to(sample.dtype)
    return (sample.float() + velocity.float() * (sigmas[step + 1] - sigma)).to(sample.dtype)
