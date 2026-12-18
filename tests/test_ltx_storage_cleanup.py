# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import logging
import sys
from unittest.mock import MagicMock

import psutil
import torch
import pytest
from safetensors.torch import save_file

from conftest import requires_gpu
from factories import (
    GPU_REFUSALS, ReadObserver, block_store, gpu_reading, illegal_memory_access, logged_memory_levels,
)
from jasna import gpu_memory
from jasna.gpu_memory import MIB
from jasna.ltx.blocks import BlockStore, OpaqueBlockStore
from jasna.ltx.model_files import PlaceholderTensors, open_tensors
from jasna.ltx import sampler, trial_shapes, transformer as T
from jasna.ltx import blocks as blocks_module
from jasna.memory_costs import DENOISE_ACTIVATION_RESERVE, REFUSAL_RETRY_SHARE, stream_budget
from jasna.models.ltx_vae import loader as vae_loader


def _small_transformer_specs(block_spec):
    """Top tensors of a working 8-wide transformer (adaln tables, patchify, prompt) and
    ``block_spec`` for each of the ``NUM_BLOCKS`` blocks."""
    top = {"patchify_proj.weight": (8, 8), "prompt_context": (1, 4, 8)}
    for prefix, rows in (("adaln_single", 72), ("prompt_adaln_single", 16)):
        for name, shape in (
            ("emb.timestep_embedder.linear_1", (8, 256)),
            ("emb.timestep_embedder.linear_2", (8, 8)),
            ("linear", (rows, 8)),
        ):
            top[f"{prefix}.{name}.weight"] = shape
            top[f"{prefix}.{name}.bias"] = (shape[0],)
    blocks = {f"blocks.{index}.{name}": shape for index in range(T.NUM_BLOCKS) for name, shape in block_spec.items()}
    return top | blocks


def _small_transformer_file(path):
    values = {name: torch.full(shape, 0.01, dtype=torch.bfloat16)
              for name, shape in _small_transformer_specs({"weight": (2, 2)}).items()}
    values["patchify_proj.weight"].fill_(1)
    values["prompt_context"].fill_(1)
    for name, tensor in values.items():
        if name.endswith(".bias") or name.startswith("blocks."):
            tensor.fill_(1)
    save_file(values, str(path), metadata={"sigmas": "[1.0, 0.0]", "stg_scale": "0.0"})
    return path


def _twenty_gib_free(device):
    return gpu_reading(20 << 30)


def _without_compiling(monkeypatch):
    monkeypatch.setattr(sampler, "compiled_block_forward", lambda device: T.block_forward)
    monkeypatch.setattr(T, "require_kernels", lambda device: None)
    monkeypatch.setattr(T, "enable_int8_attention", lambda device: None)
    monkeypatch.setattr(sampler, "compile_static", lambda function, **kwargs: function)


class _NativeStore:
    """Stands in for the native block store; records what the sampler asks of it."""

    def __init__(self, specs, device, resident):
        self.specs = specs
        self.events = []

    def activate(self, block):
        self.events.append(("activate", block))

    def begin_step(self, rows, stg):
        self.events.append(("step", rows, stg))

    def block_forward(self, x, block_rows, prompt_rows, context, rope_cos, rope_sin, stg_branch):
        self.events.append(("forward", stg_branch))
        return x

    def close(self):
        self.events.append(("close",))


def _install_native_store(monkeypatch):
    def from_reader(cls, reader, names, device, *, resident):
        specs = reader.tensor_specs()
        native = _NativeStore([{name: specs[source] for name, source in block.items()} for block in names],
                              device, resident)
        return cls(native, device, len(names), resident)
    monkeypatch.setattr(OpaqueBlockStore, "from_reader", classmethod(from_reader))


def test_close_clears_resident_storage_even_when_a_consumer_keeps_a_view():
    original = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    store = block_store([{"weight": original}], torch.device("cpu"), resident=1)
    retained = store.acquire(0)["weight"]
    assert torch.equal(retained, original)

    store.close()
    assert torch.count_nonzero(retained).item() == 0
    assert torch.equal(original, torch.arange(12, dtype=torch.float32).reshape(3, 4))
    store.close()


def test_failed_block_fill_clears_every_owned_destination(tmp_path):
    path = tmp_path / "blocks.safetensors"
    save_file({f"blocks.{i}.weight": torch.ones(4) for i in range(2)}, str(path))
    captured = []
    with open_tensors(path) as reader:
        fill = reader.get_tensor_into

        def failing_fill(name, destination):
            captured.append(destination)
            fill(name, destination)
            if name == "blocks.1.weight":
                raise ValueError("synthetic reader failure")

        reader.get_tensor_into = failing_fill
        with pytest.raises(ValueError, match="synthetic reader failure"):
            BlockStore.from_reader(reader, [{"weight": f"blocks.{i}.weight"} for i in range(2)],
                                   torch.device("cpu"), resident=2)
    assert len(captured) == 2
    assert all(torch.count_nonzero(tensor).item() == 0 for tensor in captured)


def test_transformer_close_clears_top_context_conditioning_and_blocks(tmp_path, monkeypatch):
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    original = path.read_bytes()
    _without_compiling(monkeypatch)
    transformer = sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), _twenty_gib_free)
    condition = transformer.conditions[0]
    retained = [*transformer.top.values(), transformer.context,
                condition.block_rows, condition.output_rows, condition.prompt_rows,
                *transformer.blocks.acquire(0).values()]
    assert all(torch.count_nonzero(tensor).item() > 0 for tensor in retained)
    transformer.close()
    assert all(torch.count_nonzero(tensor).item() == 0 for tensor in retained)
    assert path.read_bytes() == original
    transformer.close()


def test_failed_transformer_load_reports_its_own_error_when_cleanup_also_fails(tmp_path, monkeypatch):
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    _without_compiling(monkeypatch)

    def load_fails(*_args, **_kwargs):
        raise RuntimeError("synthetic block load failure")

    def cleanup_fails(_transformer):
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(sampler.BlockStore, "from_reader", load_fails)
    monkeypatch.setattr(sampler.LtxTransformer, "close", cleanup_fails)
    with pytest.raises(RuntimeError, match="block load failure") as raised:
        sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), _twenty_gib_free)
    assert "out of memory" in str(raised.value.__cause__)


def _native_store_refusing_more_resident_blocks_than(monkeypatch, fits, refusal):
    def from_reader(cls, reader, names, device, *, resident):
        if resident > fits:
            raise refusal(resident)
        return cls(_NativeStore(None, device, resident), device, len(names), resident)
    monkeypatch.setattr(OpaqueBlockStore, "from_reader", classmethod(from_reader))


def _native_resident_out_of_memory(resident):
    pytest.importorskip("jasna.protection.protected_model")
    from jasna.protection import ProtectionError

    return ProtectionError("LTX private load rejected: native block allocation "
                           f"(allocating {resident} resident blocks on the GPU: CUDA error: out of memory)")


class _CachingGpu:
    """Device-wide free VRAM counts what this process's allocator keeps cached as used, until
    the process empties its cache."""

    def __init__(self, free_without_cache, cached):
        self.free_without_cache = free_without_cache
        self.cached = cached

    def empty_cache(self):
        self.cached = 0

    def free(self, device):
        return gpu_reading(self.free_without_cache - self.cached)


def test_resident_blocks_are_sized_from_the_free_vram_after_the_cache_is_returned(tmp_path, monkeypatch, memory_records):
    """The worker's allocator kept ~430 MiB cached at sizing, two fewer blocks on a 12 GB card."""
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    monkeypatch.setattr(sampler, "is_frozen", lambda: True)
    monkeypatch.setattr(sampler.T, "NUM_BLOCKS", 4)
    _without_compiling(monkeypatch)
    _native_store_refusing_more_resident_blocks_than(monkeypatch, 4, lambda _resident: torch.OutOfMemoryError())
    block = 2 * 2 * 2
    gpu = _CachingGpu(DENOISE_ACTIVATION_RESERVE.bytes + 2 * block + 4 * block, cached=1 << 30)
    monkeypatch.setattr(torch.cuda, "empty_cache", gpu.empty_cache)
    transformer = sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), gpu.free)
    try:
        assert (transformer.blocks.resident, transformer.blocks.count) == (4, 4)
    finally:
        transformer.close()
    assert [(dict(record.inputs)["free"], record.outcome) for record in memory_records("resident blocks")] == [
        (gpu.free_without_cache // MIB * MIB, "4/4 resident")
    ]


@pytest.mark.parametrize(("free", "cached", "outcome", "levels"), [
    (5 << 30, 2 << 30, "3", [logging.DEBUG, logging.DEBUG]),
    (0, 0, "1+1+1", [logging.INFO, logging.DEBUG]),
], ids=["room-for-all", "memory-limited"])
def test_window_groups_log_the_free_vram_and_the_cache_they_were_cut_from(
    tmp_path, monkeypatch, memory_records, caplog, free, cached, outcome, levels
):
    """Each track's groups are logged; the info log gets only a job's first groups that memory split."""
    gpu_memory.start_memory_log()
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    _without_compiling(monkeypatch)
    cut = []
    monkeypatch.setattr(sampler, "denoise_windows", lambda references, *_args, groups, **_kwargs: cut.append(groups) or list(references))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: (1 << 30) + cached)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 1 << 30)
    vram = {"free": 5 << 30}
    transformer = sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), lambda device: gpu_reading(vram["free"]))
    vram["free"] = free
    try:
        for _ in range(2):
            transformer.denoise_chain([torch.zeros(1, 8, 2, 2, 2)] * 3, [1, 2, 3], 88, lambda _n: None)
    finally:
        transformer.close()

    first, _second = memory_records("window groups")
    assert dict(first.inputs) == {
        "free": free, "view": free, "total": free, "cached": cached, "stg": False, "windows": "3", "tokens": "16"
    }
    assert (first.outcome, logged_memory_levels(caplog, "window groups")) == (outcome, levels)
    assert first.outcome == "+".join(str(len(group)) for group in cut[0])


@pytest.mark.parametrize("refusal", [
    _native_resident_out_of_memory,
    *(lambda _resident, refused=refused: refused() for refused in GPU_REFUSALS.values()),
], ids=["native", *GPU_REFUSALS])
def test_blocks_that_the_gpu_refuses_after_sizing_stream_from_ram_instead(tmp_path, monkeypatch, refusal):
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    monkeypatch.setattr(sampler, "is_frozen", lambda: True)
    monkeypatch.setattr(sampler.T, "NUM_BLOCKS", 4)
    _without_compiling(monkeypatch)
    _native_store_refusing_more_resident_blocks_than(monkeypatch, 1, refusal)
    transformer = sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), _twenty_gib_free)
    try:
        assert (transformer.blocks.resident, transformer.blocks.count) == (1, 4)
    finally:
        transformer.close()


def test_a_gpu_fault_while_loading_blocks_is_raised_without_loading_again(tmp_path, monkeypatch):
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    monkeypatch.setattr(sampler, "is_frozen", lambda: True)
    monkeypatch.setattr(sampler.T, "NUM_BLOCKS", 4)
    _without_compiling(monkeypatch)
    _native_store_refusing_more_resident_blocks_than(monkeypatch, 1, lambda _resident: illegal_memory_access())
    with pytest.raises(torch.AcceleratorError, match="illegal memory access"):
        sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), _twenty_gib_free)


def test_blocks_the_gpu_refuses_never_stream_into_more_ram_than_is_left(tmp_path, monkeypatch):
    """#878: every retry kept more of the model in RAM until Windows ran out of memory."""
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    monkeypatch.setattr(sampler, "is_frozen", lambda: True)
    monkeypatch.setattr(sampler.T, "NUM_BLOCKS", 4)
    _without_compiling(monkeypatch)
    _native_store_refusing_more_resident_blocks_than(monkeypatch, 1, _native_resident_out_of_memory)
    monkeypatch.setattr(sampler, "committable_bytes", lambda: 0)
    with pytest.raises(sampler.NotEnoughRamError, match="more free RAM"):
        sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), _twenty_gib_free)


def test_windows_streams_blocks_that_fit_in_the_remaining_commit(tmp_path, monkeypatch, memory_records):
    """#938, #947: loads were refused when the RAM left held the streamed blocks but not 4 GB more."""
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    monkeypatch.setattr(sampler, "is_frozen", lambda: True)
    monkeypatch.setattr(sampler.T, "NUM_BLOCKS", 4)
    _without_compiling(monkeypatch)
    _native_store_refusing_more_resident_blocks_than(monkeypatch, 1, _native_resident_out_of_memory)
    monkeypatch.setattr(sampler, "stream_budget", lambda ram, platform: stream_budget(ram, "win32"))
    monkeypatch.setattr(sampler, "committable_bytes", lambda: 1 << 30)
    transformer = sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), _twenty_gib_free)
    try:
        assert (transformer.blocks.resident, transformer.blocks.count) == (1, 4)
    finally:
        transformer.close()
    assert {(dict(record.inputs)["ram_left"], record.outcome) for record in memory_records("streamed blocks ram")} == {
        (1 << 30, "at least 0/4 resident")
    }


@pytest.mark.parametrize(("ram_available", "warnings"), [(0, 1), (1 << 40, 0)], ids=("little_ram_free", "ram_free"))
def test_streamed_blocks_larger_than_the_free_ram_warn_that_the_load_will_page(
    tmp_path, monkeypatch, caplog, ram_available, warnings
):
    """Windows commits streamed blocks against the page file: with 189 MiB of RAM free a load took five minutes."""
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    monkeypatch.setattr(sampler, "is_frozen", lambda: True)
    monkeypatch.setattr(sampler.T, "NUM_BLOCKS", 4)
    _without_compiling(monkeypatch)
    _native_store_refusing_more_resident_blocks_than(monkeypatch, 1, _native_resident_out_of_memory)
    monkeypatch.setattr(sampler, "stream_budget", lambda ram, platform: stream_budget(ram, "win32"))
    monkeypatch.setattr(sampler, "committable_bytes", lambda: 1 << 30)
    memory = psutil.virtual_memory()._replace(available=ram_available)
    monkeypatch.setattr(sampler.psutil, "virtual_memory", lambda: memory)
    with caplog.at_level(logging.WARNING, logger=sampler.__name__):
        sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), _twenty_gib_free).close()
    assert sum("of RAM is free" in record.getMessage() for record in caplog.records) == warnings


@pytest.mark.parametrize(("sizes", "host_bytes", "fewest"), [
    ([4, 4, 4, 4], 100, 0),
    ([4, 4, 4, 4], 8, 2),
    ([4, 4, 4, 4], 7, 3),
    ([4, 4, 4, 4], -1, 4),
])
def test_fewest_resident_blocks_keeps_the_streamed_rest_within_the_ram_left(sizes, host_bytes, fewest):
    assert sampler.fewest_resident_blocks(sizes, host_bytes) == fewest


def test_a_refused_load_retries_with_what_fits_now_and_at_least_a_quarter_fewer():
    """A fresh check that says the refused count fits again already overstated it once: a retry asks for strictly
    fewer blocks, at least the retry share fewer, never more than fit now, and more room never gives fewer."""
    counts = range(0, 49)
    tries = {(refused, fits_now): sampler.resident_after_refusal(refused, fits_now)
             for refused in counts[1:] for fits_now in counts}
    assert all(0 <= next_try <= fits_now and next_try < refused for (refused, fits_now), next_try in tries.items())
    assert all(next_try <= REFUSAL_RETRY_SHARE.of(refused) for (refused, _), next_try in tries.items())
    assert all(tries[refused, fits_now] <= tries[refused, fits_now + 1] for refused, fits_now in tries if fits_now < 48)
    assert all(tries[refused, fits_now] <= tries[refused + 1, fits_now] for refused, fits_now in tries if refused < 48)
    assert all(tries[refused, refused] > 0 for refused in counts[2:])


def test_a_block_load_failure_other_than_gpu_memory_still_fails_the_load(tmp_path, monkeypatch):
    pytest.importorskip("jasna.protection.protected_model")
    from jasna.protection import ProtectionError

    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    monkeypatch.setattr(sampler, "is_frozen", lambda: True)
    monkeypatch.setattr(sampler.T, "NUM_BLOCKS", 4)
    _without_compiling(monkeypatch)
    _native_store_refusing_more_resident_blocks_than(
        monkeypatch, 1, lambda _resident: ProtectionError("LTX private load rejected: integrity check (open:core:32)"))
    with pytest.raises(ProtectionError, match="integrity check"):
        sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), _twenty_gib_free)


def test_frozen_trial_keeps_its_placeholder_blocks_in_the_plain_tensor_store(monkeypatch):
    spec = _small_transformer_specs({"weight": (2, 2)})
    top = {name: ("BF16", shape) for name, shape in spec.items() if not name.startswith("blocks.")}
    monkeypatch.setitem(trial_shapes.TRANSFORMER, "int8", {"top": top, "block": {"weight": ("BF16", (2, 2))}})
    monkeypatch.setattr(sampler, "is_frozen", lambda: True)
    _install_native_store(monkeypatch)
    _without_compiling(monkeypatch)
    transformer = sampler.LtxTransformer(sampler.TransformerSource(PlaceholderTensors("int8", "distilled")), torch.device("cpu"), _twenty_gib_free)
    try:
        assert isinstance(transformer.blocks, BlockStore)
        assert transformer.blocks.acquire(0)["weight"].shape == (2, 2)
    finally:
        transformer.close()


def test_block_loading_fills_final_storage_without_returning_weight_tensors(tmp_path):
    path = tmp_path / "blocks.safetensors"
    expected = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    save_file({"blocks.0.weight": expected}, str(path))
    with open_tensors(path) as reader:
        def reject_copy(_name):
            raise AssertionError("Block loading must fill its final destination")

        reader.get_tensor = reject_copy
        store = BlockStore.from_reader(reader, [{"weight": "blocks.0.weight"}], torch.device("cpu"), resident=1)
    retained = store.acquire(0)["weight"]
    assert torch.equal(retained, expected)
    store.close()
    assert torch.count_nonzero(retained).item() == 0


def test_block_loading_streams_all_destinations_in_one_reader_operation(tmp_path):
    path = tmp_path / "blocks.safetensors"
    expected = {f"blocks.{index}.weight": torch.arange(6, dtype=torch.float32) + index
                for index in range(3)}
    save_file(expected, str(path))
    with open_tensors(path) as reader:
        reads = ReadObserver(reader)
        store = BlockStore.from_reader(reader, [{"weight": name} for name in expected],
                                       torch.device("cpu"), resident=3)
    try:
        assert reads.operations == [(tuple(expected),)]
        for index, value in enumerate(expected.values()):
            assert torch.equal(store.acquire(index)["weight"], value)
    finally:
        store.close()


def test_opaque_denoise_uses_only_native_complete_block_forward(tmp_path, monkeypatch):
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    monkeypatch.setattr(sampler, "is_frozen", lambda: True)
    monkeypatch.setattr(sampler.T, "NUM_BLOCKS", 2)
    monkeypatch.setattr(sampler, "STG_BLOCK", 1)
    _install_native_store(monkeypatch)
    _without_compiling(monkeypatch)
    monkeypatch.setattr(sampler, "compiled_block_forward", lambda device: pytest.fail("Python block forward compiled"))
    monkeypatch.setattr(sampler, "compile_static", lambda function, **kwargs: pytest.fail("Python function compiled"))
    monkeypatch.setattr(sampler.T, "embed_tokens", lambda top, x, tokens_per_frame: x)
    monkeypatch.setattr(
        sampler.T, "velocity", lambda top, x, cond: torch.zeros_like(x[:, : x.shape[1] // 2]),
    )
    transformer = sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), _twenty_gib_free)
    transformer.stg_scale = 1.0
    native = transformer.blocks._native
    rope = T.Rope(cos=torch.ones(1, 1, 4, 4), sin=torch.zeros(1, 1, 4, 4))
    try:
        # two windows of different lengths in one step: the store gets each one's rows in call order
        result = transformer._denoise(
            [torch.zeros(1, 8, 8), torch.zeros(1, 4, 8)], transformer.conditions[0], [rope, rope], 1, torch.tensor(1.0),
        )
        assert [r.shape[1] for r in result] == [4, 2]
        assert native.events == [
            ("step", [8, 4], True),
            ("activate", 0), ("forward", False), ("forward", False),
            ("activate", 1), ("forward", True), ("forward", False), ("forward", True), ("forward", False),
        ]
    finally:
        transformer.close()


def test_vae_stream_failure_clears_the_entire_owned_state(tmp_path):
    path = tmp_path / "vae.safetensors"
    save_file({"encoder.weight": torch.ones(6), "encoder.bias": torch.ones(3), "decoder.bias": torch.ones(2)}, str(path))
    with open_tensors(path) as reader:
        reads = ReadObserver(reader, ValueError("synthetic final VAE verification failure"))
        with pytest.raises(ValueError, match="final VAE verification"):
            vae_loader._read_tensors(reader, ("encoder.",))
    assert len(reads.destinations) == 2
    assert all(torch.count_nonzero(tensor).item() == 0 for tensor in reads.destinations)

@requires_gpu
@pytest.mark.parametrize("resident", (0, 1, 3))
def test_cuda_block_loading_and_close_clear_retained_storage(tmp_path, resident):
    path = tmp_path / "blocks.safetensors"
    expected = {f"blocks.{index}.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4) + index + 1
                for index in range(3)}
    save_file(expected, str(path))
    original = path.read_bytes()
    with open_tensors(path) as reader:
        reads = ReadObserver(reader)
        store = BlockStore.from_reader(reader, [{"weight": name} for name in expected],
                                       torch.device("cuda"), resident=resident)
    staging = [tensor.data_ptr() for tensor in reads.destinations]
    if resident == 3:
        assert staging == [staging[0], staging[1], staging[0]] and staging[0] != staging[1]
    retained = store._resident_buffers + store._host + store._slots
    try:
        for index, name in enumerate(expected):
            assert torch.equal(store.acquire(index)["weight"].cpu(), expected[name])
            store.release(index)
    finally:
        store.close()
    assert all(torch.count_nonzero(buffer).item() == 0 for buffer in retained)
    assert path.read_bytes() == original
    store.close()


@requires_gpu
def test_cuda_stream_final_failure_clears_gpu_pinned_and_staging_storage(tmp_path, monkeypatch):
    path = tmp_path / "blocks.safetensors"
    names = [f"blocks.{index}.weight" for index in range(3)]
    save_file({name: torch.ones(4) for name in names}, str(path))
    retained = []
    allocate = BlockStore.__init__

    def observe_allocation(store, layouts, device, *, resident):
        allocate(store, layouts, device, resident=resident)
        retained.extend(store._resident_buffers + store._host + store._slots)

    monkeypatch.setattr(BlockStore, "__init__", observe_allocation)
    with open_tensors(path) as reader:
        reads = ReadObserver(reader, ValueError("synthetic final GPU verification failure"))
        with pytest.raises(ValueError, match="final GPU verification"):
            BlockStore.from_reader(reader, [{"weight": name} for name in names],
                                   torch.device("cuda"), resident=1)
    retained += reads.destinations
    assert retained
    assert all(torch.count_nonzero(tensor).item() == 0 for tensor in retained)


@requires_gpu
def test_cuda_staging_failure_closes_the_store(tmp_path, monkeypatch):
    path = tmp_path / "blocks.safetensors"
    save_file({"blocks.0.weight": torch.ones(4)}, str(path))
    stores = []
    allocate = BlockStore.__init__

    def observe_allocation(store, layouts, device, *, resident):
        allocate(store, layouts, device, resident=resident)
        stores.append(store)

    def no_pinned_memory(buffers):
        if buffers:
            raise RuntimeError("synthetic pinned allocation failure")
        return []

    monkeypatch.setattr(BlockStore, "__init__", observe_allocation)
    monkeypatch.setattr(blocks_module, "_pin_while_allowed", no_pinned_memory)
    with open_tensors(path) as reader, pytest.raises(RuntimeError, match="pinned allocation"):
        BlockStore.from_reader(reader, [{"weight": "blocks.0.weight"}], torch.device("cuda"), resident=1)
    assert stores and not stores[0]._resident_buffers


@pytest.mark.parametrize("available,streamed,passes", [(7459, 5389, False), (8186, 4875, True)])
def test_linux_ram_keeps_room_for_loading_streamed_weights(available, streamed, passes):
    sizes = [400 * MIB, streamed * MIB]
    assert (sampler.fewest_resident_blocks(sizes, stream_budget(available * MIB, "linux")) <= 1) == passes
    assert sampler.fewest_resident_blocks(sizes, stream_budget(available * MIB, "win32")) == 0


def test_block_retry_checks_commit_again(monkeypatch):
    remaining = iter([8 << 30, 0])
    monkeypatch.setattr(sampler, "committable_bytes", lambda: next(remaining))
    monkeypatch.setattr(sampler, "_opaque_blocks", lambda reader: False)

    def allocate(*args, resident):
        if resident > 1:
            raise torch.OutOfMemoryError()
        pytest.fail("the GPU retry would exhaust host memory")

    monkeypatch.setattr(BlockStore, "from_reader", allocate)
    with pytest.raises(sampler.NotEnoughRamError, match="more free RAM"):
        sampler._load_blocks(None, [], torch.device("cpu"), [512 * MIB] * 2, lambda: 2)


def test_windows_counts_the_gpu_blocks_against_its_commit(monkeypatch):
    """#1038: 26 of 48 blocks went to the GPU, the 22 for RAM fit the commit left, the 48 together did not."""
    monkeypatch.setattr(sampler, "sys", MagicMock(wraps=sys, platform="win32"))
    monkeypatch.setattr(sampler, "committable_bytes", lambda: 11290 * MIB)
    monkeypatch.setattr(sampler, "_opaque_blocks", lambda reader: False)
    monkeypatch.setattr(BlockStore, "from_reader", lambda *args, resident: pytest.fail("the load ran out of commit"))
    with pytest.raises(sampler.NotEnoughRamError, match="1.0 GB more free RAM"):
        sampler._load_blocks(None, [], torch.device("cpu"), [256 * MIB] * 48, lambda: 26)


def test_recovery_keeps_each_window_separate_even_with_apparently_free_vram(tmp_path, monkeypatch):
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    _without_compiling(monkeypatch)
    monkeypatch.setattr(sampler, "is_frozen", lambda: True)
    monkeypatch.setattr(sampler.T, "NUM_BLOCKS", 4)
    _native_store_refusing_more_resident_blocks_than(monkeypatch, 4, _native_resident_out_of_memory)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    groups_used = []

    def denoise(references, *_args, groups, **_kwargs):
        groups_used.extend(list(group) for group in groups)
        return list(references)

    monkeypatch.setattr(sampler, "denoise_windows", denoise)
    transformer = sampler.LtxTransformer(sampler.TransformerSource(path), torch.device("cpu"), _twenty_gib_free,
                                         low_memory=True)
    try:
        transformer.denoise_chain([torch.zeros(1, 8, 2, 2, 2)] * 3, [1, 2, 3], 88, lambda _n: None)
        assert groups_used == [[0], [1], [2]]
        assert transformer.blocks.resident < transformer.blocks.count
    finally:
        transformer.close()


def test_mixed_window_lengths_share_position_storage_without_changing_values(tmp_path, monkeypatch):
    path = _small_transformer_file(tmp_path / "small-transformer.safetensors")
    _without_compiling(monkeypatch)
    monkeypatch.setattr(T, "HEADS", 2)
    device = torch.device("cpu")
    transformer = sampler.LtxTransformer(sampler.TransformerSource(path), device, _twenty_gib_free)
    try:
        for side in (16, 24):
            short = transformer._rope(3, side, side)
            full = transformer._rope(16, side, side)
            expected = T.build_rope(3, side, side, dim=8, heads=2, device=device)
            for view, whole, original in ((short.cos, full.cos, expected.cos), (short.sin, full.sin, expected.sin)):
                assert torch.equal(view, original)
                assert view.data_ptr() == whole.data_ptr()
    finally:
        transformer.close()
