# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import pytest
import torch

from conftest import requires_gpu
from factories import ReadObserver, block_store
from jasna.gpu_memory import MIB
from jasna.ltx.blocks import BlockStore
from jasna.memory_costs import PAGE_LOCK_MARGIN

def _blocks(count: int) -> list[dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(0)
    return [
        {
            "a.qdata": torch.randint(-127, 128, (64, 48), dtype=torch.int8, generator=generator),
            "a.scales": torch.rand(64, generator=generator),
            "norm.weight": torch.randn(33, generator=generator).to(torch.bfloat16),
        }
        for _ in range(count)
    ]


@requires_gpu
@pytest.mark.parametrize("resident", [0, 2, 5])
def test_streamed_and_resident_blocks_hand_out_the_same_weights(resident):
    blocks = _blocks(5)
    store = block_store(blocks, torch.device("cuda"), resident=resident)
    for _ in range(3):
        for index, expected in enumerate(blocks):
            weights = store.acquire(index)
            for name, tensor in expected.items():
                assert torch.equal(weights[name].cpu(), tensor)
            store.release(index)
    store.close()


@requires_gpu
@pytest.mark.parametrize("resident, warns", [(5, False), (3, True)])
def test_streaming_blocks_from_ram_is_a_warning(resident, warns, caplog):
    with caplog.at_level("WARNING", logger="jasna.ltx.blocks"):
        block_store(_blocks(5), torch.device("cuda"), resident=resident).close()
    assert any("2 of 5 transformer blocks stream from RAM" in r.getMessage() for r in caplog.records) is warns


def test_file_order_groups_fill_a_stage_and_read_cpu_tensors_in_place():
    from jasna.ltx.blocks import _file_order_groups

    gpu = torch.empty(300, dtype=torch.uint8, device="meta")
    cpu = torch.empty(10_000, dtype=torch.uint8)
    targets = {"a": gpu, "b": cpu, "c": gpu, "d": gpu}
    assert _file_order_groups(["a", "b", "c", "d"], targets, 1024) == [
        (("a", "b", "c"), {"a": 0, "c": 512}),
        (("d",), {"d": 0}),
    ]
    assert _file_order_groups(["b"], targets, 0) == [(("b",), {})]


@requires_gpu
def test_blocks_are_read_in_file_order(tmp_path):
    from safetensors.torch import save_file

    from jasna.ltx.model_files import open_tensors

    path = tmp_path / "blocks.safetensors"
    tensors = {f"blocks.{index}.{part}": torch.full((4,), index, dtype=dtype)
               for index in range(3) for part, dtype in (("a", torch.int8), ("b", torch.float32))}
    save_file(tensors, str(path))
    names = [{part: f"blocks.{index}.{part}" for part in ("a", "b")} for index in range(3)]
    with open_tensors(path) as reader:
        stored = reader.offset_keys()
        reads = ReadObserver(reader)
        store = BlockStore.from_reader(reader, names, torch.device("cuda"), resident=3)
    try:
        assert [name for group in reads.operations[0] for name in group] == stored
        for index in range(3):
            assert all(torch.equal(tensor.cpu(), tensors[f"blocks.{index}.{part}"])
                       for part, tensor in store.acquire(index).items())
    finally:
        store.close()


@requires_gpu
def test_streamed_blocks_are_page_locked_without_power_of_two_rounding():
    torch.cuda.init()
    before = torch.cuda.memory.host_memory_stats().get("allocated_bytes.current", 0)
    store = block_store(_blocks(4), torch.device("cuda"), resident=1)
    assert all(buffer.is_pinned() for buffer in store._host)
    assert torch.cuda.memory.host_memory_stats().get("allocated_bytes.current", 0) == before
    store.close()


@requires_gpu
def test_refused_page_locking_keeps_the_rest_in_regular_ram_without_unlocking(monkeypatch, caplog):
    import jasna.ltx.blocks as blocks_module

    register = blocks_module._register
    calls = []

    def refuse_after_three(buffer):
        calls.append(buffer)
        return register(buffer) if len(calls) <= 3 else 2

    def unlocking_fails_at_the_windows_cap(buffers):
        if buffers:
            raise RuntimeError("cuMemHostUnregister failed: CUDA_ERROR_OUT_OF_MEMORY: out of memory")

    monkeypatch.setattr(blocks_module, "_register", refuse_after_three)
    monkeypatch.setattr(blocks_module, "_unregister", unlocking_fails_at_the_windows_cap)
    blocks = _blocks(6)
    with caplog.at_level("WARNING", logger="jasna.ltx.blocks"):
        store = block_store(blocks, torch.device("cuda"), resident=0)
    assert [buffer.is_pinned() for buffer in store._host] == [True, True, True, False, False, False]
    assert any("(CUDA error 2); 3 of 6 weight buffers use regular RAM" in r.getMessage() for r in caplog.records)
    for _ in range(2):
        for index, expected in enumerate(blocks):
            weights = store.acquire(index)
            for name, tensor in expected.items():
                assert torch.equal(weights[name].cpu(), tensor)
            store.release(index)
    monkeypatch.undo()
    store.close()
    assert not any(buffer.is_pinned() for buffer in calls[:3])


@requires_gpu
def test_page_locking_stops_at_the_budget_before_the_system_refuses(monkeypatch, caplog):
    import jasna.ltx.blocks as blocks_module

    blocks = _blocks(4)
    block_bytes = block_store(blocks[:1], torch.device("cuda"), resident=0)
    one = block_bytes._host[0].nbytes
    block_bytes.close()
    registered = []
    register = blocks_module._register
    monkeypatch.setattr(blocks_module, "_page_lock_budget", lambda: 2 * one + one // 2)
    monkeypatch.setattr(blocks_module, "_register", lambda buffer: registered.append(buffer) or register(buffer))
    with caplog.at_level("WARNING", logger="jasna.ltx.blocks"):
        store = block_store(blocks, torch.device("cuda"), resident=0)
    assert len(registered) == 2
    assert [buffer.is_pinned() for buffer in store._host] == [True, True, False, False]
    assert any("about half the RAM); 2 of 4 weight buffers" in r.getMessage() for r in caplog.records)
    store.close()


def test_windows_page_lock_budget_stays_below_half_the_ram(monkeypatch, memory_records):
    """Windows refuses to page-lock much more than half the RAM, and once it does every later CUDA call fails
    (#495): the budget stays under half of any RAM, by a margin, and grows with it. Linux has no such cap."""
    import sys
    from types import SimpleNamespace

    import jasna.ltx.blocks as blocks_module

    ram = {"total": 0}
    monkeypatch.setattr(blocks_module.psutil, "virtual_memory", lambda: SimpleNamespace(total=ram["total"]))
    monkeypatch.setattr(sys, "platform", "win32")

    def budget_with(total):
        ram["total"] = total
        return blocks_module._page_lock_budget()

    sizes = range(1 << 30, 257 << 30, 768 * MIB + 1)
    budgets = [budget_with(total) for total in sizes]
    assert all(budget == 0 or budget + PAGE_LOCK_MARGIN.bytes <= total // 2 for budget, total in zip(budgets, sizes))
    assert budgets == sorted(budgets) and budgets[0] == 0 < budgets[-1]
    assert [(dict(record.inputs)["ram"], record.outcome) for record in memory_records("page-lock budget")] == [
        (total // MIB * MIB, budget // MIB * MIB) for total, budget in zip(sizes, budgets)
    ]
    monkeypatch.setattr(sys, "platform", "linux")
    assert blocks_module._page_lock_budget() == sys.maxsize


@requires_gpu
def test_failed_load_reports_its_own_error_when_cleanup_also_fails(monkeypatch):
    import jasna.ltx.blocks as blocks_module

    def refuse(_buffers):
        raise RuntimeError("cuMemHostRegister failed")

    def cleanup_fails(_store):
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(blocks_module, "_pin_while_allowed", refuse)
    monkeypatch.setattr(BlockStore, "close", cleanup_fails)
    with pytest.raises(RuntimeError, match="cuMemHostRegister failed") as raised:
        block_store(_blocks(2), torch.device("cuda"), resident=0)
    assert "out of memory" in str(raised.value.__cause__)
