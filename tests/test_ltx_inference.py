from __future__ import annotations

import logging
import threading
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from conftest import requires_gpu, requires_nvidia
from factories import AnsweredReply, FakeLtxWorker, gpu_reading, install_ltx_worker
from jasna import gpu_memory, nvidia_gpus, windows_gpu_memory
from jasna.gpu_memory import MemoryRecord
from jasna.ltx import compose_pass, inference
from jasna.ltx.model_files import LtxModelFiles
from jasna.memory_costs import GPU_WINDOWS_MIN_FREE


def _files(suffix: str = "") -> LtxModelFiles:
    return LtxModelFiles(*(Path(name + suffix) for name in ("transformer", "vae", "decoder")))


@pytest.mark.parametrize("frozen,encrypted,expected", [(False, False, False), (True, False, True), (False, True, True)])
def test_licensed_bundle_routes_to_worker(monkeypatch, frozen, encrypted, expected):
    monkeypatch.setattr(inference, "is_frozen", lambda: frozen)
    assert inference.protected_bundle(_files(".enc" if encrypted else "")) is expected


def test_frozen_trial_stays_local_and_mixed_trial_is_rejected(monkeypatch):
    monkeypatch.setattr(inference, "is_frozen", lambda: True)
    trial = LtxModelFiles.placeholder("distilled", fast=False)
    assert not inference.protected_bundle(trial)
    with pytest.raises(ValueError, match="cannot be mixed"):
        inference.protected_bundle(LtxModelFiles(trial.transformer, Path("vae.enc"), Path("decoder.enc")))


def _backend(device: str = "cpu") -> inference.WorkerBackend:
    return inference.WorkerBackend({"transformer": "t.enc", "vae": "v.enc", "tuned_decoder": "d.enc", "encoder": "v.enc", "device": device})


class _Encoder(torch.nn.Module):
    def forward(self, pixels):
        return torch.full((1, 128, 16, 1, 1), 0.5, dtype=torch.bfloat16)


class _Transformer:
    conditions = [None] * 8
    blocks = inference.BlockLayout(40, 48)

    def __init__(self, source, device, free_vram):
        pass

    def denoise_chain(self, references, seeds, window_hop, advance, chain_starts=(0,)):
        advance(8)
        return [reference + 1 for reference in references]

    def native_vram_bytes(self):
        return 0

    def close(self):
        pass


def test_protected_runtime_never_loads_models_in_parent(monkeypatch, allocator, memory_records):
    worker_side = []

    class InProcessWorker:
        """The protected worker, running a real ``WorkerBackend`` in this process."""

        def __init__(self, config, cancel):
            self.backend = inference.WorkerBackend(config)

        def request(self, op, params, tensors, advance=None):
            worker_side.append(True)
            try:
                return self.backend.dispatch(op, params, tensors, advance or (lambda _n: None))
            finally:
                worker_side.pop()

        def send(self, op, params, tensors):
            result = self.request(op, params, tensors)

            class Reply:
                def answered(self):
                    pass

                def result(self):
                    return result

            return Reply()

        def close(self):
            self.backend.close()

    def in_worker_only(load):
        def guarded(*args):
            if not worker_side:
                pytest.fail("protected model loaded in the parent")
            return load(*args)
        return guarded

    monkeypatch.setattr(inference, "load_video_encoder", in_worker_only(lambda *_args: _Encoder()))
    monkeypatch.setattr(inference, "load_video_decoder", in_worker_only(lambda *_args: torch.nn.Module()))
    monkeypatch.setattr(inference, "TransformerSource", in_worker_only(lambda path: path))
    monkeypatch.setattr(inference, "LtxTransformer", in_worker_only(_Transformer))
    monkeypatch.setattr(inference, "decode_latent", lambda decoder, latent, free_bytes, generator, limit_cache: torch.ones(1, 3, 121, 2, 2))
    monkeypatch.setattr(inference, "read_gpu_memory", lambda device: gpu_reading(9 << 30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (9 << 30, 32 << 30))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    install_ltx_worker(monkeypatch, InProcessWorker)
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    pixels = torch.zeros(1, 3, 121, 2, 2, dtype=torch.uint8)
    latent = torch.zeros(1, 128, 16, 1, 1, dtype=torch.bfloat16)

    encoder = runtime.load_encoder()
    assert torch.equal(encoder.send(pixels).tensors()[0], torch.full_like(latent, 0.5))
    assert runtime.load_encoder() is encoder
    runtime.unload_encoder()
    transformer = runtime.load_transformer()
    assert [(dict(record.inputs)["with_cache"], record.outcome) for record in memory_records("block sizing figure")] == [
        (9 << 30, 9 << 30)
    ]
    steps = []
    (denoised,) = transformer.denoise_chain([latent], [43], 104, steps.append)
    assert torch.equal(denoised, latent + 1)
    assert steps == [8]
    assert len(transformer.conditions) == 8
    assert transformer.blocks == inference.BlockLayout(40, 48)
    assert not [value for value in vars(transformer).values() if isinstance(value, torch.Tensor)]
    runtime.unload_transformer()
    decoder = runtime.load_decoder()
    reply, free = compose_pass._send_window_decode(decoder, latent, 43, 512, lambda _canvas: 123)
    assert torch.equal(reply.tensors()[0], torch.full((121, 3, 2, 2), 255, dtype=torch.uint8)) and free == 123
    runtime.unload_decoder()
    runtime.close()
    assert [record.outcome for record in memory_records("process RAM") if record.outcome.startswith("worker")] == [
        "worker after encoder load", "worker during encode",
        "worker before transformer", "worker before transformer unload",
    ]


class _LoadClock:
    """``time.monotonic`` of ``inference``, moved on by each model load by its own seconds."""

    def __init__(self, monkeypatch):
        self.now = 0.0
        monkeypatch.setattr(inference.time, "monotonic", lambda: self.now)

    def taking(self, seconds, result=None):
        def load(*_args, **_kwargs):
            self.now += seconds
            return result
        return load


def _load_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("[timing] LTX model load")]


def test_a_licensed_runtime_times_each_model_load_in_the_parent(monkeypatch, caplog):
    clock = _LoadClock(monkeypatch)
    seconds = {"load_encoder": 2.0, "prepare_transformer": 0.5, "load_transformer": 7.0, "load_decoder": 3.0}

    def request(op, params, tensors, advance=None):
        clock.now += seconds.get(op, 0.0)
        return ({"steps": 8, "resident": 40, "count": 48} if op == "load_transformer" else {}), []

    monkeypatch.setattr(inference, "read_gpu_memory", lambda device: gpu_reading(9 << 30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    monkeypatch.setattr(runtime, "request", request)
    with caplog.at_level("INFO", logger=inference.logger.name):
        runtime.load_encoder()
        runtime.prepare_transformer()
        runtime.load_transformer()
        runtime.load_decoder()
        runtime.load_decoder()
    assert _load_lines(caplog) == [
        "[timing] LTX model load: encoder 2.0s", "[timing] LTX model load: transformer file 0.5s",
        "[timing] LTX model load: transformer 7.0s", "[timing] LTX model load: decoder 3.0s",
    ]


def test_a_local_runtime_times_the_same_model_loads(monkeypatch, caplog):
    clock = _LoadClock(monkeypatch)
    monkeypatch.setattr(inference, "load_video_encoder", clock.taking(1.0, object()))
    monkeypatch.setattr(inference, "load_gpu_libraries_ahead", lambda device, dtype: None)
    monkeypatch.setattr(inference, "TransformerSource", clock.taking(0.5, object()))
    monkeypatch.setattr(inference, "LtxTransformer", clock.taking(6.0, object()))
    monkeypatch.setattr(inference, "load_video_decoder", clock.taking(2.0, object()))
    runtime = inference.ModelRuntime(LtxModelFiles.placeholder("distilled", fast=False), torch.device("cpu"), threading.Event())
    with caplog.at_level("INFO", logger=inference.logger.name):
        runtime.load_encoder()
        runtime.prepare_transformer()
        runtime.load_transformer()
        runtime.load_decoder()
    assert _load_lines(caplog) == [
        "[timing] LTX model load: encoder 1.0s", "[timing] LTX model load: transformer file 0.5s",
        "[timing] LTX model load: transformer 6.0s", "[timing] LTX model load: decoder 2.0s",
    ]


@pytest.mark.parametrize("models,protected,resuming,expected", [
    (frozenset({"ltx"}), True, False, True),
    (frozenset({"ltx"}), False, False, False),
    (frozenset({"ltx"}), True, True, False),
    (frozenset({"ltx", "basicvsrpp"}), True, False, False),
    (frozenset({"basicvsrpp"}), True, False, False),
])
def test_only_a_fresh_protected_ltx_only_job_starts_its_worker_with_the_job(models, protected, resuming, expected):
    assert inference.worker_starts_with_job(models, protected=protected, resuming=resuming) is expected


def test_a_runtime_started_ahead_loads_the_encoder_before_the_encode_pass_asks_for_it(monkeypatch):
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    requests, encoder_loaded = [], threading.Event()

    def request(op, params, tensors, advance=None):
        requests.append((op, threading.current_thread() is threading.main_thread()))
        if op == "load_encoder":
            encoder_loaded.set()
        return {}, []

    monkeypatch.setattr(runtime, "request", request)
    runtime.start_ahead()
    assert encoder_loaded.wait(5)
    runtime.prepare_transformer()
    assert isinstance(runtime.load_encoder(), inference.WorkerEncoder)
    assert requests == [("prepare_transformer", False), ("load_encoder", False)]


def test_a_failed_start_ahead_fails_the_pass_that_waits_for_it_and_closing_only_logs_it(monkeypatch, caplog):
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())

    def request(op, params, tensors, advance=None):
        raise RuntimeError("LTX worker could not start")

    monkeypatch.setattr(runtime, "request", request)
    runtime.start_ahead()
    with pytest.raises(RuntimeError, match="could not start"):
        runtime.load_encoder()
    with caplog.at_level(logging.DEBUG, logger=inference.logger.name):
        runtime.close()
    assert "could not start" in caplog.text


def test_a_finished_job_leaves_its_worker_running_for_the_next_jobs_runtime(monkeypatch):
    install_ltx_worker(monkeypatch, FakeLtxWorker)
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    runtime.load_encoder()

    worker = runtime.leave_worker()

    assert (worker.jobs_ended, worker.running()) == (1, True)
    next_job = threading.Event()
    next_runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), next_job)
    next_runtime.adopt_worker(worker)
    assert isinstance(next_runtime.load_encoder(), inference.WorkerEncoder)
    assert worker.requests == ["load_encoder", "load_encoder"], "the next job loads its models again, in the same worker"
    assert worker.cancel is next_job
    next_runtime.close()
    assert worker.stopped


def test_a_worker_that_cannot_end_its_job_is_stopped_instead_of_left(monkeypatch, caplog):
    started = []

    class Failing(FakeLtxWorker):
        def __init__(self, config, cancel):
            super().__init__(config, cancel)
            started.append(self)

        def end_job(self):
            raise RuntimeError("LTX inference worker stopped during end_job (signal 9).")

    install_ltx_worker(monkeypatch, Failing)
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    runtime.load_encoder()

    with caplog.at_level(logging.WARNING, logger=inference.logger.name):
        assert runtime.leave_worker() is None

    assert [worker.stopped for worker in started] == [True] and "could not be kept" in caplog.text


def test_a_worker_that_stopped_while_ending_its_job_is_not_left(monkeypatch):
    class StopsAtTheEnd(FakeLtxWorker):
        def end_job(self):
            self.died = True

    install_ltx_worker(monkeypatch, StopsAtTheEnd)
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    runtime.load_encoder()

    assert runtime.leave_worker() is None


def test_a_job_leaves_no_worker_when_it_started_none(monkeypatch):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    local = inference.ModelRuntime(LtxModelFiles.placeholder("distilled", fast=False), torch.device("cpu"), threading.Event())
    protected = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())

    assert local.leave_worker() is None
    assert protected.leave_worker() is None


def test_a_job_whose_worker_failed_to_start_ahead_leaves_none(monkeypatch):
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())

    def request(op, params, tensors, advance=None):
        raise RuntimeError("LTX worker could not start")

    monkeypatch.setattr(runtime, "request", request)
    runtime.start_ahead()

    assert runtime.leave_worker() is None


LICENSE_CHECK_REFUSAL = "LTX inference failed: the license check did not pass"
MODEL_READ_FAILED_AUTHENTICATION = (
    "LTX inference failed: decryption failed authentication — the model file may be corrupt or "
    "incompletely downloaded; download it again."
)


@pytest.mark.parametrize("error,restarts,expected", [
    (inference.BrokenResultError([0]), 0, True),
    (inference.BrokenResultError([0]), 1, False),
    (RuntimeError(LICENSE_CHECK_REFUSAL), 0, True),
    (RuntimeError(LICENSE_CHECK_REFUSAL), 1, False),
    (RuntimeError(MODEL_READ_FAILED_AUTHENTICATION), 0, True),
    (RuntimeError(MODEL_READ_FAILED_AUTHENTICATION), 1, False),
    (RuntimeError("LTX inference failed: could not read the model file"), 0, False),
    (RuntimeError("LTX could not verify the license on this computer."), 0, False),
    (RuntimeError("LTX inference worker stopped during load_transformer (signal 9)."), 0, False),
    (torch.OutOfMemoryError("CUDA out of memory"), 0, False),
    (inference.Cancelled(), 0, False),
])
def test_only_a_broken_result_failed_license_check_or_model_read_restarts_ltx_and_only_once(
    error, restarts, expected
):
    assert inference.restarts_after(error, restarts) is expected


def test_a_load_the_license_check_refuses_gets_one_fresh_worker_per_job(monkeypatch, caplog):
    clients = []

    class RefusingFirstWorker:
        def __init__(self, config, cancel):
            self.closed = False
            clients.append(self)

        def request(self, op, params, tensors, advance=None):
            if len(clients) == 1 or op == "load_decoder":
                raise RuntimeError(LICENSE_CHECK_REFUSAL)
            return ({"steps": 8, "resident": 40, "count": 48} if op == "load_transformer" else {}), []

        def close(self):
            self.closed = True

    class WorkerCancelled(Exception):
        pass

    install_ltx_worker(monkeypatch, RefusingFirstWorker, cancelled=WorkerCancelled)
    monkeypatch.setattr(inference, "read_gpu_memory", lambda device: gpu_reading(9 << 30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    with caplog.at_level("WARNING", logger=inference.logger.name):
        transformer = runtime.load_transformer()
    assert transformer.blocks == inference.BlockLayout(40, 48)
    assert [client.closed for client in clients] == [True, False]
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    runtime.unload_transformer()
    with pytest.raises(RuntimeError, match="license check did not pass"):
        runtime.load_decoder()
    assert len(clients) == 2


def test_runtime_construction_and_unused_close_do_not_start_worker(monkeypatch):
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    monkeypatch.setattr(runtime, "request", lambda *_args: pytest.fail("unused worker started"))
    runtime.close()
    assert runtime._client is None


@pytest.fixture
def allocator(monkeypatch):
    """PyTorch's peak allocation stats for a backend on the CPU (the worker runs on CUDA)."""
    stats = {"peak": 0, "allocated": 0}
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: stats.update(peak=stats["allocated"]))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: stats["peak"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: stats["allocated"])
    return stats


def test_ending_a_job_leaves_the_worker_backend_holding_what_a_new_one_holds(monkeypatch, allocator):
    class Source:
        closed = False

        def __init__(self, path):
            pass

        def close(self):
            Source.closed = True

    loads = []
    monkeypatch.setattr(inference, "load_video_encoder", lambda *_args: loads.append("encoder") or _Encoder())
    monkeypatch.setattr(inference, "load_video_decoder", lambda *_args: loads.append("decoder") or torch.nn.Linear(1, 1))
    monkeypatch.setattr(inference, "TransformerSource", Source)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(inference, "release_blas_workspaces", lambda: None)
    backend = _backend()
    allocator["allocated"] = 3 << 20
    for op in ("load_encoder", "prepare_transformer", "load_decoder"):
        backend.dispatch(op, {}, [], lambda _count: None)
    assert backend.dispatch("stats", {}, [], lambda _count: None) == ({"peak_vram_bytes": 3 << 20}, [])

    assert backend.dispatch("end_job", {}, [], lambda _count: None) == ({}, [])

    assert backend.dispatch("stats", {}, [], lambda _count: None) == ({"peak_vram_bytes": 0}, [])
    assert (backend.encoder, backend.transformer, backend.decoder) == (None, None, None)
    assert Source.closed, "the transformer file opened ahead stayed open"
    backend.dispatch("load_encoder", {}, [], lambda _count: None)
    assert loads == ["encoder", "decoder", "encoder"]
    backend.close()


def test_backend_rejects_inference_before_load_and_arbitrary_dispatch(allocator):
    backend = _backend()
    for op in ("encode", "denoise_chain", "decode"):
        with pytest.raises(RuntimeError, match="is not loaded"):
            backend.dispatch(op, {}, [], lambda _n: None)
    with pytest.raises(ValueError, match="unsupported"):
        backend.dispatch("state_dict", {}, [], lambda _n: None)
    backend.close()


def test_backend_module_unload_wipes_parameters(monkeypatch, allocator):
    backend = _backend()
    backend.encoder = torch.nn.Linear(2, 2)
    parameters = list(backend.encoder.parameters())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    backend.dispatch("unload_encoder", {}, [], lambda _n: None)
    assert backend.encoder is None
    assert all(torch.count_nonzero(parameter).item() == 0 for parameter in parameters)


@requires_nvidia
def test_the_worker_runs_on_the_card_of_this_process_named_by_its_uuid(monkeypatch):
    """The worker never gets ``CUDA_DEVICE_ORDER``, so a GPU number, or no choice at all, can mean another card
    there than here; the card's nvidia-smi UUID means the same card in both."""
    configs = []

    class Client:
        def __init__(self, config, cancel):
            configs.append(config)

        def request(self, op, params, tensors, advance=None):
            return {}, []

    install_ltx_worker(monkeypatch, Client)
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cuda:0"), threading.Event())
    runtime.request("load_encoder", {}, [])

    names = {gpu.uuid: gpu.name for gpu in nvidia_gpus.read_nvidia_gpus(timeout=5.0)}
    assert names[configs[0]["cuda_visible_devices"]] == torch.cuda.get_device_name(0)
    assert configs[0]["device"] == "cuda:0"


def test_runtime_reuses_transport_updates_cancel_and_translates_cancellation(monkeypatch):
    clients = []

    class WorkerCancelled(Exception):
        pass

    class Client:
        def __init__(self, config, cancel):
            self.config, self.cancel, self.closed = config, cancel, False
            clients.append(self)

        def request(self, op, params, tensors, advance=None):
            if self.cancel.is_set():
                raise WorkerCancelled()
            return {}, []

        def close(self):
            self.closed = True

    install_ltx_worker(monkeypatch, Client, WorkerCancelled)
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    runtime.request("load_encoder", {}, [])
    assert Path(clients[0].config["transformer"]).is_absolute()
    next_cancel = threading.Event()
    runtime.cancel = next_cancel
    runtime.request("load_decoder", {}, [])
    assert len(clients) == 1 and clients[0].cancel is next_cancel
    next_cancel.set()
    with pytest.raises(inference.Cancelled):
        runtime.request("load_transformer", {}, [])
    assert clients[0].closed and runtime._client is None


def test_runtime_reports_its_own_and_the_workers_peak_apart(monkeypatch):
    class Client:
        def __init__(self, config, cancel):
            pass

        def request(self, op, params, tensors, advance=None):
            return ({"peak_vram_bytes": 9 << 30} if op == "stats" else {}), []

    install_ltx_worker(monkeypatch, Client)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 2 << 30)
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    assert runtime.peak_vram_bytes() == (2 << 30, None)
    runtime.request("load_encoder", {}, [])
    assert runtime.peak_vram_bytes() == (2 << 30, 9 << 30)


def test_worker_peak_vram_counts_the_native_block_store(monkeypatch, allocator):
    backend = _backend()
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    class Transformer:
        def native_vram_bytes(self):
            return 13 << 30

        def denoise_chain(self, references, seeds, window_hop, advance, chain_starts=(0,)):
            allocator["peak"] = 5 << 30
            return references

        def close(self):
            pass

    backend.encoder = lambda pixels: allocator.update(peak=9 << 30) or torch.zeros(1, 128, 16, 16, 16)
    backend.dispatch("encode", {}, [torch.zeros(1, 3, 121, 512, 512, dtype=torch.uint8)], lambda _n: None)
    backend.transformer = Transformer()
    backend.dispatch("denoise_chain", {"seeds": [1], "window_hop": 88}, [torch.zeros(1)], lambda _n: None)
    backend.dispatch("unload_transformer", {}, [], lambda _n: None)

    stats, _ = backend.dispatch("stats", {}, [], lambda _n: None)
    assert stats["peak_vram_bytes"] == (5 << 30) + (13 << 30)


def test_worker_peak_vram_does_not_add_the_freed_load_probe_to_the_blocks(monkeypatch, allocator):
    """Loading probes how much VRAM it can allocate and frees it before the native store
    allocates the blocks, so the probe and the blocks never coexist."""
    gib = 1 << 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (20 * gib, 24 * gib))

    class Transformer:
        conditions = [None] * 8
        blocks = inference.BlockLayout(48, 48)

        def __init__(self, source, device, free_vram):
            allocator["peak"] = 15 * gib
            self.native = 12 * gib

        def native_vram_bytes(self):
            return self.native

    monkeypatch.setattr(inference, "TransformerSource", lambda path: path)
    monkeypatch.setattr(inference, "LtxTransformer", Transformer)
    backend = _backend()
    backend.dispatch("load_transformer", {"free_bytes": 20 * gib}, [], lambda _n: None)

    stats, _ = backend.dispatch("stats", {}, [], lambda _n: None)
    assert stats["peak_vram_bytes"] == 15 * gib


def _transformer_peaking_at(allocator, native_bytes: int, torch_peak: int):
    class Transformer:
        conditions = [None] * 8
        blocks = inference.BlockLayout(48, 48)

        def __init__(self, source, device, free_vram):
            pass

        def native_vram_bytes(self):
            return native_bytes

        def denoise_chain(self, references, seeds, window_hop, advance, chain_starts=(0,)):
            allocator["peak"] = torch_peak
            return references

        def close(self):
            pass

    return Transformer


@pytest.mark.parametrize(("torch_peak_gib", "outcome"), [(3, "within"), (5, "over")])
def test_the_worker_checks_its_denoise_peak_against_the_free_vram_its_blocks_were_sized_from(
    monkeypatch, allocator, memory_records, caplog, torch_peak_gib, outcome
):
    """With 10 GiB free at load, 6 GiB of blocks and the activations beside them must stay within it."""
    gib = 1 << 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (10 * gib, 24 * gib))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(inference, "TransformerSource", lambda path: path)
    monkeypatch.setattr(inference, "LtxTransformer", _transformer_peaking_at(allocator, 6 * gib, torch_peak_gib * gib))
    backend = _backend()
    backend.dispatch("load_transformer", {"free_bytes": 10 * gib}, [], lambda _n: None)
    backend.dispatch("denoise_chain", {"seeds": [1], "window_hop": 88}, [torch.zeros(1)], lambda _n: None)
    backend.dispatch("unload_transformer", {}, [], lambda _n: None)

    assert memory_records("denoise pass") == [
        MemoryRecord("check", "denoise pass", (("granted", 10 * gib), ("measured", (6 + torch_peak_gib) * gib)), outcome)
    ]
    warned = [entry for entry in caplog.records if entry.name == inference.logger.name and entry.levelno == logging.WARNING]
    assert bool(warned) is (outcome == "over")


def test_the_worker_checks_each_window_decode_against_its_budget(monkeypatch, allocator, memory_records):
    """The decoder's weights (1 GiB) are held before each decode; a budget covers what a decode adds."""
    gib = 1 << 30
    rises = iter((3 * gib, 5 * gib, 9 * gib // 2))

    def decoded(decoder, latent, seed, free_bytes, device, limit_cache):
        allocator["peak"] = allocator["allocated"] + next(rises)
        return torch.zeros(1)

    monkeypatch.setattr(inference, "decoded_frames", decoded)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    allocator["allocated"] = gib
    backend = _backend()
    backend.decoder = torch.nn.Linear(1, 1)
    for _window in range(3):
        backend.dispatch("decode", {"seed": 1, "free_bytes": 4 * gib}, [torch.zeros(1)], lambda _n: None)
    backend.dispatch("unload_decoder", {}, [], lambda _n: None)

    assert memory_records("compose pass") == [
        MemoryRecord("check", "compose pass", (("granted", 4 * gib), ("measured", 5 * gib), ("windows", "3")), "over in 2")
    ]


@pytest.mark.parametrize("torch_peak,torch_end,native_before,native_after,expected", [
    pytest.param(15994, 120, 0, 12831, 15994, id="load-probe-freed-before-the-blocks"),
    pytest.param(8000, 120, 0, 12831, 12951, id="load-blocks-outlast-a-smaller-probe"),
    pytest.param(5000, 300, 12831, 12831, 17831, id="denoise-beside-resident-blocks"),
    pytest.param(400, 0, 12831, 0, 13231, id="unload-frees-the-blocks"),
])
def test_operation_peak_counts_native_bytes_only_while_they_exist(torch_peak, torch_end, native_before, native_after, expected):
    assert inference.operation_peak_vram_bytes(torch_peak, torch_end, native_before, native_after) == expected


def test_windows_the_worker_denoised_into_non_finite_numbers_raise_with_their_places(monkeypatch, allocator):
    backend = _backend()

    class BrokenSecond(_Transformer):
        def denoise_chain(self, references, seeds, window_hop, advance, chain_starts=(0,)):
            return [torch.full_like(r, float("nan")) if i == 1 else r for i, r in enumerate(references)]

    class Worker(FakeLtxWorker):
        def request(self, op, params, tensors, advance=None):
            return backend.dispatch(op, params, tensors, advance or (lambda _n: None))

    monkeypatch.setattr(inference, "TransformerSource", lambda path: path)
    monkeypatch.setattr(inference, "LtxTransformer", BrokenSecond)
    monkeypatch.setattr(inference, "read_gpu_memory", lambda device: gpu_reading(9 << 30))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (9 << 30, 32 << 30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    install_ltx_worker(monkeypatch, Worker)
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    with pytest.raises(inference.BrokenResultError) as broken:
        runtime.load_transformer().denoise_chain([torch.zeros(1)] * 3, [1] * 3, 88, lambda _n: None)
    assert broken.value.positions == [1]


def test_worker_reports_denoise_progress_after_gpu_completion(monkeypatch, allocator):
    backend = _backend()
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append(("synchronize", device)))

    class Transformer:
        def native_vram_bytes(self):
            return 0

        def denoise_chain(self, references, seeds, window_hop, advance, chain_starts=(0,)):
            for count in (1, 2):
                events.append(("queued", count))
                advance(count)
            return references

    backend.transformer = Transformer()
    latent = torch.zeros(1)
    _, result = backend.dispatch(
        "denoise_chain", {"seeds": [1], "window_hop": 88}, [latent],
        lambda count: events.append(("progress", count)),
    )
    assert result == [latent]
    assert events == [
        ("queued", 1), ("synchronize", backend.device), ("progress", 1),
        ("queued", 2), ("synchronize", backend.device), ("progress", 2),
    ]


def test_worker_sizes_the_transformer_from_the_parents_device_wide_free_vram(monkeypatch, allocator):
    """On Windows the worker's CUDA view misses the parent's and other programs' VRAM."""
    gib = 1 << 30
    worker_view = {"free": 30 * gib}
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (worker_view["free"], 32 * gib))
    readers = []

    class Transformer:
        conditions = [None] * 8
        blocks = inference.BlockLayout(40, 48)

        def __init__(self, path, device, free_vram):
            readers.append(free_vram)

        def native_vram_bytes(self):
            return 0

    monkeypatch.setattr(inference, "TransformerSource", lambda path: path)
    monkeypatch.setattr(inference, "LtxTransformer", Transformer)
    backend = _backend()
    backend.dispatch("load_transformer", {"free_bytes": 14 * gib}, [], lambda _n: None)
    worker_view["free"] = 25 * gib
    assert readers[0](torch.device("cpu")).usable == 9 * gib


def test_local_transformer_reads_device_wide_free_vram(monkeypatch):
    """On Windows CUDA's free figure misses every other process's VRAM; NVML's covers the device."""
    received = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(gpu_memory, "is_nvidia_device", lambda device: True)
    monkeypatch.setattr(windows_gpu_memory, "nvml_free_bytes", lambda device: 5 << 30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (20 << 30, 32 << 30))
    monkeypatch.setattr(inference, "TransformerSource", lambda path: path)
    monkeypatch.setattr(inference, "LtxTransformer", lambda path, device, free_vram: received.append(free_vram))
    runtime = inference.ModelRuntime(LtxModelFiles.placeholder("distilled", fast=False), torch.device("cpu"), threading.Event())
    runtime.load_transformer()
    assert received[0](torch.device("cpu")).usable == 5 << 30


class _TwoProcessGpu:
    """Device-wide free VRAM as both processes read it: what other work leaves (``outside``) less
    the cache each process's allocator keeps after a decode, until that process empties it."""

    window_cache = 1 << 30

    def __init__(self):
        self.outside = 0
        self.cache = {"parent": 0, "worker": 0}
        self.caller = "parent"
        self.decoded_with = []

    def free_bytes(self, canvas):
        return self.outside - sum(self.cache.values())

    def empty_cache(self):
        self.cache[self.caller] = 0

    def decode(self, decoder, latent, free_bytes, generator, limit_cache):
        self.decoded_with.append(free_bytes)
        self.cache[self.caller] = self.window_cache
        return torch.zeros(1, 3, 2, 4, 4)


class _WorkerOnGpu:
    """``ModelRuntime`` running the worker's backend as the worker process of a ``_TwoProcessGpu``."""

    def __init__(self, gpu, backend):
        self._gpu, self._backend = gpu, backend

    def request(self, op, params, tensors, advance=None):
        self._gpu.caller = "worker"
        try:
            return self._backend.dispatch(op, params, tensors, lambda _n: None)
        finally:
            self._gpu.caller = "parent"

    def send(self, op, params, tensors):
        return AnsweredReply(self.request(op, params, tensors)[1])


def test_worker_decodes_pick_the_layouts_of_local_decodes_while_the_worker_keeps_a_roomy_cache(
        monkeypatch, allocator):
    """After a roomy decode the worker keeps its allocator cache; a later reading under
    ``GPU_WINDOWS_MIN_FREE`` has it released before reading again, as a local decode
    empties this process's cache. From that budget on every layout is the one of unlimited
    memory, so budgets are compared up to it."""
    gib = 1 << 30
    outside = [30 * gib, int(18.5 * gib), 10 * gib, 10 * gib, 30 * gib]
    latent = torch.zeros(1, 128, 16, 16, 16)

    worker_gpu = _TwoProcessGpu()
    monkeypatch.setattr(torch.cuda, "empty_cache", worker_gpu.empty_cache)
    monkeypatch.setattr(inference, "decode_latent", worker_gpu.decode)
    backend = _backend()
    backend.decoder = object()
    decoder = inference.WorkerDecoder(_WorkerOnGpu(worker_gpu, backend))
    worker_caches = []
    for free in outside:
        worker_gpu.outside = free
        reply, _ = compose_pass._send_window_decode(decoder, latent, 1, 512, worker_gpu.free_bytes)
        reply.tensors()
        worker_caches.append(worker_gpu.cache["worker"])

    local_gpu = _TwoProcessGpu()
    monkeypatch.setattr(torch.cuda, "empty_cache", local_gpu.empty_cache)
    monkeypatch.setattr(inference, "decode_latent", local_gpu.decode)
    for free in outside:
        local_gpu.outside = free
        compose_pass._decode_window(object(), latent, 1, 512, local_gpu.free_bytes, torch.device("cpu"))

    def up_to_roomy(budgets):
        return [min(free, GPU_WINDOWS_MIN_FREE.bytes) for free in budgets]

    assert worker_caches == [1 << 30, 1 << 30, 0, 0, 1 << 30]
    assert up_to_roomy(worker_gpu.decoded_with) == up_to_roomy(local_gpu.decoded_with)
    assert up_to_roomy(worker_gpu.decoded_with) == [18 * gib, 18 * gib, 10 * gib, 10 * gib, 18 * gib]


def test_worker_budget_leaves_the_parents_compose_cache_to_the_parent(monkeypatch, allocator):
    """The parent's compose frames run beside the worker's decode and reuse what its allocator
    keeps; a worker budget that counted those blocks as free took them from under the parent,
    which ran out of memory (RTX 2060 SUPER, 0.13.1)."""
    gib = 1 << 30
    gpu = _TwoProcessGpu()
    gpu.outside, gpu.cache["parent"] = 10 * gib, gib
    monkeypatch.setattr(torch.cuda, "empty_cache", gpu.empty_cache)
    monkeypatch.setattr(inference, "decode_latent", gpu.decode)
    backend = _backend()
    backend.decoder = object()
    decoder = inference.WorkerDecoder(_WorkerOnGpu(gpu, backend))
    reply, budget = compose_pass._send_window_decode(decoder, torch.zeros(1, 128, 16, 16, 16), 1, 512, gpu.free_bytes)
    reply.tensors()
    assert (budget, gpu.cache["parent"]) == (9 * gib, gib)


@pytest.mark.parametrize("reading, decoded_with", [(0, 1), (5 << 30, 5 << 30)])
def test_worker_decode_on_a_full_card_still_gets_a_budget(monkeypatch, allocator, memory_records, reading,
                                                          decoded_with):
    """A full card reads 0 free (#997): the worker still decodes the window, in its smallest tiles,
    and the logged decision keeps the reading."""
    gpu = _TwoProcessGpu()
    gpu.outside = reading
    monkeypatch.setattr(torch.cuda, "empty_cache", gpu.empty_cache)
    monkeypatch.setattr(inference, "decode_latent", gpu.decode)
    backend = _backend()
    backend.decoder = object()
    decoder = inference.WorkerDecoder(_WorkerOnGpu(gpu, backend))
    reply, _ = compose_pass._send_window_decode(decoder, torch.zeros(1, 128, 16, 16, 16), 1, 512, gpu.free_bytes)
    reply.tensors()
    assert gpu.decoded_with == [decoded_with]
    assert [record.outcome for record in memory_records("decode budget")] == [reading]


@requires_gpu
def test_worker_decode_returns_its_vram_before_the_parent_reads_the_next_budget(monkeypatch):
    """The parent sizes the next window's decode from device-wide free VRAM, which counts the
    worker's allocator cache."""
    device = torch.device("cuda")
    monkeypatch.setattr(
        inference, "decode_latent", lambda decoder, latent, free_bytes, generator, limit_cache: torch.rand(1, 3, 33, 512, 512, device=device)
    )
    backend = _backend("cuda")
    backend.decoder = object()
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved(device)
    _, (frames,) = backend.dispatch("decode", {"seed": 1, "free_bytes": 4 << 30}, [torch.zeros(1, 128, 5, 16, 16)], lambda _n: None)
    assert frames.device.type == "cpu" and frames.shape == (33, 3, 512, 512)
    assert torch.cuda.memory_reserved(device) == reserved


@requires_gpu
def test_parent_returns_its_cached_vram_before_the_worker_sizes_the_resident_blocks(monkeypatch, memory_records):
    """The worker cannot use the blocks this process's allocator keeps cached (an encode pass's
    window pixels), so they must not shrink the free VRAM the resident blocks are sized from. The card
    holds nothing but this process: the whole card's free VRAM is CUDA's."""
    device = torch.device("cuda")
    monkeypatch.setattr(windows_gpu_memory, "nvml_free_bytes", lambda device: torch.cuda.mem_get_info(device)[0])
    reserved_at_load = []

    class Client:
        def __init__(self, config, cancel):
            pass

        def request(self, op, params, tensors, advance=None):
            if op == "load_transformer":
                reserved_at_load.append(torch.cuda.memory_reserved(device))
                return {"steps": 4, "resident": 36, "count": 48}, []
            return {}, []

    install_ltx_worker(monkeypatch, Client)
    runtime = inference.ModelRuntime(_files(".enc"), device, threading.Event())
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved(device)
    window_pixels = torch.empty((3, 121, 512, 512), dtype=torch.uint8, device=device)
    del window_pixels
    runtime.load_transformer()
    assert reserved_at_load == [reserved]
    (figure,) = memory_records("block sizing figure")
    assert figure.outcome > dict(figure.inputs)["with_cache"]


def test_worker_opens_the_transformer_file_ahead_on_its_own_thread(monkeypatch, allocator):
    """``prepare_transformer`` runs while the encoder holds the GPU: the file is opened on another
    thread and the later load takes that source instead of opening the file again."""
    opened, loaded, released = [], [], []

    class Source:
        def __init__(self, path):
            opened.append((path, threading.current_thread() is not threading.main_thread()))

        def close(self):
            released.append(self)

    class Transformer:
        conditions = [None] * 4
        blocks = inference.BlockLayout(48, 48)

        def __init__(self, source, device, free_vram):
            loaded.append(source)

        def native_vram_bytes(self):
            return 0

        def close(self):
            pass

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (8 << 30, 32 << 30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(inference, "TransformerSource", Source)
    monkeypatch.setattr(inference, "LtxTransformer", Transformer)
    backend = _backend()
    backend.dispatch("prepare_transformer", {}, [], lambda _n: None)
    backend.dispatch("prepare_transformer", {}, [], lambda _n: None)
    backend.dispatch("load_transformer", {"free_bytes": 8 << 30}, [], lambda _n: None)
    backend.dispatch("prepare_transformer", {}, [], lambda _n: None)
    assert opened == [(Path("t.enc"), True)] and len(loaded) == 1 and isinstance(loaded[0], Source)
    backend.dispatch("unload_transformer", {}, [], lambda _n: None)
    backend.dispatch("prepare_transformer", {}, [], lambda _n: None)
    backend.close()
    assert len(opened) == 2 and len(released) == 1 and released[0] is not loaded[0]


def test_unused_transformer_file_opened_ahead_closes_with_the_worker_even_after_failing(monkeypatch, allocator):
    def failing(path):
        raise RuntimeError("synthetic license failure")

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (8 << 30, 32 << 30))
    monkeypatch.setattr(inference, "TransformerSource", failing)
    backend = _backend()
    backend.dispatch("prepare_transformer", {}, [], lambda _n: None)
    backend.close()
    backend = _backend()
    backend.dispatch("prepare_transformer", {}, [], lambda _n: None)
    with pytest.raises(RuntimeError, match="synthetic license failure"):
        backend.dispatch("load_transformer", {"free_bytes": 8 << 30}, [], lambda _n: None)
    backend.close()


def test_runtime_asks_the_worker_to_open_the_transformer_only_while_none_is_loaded(monkeypatch):
    requests = []
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    monkeypatch.setattr(inference, "read_gpu_memory", lambda device: gpu_reading(9 << 30))

    def request(op, params, tensors, advance=None):
        requests.append(op)
        return ({"steps": 4, "resident": 48, "count": 48} if op == "load_transformer" else {}), []

    monkeypatch.setattr(runtime, "request", request)
    runtime.prepare_transformer()
    runtime.load_transformer()
    runtime.prepare_transformer()
    assert requests == ["prepare_transformer", "load_transformer"]


def test_local_runtime_opens_the_transformer_file_ahead_once(monkeypatch):
    """Without a worker the runtime opens the file itself in ``prepare_transformer`` (the scan's
    thread); the load takes that source, and one never loaded is closed with the runtime."""
    opened, loaded, closed = [], [], []

    class Source:
        def __init__(self, path):
            opened.append(path)

        def close(self):
            closed.append(self)

    monkeypatch.setattr(inference, "TransformerSource", Source)
    monkeypatch.setattr(
        inference, "LtxTransformer",
        lambda source, device, free_vram: loaded.append(source) or SimpleNamespace(close=lambda: None),
    )
    files = LtxModelFiles.placeholder("distilled", fast=False)
    runtime = inference.ModelRuntime(files, torch.device("cpu"), threading.Event())
    runtime.prepare_transformer()
    runtime.prepare_transformer()
    runtime.load_transformer()
    runtime.prepare_transformer()
    assert len(opened) == 1 and len(loaded) == 1 and isinstance(loaded[0], Source)
    runtime.unload_transformer()
    runtime.prepare_transformer()
    runtime.close()
    assert len(opened) == 2 and len(closed) == 1 and closed[0] is not loaded[0]


def test_transformer_short_of_commit_after_encode_can_load_in_a_fresh_worker(monkeypatch):
    class TightCommit(FakeLtxWorker):
        def request(self, op, params, tensors, advance=None):
            if op == "load_transformer" and self.encoded:
                raise RuntimeError("LTX inference failed in the protected worker: NotEnoughRamError: LTX needs more free RAM")
            if op == "load_encoder":
                self.encoded = True
            return super().request(op, params, tensors, advance=advance)

    def serve(config, cancel):
        client = TightCommit(config, cancel)
        client.encoded = False
        return client

    install_ltx_worker(monkeypatch, serve, cancelled=InterruptedError)
    monkeypatch.setattr(inference, "read_gpu_memory", lambda device: gpu_reading(9 << 30))
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    runtime.load_encoder()
    runtime.unload_encoder()
    assert runtime.load_transformer().blocks == inference.BlockLayout(40, 48)
    runtime.close()


def test_decoder_load_oom_does_not_discard_a_kept_preview_transformer(monkeypatch):
    class NoDecoder(FakeLtxWorker):
        def request(self, op, params, tensors, advance=None):
            if op == "load_decoder":
                raise torch.OutOfMemoryError("decoder load failed")
            return super().request(op, params, tensors, advance=advance)

    install_ltx_worker(monkeypatch, NoDecoder, cancelled=InterruptedError)
    monkeypatch.setattr(inference, "read_gpu_memory", lambda device: gpu_reading(9 << 30))
    runtime = inference.ModelRuntime(_files(".enc"), torch.device("cpu"), threading.Event())
    try:
        kept = runtime.load_transformer()
        with pytest.raises(torch.OutOfMemoryError, match="decoder load failed"):
            runtime.load_decoder()
        assert runtime.load_transformer() is kept
    finally:
        runtime.close()
