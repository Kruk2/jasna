# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""LTX model ownership and the tensor-only protected inference boundary."""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import torch

from jasna._frozen import is_frozen
from jasna.accelerator import cuda_gpu_uuid, is_nvidia_device, load_gpu_libraries_ahead, release_blas_workspaces
from jasna.gpu_memory import (
    MIB, GpuReading, gpu_refused_allocation, log_memory_check, log_memory_decision, log_process_memory, read_gpu_memory,
    read_gpu_memory_beside, start_memory_log,
)
from jasna.ltx.host_tensors import zero_tensors
from jasna.ltx.model_files import LtxModelFiles, PlaceholderTensors
from jasna.ltx.sampler import LtxTransformer, TransformerSource
from jasna.memory_costs import GPU_WINDOWS_MIN_FREE
from jasna.models.ltx_vae import decode_latent, load_video_decoder, load_video_encoder
from jasna.pixels import to_uint8
from jasna.tensor_utils import half_dtype

logger = logging.getLogger(__name__)
T = TypeVar("T")

class Cancelled(Exception):
    """The job was cancelled during an LTX pass."""


class BrokenResultError(RuntimeError):
    """The transformer gave latents that are not finite numbers: ``positions`` are those windows' places in the
    denoise request."""

    def __init__(self, positions: Sequence[int]) -> None:
        super().__init__(
            "LTX produced a broken result. Resume the job to try again; if it keeps happening, post the log."
        )
        self.positions = list(positions)


def broken_positions(latents: Sequence[torch.Tensor]) -> list[int]:
    """The places of the latents that are not all finite (host tensors, so this waits for no GPU work)."""
    return [position for position, latent in enumerate(latents) if not torch.isfinite(latent).all()]


LICENSE_CHECK_FAILED = "the license check did not pass"
MODEL_READ_FAILED_AUTHENTICATION = "decryption failed authentication"


def model_read_failed_authentication(error: BaseException) -> bool:
    """Whether the worker read model bytes that failed authentication. A read can go wrong once
    and pass in a fresh worker that reads the file again."""
    return MODEL_READ_FAILED_AUTHENTICATION in str(error)


def restarts_after(error: BaseException, restarts: int) -> bool:
    """Whether a job's LTX gets a fresh worker and one more try after ``error``: only a broken
    result, a failed license check or a model load whose read failed authentication, and only
    once per job. Only model loads (``ModelRuntime._retried``) pass it other errors than a broken result."""
    return restarts == 0 and (
        isinstance(error, BrokenResultError)
        or LICENSE_CHECK_FAILED in str(error)
        or model_read_failed_authentication(error)
    )


def vae_pixels(pixels: torch.Tensor, device: torch.device) -> torch.Tensor:
    """uint8 pixels as the VAE encoder takes them: in [-1, 1], ``half_dtype(device)`` on ``device``."""
    return pixels.to(device).float().div_(127.5).sub_(1.0).to(half_dtype(device))


def _all_finite(tensor: torch.Tensor) -> bool:
    # aminmax propagates NaNs without allocating a mask the size of the decoded window.
    return all(map(math.isfinite, torch.stack(torch.aminmax(tensor)).tolist()))


def decoded_frames(
    decoder, latent: torch.Tensor, seed: int, free_bytes: int, device: torch.device, *, limit_cache: bool
) -> torch.Tensor:
    """One window's latent decoded within ``free_bytes`` with noise from ``seed``, as uint8 ``[F, 3, S, S]``
    on ``device``."""
    generator = torch.Generator(device=device).manual_seed(seed)
    latent = latent.to(device)
    video = decode_latent(decoder, latent, free_bytes, generator, limit_cache=limit_cache)
    if not _all_finite(video):
        if not _all_finite(latent):
            detail = "non-finite decoder input"
        elif any(not _all_finite(weight) for weight in decoder.state_dict().values() if weight.numel()):
            detail = "non-finite decoder weights"
        else:
            detail = "input and weights are finite"
        raise RuntimeError(
            f"LTX decoder produced non-finite pixels ({detail}). "
            "Start the same video again to continue from the saved work."
        )
    return to_uint8(((video + 1.0) / 2.0)[0].float()).permute(1, 0, 2, 3).contiguous()


def protected_bundle(files: LtxModelFiles) -> bool:
    sources = (files.transformer, files.vae, files.tuned_decoder, files.video_encoder)
    if all(isinstance(source, PlaceholderTensors) for source in sources):
        return False
    if any(isinstance(source, PlaceholderTensors) for source in sources):
        raise ValueError("LTX trial and licensed model files cannot be mixed")
    return is_frozen() or any(source.suffix == ".enc" for source in sources)


@dataclass(frozen=True)
class BlockLayout:
    resident: int
    count: int


class WorkerEncoder:
    def __init__(self, runtime: ModelRuntime) -> None:
        self._runtime = runtime

    def send(self, pixels: torch.Tensor) -> PendingReply:
        """Send one window's uint8 ``[1, 3, F, S, S]`` host pixels to the worker's encoder; its latent comes
        through the reply."""
        return self._runtime.send("encode", {}, [pixels])


class WorkerTransformer:
    def __init__(self, runtime: ModelRuntime, info: dict) -> None:
        self._runtime = runtime
        self.conditions = range(info["steps"])
        self.blocks = BlockLayout(info["resident"], info["count"])

    def denoise_chain(
        self,
        references: Sequence[torch.Tensor],
        seeds: Sequence[int],
        window_hop: int,
        advance: Callable[[int], None],
        chain_starts: Collection[int] = (0,),
    ) -> list[torch.Tensor]:
        """The windows as the worker saves them; broken ones raise ``BrokenResultError`` from the worker's check."""
        params, tensors = self._runtime.request(
            "denoise_chain",
            {"seeds": list(seeds), "window_hop": window_hop, "chain_starts": sorted(chain_starts)},
            list(references),
            advance,
        )
        if "broken" in params:
            raise BrokenResultError(params["broken"])
        return tensors


class WorkerDecoder:
    def __init__(self, runtime: ModelRuntime) -> None:
        self._runtime = runtime
        self._worker_keeps_cache = False

    def send_window(self, latent: torch.Tensor, seed: int, free_bytes: int) -> PendingReply:
        """Send one window to the worker's decoder; its uint8 ``[F, 3, S, S]`` frames come through the reply.
        After a decode with a budget of ``GPU_WINDOWS_MIN_FREE`` the worker keeps its allocator's cache."""
        self._worker_keeps_cache = free_bytes >= GPU_WINDOWS_MIN_FREE.bytes
        # a full card reads 0 free: the window still decodes, in the smallest tiles
        return self._runtime.send("decode", {"seed": seed, "free_bytes": max(1, free_bytes)}, [latent])

    def release_cache(self) -> None:
        """Have the worker hand the cache a roomy decode left back to the driver, so the next
        budget reading counts it as free (device-wide free VRAM counts it as used)."""
        if self._worker_keeps_cache:
            self._runtime.request("empty_cache", {}, [])
            self._worker_keeps_cache = False


class PendingReply:
    """A request the worker answers in request order (``answered`` once its result header is in, ``tensors`` once
    its tensors are too); a cancelled job raises ``Cancelled`` from either."""

    def __init__(self, runtime: ModelRuntime, reply) -> None:
        self._runtime = runtime
        self._reply = reply

    def answered(self) -> None:
        self._runtime._cancellable(self._reply.answered)

    def tensors(self) -> list[torch.Tensor]:
        return self._runtime._cancellable(self._reply.result)[1]


def worker_starts_with_job(models: frozenset[str], *, protected: bool, resuming: bool) -> bool:
    """Whether a job starts its LTX worker (license grant, transformer file, encoder) when the job
    starts, beside its setup and scan, instead of at the scan: only for protected
    weights (trial and plaintext run in this process), only when LTX is the job's only model
    (BasicVSR++ ranges run first, and the worker would hold GPU memory beside them), and not
    when resuming (saved work may need no encoder)."""
    return protected and models == {"ltx"} and not resuming


class ModelRuntime:
    """One lazy worker reused across LTX passes; plaintext development and trial stay local.
    A job owns one runtime; its worker may outlive it for the session's next job
    (``leave_worker``, ``adopt_worker``)."""

    def __init__(self, files: LtxModelFiles, device: torch.device, cancel: threading.Event) -> None:
        self.files = files
        self.device = device
        self.cancel = cancel
        self.protected = protected_bundle(files)
        self._client = None
        self._encoder = None
        self._transformer = None
        self._transformer_opening = False
        self._decoder = None
        self._transformer_source: TransformerSource | None = None
        self._ahead: Future[None] | None = None
        self._restarts = 0
        self._low_memory = False
        self._encoded = False

    def restart_after(self, error: BaseException, *, denoising: bool) -> bool:
        """Whether ``error`` gets the job's one restart (``restarts_after``); if so the worker and
        its models are stopped here, so the next load starts a fresh one."""
        if self._restarts or self.cancel.is_set():
            return False
        if denoising and gpu_refused_allocation(error):
            self._low_memory = True
            logger.warning("LTX ran out of GPU memory during denoise. Retrying once with one window at a time.")
        elif self._encoded and self.protected and "NotEnoughRamError:" in str(error):
            # A resumed job skips the encoder. Reclaim its process and compiled graphs first (#989).
            logger.warning("LTX ran short of RAM after encoding. Retrying the load in a fresh process.")
        elif restarts_after(error, self._restarts):
            logger.warning("LTX hit an error, restarting it once")
        else:
            return False
        self._restarts += 1
        self._stop()
        return True

    def _retried(self, load: Callable[[], T]) -> T:
        while True:
            try:
                return load()
            except Exception as error:
                if not self.restart_after(error, denoising=False):
                    raise

    @contextmanager
    def _timed_load(self, model: str) -> Iterator[None]:
        """Logs the wall seconds of one model load (with a worker: its request, which also starts
        the worker and checks the license when they come first)."""
        started = time.monotonic()
        if is_frozen():
            from jasna.protection.protected_tensors import verify_model_runtime

            verify_model_runtime(self.files, self.protected)
        yield
        logger.debug("[timing] LTX model load: %s %.1fs", model, time.monotonic() - started)

    def start_ahead(self) -> None:
        """Start the worker on a thread of its own: it takes its license grant, opens the
        transformer file and loads the encoder while this process does other work. Every later
        call waits for that start, and its failure raises there."""
        starting = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LtxWorkerStart")
        self._ahead = starting.submit(self._load_ahead)
        starting.shutdown(wait=False)

    def _load_ahead(self) -> None:
        self._retried(self._prepare_transformer)
        self._retried(self._load_encoder)

    def _wait_ahead(self) -> None:
        if self._ahead is not None:
            self._ahead.result()

    def request(self, op: str, params: dict, tensors: list[torch.Tensor], advance=None):
        client = self._worker_client()
        return self._cancellable(lambda: client.request(op, params, tensors, advance=advance))

    def send(self, op: str, params: dict, tensors: list[torch.Tensor]) -> PendingReply:
        """Send a request without waiting for its reply, so the next one can go out while this one's result still
        crosses the pipe."""
        client = self._worker_client()
        return PendingReply(self, self._cancellable(lambda: client.send(op, params, tensors)))

    def _worker_client(self):
        if self._client is None:
            from jasna.license_api import require_protection

            require_protection()
            from jasna.protection.ltx_worker import WorkerClient

            device, cuda_visible_devices = worker_gpu(self.device)
            self._client = WorkerClient(
                {"transformer": str(self.files.transformer.resolve()), "vae": str(self.files.vae.resolve()),
                 "tuned_decoder": str(self.files.tuned_decoder.resolve()),
                 "encoder": str(self.files.video_encoder.resolve()), "device": device,
                 "cuda_visible_devices": cuda_visible_devices}, self.cancel
            )
        self._client.cancel = self.cancel
        return self._client

    def adopt_worker(self, worker) -> None:
        """Use the idle worker the session's previous job left (``leave_worker``) instead of
        starting one."""
        worker.cancel = self.cancel
        self._client = worker
        logger.info("[timing] LTX worker: kept from the previous video")

    def _cancellable(self, call: Callable):
        from jasna.protection.ltx_worker import WorkerCancelled

        try:
            return call()
        except WorkerCancelled:
            self._stop()
            raise Cancelled() from None

    def load_encoder(self):
        self._wait_ahead()
        return self._retried(self._load_encoder)

    def _load_encoder(self):
        if self._encoder is None:
            with self._timed_load("encoder"):
                if self.protected:
                    self.request("load_encoder", {}, [])
                    self._encoder = WorkerEncoder(self)
                else:
                    self._encoder = load_video_encoder(self.files.vae, self.device, self.files.encoder)
        return self._encoder

    def unload_encoder(self) -> None:
        if self._encoder is not None:
            self._encoder = None
            if self.protected:
                self.request("unload_encoder", {}, [])
                self._encoded = True
            else:
                torch.cuda.empty_cache()

    def prepare_transformer(self) -> None:
        """Open the transformer file and read its host-side part (in the worker when protected) while
        the GPU is still busy (scan, encode); nothing of the transformer reaches the GPU before
        ``load_transformer``. Locally it also loads the GPU libraries the later passes call first."""
        self._wait_ahead()
        self._retried(self._prepare_transformer)

    def _prepare_transformer(self) -> None:
        if self._transformer is not None:
            return
        if self.protected:
            if not self._transformer_opening:
                with self._timed_load("transformer file"):
                    self.request("prepare_transformer", {}, [])
                self._transformer_opening = True
        elif self._transformer_source is None:
            with self._timed_load("transformer file"):
                load_gpu_libraries_ahead(self.device, torch.bfloat16)
                self._transformer_source = TransformerSource(self.files.transformer)

    def load_transformer(self):
        self._wait_ahead()
        return self._retried(self._load_transformer)

    def _load_transformer(self):
        if self._transformer is None:
            with self._timed_load("transformer"):
                log_process_memory("app before transformer")
                options = {"low_memory": True} if self._low_memory else {}
                if self.protected:
                    info, _ = self.request("load_transformer", {"free_bytes": self._free_bytes_for_worker(), **options}, [])
                    logger.info("LTX blocks: %d of %d on the GPU, the rest stream from RAM", info["resident"], info["count"])
                    self._transformer = WorkerTransformer(self, info)
                    self._transformer_opening = False
                else:
                    source, self._transformer_source = self._transformer_source, None
                    self._transformer = LtxTransformer(source or TransformerSource(self.files.transformer),
                                                       self.device, read_gpu_memory, **options)
        return self._transformer

    def _free_bytes_for_worker(self) -> int:
        """Device-wide free VRAM once this process's allocator has handed back its cached blocks
        (an encode pass's window pixels): only this process could reuse them, not the worker."""
        with_cache = read_gpu_memory(self.device).usable
        torch.cuda.empty_cache()
        reading = read_gpu_memory(self.device)
        log_memory_decision("block sizing figure", reading.usable, with_cache=with_cache, **reading.figures())
        return reading.usable

    def unload_transformer(self) -> None:
        if self._transformer is not None:
            model, self._transformer = self._transformer, None
            if self.protected:
                self.request("unload_transformer", {}, [])
            else:
                model.close()
                del model
                torch.cuda.empty_cache()

    def load_decoder(self):
        self._wait_ahead()
        return self._retried(self._load_decoder)

    def _load_decoder(self):
        if self._decoder is None:
            with self._timed_load("decoder"):
                if self.protected:
                    self.request("load_decoder", {}, [])
                    self._decoder = WorkerDecoder(self)
                else:
                    self._decoder = load_video_decoder(self.files.vae, self.files.tuned_decoder, self.device)
        return self._decoder

    def unload_decoder(self) -> None:
        if self._decoder is not None:
            self._decoder = None
            if self.protected:
                self.request("unload_decoder", {}, [])
            else:
                torch.cuda.empty_cache()

    def readable_saves(self, windows: list[torch.Tensor]) -> list[bool]:
        """Which denoised windows an earlier run saved this runtime can still decode. The worker answers for the
        windows it saves; local models read plain latents."""
        if not self.protected:
            return [window.dtype == torch.bfloat16 for window in windows]
        self._wait_ahead()
        params, _ = self._retried(lambda: self.request("saved_windows", {}, windows))
        return params["readable"]

    def close(self) -> None:
        """Waits for a start begun by ``start_ahead`` first; its failure is only logged, since
        nothing needs that worker any more."""
        ahead, self._ahead = self._ahead, None
        if ahead is not None and (error := ahead.exception()) is not None:
            logger.debug("LTX worker started ahead of a job that ended first failed: %r", error)
        self._stop()

    def leave_worker(self):
        """``close`` for a job that finished while the session's next one wants the worker: it
        stays running with no model, no transformer file and its license check ended, so that
        job's first load takes a check of its own. Returns it, or None when none stays (local
        models, none started, or it could not end the job and was stopped)."""
        if not self.protected or (self._ahead is not None and self._ahead.exception() is not None):
            self.close()
            return None
        self._ahead = None
        client = self._release_client()
        if client is None:
            return None
        try:
            client.end_job()
        except Exception as error:
            logger.warning("LTX worker could not be kept for the next video, stopping it: %s", error)
            client.close()
            return None
        if not client.running():
            client.close()
            return None
        return client

    def _release_client(self):
        self._encoder = self._transformer = self._decoder = None
        self._transformer_opening = False
        client, self._client = self._client, None
        return client

    def _stop(self) -> None:
        if self.protected:
            client = self._release_client()
            if client is not None:
                client.close()
        else:
            self.unload_encoder()
            self.unload_transformer()
            self.unload_decoder()
            if self._transformer_source is not None:
                self._transformer_source.close()
                self._transformer_source = None

    def peak_vram_bytes(self) -> tuple[int, int | None]:
        """This process's peak and the worker's (``None`` without one). They are kept apart:
        the two peaks need not happen at the same time, so their sum overstates the use."""
        parent_peak = torch.cuda.max_memory_allocated(self.device)
        if self.protected and self._client is not None:
            stats, _ = self.request("stats", {}, [])
            return parent_peak, stats["peak_vram_bytes"]
        return parent_peak, None


def worker_gpu(device: torch.device) -> tuple[str, str | None]:
    """The worker's device and ``CUDA_VISIBLE_DEVICES``, so it runs on this process's ``device``. The worker gets
    no ``CUDA_DEVICE_ORDER``, so an NVIDIA worker sees only this card, named by its UUID; an AMD worker keeps the
    app's own selection, as ``HIP_VISIBLE_DEVICES`` does."""
    if not is_nvidia_device(device):
        return str(device), os.environ.get("CUDA_VISIBLE_DEVICES")
    return "cuda:0", cuda_gpu_uuid(device)


def free_vram_beside_parent(device: torch.device, parent_free_bytes: int) -> Callable[[torch.device], GpuReading]:
    """Device-wide free VRAM inside the worker, from the parent's device-wide figure taken just
    before loading: on Windows the worker's CUDA view misses every other process's memory (the
    parent's included), so that gap is subtracted from it from then on. On Windows AMD the worker's
    own Windows budget caps it too (``gpu_memory.read_gpu_memory_beside``)."""
    hidden = max(0, torch.cuda.mem_get_info(device)[0] - parent_free_bytes)
    return lambda current: read_gpu_memory_beside(current, hidden)


def operation_peak_vram_bytes(torch_peak: int, torch_end: int, native_before: int, native_after: int) -> int:
    """One operation's peak: PyTorch's allocator plus the transformer blocks the native store
    holds outside it. PyTorch's peak only coexists with the native bytes there at the start:
    loading probes VRAM and frees it before the store allocates the blocks."""
    return max(torch_peak + native_before, torch_end + native_after)


class PassMemory:
    """What the worker's passes used against what they were granted, checked when a pass's model unloads: the
    denoise peak against the free VRAM its blocks were sized from, and each window decode's rise above what the
    worker held before it against that window's budget."""

    def __init__(self) -> None:
        self._denoise_granted: int | None = None
        self._denoise_peak = 0
        self._decodes: list[tuple[int, int]] = []

    def ran(self, op: str, params: dict, peak: int, rise: int) -> None:
        if op == "load_transformer":
            self._denoise_granted, self._denoise_peak = params["free_bytes"], 0
        elif op == "denoise_chain":
            self._denoise_peak = max(self._denoise_peak, peak)
        elif op == "decode":
            self._decodes.append((params["free_bytes"], rise))
        elif op == "unload_transformer" and self._denoise_granted is not None and self._denoise_peak:
            self._check_denoise(self._denoise_granted, self._denoise_peak)
            self._denoise_granted = None
        elif op == "unload_decoder" and self._decodes:
            self._check_decodes(self._decodes)
            self._decodes = []

    @staticmethod
    def _check_denoise(granted: int, measured: int) -> None:
        log_memory_check("denoise pass", "within" if measured <= granted else "over", granted=granted, measured=measured)
        if measured > granted:
            logger.warning("LTX needed %d MiB of GPU memory to denoise, more than the %d MiB free when it planned it; "
                           "on Windows that runs slower. Closing other programs that use the GPU helps",
                           measured // MIB, granted // MIB)

    @staticmethod
    def _check_decodes(decodes: list[tuple[int, int]]) -> None:
        granted, measured = max(decodes, key=lambda decode: decode[1] - decode[0])
        over = sum(rise > budget for budget, rise in decodes)
        log_memory_check("compose pass", f"over in {over}" if over else "within", granted=granted, measured=measured,
                         windows=str(len(decodes)))
        if over:
            logger.warning("LTX needed up to %d MiB of GPU memory to decode a window, more than its %d MiB budget, in "
                           "%d of %d windows; on Windows that runs slower", measured // MIB, granted // MIB, over,
                           len(decodes))


class WorkerBackend:
    """Only the authenticated child owns models; dispatch exposes whole inference operations."""

    def __init__(self, config: dict) -> None:
        self.device = torch.device(config["device"])
        self.files = LtxModelFiles(*(Path(config[key]) for key in ("transformer", "vae", "tuned_decoder")),
                                   None if config["encoder"] == config["vae"] else Path(config["encoder"]))
        self.encoder = None
        self.transformer = None
        self.decoder = None
        self.peak_vram_bytes = 0
        self._passes = PassMemory()
        self._preparer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LtxTransformerSource")
        self._prepared: Future[TransformerSource] | None = None

    def _unload_module(self, name: str) -> None:
        model = getattr(self, name)
        if model is not None:
            setattr(self, name, None)
            zero_tensors(model.state_dict().values())
            del model
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def dispatch(self, op: str, params: dict, tensors: list[torch.Tensor], advance: Callable[[int], None]):
        if op == "stats":
            return {"peak_vram_bytes": self.peak_vram_bytes}, []
        if op == "end_job":
            self._end_job()
            return {}, []
        allocated_before = 0
        if torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats(self.device)
            allocated_before = torch.cuda.memory_allocated(self.device)
        native_before = self._native_vram_bytes()
        result = self._run(op, params, tensors, advance)
        if torch.cuda.is_initialized():
            torch_peak = torch.cuda.max_memory_allocated(self.device)
            peak = operation_peak_vram_bytes(
                torch_peak, torch.cuda.memory_allocated(self.device), native_before, self._native_vram_bytes()
            )
            self.peak_vram_bytes = max(self.peak_vram_bytes, peak)
            self._passes.ran(op, params, peak, torch_peak - allocated_before)
        return result

    def _native_vram_bytes(self) -> int:
        return self.transformer.native_vram_bytes() if self.transformer is not None else 0

    def _run(self, op: str, params: dict, tensors: list[torch.Tensor], advance: Callable[[int], None]):
        if op == "load_encoder":
            if self.encoder is None:
                self.encoder = load_video_encoder(self.files.vae, self.device, self.files.encoder)
                log_process_memory("worker after encoder load")
        elif op == "unload_encoder":
            self._unload_module("encoder")
        elif op == "encode":
            if self.encoder is None:
                raise RuntimeError("LTX encoder is not loaded")
            latent = self.encoder(vae_pixels(tensors[0], self.device)).to("cpu").contiguous()
            log_process_memory("worker during encode")
            return {}, [latent]
        elif op == "prepare_transformer":
            if self.transformer is None and self._prepared is None:
                self._prepared = self._preparer.submit(TransformerSource, self.files.transformer)
        elif op == "load_transformer":
            if self.transformer is None:
                log_process_memory("worker before transformer")
                free_vram = free_vram_beside_parent(self.device, params["free_bytes"])
                options = {"low_memory": True} if params.get("low_memory") else {}
                self.transformer = LtxTransformer(self._transformer_source(), self.device, free_vram, **options)
            return {"steps": len(self.transformer.conditions), "resident": self.transformer.blocks.resident,
                    "count": self.transformer.blocks.count}, []
        elif op == "unload_transformer":
            if self.transformer is not None:
                log_process_memory("worker before transformer unload")
                self.transformer.close()
                self.transformer = None
                torch.cuda.empty_cache()
        elif op == "denoise_chain":
            if self.transformer is None:
                raise RuntimeError("LTX transformer is not loaded")

            def completed(count: int) -> None:
                # The parent times progress on its CPU clock, outside this GPU process.
                torch.cuda.synchronize(self.device)
                advance(count)

            latents = self.transformer.denoise_chain(
                tensors, params["seeds"], params["window_hop"], completed, params.get("chain_starts", (0,))
            )
            broken = broken_positions(latents)
            return ({"broken": broken}, []) if broken else ({}, latents)
        elif op == "load_decoder":
            if self.decoder is None:
                self.decoder = load_video_decoder(self.files.vae, self.files.tuned_decoder, self.device)
        elif op == "unload_decoder":
            self._unload_module("decoder")
        elif op == "decode":
            if self.decoder is None:
                raise RuntimeError("LTX decoder is not loaded")
            frames = decoded_frames(self.decoder, tensors[0], params["seed"], params["free_bytes"], self.device,
                                    limit_cache=True).to("cpu")
            if params["free_bytes"] < GPU_WINDOWS_MIN_FREE.bytes:
                # the parent's next budget reading counts this cache as used
                torch.cuda.empty_cache()
            return {}, [frames]
        elif op == "empty_cache":
            torch.cuda.empty_cache()
        else:
            raise ValueError("unsupported LTX inference operation")
        return {}, []

    def _transformer_source(self) -> TransformerSource:
        """The file opened ahead by ``prepare_transformer``, else opened now."""
        prepared, self._prepared = self._prepared, None
        return prepared.result() if prepared is not None else TransformerSource(self.files.transformer)

    def _drop_prepared(self) -> None:
        prepared, self._prepared = self._prepared, None
        if prepared is None:
            return
        try:
            source = prepared.result()
        except Exception as error:
            logger.debug("LTX transformer file opened ahead was never used; opening it had failed: %r", error)
            return
        source.close()

    def _unload_models(self) -> None:
        self._drop_prepared()
        self._unload_module("encoder")
        if self.transformer is not None:
            self.transformer.close()
            self.transformer = None
        self._unload_module("decoder")

    def _end_job(self) -> None:
        """Between two jobs the worker holds what a new one holds: no model, no transformer file,
        no cached or BLAS workspace VRAM, and its peak starts over."""
        self._unload_models()
        torch.cuda.empty_cache()
        release_blas_workspaces()
        self.peak_vram_bytes = 0
        self._passes = PassMemory()
        start_memory_log()
        log_process_memory("worker at job end")

    def close(self) -> None:
        self._unload_models()
        self._preparer.shutdown()
