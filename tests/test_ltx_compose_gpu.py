# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The LTX compose pass on the GPU: the colour-match histogram median against torch.quantile, the
frame loop's streams and the compose kernels against the Torch path."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from conftest import requires_gpu
from factories import NullProgressBar, track_plan
from jasna.ltx.compose import masked_median
from jasna.ltx.resume_files import LatentStore
from jasna.media.cuda_kernel import has_precompiled_kernels
from jasna.memory_costs import GPU_WINDOWS_MIN_FREE

pytestmark = requires_gpu


def _latents(directory, count: int):
    """A segment's latent store holding ``count`` small window latents."""
    from jasna.ltx.resume_files import LatentStore

    store = LatentStore(directory, "denoised")
    for index in range(count):
        store.put(index, torch.zeros(1))
    return store


def test_masked_median_equals_quantile_without_a_host_sync():
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    for spread in (0, 1, 7, 255):
        for density in (0.0, 1e-5, 0.3, 1.0):
            difference = torch.randint(-spread, spread + 1, (3, 300, 500), generator=generator, device=device).float()
            mask = torch.rand(300, 500, generator=generator, device=device) < density
            torch.cuda.set_sync_debug_mode("error")
            try:
                median = masked_median(difference, mask)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            if mask.any():
                expected = torch.quantile(difference[:, mask], 0.5, dim=1)
            else:
                expected = torch.zeros(3, device=device)
            assert torch.equal(median, expected)


def test_compose_span_reads_and_decodes_on_threads_of_their_own_below_the_frame_loop_priority(monkeypatch, tmp_path):
    import threading

    from jasna.ltx import compose_pass
    from jasna.ltx import spans as ltx_spans
    from jasna.ltx.camera import CropFrame
    from jasna.ltx.windows import Window

    device = torch.device("cuda:0")
    crop = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))
    plan = track_plan([Window(0, 0, 0, 6, (crop,) * 6)])
    reads, decodes, writes = [], [], []

    def decode(decoder, latent, seed, canvas, budget, device):
        decodes.append((threading.current_thread() is threading.main_thread(), torch.cuda.current_stream().priority))
        return torch.zeros(6, 3, 4, 4, dtype=torch.uint8, device=device)

    class Writer:
        def write(self, frame, pts):
            writes.append(torch.cuda.current_stream().priority)

        def finish(self):
            pass

        def close(self):
            pass

    def frames():
        reads.append(threading.current_thread() is threading.main_thread())
        yield torch.zeros(6, 3, 4, 4, dtype=torch.uint8, device=device), list(range(6))

    monkeypatch.setattr(compose_pass, "_decode_window", decode)
    monkeypatch.setattr(compose_pass, "composite_frame", lambda source, candidates, *, feather, projector: source)
    span = ltx_spans.LtxSpan(frames, (ltx_spans.LtxSegment(*ltx_spans.WHOLE_VIDEO_PTS, 0),), Writer)
    compose_pass.compose_span(
        span, [[plan]], None, [_latents(tmp_path, 1)], [LatentStore(tmp_path, "reference")], frame_h=64,
        budget=lambda canvas: 0, device=device, bar=NullProgressBar(), cancel=threading.Event(), super_res=None,
        projector=None,
        decode_stream=torch.cuda.Stream(device), frame_stream=torch.cuda.Stream(device, priority=-1),
    )
    assert reads == [False]
    assert decodes == [(False, 0)]
    assert len(writes) == 6 and all(priority < 0 for priority in writes)


def test_decoded_windows_stay_on_the_gpu_from_a_roomy_decode_budget_on(monkeypatch):
    from jasna.ltx import compose_pass, inference

    device = torch.device("cuda")
    monkeypatch.setattr(
        inference, "decode_latent", lambda decoder, latent, free_bytes, generator, limit_cache: torch.zeros(1, 3, 6, 4, 4, device=device)
    )

    def decoded(free_bytes):
        return compose_pass._decode_window(None, torch.zeros(1, 128, 1, 1, 1), 0, 512, lambda canvas: free_bytes, device)

    assert decoded(GPU_WINDOWS_MIN_FREE.bytes).is_cuda
    assert decoded(GPU_WINDOWS_MIN_FREE.bytes - 1).is_cpu


@pytest.mark.parametrize("roomy", [False, True], ids=["host-memory windows", "gpu windows"])
def test_frames_take_decoded_windows_without_waiting_for_the_gpu(monkeypatch, tmp_path, roomy):
    from jasna.ltx import compose_pass, inference
    from jasna.ltx.camera import CropFrame
    from jasna.ltx.windows import Window

    device = torch.device("cuda")
    monkeypatch.setattr(
        inference, "decode_latent", lambda decoder, latent, free_bytes, generator, limit_cache: torch.zeros(1, 3, 6, 4, 4, device=device)
    )
    budget = GPU_WINDOWS_MIN_FREE.bytes if roomy else 1
    crop = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))
    plan = track_plan([Window(0, 0, 0, 6, (crop,) * 6)])
    canvases = []

    def composite(source, candidates, *, feather, projector):
        canvases.extend(candidate.canvas.device.type for candidate in candidates)
        return source

    monkeypatch.setattr(compose_pass, "composite_frame", composite)
    decodes = ThreadPoolExecutor(max_workers=1)
    try:
        composer = compose_pass._SegmentComposer(
            [plan], None, _latents(tmp_path, 1), LatentStore(tmp_path, "reference"), seed=0, feather=1,
            budget=lambda canvas: budget, device=device, bar=NullProgressBar(), decodes=decodes, receives=decodes, latent_reads=decodes,
            stream=torch.cuda.Stream(device), super_res=None, projector=None,
        )
        composer.frame(torch.zeros(3, 4, 4, dtype=torch.uint8, device=device))
        torch.cuda.set_sync_debug_mode("error")
        try:
            for _ in range(5):
                composer.frame(torch.zeros(3, 4, 4, dtype=torch.uint8, device=device))
        finally:
            torch.cuda.set_sync_debug_mode("default")
    finally:
        decodes.shutdown()
    assert canvases == ["cuda"] * 6


@pytest.mark.parametrize(("held", "windows_read"), [("cpu", 3), ("cuda", 6)], ids=["host-memory windows", "gpu windows"])
def test_composer_decodes_further_ahead_once_windows_wait_on_the_gpu(monkeypatch, tmp_path, held, windows_read):
    from concurrent.futures import Future

    from jasna.ltx import compose_pass
    from jasna.ltx.camera import CropFrame
    from jasna.ltx.plan import TrackPlan
    from jasna.ltx.windows import Window

    device = torch.device("cuda")
    monkeypatch.setattr(compose_pass, "DECODE_AHEAD", 2)
    monkeypatch.setattr(compose_pass, "GPU_DECODE_AHEAD", 5)
    monkeypatch.setattr(
        compose_pass, "_decode_window",
        lambda decoder, latent, seed, canvas, budget, device: torch.zeros(13, 3, 4, 4, dtype=torch.uint8, device=held),
    )
    monkeypatch.setattr(compose_pass, "composite_frame", lambda source, candidates, *, feather, projector: source)
    crop = CropFrame((0, 0, 4, 4), (4, 4), (0, 0, 0, 0))
    plans = [
        TrackPlan(index, 0, ((),) * 103, (1.0,) * 103, (Window(index, index, start, 13, (crop,) * 13),), 10, "ltx")
        for index, start in enumerate(range(0, 100, 10))
    ]
    read = []

    class LatentReads:
        def submit(self, read_latent, index):
            read.append(index)
            latent = Future()
            latent.set_result(read_latent(index))
            return latent

    decodes = ThreadPoolExecutor(max_workers=1)
    try:
        composer = compose_pass._SegmentComposer(
            plans, None, _latents(tmp_path, len(plans)), LatentStore(tmp_path, "reference"), seed=0, feather=1, budget=lambda canvas: 0,
            device=device, bar=NullProgressBar(), decodes=decodes, receives=decodes, latent_reads=LatentReads(), stream=torch.cuda.Stream(device),
            super_res=None, projector=None,
        )
        composer.frame(torch.zeros(3, 4, 4, dtype=torch.uint8, device=device))
    finally:
        decodes.shutdown()
    assert read == list(range(windows_read))


def test_composite_frame_queues_its_work_without_waiting_for_the_gpu():
    from jasna.ltx.camera import letterbox
    from jasna.ltx.compose import Candidate, composite_frame

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    source = torch.randint(0, 256, (3, 360, 640), dtype=torch.uint8, generator=generator, device=device)
    canvas = torch.randint(0, 256, (3, 256, 256), dtype=torch.uint8, generator=generator, device=device)
    left = [[150.0, 120.0], [230.0, 120.0], [230.0, 200.0], [150.0, 200.0]]
    right = [[420.0, 140.0], [500.0, 140.0], [500.0, 220.0]]
    candidates = [
        Candidate(canvas, letterbox((100, 60, 300, 260), 256), 1.0, 0, [left], 1.0),
        Candidate(canvas, letterbox((380, 80, 560, 300), 256), 0.6, 1, [right], 0.5),
    ]
    expected = composite_frame(source, candidates, feather=8, projector=None)
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = composite_frame(source, candidates, feather=8, projector=None)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(out, expected)
    assert not torch.equal(out, source)


@pytest.mark.parametrize("feather", [7, 12, 40])
def test_crop_edge_ramps_are_bit_identical_on_the_gpu_and_the_cpu(feather):
    from jasna.ltx.compose import crop_edge_ramp

    shape, box, window = (300, 500), (37, 23, 431, 277), (10, 5, 480, 290)
    on_gpu = crop_edge_ramp(box, shape, feather, window, torch.device("cuda"))
    assert on_gpu.is_cuda
    assert torch.equal(on_gpu.cpu(), crop_edge_ramp(box, shape, feather, window, torch.device("cpu")))


@pytest.mark.parametrize("out_size, in_size", [(1, 512), (37, 64), (300, 333), (511, 512), (700, 768)])
def test_area_weights_are_bit_identical_on_the_gpu_and_the_cpu(out_size, in_size):
    from jasna.ltx.compose import _area_weights

    on_gpu = _area_weights(out_size, in_size, torch.device("cuda"))
    assert on_gpu.is_cuda
    assert torch.equal(on_gpu.cpu(), _area_weights(out_size, in_size, torch.device("cpu")))


def _random_polygon(rng: np.random.Generator, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    angles = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(3, 12)))
    radii = rng.uniform(0.3, 1.0, len(angles))
    centre, half = np.array([(x1 + x2) / 2, (y1 + y2) / 2]), np.array([(x2 - x1) / 2, (y2 - y1) / 2])
    return (centre + half * radii[:, None] * np.stack([np.cos(angles), np.sin(angles)], 1)).astype(np.float32)


def _random_candidates(rng: np.random.Generator, height: int, width: int, device: torch.device):
    """Up to three tracks, each with one or two windows: crops cut by the frame edge, canvases that
    shrink and enlarge onto their crops, crossfade weights and tracks without polygons."""
    from jasna.ltx.camera import letterbox
    from jasna.ltx.compose import Candidate

    candidates = []
    for track in range(rng.integers(1, 4)):
        side = int(rng.integers(40, min(height, width) // 2))
        x1 = max(int(rng.integers(-side // 3, width - side + side // 3)), 0)
        y1 = max(int(rng.integers(-side // 3, height - side + side // 3)), 0)
        box = (x1, y1, min(x1 + side + int(rng.integers(-20, 20)), width), min(y1 + side, height))
        polygons = [] if rng.random() < 0.1 else [_random_polygon(rng, box) for _ in range(rng.integers(1, 3))]
        for _ in range(rng.integers(1, 3)):
            canvas_side = int(rng.choice([64, 512]))
            canvas = torch.from_numpy(rng.integers(0, 256, (3, canvas_side, canvas_side), dtype=np.uint8)).to(device)
            weight = float(np.float32(rng.choice([1.0, rng.uniform(0.01, 1.0)])))
            candidates.append(Candidate(canvas, letterbox(box, canvas_side), weight, track, polygons, 1.0))
    return candidates


@pytest.fixture
def compositing_caches_released():
    """Compositing keeps its Gaussian bands and resampling weights on the GPU. Left there after
    full-size frames they pin reserved memory, which the tests that measure it would see."""
    yield
    from jasna.ltx import compose
    from jasna.tracking import blending

    for cached in (compose._gaussian_band, compose._gaussian, compose._area_weights, blending.ellipse_row_reach):
        cached.cache_clear()
    torch.cuda.empty_cache()


def test_4k_blur_band_needs_no_second_full_matrix(compositing_caches_released):
    from jasna.ltx import compose
    from jasna.ltx.camera import feather_pixels

    device = torch.device("cuda")
    compose._gaussian_band.cache_clear()
    before = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    band = compose._gaussian_band(feather_pixels(2160), 4096, device)
    assert torch.cuda.max_memory_allocated(device) - before < 2 * band.nbytes


@pytest.mark.skipif(
    not torch.cuda.is_available() or not has_precompiled_kernels(torch.device("cuda")),
    reason="needs a GPU the precompiled kernels support",
)
@pytest.mark.parametrize("height, width", [(360, 640), (1080, 1920), (2160, 3840)])
def test_composite_on_the_compose_kernels_is_bit_identical_to_torch(height, width, compositing_caches_released):
    from jasna.ltx.compose import composite_on_kernels, composite_on_torch
    from jasna.ltx.camera import feather_pixels

    device = torch.device("cuda")
    rng = np.random.default_rng(height)
    feather = feather_pixels(height)
    frames = [
        (torch.from_numpy(rng.integers(0, 256, (3, height, width), dtype=np.uint8)).to(device),
         _random_candidates(rng, height, width, device))
        for _ in range(40)
    ]
    on_kernels = [composite_on_kernels(source, live, feather=feather) for source, live in frames]
    on_torch = [composite_on_torch(source, live, feather=feather, projector=None) for source, live in frames]
    assert all(torch.equal(k, t) for k, t in zip(on_kernels, on_torch, strict=True))
    assert sum(not torch.equal(k, source) for k, (source, _) in zip(on_kernels, frames)) > 30
