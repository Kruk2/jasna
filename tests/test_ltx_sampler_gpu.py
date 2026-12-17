# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The sampler's per-step arithmetic on the GPU: no host syncs, same bits as device-side sigmas."""

from __future__ import annotations

import pytest
import torch

from conftest import requires_gpu
from jasna.ltx.windows import LATENT_FRAMES, WINDOW_HOP, shared_latents, window_hop
from jasna.ltx.sampler import _euler, denoise_windows, fuse_overlaps

pytestmark = requires_gpu

SIGMAS = torch.tensor([1.0, 0.99375, 0.9875, 0.975, 0.909375, 0.725, 0.421875, 0.0], dtype=torch.float32)


def test_euler_with_cpu_sigmas_matches_device_sigmas_bit_for_bit():
    generator = torch.Generator(device="cuda").manual_seed(0)
    sample = torch.randn(1, 4096, 128, device="cuda", generator=generator).bfloat16()
    for step in range(len(SIGMAS) - 1):
        denoised = torch.randn(1, 4096, 128, device="cuda", generator=generator).bfloat16()
        expected = _euler(sample, denoised, SIGMAS.cuda(), step)
        sample = _euler(sample, denoised, SIGMAS, step)
        assert torch.equal(sample, expected)


def test_euler_and_overlap_fusion_do_not_sync_the_device():
    latents = [torch.randn(1, 16 * 64, 128, device="cuda").bfloat16() for _ in range(3)]
    denoised = torch.randn(1, 16 * 64, 128, device="cuda").bfloat16()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        latents = [_euler(latent, denoised, SIGMAS, 0) for latent in latents]
        shared = shared_latents(WINDOW_HOP)
        fuse_overlaps(latents, 64, shared, shared.ramp)
    finally:
        torch.cuda.set_sync_debug_mode(0)


def _windows(count: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return [torch.randn(1, 128, LATENT_FRAMES, 4, 4, generator=generator).bfloat16() for _ in range(count)]


def _fake_denoise(peaks: list[int]):
    def denoise(inputs, step):
        peaks.append(torch.cuda.memory_allocated())
        halves = [x.shape[1] // 2 for x in inputs]
        return [(x[:, :h].float() * 0.7 + x[:, h:].float() * 0.2 + 0.01 * step).bfloat16() for x, h in zip(inputs, halves)]

    return denoise


def _denoise_windows(references, group, peaks, window_hop, chain_starts=(0,), seeds=None):
    return denoise_windows(
        references,
        list(range(len(references))) if seeds is None else seeds,
        SIGMAS,
        window_hop=window_hop,
        steps=len(SIGMAS) - 1,
        groups=[range(start, min(start + group, len(references))) for start in range(0, len(references), group)],
        denoise=_fake_denoise(peaks),
        advance=lambda _n: None,
        device=torch.device("cuda"),
        chain_starts=chain_starts,
    )


def _window(frames: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(1, 128, frames, 4, 4, generator=generator).bfloat16()


def test_tracks_denoised_together_give_the_same_bits_as_each_on_its_own():
    """Two tracks in one call: a 3-window one whose last window is short, then a lone short window."""
    hop = window_hop(17)
    long_track = [_window(LATENT_FRAMES, 1), _window(LATENT_FRAMES, 2), _window(4, 3)]
    lone = [_window(2, 4)]
    expected = _denoise_windows(long_track, 1, [], hop, seeds=[5, 5, 5]) + _denoise_windows(lone, 1, [], hop, seeds=[5])
    out = _denoise_windows(long_track + lone, 3, [], hop, chain_starts={0, 3}, seeds=[5] * 4)
    assert [latent.shape[2] for latent in out] == [LATENT_FRAMES, LATENT_FRAMES, 4, 2]
    assert all(torch.equal(a, b) for a, b in zip(out, expected))


def test_a_short_last_window_shares_its_overlap_with_the_window_before_it():
    hop = window_hop(17)
    full, short = _denoise_windows([_window(LATENT_FRAMES, 1), _window(4, 2)], 2, [], hop)
    assert torch.equal(full[:, :, 14:16], short[:, :, 1:3])
    apart = _denoise_windows([_window(LATENT_FRAMES, 1), _window(4, 2)], 2, [], hop, chain_starts={0, 1})
    assert not torch.equal(apart[0][:, :, 14:16], apart[1][:, :, 1:3])


@pytest.mark.parametrize("window_hop", [WINDOW_HOP, window_hop(17)])
@pytest.mark.parametrize("group", [3, 7])
def test_denoising_windows_in_groups_gives_the_same_bits_as_one_at_a_time(group, window_hop):
    references = _windows(7)
    expected = _denoise_windows(references, 1, [], window_hop)
    out = _denoise_windows(references, group, [], window_hop)
    assert len(out) == 7
    assert all(torch.equal(a, b) for a, b in zip(out, expected))


def test_denoise_windows_keeps_only_the_group_being_denoised_on_the_gpu():
    peaks = {}
    for count in (4, 64):
        peaks[count] = []
        _denoise_windows(_windows(count), 2, peaks[count], WINDOW_HOP)
    window_bytes = 2 * 128 * LATENT_FRAMES * 4 * 4 * 2
    assert max(peaks[64]) - max(peaks[4]) < window_bytes


@pytest.mark.parametrize("pinned_chunks", [0, 1])
def test_page_locked_host_refusal_keeps_mixed_length_overlap_results(monkeypatch, caplog, pinned_chunks):
    from jasna.gpu_memory import start_memory_log

    references = [_window(LATENT_FRAMES, 1), _window(4, 2), _window(2, 3)]
    hop = window_hop(17)
    expected = _denoise_windows(references, 2, [], hop, chain_starts={0, 2})
    empty = torch.empty
    attempts = 0

    def refuse_pinned(*args, **kwargs):
        nonlocal attempts
        if kwargs.get("pin_memory"):
            attempts += 1
            if attempts > pinned_chunks:
                raise torch.OutOfMemoryError("cannot pin host memory")
        return empty(*args, **kwargs)

    start_memory_log()
    monkeypatch.setattr(torch, "empty", refuse_pinned)
    with caplog.at_level("INFO", logger="jasna.gpu_memory"):
        actual = _denoise_windows(references, 2, [], hop, chain_starts={0, 2})
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    assert attempts == pinned_chunks + 1
    assert "memory decision denoise host" in caplog.text and "pageable" in caplog.text
    assert any(f"refused={kib}KiB" in caplog.text for kib in (16, 32, 128))
