# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import pytest
import torch

import jasna.restorer.denoise as denoise
from conftest import requires_gpu
from jasna.restorer.denoise import DenoiseStrength, apply_denoise, spatial_denoise

pytestmark = requires_gpu


def _device() -> torch.device:
    return torch.device("cuda:0")


@pytest.fixture
def torch_path(monkeypatch):
    """Runs spatial_denoise through the Torch expression the kernel replaced."""

    def run(callable_):
        monkeypatch.setattr(denoise, "has_precompiled_kernels", lambda device: False)
        try:
            return callable_()
        finally:
            monkeypatch.undo()

    return run


CASES = [
    (4, 64, 64, 5, 1.5, 0.07),
    (4, 64, 64, 7, 3.0, 0.12),
    (2, 33, 41, 5, 2.0, 0.10),
    (1, 5, 5, 5, 2.0, 0.10),
    (1, 9, 9, 5, 2.0, 0.10),
]


@pytest.mark.parametrize(("count", "height", "width", "size", "sigma_s", "sigma_r"), CASES)
def test_kernel_matches_the_torch_expression(
    torch_path, count, height, width, size, sigma_s, sigma_r
):
    generator = torch.Generator(device="cuda").manual_seed(0)
    frames = torch.rand(
        count, 3, height, width, generator=generator, device=_device()
    )

    got = spatial_denoise(frames, size, sigma_s, sigma_r)
    reference = torch_path(lambda: spatial_denoise(frames, size, sigma_s, sigma_r))

    assert torch.allclose(got, reference, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("strength", [DenoiseStrength.LOW, DenoiseStrength.MEDIUM, DenoiseStrength.HIGH])
def test_uint8_output_stays_within_one_code(torch_path, strength):
    generator = torch.Generator(device="cuda").manual_seed(1)
    clip = torch.randint(
        0, 256, (6, 3, 256, 256), generator=generator, device=_device(), dtype=torch.uint8
    )

    def denoise_u8():
        return apply_denoise(clip.float().div(255.0), strength).mul(255.0).round().clamp(0, 255).to(torch.uint8)

    got = denoise_u8()
    reference = torch_path(denoise_u8)

    # The kernel sums the window in a different order than 25 chained tensor
    # ops, which is worth about 2e-7 and only matters where a sample sits on a
    # rounding boundary: no sample seen off by more than one code, and under a
    # thousandth of a percent off at all even at the strongest setting.
    difference = (got.int() - reference.int()).abs()
    assert difference.max().item() <= 1
    assert (difference != 0).float().mean().item() < 1e-5


def test_output_is_a_fresh_tensor():
    frames = torch.rand(2, 3, 16, 16, device=_device())

    out = spatial_denoise(frames, 5, 2.0, 0.10)

    assert out.data_ptr() != frames.data_ptr()
    assert out.shape == frames.shape
    assert out.dtype is frames.dtype


def test_half_precision_clips_use_the_kernel():
    frames = torch.rand(2, 3, 16, 16, device=_device())

    out = spatial_denoise(frames.half(), 5, 2.0, 0.10)

    assert out.dtype is torch.float16
    assert torch.equal(out, spatial_denoise(frames.half().float(), 5, 2.0, 0.10).half())
