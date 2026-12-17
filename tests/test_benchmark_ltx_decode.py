# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import benchmark_ltx_decode as bench
import pytest
import torch


def test_unknown_variant_option_is_rejected():
    with pytest.raises(ValueError, match="fast"):
        bench.variant_patches("eager+fast", decoder=None)


def test_psnr_of_identical_decodes_is_infinite():
    video = torch.rand(1, 3, 2, 4, 4) - 0.5
    assert bench.psnr(video, video) == float("inf")
    assert bench.psnr(video, video + 0.1) == pytest.approx(10 * torch.log10(torch.tensor(4 / 0.01)).item(), rel=1e-4)


def test_a_variant_swaps_the_decoders_na3d_and_restores_the_shipped_kernels():
    from jasna.models.ltx_vae import transformer as T

    decoder = T.ChunkedDiffusionNABlock(64, (3, 5, 5), context_channels=16, head_dim=32)
    shipped = T.DecoderKernels(residual_swiglu=print)
    T.use_kernels(decoder, shipped)

    with bench.variant_patches("kitchen", decoder):
        assert decoder.attn.kernels == shipped._replace(na3d=bench.kitchen_na3d)

    assert decoder.attn.kernels is shipped


@pytest.mark.parametrize(("budget_gib", "expected"), [(None, 15 << 30), (2.5, 5 << 29)])
def test_decode_budget_defaults_to_the_gpus_segment_budget_without_an_encoder(budget_gib, expected):
    assert bench.decode_budget(budget_gib, total_bytes=24 << 30, canvas=768) == expected
