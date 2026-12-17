# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import pytest
import torch

import jasna.restorer.basicvsrpp_mosaic_restorer as br
import jasna.restorer.basicvsrpp_sub_engines as sub_engines
from conftest import requires_gpu
from jasna.models.basicvsrpp.mmagic.basicvsr_plusplus_net import BasicVSRPlusPlusNet


class _CaptureIdentityModel:
    def __init__(self) -> None:
        self.captured_inputs: torch.Tensor | None = None

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        self.captured_inputs = inputs.detach().clone()
        return inputs


def _make_restorer(monkeypatch, model):
    monkeypatch.setattr(br, "load_model", lambda checkpoint_path, device, fp16: model)
    return br.BasicvsrppMosaicRestorer(
        checkpoint_path="unused.pth",
        device=torch.device("cpu"),
        max_clip_size=30,
        use_tensorrt=False,
        fp16=False,
    )


def test_raw_process_feeds_the_model_one_contiguous_clip_in_unit_range(monkeypatch) -> None:
    model = _CaptureIdentityModel()
    restorer = _make_restorer(monkeypatch, model)
    frames = [torch.randint(0, 256, (3, 256, 256), dtype=torch.uint8) for _ in range(2)]

    out = restorer.raw_process(frames)

    assert out.shape == (2, 3, 256, 256)
    clip = model.captured_inputs
    assert clip.shape == (1, 2, 3, 256, 256) and clip.dtype == torch.float32 and clip.is_contiguous()
    assert torch.equal(clip[0], torch.stack(frames).float().div(255.0))


@pytest.mark.usefixtures("nvidia_vendor")
@pytest.mark.parametrize("engines_loaded", [True, False])
def test_the_restorer_tells_whether_its_tensorrt_engines_loaded(monkeypatch, engines_loaded) -> None:
    class _SplitForward:
        def close(self) -> None:
            pass

    monkeypatch.setattr(br, "load_model", lambda checkpoint_path, device, fp16: _CaptureIdentityModel())
    monkeypatch.setattr(sub_engines, "create_split_forward", lambda **_kwargs: _SplitForward() if engines_loaded else None)

    restorer = br.BasicvsrppMosaicRestorer(
        checkpoint_path="unused.pth", device=torch.device("cuda", 0), max_clip_size=30, use_tensorrt=True, fp16=True,
    )

    assert restorer.uses_tensorrt is engines_loaded


@pytest.mark.parametrize("fast_fp16, dtype", [(True, torch.float16), (False, torch.float32)])
def test_pytorch_restoration_runs_fp32_on_gpus_without_fast_fp16(monkeypatch, fast_fp16, dtype) -> None:
    model = _CaptureIdentityModel()
    loaded_fp16 = []
    monkeypatch.setattr(br, "has_fast_fp16", lambda device: fast_fp16)
    monkeypatch.setattr(br, "load_model", lambda checkpoint_path, device, fp16: loaded_fp16.append(fp16) or model)
    restorer = br.BasicvsrppMosaicRestorer(
        checkpoint_path="unused.pth", device=torch.device("cpu"), max_clip_size=30, use_tensorrt=False, fp16=True,
    )

    restorer.raw_process([torch.randint(0, 256, (3, 256, 256), dtype=torch.uint8)])

    assert loaded_fp16 == [dtype == torch.float16]
    assert model.captured_inputs.dtype == dtype


def test_amd_restores_through_the_eager_split_forward_when_graphs_are_off(monkeypatch) -> None:
    clips = []

    class _Split:
        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            clips.append(x.detach().clone())
            return x

    model = _CaptureIdentityModel()
    monkeypatch.setenv(br.AMD_GRAPHS_ENV, "0")
    monkeypatch.setattr(br, "is_amd_device", lambda device: True)
    monkeypatch.setattr(sub_engines, "create_eager_split_forward", lambda generator: _Split())
    restorer = _make_restorer(monkeypatch, model)

    restorer.raw_process([torch.randint(0, 256, (3, 256, 256), dtype=torch.uint8)])

    assert [clip.shape for clip in clips] == [(1, 1, 3, 256, 256)]
    assert model.captured_inputs is None


@requires_gpu
def test_amd_graph_replay_matches_the_eager_forward(monkeypatch) -> None:
    torch.manual_seed(0)
    generator = BasicVSRPlusPlusNet(mid_channels=16, num_blocks=1).cuda().eval()
    monkeypatch.setattr(br, "is_amd_device", lambda device: True)
    monkeypatch.setattr(br, "load_model", lambda checkpoint_path, device, fp16: generator)

    def restorer():
        return br.BasicvsrppMosaicRestorer(
            checkpoint_path="unused.pth", device=torch.device("cuda"), max_clip_size=6, use_tensorrt=False, fp16=False,
        )

    graphed = restorer()
    monkeypatch.setenv(br.AMD_GRAPHS_ENV, "0")
    eager = restorer()

    for length in (6, 6, 4):
        frames = [torch.randint(0, 256, (3, 256, 256), dtype=torch.uint8, device="cuda") for _ in range(length)]
        torch.testing.assert_close(graphed.raw_process(frames), eager.raw_process(frames), atol=1e-2, rtol=0)


RESTORATION_WEIGHTS = "model_weights/lada_mosaic_restoration_model_generic_v1.2.pth"


def _has_tensorrt_sub_engines() -> bool:
    from jasna.accelerator import cuda_arch_name, is_nvidia_device
    from jasna.engine_paths import all_basicvsrpp_sub_engines_exist

    device = torch.device("cuda")
    return (
        torch.cuda.is_available()
        and is_nvidia_device(device)
        and all_basicvsrpp_sub_engines_exist(RESTORATION_WEIGHTS, True, cuda_arch_name(device))
    )


@pytest.mark.slow
@pytest.mark.skipif(not _has_tensorrt_sub_engines(), reason="needs an NVIDIA GPU with the BasicVSR++ sub-engines")
def test_tensorrt_restoration_is_the_same_from_a_side_stream() -> None:
    """The LTX encode thread restores routed mosaics on its own CUDA stream."""
    restorer = br.BasicvsrppMosaicRestorer(
        checkpoint_path=RESTORATION_WEIGHTS, device=torch.device("cuda"), max_clip_size=30, use_tensorrt=True, fp16=True,
    )
    generator = torch.Generator().manual_seed(0)
    coarse = torch.randint(0, 256, (12, 3, 16, 16), dtype=torch.uint8, generator=generator)
    frames = list(torch.nn.functional.interpolate(coarse.float(), size=(256, 256), mode="nearest").to(torch.uint8).cuda())

    expected = restorer.raw_process(frames).float().cpu()
    with torch.cuda.stream(torch.cuda.Stream()):
        from_side_stream = restorer.raw_process(frames).float().cpu()

    torch.testing.assert_close(from_side_stream, expected, atol=2e-3, rtol=0)


def test_a_closed_restorer_loads_its_model_again_on_the_next_clip(monkeypatch) -> None:
    loads = []
    monkeypatch.setattr(br, "load_model", lambda checkpoint_path, device, fp16: loads.append(1) or _CaptureIdentityModel())
    restorer = br.BasicvsrppMosaicRestorer(
        checkpoint_path="unused.pth", device=torch.device("cpu"), max_clip_size=30, use_tensorrt=False, fp16=False
    )
    clip = [torch.zeros(3, 4, 4, dtype=torch.uint8)] * 2

    restorer.close()
    assert restorer.model is None
    restorer.raw_process(clip)
    restorer.raw_process(clip)

    assert len(loads) == 2
