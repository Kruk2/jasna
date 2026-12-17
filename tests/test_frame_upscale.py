# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import importlib.util
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from factories import RecordingWriter, make_pipeline, session_config, video_metadata
from jasna.media.frame_rate import FrameRateRetarget
from jasna.models.span import SPAN_BLOCKS, Span
from jasna.session_factory import UPSCALE_RTX_NEEDS_NVIDIA, upscale_model_unavailable_reason
from jasna.settings_tag import job_settings
from jasna.upscale import FrameUpscaleWriter, finish_frame, upscaled_metadata, upscaled_size
from jasna.upscale.dlss5 import (
    DLSS5_RUNTIME_FILES,
    MotionGuide,
    dlss5_mode,
    dlss5_runtime_dir,
    dlss5_unavailable_reason,
    render_size_from_setup,
)
from jasna.upscale.network import UPSCALE_NETWORKS, network_engine_path, network_input_sizes
from jasna.vr180 import VrModeResolution

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        ((1920, 1080), 2160, (3840, 2160)),
        ((1280, 720), 1080, (1920, 1080)),
        ((854, 480), 1080, (1922, 1080)),
        ((3840, 1920), 2160, (4320, 2160)),
        ((1280, 720), 1200, (2134, 1200)),
        ((854, 480), 4320, (7686, 4320)),
        ((1920, 1080), 1080, None),
        ((3840, 2160), 1440, None),
    ],
)
def test_the_upscaled_size_keeps_the_aspect_ratio_with_an_even_width(source, target, expected):
    assert upscaled_size(*source, target) == expected


def test_the_encoder_sees_the_upscaled_size_and_a_bitrate_grown_with_the_pixels():
    metadata = upscaled_metadata(video_metadata(video_width=1920, video_height=1080, video_bitrate=5_000_000), (3840, 2160))

    assert (metadata.video_width, metadata.video_height, metadata.video_bitrate) == (3840, 2160, 20_000_000)


@pytest.mark.parametrize(
    ("model", "source_height", "output_height", "passes"),
    [
        ("span", 1080, 2160, 1), ("span", 720, 1080, 1), ("span", 720, 1440, 1), ("span", 720, 2160, 2),
        ("span", 480, 2160, 2), ("realplksr", 1080, 2160, 1), ("realplksr", 480, 2160, 1), ("realplksr", 270, 2160, 2),
    ],
)
def test_a_network_runs_twice_only_when_one_pass_leaves_the_frame_much_smaller(
    model, source_height, output_height, passes
):
    network = UPSCALE_NETWORKS[model]
    source, output = (source_height * 16 // 9, source_height), (output_height * 16 // 9, output_height)

    sizes = network_input_sizes(network, source, output)

    assert [height for _, height in sizes] == [source_height * network.scale**index for index in range(passes)]


def test_each_network_input_size_and_precision_has_its_own_engine():
    paths = {
        network_engine_path(network, size, fp16=fp16, gpu="sm89").name
        for network in UPSCALE_NETWORKS.values() for size in ((1920, 1080), (1280, 720)) for fp16 in (True, False)
    }

    assert len(paths) == 4 * len(UPSCALE_NETWORKS)
    assert all(name.endswith(".engine") for name in paths)


def test_a_model_output_is_resized_to_exactly_the_output_size():
    upscaled = torch.rand(1, 3, 16, 32)

    frame = finish_frame(upscaled, torch.zeros(3, 8, 16, dtype=torch.uint8), (24, 12), 1.0)

    assert frame.shape == (3, 12, 24) and frame.dtype == torch.uint8


@pytest.mark.parametrize("strength", [0.0, 0.5, 1.0])
def test_strength_mixes_the_model_output_with_a_plain_resize(strength):
    source = torch.full((3, 4, 4), 100, dtype=torch.uint8)
    upscaled = torch.full((1, 3, 8, 8), 200 / 255)

    frame = finish_frame(upscaled, source, (8, 8), strength)

    assert torch.all(frame == round(100 + strength * 100))


def _shapes(writer: RecordingWriter) -> list[tuple[tuple[int, ...], int]]:
    return [(tuple(frame.shape), pts) for frame, pts in writer.written]


class _NearestUpscaler:
    def __init__(self):
        self.closed = False

    def __call__(self, frame):
        return F.interpolate(frame[None].float(), scale_factor=2, mode="nearest")[0].to(torch.uint8)

    def close(self):
        self.closed = True


def test_the_upscale_writer_writes_upscaled_frames_and_owns_the_upscaler():
    writer, upscaler = RecordingWriter(), _NearestUpscaler()
    upscale = FrameUpscaleWriter(writer, upscaler)

    upscale.write(torch.zeros(3, 4, 6, dtype=torch.uint8), 7)
    upscale.finish()
    upscale.close()

    assert _shapes(writer) == [((3, 8, 12), 7)]
    assert writer.finished and writer.closed and upscaler.closed


def test_the_upscaler_is_closed_when_the_writer_fails_to_close():
    upscaler = _NearestUpscaler()

    with pytest.raises(RuntimeError, match="encoder failed"):
        FrameUpscaleWriter(RecordingWriter(fail_on_close=True), upscaler).close()
    assert upscaler.closed


@pytest.mark.usefixtures("nvidia_vendor")
def test_an_upscaling_job_encodes_at_the_upscaled_size_and_upscales_every_frame():
    pipeline = make_pipeline(device=torch.device("cuda", 0), upscale_model="span", upscale_height=1080)
    metadata = video_metadata(video_width=960, video_height=540, video_bitrate=1_000_000)
    inner = RecordingWriter()

    encoder = pipeline._video_encoder(metadata, pipeline._resolve_frame_rate(metadata), {"output": {}})
    with patch("jasna.pipeline.build_frame_upscaler", return_value=_NearestUpscaler()):
        pipeline._frame_writer(inner, metadata, None).write(torch.zeros(3, 540, 960, dtype=torch.uint8), 0)

    assert (encoder.metadata.video_width, encoder.metadata.video_height) == (1920, 1080)
    assert _shapes(inner) == [((3, 1080, 1920), 0)]


@pytest.mark.usefixtures("nvidia_vendor")
def test_a_video_already_at_the_target_height_is_not_upscaled():
    pipeline = make_pipeline(device=torch.device("cuda", 0), upscale_model="span", upscale_height=1080)
    metadata = video_metadata(video_width=1920, video_height=1080)
    inner = RecordingWriter()

    assert pipeline._frame_writer(inner, metadata, None) is inner


@pytest.mark.parametrize(
    ("vendor", "model", "reason"),
    [
        ("amd", "rtx-super-res", UPSCALE_RTX_NEEDS_NVIDIA),
        ("cpu", "span", "Upscaling needs a GPU"),
        ("cpu", "rtx-super-res", "Upscaling needs a GPU"),
        ("amd", "realplksr", None),
        ("nvidia", "rtx-super-res", None),
    ],
)
def test_an_upscaler_the_gpu_cannot_run_names_the_cause(vendor, model, reason):
    from jasna.accelerator import AcceleratorVendor

    with patch("jasna.accelerator.vendor_for_device", return_value=AcceleratorVendor(vendor)):
        assert upscale_model_unavailable_reason(torch.device("cuda", 0), model) == reason


@pytest.mark.parametrize(
    ("overrides", "recorded"),
    [
        ({}, None),
        ({"upscale_model": "span", "upscale_height": 1440, "upscale_strength": 0.8},
         {"model": "span", "height": 1440, "strength": 0.8}),
        ({"upscale_model": "rtx-super-res", "upscale_rtx_quality": "ultra", "upscale_rtx_denoise": "low"},
         {"model": "rtx-super-res", "height": 2160, "strength": 1.0,
          "quality": "ultra", "denoise": "low", "deblur": "none"}),
        ({"upscale_model": "dlss5", "upscale_dlss5_style": "cinematic", "upscale_dlss5_intensity": 0.5},
         {"model": "dlss5", "height": 2160, "strength": 1.0, "preset": "m", "style": "cinematic", "intensity": 0.5}),
    ],
)
def test_the_settings_tag_records_the_upscaling(overrides, recorded):
    settings = job_settings(
        session_config(**overrides), models=frozenset({"basicvsrpp"}), segments=None,
        vr=VrModeResolution("auto", "off", "", 16 / 9, "raw"), ltx_weights=None, ltx_large_canvas=None,
        basicvsrpp_tensorrt=False, frame_rate=FrameRateRetarget(Fraction(24), Fraction(24)), deinterlace="off",
    )

    assert settings["output"]["upscale"] == recorded


@pytest.mark.parametrize(
    ("source", "output", "expected"),
    [
        ((1920, 1080), (3840, 2160), ((3840, 2160), 0)),
        ((1920, 1080), (2560, 1440), ((2880, 1620), 2)),
        ((1280, 720), (1920, 1080), ((1920, 1080), 2)),
        ((1280, 720), (3840, 2160), ((3840, 2160), 3)),
        ((854, 480), (3840, 2160), ((2562, 1440), 3)),
    ],
)
def test_dlss5_takes_the_smallest_mode_that_reaches_the_output_height(source, output, expected):
    assert dlss5_mode(source, output) == expected


def _setup_reply(*, magic=0x34505553, ok=1, result=1, render=(1920, 1080), output=(3840, 2160), preset=13) -> bytes:
    return struct.pack("<12I", magic, ok, result, *render, *output, 0, 0, 0, 0, preset)


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (_setup_reply(magic=0), "version-4"),
        (_setup_reply(ok=0, result=0xBAD00005), "0xBAD00005"),
        (_setup_reply(output=(2880, 1620)), "different"),
        (_setup_reply(preset=12), "different"),
    ],
)
def test_a_dlss5_worker_that_did_not_set_up_as_asked_is_refused(reply, error):
    with pytest.raises(RuntimeError, match=error):
        render_size_from_setup(reply, (3840, 2160), "m")


def test_the_dlss5_worker_reports_its_render_size():
    assert render_size_from_setup(_setup_reply(render=(1918, 1080)), (3840, 2160), "m") == (1918, 1080)


def _texture(width: int, height: int) -> np.ndarray:
    smooth = F.interpolate(torch.rand(1, 1, height // 8, width // 8, generator=torch.Generator().manual_seed(0)),
                           size=(height, width), mode="bicubic")
    return (smooth[0, 0].clamp(0, 1) * 255).to(torch.uint8).numpy()


def test_dlss5_motion_points_to_where_each_pixel_was_and_resets_at_cuts():
    guide = MotionGuide()
    texture = _texture(400, 240)
    moved_right = np.roll(texture, 4, axis=1)

    first = guide.next(texture)
    flow = guide.next(moved_right)
    cut = guide.next(255 - moved_right)

    assert first is None and cut is None
    assert flow[40:-40, 40:-40, 0].mean() == pytest.approx(-4.0, abs=0.5)
    assert abs(flow[40:-40, 40:-40, 1].mean()) < 0.5


@pytest.mark.usefixtures("nvidia_vendor")
def test_dlss5_names_the_runtime_files_it_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    for name in DLSS5_RUNTIME_FILES[:3]:
        (tmp_path / name).touch()

    reason = dlss5_unavailable_reason(torch.device("cuda", 0), tmp_path)

    assert reason.endswith(", ".join(DLSS5_RUNTIME_FILES[3:]))
    for name in DLSS5_RUNTIME_FILES[3:]:
        (tmp_path / name).touch()
    assert dlss5_unavailable_reason(torch.device("cuda", 0), tmp_path) is None


@pytest.mark.usefixtures("nvidia_vendor")
@pytest.mark.parametrize(("capability", "refused"), [((7, 5), True), ((8, 0), True), ((8, 6), False), ((12, 0), False)])
def test_dlss5_needs_an_rtx_30_or_newer_gpu(monkeypatch, tmp_path, capability, refused):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)

    reason = dlss5_unavailable_reason(torch.device("cuda", 0), tmp_path)

    assert reason.startswith("DLSS 5 upscaling needs an NVIDIA RTX 30-series") is refused


def test_dlss5_runs_on_windows_only(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")

    assert dlss5_unavailable_reason(torch.device("cuda", 0), tmp_path) == "DLSS 5 upscaling runs on Windows only"


def _training_span_state(generator: torch.Generator) -> dict[str, torch.Tensor]:
    """A SPAN training checkpoint with random weights: each Conv3XC as its 1x1 -> 3x3 -> 1x1 chain plus a skip."""
    state = {}

    def conv(name, out_channels, in_channels, kernel):
        state[f"{name}.weight"] = torch.randn(out_channels, in_channels, kernel, kernel, generator=generator) * 0.1
        state[f"{name}.bias"] = torch.randn(out_channels, generator=generator) * 0.1

    def conv3xc(name, in_channels, out_channels):
        conv(f"{name}.sk", out_channels, in_channels, 1)
        conv(f"{name}.conv.0", in_channels * 2, in_channels, 1)
        conv(f"{name}.conv.1", out_channels * 2, in_channels * 2, 3)
        conv(f"{name}.conv.2", out_channels, out_channels * 2, 1)

    conv3xc("conv_1", 3, 8)
    for block in range(1, SPAN_BLOCKS + 1):
        for index in (1, 2, 3):
            conv3xc(f"block_{block}.c{index}_r", 8, 8)
    conv3xc("conv_2", 8, 8)
    conv("conv_cat", 8, 32, 1)
    conv("upsampler.0", 12, 8, 3)
    return state


def _training_conv3xc(state, name, image):
    """How SPAN trains a Conv3XC: the three convolutions on a zero-padded input, plus the 1x1 skip."""
    padded = F.pad(image, (1, 1, 1, 1))
    out = F.conv2d(padded, state[f"{name}.conv.0.weight"], state[f"{name}.conv.0.bias"])
    out = F.conv2d(out, state[f"{name}.conv.1.weight"], state[f"{name}.conv.1.bias"])
    out = F.conv2d(out, state[f"{name}.conv.2.weight"], state[f"{name}.conv.2.bias"])
    return out + F.conv2d(image, state[f"{name}.sk.weight"], state[f"{name}.sk.bias"])


def test_folded_span_weights_compute_what_the_training_convolutions_compute_away_from_the_border():
    import fuse_span_weights as fuse

    state = _training_span_state(torch.Generator().manual_seed(0))
    image = torch.rand(1, 8, 12, 12, generator=torch.Generator().manual_seed(1))

    folded = fuse.fused_weights(state)
    network = Span(folded, scale=2)

    expected = _training_conv3xc(state, "block_1.c1_r", image)
    actual = network.blocks[0][0](image)
    assert torch.allclose(actual[..., 2:-2, 2:-2], expected[..., 2:-2, 2:-2], atol=1e-5)
    assert network(torch.rand(1, 3, 6, 10)).shape == (1, 3, 12, 20)


def _realplksr_weights(*, blocks: int, dim: int, scale: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    weights = {}

    def conv(name, out_channels, in_channels, kernel):
        weights[f"{name}.weight"] = torch.randn(out_channels, in_channels, kernel, kernel, generator=generator) * 0.1
        weights[f"{name}.bias"] = torch.randn(out_channels, generator=generator) * 0.1

    conv("feats.0", dim, 3, 3)
    for index in range(1, blocks + 1):
        conv(f"feats.{index}.channel_mixer.0", dim * 2, dim, 3)
        conv(f"feats.{index}.channel_mixer.2", dim, dim * 2, 3)
        conv(f"feats.{index}.lk.conv", dim // 4, dim // 4, 5)
        conv(f"feats.{index}.attn.f.0", dim, dim, 3)
        conv(f"feats.{index}.refine", dim, dim, 1)
        weights[f"feats.{index}.norm.weight"] = torch.ones(dim)
        weights[f"feats.{index}.norm.bias"] = torch.zeros(dim)
    conv(f"feats.{blocks + 2}", 3 * scale**2, dim, 3)
    return weights


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_realplksr_group_norm_matches_torch_group_norm(dtype):
    from jasna.models.realplksr import group_norm

    generator = torch.Generator().manual_seed(0)
    norm = torch.nn.GroupNorm(4, 64)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(64, generator=generator))
        norm.bias.copy_(torch.randn(64, generator=generator))
    features = torch.randn(2, 64, 9, 13, generator=generator) * 3 + 1

    expected = norm(features)
    actual = group_norm(features.to(dtype), norm.to(dtype)).float()

    assert torch.allclose(actual, expected, atol=1e-5 if dtype == torch.float32 else 2e-2)


def test_realplksr_exports_its_group_norms_for_tensorrt_to_fuse():
    import io

    onnx = pytest.importorskip("onnx")
    from jasna.models.realplksr import RealPlksr

    exported = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            RealPlksr(_realplksr_weights(blocks=2, dim=8, scale=2), scale=2), (torch.zeros(1, 3, 8, 12),), exported,
            input_names=["image"], output_names=["upscaled"], opset_version=17, dynamo=False,
        )

    operators = {node.op_type for node in onnx.load_from_string(exported.getvalue()).graph.node}
    assert "InstanceNormalization" in operators and "ReduceMean" not in operators


def test_realplksr_adds_its_detail_to_a_nearest_neighbour_upscale():
    from jasna.models.realplksr import RealPlksr

    weights = _realplksr_weights(blocks=2, dim=8, scale=4)
    weights["feats.4.weight"].zero_()
    weights["feats.4.bias"].zero_()
    image = torch.rand(1, 3, 5, 7, generator=torch.Generator().manual_seed(1))

    upscaled = RealPlksr(weights, scale=4)(image)

    assert torch.equal(upscaled, F.interpolate(image, scale_factor=4, mode="nearest"))


def test_realplksr_large_kernel_features_past_fp16_range_still_give_the_fp32_upscale_in_fp16():
    from jasna.models.realplksr import RealPlksr

    weights = _realplksr_weights(blocks=2, dim=8, scale=2)
    image = torch.rand(1, 3, 16, 24, generator=torch.Generator().manual_seed(1))
    expected = RealPlksr(weights, scale=2)(image)
    # The same network with its large-kernel features 2**18 times louder (~1e5, past fp16's 65504).
    loud = dict(weights)
    for block in (1, 2):
        loud[f"feats.{block}.lk.conv.weight"] = weights[f"feats.{block}.lk.conv.weight"] * 2**18
        loud[f"feats.{block}.lk.conv.bias"] = weights[f"feats.{block}.lk.conv.bias"] * 2**18
        for reader in ("attn.f.0", "refine"):
            quieter = weights[f"feats.{block}.{reader}.weight"].clone()
            quieter[:, :2] /= 2**18
            loud[f"feats.{block}.{reader}.weight"] = quieter

    upscaled = RealPlksr(loud, scale=2).half()(image.half()).float()

    assert torch.allclose(upscaled, expected, atol=2e-2)


NETWORK_GPU_SCRIPT = """
import sys
import torch
from jasna.accelerator import cuda_arch_name
from jasna.upscale.network import UPSCALE_NETWORKS, NetworkFrameUpscaler, compile_network_engine, network_engine_path

network = UPSCALE_NETWORKS[sys.argv[1]]
device = torch.device("cuda")
torch.manual_seed(0)
frame = (torch.rand(3, 36, 64) * 255).to(torch.uint8).to(device)
output = (64 * network.scale, 36 * network.scale)
engine = network_engine_path(network, (64, 36), fp16=True, gpu=cuda_arch_name(device))
compile_network_engine(network, (64, 36), device, fp16=True)
try:
    upscaler = NetworkFrameUpscaler(network, device, source_size=(64, 36), output_size=output, fp16=True, strength=1.0)
    with torch.cuda.stream(torch.cuda.Stream(device, priority=-1)):
        tensorrt = upscaler(frame)
    torch.cuda.synchronize()
    upscaler.close()
finally:
    engine.unlink()
reference = network.network().to(device)(frame[None].float() / 255.0).clamp(0, 1).mul(255).round()[0]
error = (tensorrt.float() - reference).abs().mean().item()
print(tuple(tensorrt.shape) == (3, output[1], output[0]), tensorrt.dtype, error < 1.0)
"""


@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("tensorrt") is None, reason="needs CUDA and TensorRT"
)
@pytest.mark.parametrize("model", sorted(UPSCALE_NETWORKS))
def test_the_tensorrt_engine_matches_the_pytorch_network(model):
    if not (REPO / UPSCALE_NETWORKS[model].weights_path).exists():
        pytest.skip(f"needs the {model} weights in model_weights")
    result = subprocess.run(
        [sys.executable, "-c", NETWORK_GPU_SCRIPT, model], capture_output=True, text=True, check=True, cwd=REPO
    )
    assert result.stdout.split("\n")[-2] == "True torch.uint8 True"


RTX_GPU_SCRIPT = """
import sys
import torch
from jasna.upscale.rtx import RtxFrameUpscaler

device = torch.device("cuda")
torch.manual_seed(0)
width, height = int(sys.argv[1]), int(sys.argv[2])
frame = (torch.rand(3, height, width) * 255).to(torch.uint8).to(device)
upscaler = RtxFrameUpscaler(
    device, source_size=(width, height), output_size=(2 * width, 2 * height), quality="high", denoise="low",
    deblur="none", strength=1.0,
)
expected = upscaler(frame)
with torch.cuda.stream(torch.cuda.Stream(device, priority=-1)):
    side = upscaler(frame)
torch.cuda.synchronize()
upscaler.close()
print(tuple(side.shape), side.dtype, torch.equal(side, expected))
"""


# nvvfx pads its output rows to a multiple of 8 pixels, so an 854 wide denoised frame reaches
# super resolution with a row pitch of 856 (issue #897).
@pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("nvvfx") is None, reason="needs CUDA and nvvfx"
)
@pytest.mark.parametrize("width, height", [(480, 270), (854, 480)])
def test_rtx_upscaling_runs_from_a_side_stream(width, height):
    # A subprocess, since test_rtx_superres_restorer installs a fake nvvfx module.
    result = subprocess.run(
        [sys.executable, "-c", RTX_GPU_SCRIPT, str(width), str(height)], capture_output=True, text=True, check=True
    )
    assert result.stdout.split("\n")[-2] == f"(3, {2 * height}, {2 * width}) torch.uint8 True"


DLSS5_GPU_SCRIPT = """
import torch
from jasna.upscale.dlss5 import Dlss5FrameUpscaler, dlss5_runtime_dir

device = torch.device("cuda")
torch.manual_seed(0)
frames = [(torch.rand(3, 270, 480, device=device) * 255).to(torch.uint8) for _ in range(3)]
upscaler = Dlss5FrameUpscaler(
    device, source_size=(480, 270), output_size=(1280, 720), preset="m", style="default", intensity=1.0,
    strength=1.0, runtime_dir=dlss5_runtime_dir(),
)
outputs = [upscaler(frame) for frame in frames]
upscaler.close()
print([tuple(output.shape) for output in outputs] == [(3, 720, 1280)] * 3, outputs[0].dtype, outputs[0].is_contiguous())
"""


@pytest.mark.skipif(sys.platform != "win32" or not torch.cuda.is_available(), reason="needs Windows and CUDA")
def test_dlss5_upscales_frames_with_the_worker():
    if dlss5_unavailable_reason(torch.device("cuda", 0), dlss5_runtime_dir()):
        pytest.skip("needs the DLSS 5 runtime in model_weights/dlss5")
    result = subprocess.run([sys.executable, "-c", DLSS5_GPU_SCRIPT], capture_output=True, text=True, check=True, cwd=REPO)
    assert result.stdout.split("\n")[-2] == "True torch.uint8 True"


def _release_zip(path: Path) -> bytes:
    import zipfile

    with zipfile.ZipFile(path, "w") as archive:
        for name in DLSS5_RUNTIME_FILES:
            archive.writestr(f"bin/runtime/{name}", f"runtime {name}")
        archive.writestr("bin/python/python.exe", "not needed")
    return path.read_bytes()


def test_a_runtime_file_that_fails_to_extract_is_not_left_as_installed(tmp_path):
    import zipfile

    from jasna.upscale import dlss5

    damaged = _release_zip(tmp_path / "release.zip").replace(b"runtime dxgi.dll", b"runtime dxgi.dlL")
    (tmp_path / "release.zip").write_bytes(damaged)
    runtime = tmp_path / "dlss5"

    with pytest.raises(zipfile.BadZipFile):
        dlss5.extract_dlss5_runtime(tmp_path / "release.zip", runtime)

    assert [path.name for path in runtime.iterdir()] == ["nvngx.dll"]


@pytest.mark.parametrize("matches", [True, False])
def test_the_dlss5_download_installs_only_the_runtime_of_the_expected_release(monkeypatch, tmp_path, matches):
    import hashlib
    import io
    import urllib.request
    import urllib.response

    from jasna.upscale import dlss5

    release = _release_zip(tmp_path / "release.zip")
    expected = hashlib.sha256(release if matches else b"another release").hexdigest()
    monkeypatch.setattr(dlss5, "DLSS5_RELEASE_SHA256", expected)
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, **kwargs: urllib.response.addinfourl(io.BytesIO(release), {}, request.full_url, 200)
    )
    runtime = tmp_path / "dlss5"
    progress = []

    if matches:
        dlss5.download_dlss5_runtime(runtime, lambda done, total: progress.append(done))
    else:
        with pytest.raises(RuntimeError, match="checksum mismatch.*extract the files of its bin/runtime/ folder"):
            dlss5.download_dlss5_runtime(runtime, lambda done, total: progress.append(done))

    installed = sorted(path.name for path in runtime.iterdir())
    assert installed == (sorted(DLSS5_RUNTIME_FILES) if matches else [])
    assert progress[-1] == len(release)
    if matches:
        assert (runtime / "nvngx_dlssnr.dll").read_text() == "runtime nvngx_dlssnr.dll"


def test_cli_asks_before_downloading_the_dlss5_runtime(monkeypatch, tmp_path):
    from jasna import cli_downloads
    from jasna.upscale import dlss5

    asked = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(dlss5, "dlss5_runtime_dir", lambda: tmp_path)
    monkeypatch.setattr("builtins.input", lambda prompt: asked.append(prompt) or "n")
    cli_downloads.ensure_dlss5_runtime(session_config(upscale_model="span"))
    assert asked == []

    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit, match="Run jasna in a terminal"):
        cli_downloads.ensure_dlss5_runtime(session_config(upscale_model="dlss5"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    with pytest.raises(SystemExit, match="needs this download"):
        cli_downloads.ensure_dlss5_runtime(session_config(upscale_model="dlss5"))
    assert "unofficial" in asked[0] and "467 MB" in asked[0]

    for name in DLSS5_RUNTIME_FILES:
        (tmp_path / name).touch()
    cli_downloads.ensure_dlss5_runtime(session_config(upscale_model="dlss5"))
    assert len(asked) == 1


@pytest.mark.parametrize("model", sorted(UPSCALE_NETWORKS))
def test_without_tensorrt_the_pytorch_network_upscales_in_as_many_passes_as_needed(model):
    from jasna.upscale.network import NetworkFrameUpscaler

    network = UPSCALE_NETWORKS[model]
    if not (REPO / network.weights_path).exists():
        pytest.skip(f"needs the {model} weights in model_weights")
    torch.manual_seed(0)
    frame = (torch.rand(3, 18, 32) * 255).to(torch.uint8)
    output = (32 * network.scale**2, 18 * network.scale**2)
    upscaler = NetworkFrameUpscaler(
        network, torch.device("cpu"), source_size=(32, 18), output_size=output, fp16=False, strength=1.0
    )

    upscaled = upscaler(frame)

    module = network.network()
    with torch.no_grad():
        reference = module(module(frame[None].float() / 255.0).clamp(0, 1)).clamp(0, 1).mul(255).round()[0]
    assert tuple(upscaled.shape) == (3, output[1], output[0]) and upscaled.dtype == torch.uint8
    assert (upscaled.float() - reference).abs().max().item() <= 1.0
