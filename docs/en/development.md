# Running from Source

This page is for developers. To just use Jasna, download a release package: it
bundles its own Python/Tk runtime, `ffmpeg` and `ffprobe`.

The public checkout runs the GUI, CLI and free **BasicVSR++** without the private
protection module. Activation and the licensed **unet-4x**, **SD 1.5** and **LTX**
models require the official release. LTX trial mode uses random weights and
does not restore videos. A missing private module disables activation; errors
inside an installed module still report a failure.

## LTX model versions

Each app release pins its model branch and expected file hashes in
`jasna/ltx/model_files.py`: `LTX_MODEL_BRANCH` next to `LTX_DOWNLOADS`. Both
Hugging Face and its mirror use that branch. Released 0.11.3 and older keep
their original `main` URLs.

When publishing new model files, create the version branch, check that its files
download and load, then register it with the matching sizes and hashes before
building the app. Release builds use these downloaded model files; source
checkouts use plaintext models. Retain earlier branch contents for their shipped
releases. This release mapping is shared by NVIDIA and AMD.

## Requirements

- Python **3.12+** (releases ship 3.13 on NVIDIA, 3.12 on AMD).
- `ffmpeg` and `ffprobe` **8** on `PATH`.
- libVLC 3 for GUI player audio (Ubuntu: `libvlc5 vlc-plugin-base`).
- Optional, NVIDIA: the CUDA 13 toolkit (`nvcc`), a C++ compiler `nvcc` accepts and
  `ninja` (in the `dev` extra) build the native LTX block on first use (see
  [Benchmarks](#benchmarks)); without them LTX runs its `torch.compile` path.
  On Windows start jasna from an x64 Developer prompt of VS 2022, so MSVC's
  `cl` is on `PATH` (CUDA 13.0 does not accept VS 2026's MSVC), or run
  `python scripts/build_ltx_native.py` once from any shell: it finds Visual
  Studio itself and keeps the built block for later runs. Run it again after
  updating the code or torch, or changing the GPU.
- Optional, NVIDIA: a `python_vali` wheel built from
  <https://codeberg.org/Kruk2/vali> (needs CUDA 13, `cmake`, `ninja`; on
  Windows also VS Build Tools 2022 with C++). Without that fork the decoder
  falls back to PyAV for every video.

## NVIDIA

Create the venv from your distribution's Python, whose Tk uses Xft. A
standalone Python with a `no-xft` Tk renders every GUI font as bitmap `fixed`.

```bash
uv venv --python /usr/bin/python3.13 --no-managed-python --no-python-downloads .venv
source .venv/bin/activate
uv pip install -e ".[nvidia,dev]" --extra-index-url https://download.pytorch.org/whl/cu130
```

Ubuntu 22.04 has no Python 3.13 package; build one against `tk-dev` and
`libxft-dev`.

On Windows (NVIDIA), run the same `uv pip install` line in a Python 3.13 venv.

Release builders must install the project's required `ultralytics>=8.4.96,<8.5` before
freezing. Older versions fail to load YOLO checkpoints in release builds, even when the
same checkpoint works in development.
YOLO ONNX export needs neither onnxruntime nor onnxslim (releases bundle
neither).
The NVIDIA extras also install SciPy, which LTX needs; release builds must
include it.

## AMD (ROCm 10.1)

Linux: work inside `rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0`.
This image installs Python packages system-wide. Inside the container, run:

```bash
python3 -m pip install --break-system-packages uv
uv pip install --system --break-system-packages -e ".[amd,dev]"
```

Windows: use Python 3.12 and [AMD's driver for ROCm 10.1](https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-ROCM-10-01.html)
(26.10.41.05; Windows driver version 32.0.31041.5005), then reboot.
Release users only install the driver: Jasna bundles ROCm 10.1.

The shared startup driver check reads Windows display-driver versions through
`Win32_VideoController` (minimum 32.0.21017.2052, the Azure V710 cloud driver). On Linux it checks the loaded
`/sys/module/amdgpu/version` release identifier against AMD driver 30.10.2,
the oldest driver supported by [AMD's compatibility matrix](https://instinct.docs.amd.com/projects/amdgpu-docs/en/latest/compatibility/compatibility-matrix.html).
Older or unrecognized versions and mixed Windows driver support produce a
warning; processing still runs. The in-kernel `amdgpu` driver of distribution
kernels has no version file and passes when PyTorch can use the GPU; a hidden
`/sys/module/amdgpu` (some containers) produces a warning.

For source development, install the matching PyTorch builds and GPU kernel
packs from AMD's index:

```powershell
$I = "https://stable.repo.amd.com/rocm/whl-next/"
$D = "device-gfx1030,device-gfx1031,device-gfx1032,device-gfx1033,device-gfx1034,device-gfx1035,device-gfx1036,device-gfx1100,device-gfx1101,device-gfx1102,device-gfx1103,device-gfx1150,device-gfx1151,device-gfx1152,device-gfx1153,device-gfx1200,device-gfx1201"
pip install --index-url $I "torch[$D]==2.14.0+rocm10.1.0" "torchvision[$D]==0.29.0a0+rocm10.1.0"
uv pip install -e ".[amd,dev]"
```

AMD's matching torchvision 0.29 wheel is labeled `0.29.0a0` in its stable index.
Keep the complete ROCm version suffix so another vendor's wheel cannot satisfy the pin.
If installing those AMD wheels with uv 0.10 instead of pip, add `--prerelease=allow`
so its matching torchvision GPU packages resolve.
Check the installed builds:

```bash
python -c "import torch, torchvision; assert torch.version.hip and torch.__version__ == '2.14.0+rocm10.1.0'; assert torchvision.__version__ == '0.29.0a0+rocm10.1.0'; print('ROCm OK')"
```

To compile native LTX code on Windows, open an x64 Visual Studio developer
shell and initialize the matching development wheel. Its HIP headers require
the SDK's `clang-cl`; MSVC `cl` cannot compile them:

```powershell
pip install --no-deps --index-url $I rocm-sdk-devel==10.1.0
python -m rocm_sdk init --quiet
$R = (python -m rocm_sdk path --root).Trim()
$env:ROCM_HOME = $R
$env:HIP_PATH = $R
$env:HIP_DEVICE_LIB_PATH = "$R\lib\llvm\amdgcn\bitcode"
$env:CXX = "$R\lib\llvm\bin\clang-cl.exe"
```

Release builds need every pack above (the build checks). For your own GPU, its
`device-gfx*` extra is enough.

AMD runs RF-DETR as the `rfdetr` torch model and decodes/encodes with AMF
(software decode when AMF can't). UNet 4x secondary restoration uses a PyTorch
network loaded from the same ONNX model as NVIDIA's TensorRT path. Its fixed
forward pass compiles when Triton is installed; Windows AMD pins
`triton-windows==3.8.0.post29`. Compilation preserves intermediate FP16 rounding
(`emulate_precision_casts=True`) because frame feedback amplifies rounding changes.
TVAI and RTX Super Res still require NVIDIA.
The model runs rfdetr's export forward with Jasna's own transformer and
deformable-attention forwards (`mosaic/rfdetr_sync_free.py`), which never wait
for the GPU; recheck them against rfdetr's code when bumping the `rfdetr` pin.
`--device cuda:N` picks the GPU, but FFmpeg 8's Linux AMF ignores the adapter,
so isolate the GPU at the container or host level on multi-GPU machines.

`accelerator.configure_rocm_process_env` sets MIOpen defaults at start-up; a
variable already in the environment wins. `MIOPEN_FIND_MODE=HYBRID` keeps the
conv benchmarks across runs, and `MIOPEN_DEBUG_CONV_GEMM=0` keeps the first
benchmark of a new shape from trying the im2col/GEMM solvers, whose workspace
(17 GiB for the LTX VAE encoder at 768) runs a 16 GB card out of memory.
Experimental attention defaults to enabled on both Windows and Linux through
`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`; an explicit `0` opts out.

AMF encodes nothing smaller than 96x38 (H.264), 384x128 (HEVC) or 320x128 (AV1) on an R9700;
smaller frames fail or hang, so `encoder_settings.require_encodable_size` rejects such
videos before the job. `av1_amf` pads the width to a multiple of 8 (854 → 856); that is left as is.

## Linux ARM64 on DGX Spark

Use Ubuntu 24.04 on GB10 (`sm_121`), Python 3.13 and CUDA 13.0. The
`linux-arm64-nvidia` package uses ARM64 binaries throughout. NVIDIA VFX
is unavailable, so RTX Super Resolution and frame generation are disabled.

For source builds, use the CUDA 13.0 aarch64 PyTorch index. Install the
matching ARM64 PyAV 18.1.1 and VALI 4.8.8 wheels together. Stock PyAV wheels
can lack NVIDIA video codecs. [Release sources](../../RELEASE_SOURCES.md)
lists the FFmpeg revision and ARM64 change. Check the installed codecs with
`python -c "import av; print(av.codec.Codec('hevc_nvenc', 'w'), av.codec.Codec('h264_cuvid', 'r'))"`.

## Windows on Arm (ARM64)

The official installers are x86_64 only; on Windows 11 on Arm, run from source.
The GPU path is verified on NVIDIA GB10 hardware (RTX Spark class, `sm_121`)
using native `win_arm64` CUDA wheels. Snapdragon X has no CUDA path and is
untested.

Prerequisites: Python 3.13 through [uv](https://docs.astral.sh/uv/) (python.org
ships no ARM64 installers; the CUDA wheels below are built for cp313) and a
native ARM64 FFmpeg 8 on `PATH` (e.g. the `winarm64` builds from
[BtbN's FFmpeg builds](https://github.com/BtbN/FFmpeg-Builds/releases)).

```powershell
uv python install 3.13
uv venv --python 3.13 .venv
.venv\Scripts\activate
uv pip install -e .[nvidia] --extra-index-url https://pypi.nvidia.com/nvtorch_oot
```

The `nvidia` extra carries `win_arm64` markers: `torch`/`torchvision` resolve to
the `+cu134` builds from NVIDIA's index above and `triton-windows` to
3.8.0.post29; `tensorrt`, `torch-tensorrt`, `nvidia-vfx` and `python_vali` are
excluded because they have no `win_arm64` wheels at all. OpenCV stays on 5.1
everywhere; 5.1.0.95 is the first release with a `win_arm64` wheel. Check:

```powershell
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

On GB10 this prints
`NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU) (12, 1)`.

| Area | Status | Notes |
| --- | --- | --- |
| PyTorch CUDA | works | native `win_arm64` wheels from [NVIDIA's index](https://pypi.nvidia.com/nvtorch_oot/), `sm_121` |
| Restoration inference (torch path, e.g. BasicVSR++ checkpoints) | works | model forward passes verified on GB10 hardware |
| Mosaic detection (RF-DETR / YOLO) | does not work yet | the NVIDIA path builds TensorRT engines; `tensorrt==10.16.1.11` has no `win_arm64` wheel, and engine builds with the 11.x ARM64 wheels fail |
| Output encoding | works on the CPU | PyAV `win_arm64` wheels ship without NVENC (`hevc_nvenc` missing in `av==18.1.0`), so Jasna falls back to the CPU encoder; `--video-encoder cpu`, FFV1 and ProRes verified on GB10 |
| LTX | not verified | `comfy-kitchen==0.2.38` does ship a `win_arm64` wheel; the Triton kernels have not been exercised on `sm_121` |

The detection gap is being worked on as a separate small PR, tracked in
[#641](https://github.com/Kruk2/jasna/issues/641).

## Run

```bash
python -m jasna                                    # GUI
python -m jasna --input in.mp4 --output out.mp4    # CLI (see docs/en/cli.md)
```

`JASNA_DECODE_BACKEND=vali|pyav-hw|pyav-sw` forces a decoder on the CLI (the GUI
has **Video Decoder** in the Expert view); the default `auto` prefers VALI on NVIDIA.

## Tests

```bash
python -m pytest
```

`PYTHON=python scripts/check.sh` is the quick check before a commit: it runs
`ruff check` (the `dev` extra installs ruff) and the fast CPU-only tests.

GUI tests need a screen; on a headless or locked desktop run them under
`xvfb-run -a -s "-screen 0 1920x1080x24"` (the default 640x480 screen cuts
off footer widgets). GPU tests need the matching GPU.

The suite passes on NVIDIA and AMD hosts and in a public checkout without the
protection submodule. A test of NVIDIA-only behavior that mocks the GPU takes the
`nvidia_vendor` fixture (`tests/conftest.py`); tests that need TensorRT, NVDEC,
NVFP4 or the protection source skip when they are missing.

On an idle AMD GPU, run the driver memory cleanup check explicitly:

```bash
JASNA_TEST_AMD_VRAM_CLEANUP=1 python -m pytest -q -s tests/test_amd_vram_cleanup_gpu.py
```

It fills most VRAM with a synthetic marker, kills that process, and scans new
HIP allocations in a fresh process. A pass applies only to the tested driver and GPU.

## CUDA kernels

`jasna/media/*.cu` are prebuilt into committed binaries next to them, so
running Jasna needs no GPU compiler: a `.fatbin` for NVIDIA and a `.hipfb`
offload bundle for AMD (same source, loaded through the HIP module API on Linux
and Windows). After editing a `.cu`, rebuild both. The fatbin needs CUDA 13 and
`g++-15` (override with `CCBIN=`); the bundle needs ROCm's `hipcc` (override with
`HIPCC=`), e.g. on the AMD test machine:

```bash
scripts/build_fatbins.sh        # every kernel
scripts/build_fatbins.sh cas    # just jasna/media/cas.cu
scripts/build_hipfbs.sh         # every kernel, all AMD targets
scripts/build_hipfbs.sh cas
```

`build_hipfbs.sh` reads the AMD targets from
`accelerator.HIP_KERNEL_ARCHITECTURES` (`PYTHON=` picks an interpreter with Torch;
`tests/test_cuda_kernel.py` checks the committed bundles). Release builds must
ship every new kernel.
Every
kernel needs a Torch equivalent: AMD GPUs outside the bundle and CPU use it, and
the tests use it as the reference. The GPU parity tests run on whichever vendor
the machine has.

Three AMD paths run Triton kernels compiled ahead of time, on Linux and Windows
alike: the BasicVSR++ propagation step
(`restorer/basicvsrpp_fused_body.py`), the RF-DETR segmentation-head blocks
(`mosaic/rfdetr_fused_head.py`) and the LTX VAE kernels
(`models/ltx_vae/{na,diffusion,layout}_hip.py`). The BasicVSR++ and RF-DETR Triton sources sit next to their build scripts
(`scripts/basicvsrpp_triton.py`, `scripts/rfdetr_triton.py`), the LTX VAE ones
next to their launchers (`models/ltx_vae/{na,diffusion,layout}_triton.py`;
NVIDIA also runs `na_triton` JIT); `scripts/build_basicvsrpp_hipfbs.py`, `scripts/build_rfdetr_hipfbs.py` and
`scripts/build_ltx_vae_hipfbs.py` list the kernels; all build through
`scripts/triton_hipfb.py` (compiler: `media/triton_hip.compile_hip`, shared with
the LTX native block's AMD kernels)
on a Linux ROCm machine with the ROCm Torch + Triton venv, for
`accelerator.TRITON_HIP_ARCHITECTURES` (RDNA3, RDNA3.5, RDNA4), into
`jasna/media/*.hipfb` plus a generated launch table (`*_hip_launch.py`); commit
all of them. Each runtime module owns its kernels' Triton argument types, which
the build compiles and `cuda_kernel.aot_kernel` launches with. Shapes and tiles
are fixed (RF-DETR: 144² and 192² mask features, 256 channels); `--tune` times
tile candidates on the local GPU (current tiles were picked on a gfx1201).
Other GPUs and fp32 run the torch modules, which are the reference for the
parity tests in `tests/test_basicvsrpp_fused_body.py` and
`tests/test_rfdetr_fused_head.py`. The bundles are AMD-only.

```bash
python scripts/build_basicvsrpp_hipfbs.py          # ~1 min, all targets
python scripts/build_rfdetr_hipfbs.py              # ~30 s, all targets
python scripts/build_ltx_vae_hipfbs.py             # all targets
python scripts/build_basicvsrpp_hipfbs.py --tune   # needs an AMD GPU (same for rfdetr)
```

## Benchmarks

Run by the maintainer only, on an otherwise idle GPU. Inputs live in the
gitignored `assets/benchmark/`. Write results to
`benchmarks/<date>_<topic>.{csv,md}` and never edit an old CSV.

The release suite is one H.264 input per resolution plus the 8K VR clip,
median of three runs, with `--max-clip-size 180 --temporal-overlap 15
--secondary-restoration none`. Add `--codecs` (HEVC 10-bit and AV1) when the
change touches decode, encode or pixel formats; H.264 hides decode differences.

```bash
PYTHON=python scripts/run_benchmarks.sh benchmarks/scratch             # ~8 min
# Add --codecs for extra codecs or --scan for the GUI mosaic scan.
P=python   # the venv Python with jasna installed
$P scripts/benchmark_decode_backends.py --backends vali pyav-hw pyav-sw   # e2e per decoder
$P scripts/benchmark_scan_backends.py --backends vali                     # GUI mosaic scan
$P scripts/benchmark_releases.py --release v0.9.0=/path/to/jasna --source HEAD=. --workdir WORKDIR/releases --csv out.csv
$P scripts/benchmark_ltx_denoise.py --model undistilled --csv out.csv    # LTX denoise, trial weights
$P scripts/benchmark_ltx_decode.py --variants shipped,kitchen,eager      # LTX VAE decode
$P scripts/benchmark_ltx_encode.py --variants fp32,eager,shipped        # LTX VAE encode, real weights
$P scripts/benchmark_ltx_encode.py --peaks --variants fp32,eager+cl3d+compile,kitchen3+cl3d+compile,kitchen6+cl3d+compile,shipped
$P scripts/benchmark_ltx_encoder_convs.py --json convs.json            # Triton conv launches of the encoder head
$P scripts/benchmark_na3d.py                                             # Triton NA kernel
```

The second encode line decides a GPU's entry in `ENCODER_HEADS`
(`jasna/models/ltx_vae/video_encoder.py`): list the GPU's CUDA capability when
the fastest `kitchenN` beats the bf16 encoder (`eager+cl3d+compile`) with
latents no further from `fp32`. The third line then prints the entry's
`triton_convs`: the head convs where the Triton conv beats kitchen, each with
its fastest launch. Add `--verify` to that command to compare candidate heads
with the kitchen head on the sample clip at both canvas sizes. It selects
the fastest candidate that beats the kitchen head at both sizes and stays
within the FP32 error tolerance. The encode benchmark and this verification
use `model_weights/ltx-restore/vae.safetensors` and the checked-in
`assets/test_clip1_1080p.mp4` by default.

`scripts/memory_report.py` lists what in a Jasna log took a slower or smaller
path because of memory: reduced memory decisions, checks or plans that came out
over, and out-of-memory warnings. On a PC with plenty of VRAM and RAM the list
must be empty; `--expect-roomy` exits with status 1 when it is not.

```bash
python scripts/memory_report.py jasna.log --expect-roomy
```

`scripts/bench_common.py` holds what the benchmark scripts share: the RAM/VRAM
sampler (VRAM through `nvidia-smi`, so AMD runs report 0), frame counts, GPU
kernel timing and the measured commit.

## LTX native block

- Source-mode LTX runs the public native block (`jasna/ltx/native/`): one
  C++/CUDA call per transformer block, built on first use into the compile
  cache (~1-2 min). Without the toolchain, or on a GPU missing from the kernel
  tables, it uses the `torch.compile`/Triton path.
- `JASNA_LTX_NATIVE=0` forces `torch.compile`, for an A/B in one tree.
- `jasna.ltx.native.prebuild(dir)` builds the extension and the kernels of every
  table architecture of the build's vendor for a release (cubins per SM; under
  ROCm `.hsaco` per gfx name, gfx1100-1103/1150/1151/1200/1201); copy `dir` to `jasna/ltx/native/prebuilt/`. Shipped kernels load
  without Triton.
- Launch constants and tile tables live in `jasna/ltx/kernel_policy.py`, which
  imports no Triton; `kernels.py` and the native block both read it.
- INT8 self-attention is comfy-kitchen 0.2.38's SageAttention, vendored in
  `jasna/ltx/native/sage_attention/` (bf16, unmasked subset; provenance and
  edits in its `NOTICE`). It compiles with comfy-kitchen's nvcc flags
  (`--use_fast_math` must not reach `glue.cu`) and must stay bit-identical with
  `comfy_kitchen.int8_attention` (`tests/test_ltx_native_gpu.py`). Re-vendor it
  when the torch path's comfy-kitchen pin changes.
- AMD (Linux ROCm with Triton) builds the same sources: `gpu_runtime.h` maps
  the CUDA spellings, hipcc compiles `glue.cu` and comfy-kitchen 0.2.38's HIP
  INT8 attention (`sage_attention_hip/`, bit-identical with
  `comfy_kitchen.int8_attention` there) into objects, and the host compiler
  builds `block.cpp` (nothing is hipified). INT8 only, AMD tiles by gfx name,
  INT8 cross-attention and the gated-quantize epilogue as the AMD torch path.
  The q/k norm and RoPE run inside comfy-kitchen's Q/K quantization
  (`norm_rope_quant.hip`, compiled with its `quant_qk_int8.hip`); its codes must
  stay equal to `glue.cu`'s `norm_rope` followed by the vendored quantizer.
  `PYTORCH_ROCM_ARCH` picks the gfx targets (default: this GPU). Without
  Triton (Windows ROCm) the block needs shipped kernels; checked on Linux with
  Triton blocked. The Windows extension build (MSVC + HIP SDK flags) is
  untested.
- Release packaging keeps the vendored kernels' `NOTICE` in `licenses/`.
- A change to any path must be compared with identical weights, inputs, seeds
  and warmed caches.
- GPU-qualified on SM 12.0 (RTX 5090), SM 8.9 (RTX 4090), SM 8.6 (RTX 3090),
  SM 7.5 (RTX 2080 Ti) and gfx1201 (Radeon AI PRO R9700). Below SM 12.0 it is INT8 only: plain Triton GEMMs on
  SM 8.x, cuBLAS INT8 GEMMs with the Triton epilogue on SM 7.5. Cubins for
  another SM do not by themselves establish support.

## Release checklist

1. Same version in `pyproject.toml`, `jasna/__init__.py`, the git tag and
   `RELEASE_SOURCES.md`; that file must match the PyAV, VALI, FFmpeg, Python
   and other dependency revisions used by the build.
2. The unpacked package contains `LICENSE`, `LICENSING.md`, `NOTICE`,
   `RELEASE_SOURCES.md`, `assets/THIRD_PARTY_*.md` and `licenses/`.
3. Every bundled model hash matches `assets/THIRD_PARTY_MODELS.md`.
4. Upload every archive part **and** its `.sha256` to the same GitHub release.

Official release packaging is maintained separately.
