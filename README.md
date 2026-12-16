> **The only places to get a genuine License code for the supporter models are [Ko-fi](https://ko-fi.com/kruk2), [Unifans](https://app.unifans.io/c/kruk2), and for China the seller in the [Chinese README](README.zh.md#在闲鱼购买).**
>
> **支持者模型的正版许可证码只能通过 [Ko-fi](https://ko-fi.com/kruk2)、[Unifans](https://app.unifans.io/c/kruk2) 或 [闲鱼](README.zh.md#在闲鱼购买) 获取。**

[**English**](README.md) | [日本語](README.ja.md) | [中文](README.zh.md)

# <img width="32" src="https://github.com/Kruk2/jasna/blob/main/assets/jasna-logo.png?raw=true" /> Jasna

Jasna uses your GPU to restore mosaics in videos and images. Video restoration
with BasicVSR++ is free. LTX and still images are for supporters.

<img width="1280" height="820" alt="Jasna main window" src="assets/jasna-main-window.png" />

## What you need

- **NVIDIA** GTX 16-series / RTX 20-series or newer, with a recent driver
  (610+ on Windows, 580+ on Linux). GTX 10-series and older don't work.
- **NVIDIA DGX Spark** (GB10) with Ubuntu 24.04. Download `linux-arm64-nvidia`.
  RTX Super Resolution and frame generation are unavailable on Spark.
- **AMD** Radeon RX 6000 or newer (experimental). RX 7000/9000 are tested;
  RX 6000 is untested.
- A folder on a local disk, with no Chinese, Japanese, accented or other
  non-English characters in its path.

<details>
<summary>More details</summary>

- NVIDIA: your GPU needs compute capability 7.5 or higher in NVIDIA's
  [GPU table](https://developer.nvidia.com/cuda/gpus). Data-center GPUs like
  A100, H100 and B200 don't work.
- AMD: see the table below. UNet 4x secondary restoration is supported.
- CPU: needs AES instructions (AES-NI). Almost every CPU from the last 10 years
  has them. In a virtual machine, set the CPU type to `host`.
- Disk format: NTFS on Windows; ext4, Btrfs, XFS or ZFS on Linux. Network disks
  are not supported. Use an SSD; on a hard disk (HDD) Jasna starts and loads
  models slowly.
- LTX runs on NVIDIA GTX 16-series (very slow), RTX, DGX Spark and AMD Radeon
  RX 7000/9000. AMD integrated GPUs are untested. You need at least 6 GB of
  VRAM and 16 GB of RAM. On Linux, use kernel 5.8 or newer.
  LTX on WSL2 with NVIDIA GPUs is experimental.
  See [What LTX needs](docs/en/models.md#what-ltx-needs).

| AMD GPU | Jasna | LTX |
| --- | --- | --- |
| Radeon RX 9060/9070, Radeon AI PRO R9700 | yes | yes (Windows: beta) |
| Radeon RX 7600–7900, Radeon PRO W7000 | yes | yes (Windows: beta) |
| Radeon 740M/760M/780M/880M/890M, Ryzen AI Max (8050S/8060S) | yes, untested | yes, untested |
| Radeon RX 6000, Radeon PRO W6000 | yes, untested | no |
| Radeon 610M/660M/680M/820M/840M/860M | yes, untested | no |
| Radeon RX 5000, Radeon PRO W5000, RX Vega, RX 500 and older | no | no |

</details>

## Quick start

1. [Download Jasna](https://github.com/Kruk2/jasna/releases/latest) for your system and graphics card. Save **all parts** in one folder.
2. On Windows, open the file ending in `.7z.001` with 7-Zip. Extract it into a new, empty folder such as `C:\Jasna`.
   For [AMD or Linux](docs/en/gui.md#amd-and-linux-setup), check the extra setup steps first.
3. Double-click `jasna.exe` on Windows. Add a video, leave **BasicVSR++** selected and press **▶**.
4. Jasna saves the result next to the original. For example, `Sample 1.mp4` becomes `Sample 1_restored.mp4`.

**The first job takes longer.** On NVIDIA, allow 15–60 minutes for Jasna to prepare the models. Close other GPU apps during setup. On AMD, only UNet 4x needs this preparation.

Already using Jasna? See [how to update](docs/en/gui.md#updates).

## Choosing a model

- **BasicVSR++** is free and fast. Start here.
- **LTX** adds more detail and takes longer. Supporters can use it for all mosaics or just the larger ones.
  Start with [**v2 Standard**](docs/en/models.md#ltx-options).
- **Trial mode** lets you check LTX speed for free. It skips restoration.

[Compare models and processing times](docs/en/models.md#how-long-it-takes) · [Check LTX requirements](docs/en/models.md#what-ltx-needs)

## What Jasna can do

- [Choose scenes to restore](docs/en/segments.md), [scan a selected range](docs/en/segments.md#mosaic-scanning) or [let Jasna find scenes automatically](docs/en/segments.md#only-the-scenes-with-mosaics).
  Jasna can copy long stretches without mosaics at their original quality.
- [Export mosaic times and bounding boxes to JSON](docs/en/cli.md#find-mosaics-without-restoring) with `--scan-output`. Set `--scan-interval` to choose how often to check.
- [Queue videos](docs/en/gui.md#the-queue) and pick a preset for each one. Each preset can have its own [filename pattern](docs/en/gui.md#output-settings).
- [Pause and continue](docs/en/models.md#pause-and-continue) long LTX jobs. For whole videos, step 4 restarts if interrupted.
- [Upscale, sharpen or adjust colors](docs/en/advanced_processing.md), even without mosaic restoration.
- [Double the frame rate](docs/en/gui.md#frame-generation) for smoother motion on RTX 40 and 50 cards.
- [Restore VR180 videos](docs/en/vr180.md) and [still images](docs/en/models.md#still-image-restoration-sd-15).
- Watch while Jasna restores a video [in the app](docs/en/gui.md#video-player) or [in a browser](docs/en/streaming.md).

## Help and community

- [App guide](docs/en/gui.md): the queue, presets, output names, the Video
  Player and activation.
- Problem? Click **Logs** at the bottom of the app, then **Export** to save a
  log file. Attach it when you ask for help.

## Supporting the project

Jasna is free. Your support pays for training new models, mostly GPU rental.
Supporters get a License code for the supporter models:

| Support | Models |
| --- | --- |
| **$15 USD** (Ko-fi: **14 EUR**) or more in total | **UNet 4x**: makes restored areas sharper.<br>**SD 1.5**: experimental model for still images. |
| **$25 USD** (Ko-fi: **23 EUR**) | **UNet 4x** and **SD 1.5**, plus<br>**LTX**: much slower than BasicVSR++, but more detail. Includes future updates of this LTX model. |

Supporters who gave **$15 USD or more on or before 14 October 2026** get LTX for free.

**Before you choose LTX:**

- Run LTX in **Trial mode (speed test)** on your PC. It is free and shows if your GPU can
  run LTX and how long it takes. The video is not restored. See
  [What LTX needs](docs/en/models.md#what-ltx-needs).

### Where to support

License codes come **only** from here:

- [Ko-fi](https://ko-fi.com/kruk2)
- [Unifans](https://app.unifans.io/c/kruk2)
- For China: see the [Chinese README](README.zh.md#在闲鱼购买)

Anyone else selling Jasna, codes or modified files is a scam: their keys don't
work, and their files can run hidden code on your PC. Download Jasna only from
GitHub.

### How to activate

1. Support on one of the pages above. You get a **License code**.
2. In Jasna, open **Activate Jasna**, enter the License code, choose
   **This is my PC** or **Rented or shared PC** and press **Activate**.

One License code works on **3 devices at the same time**. On your own PC with
a TPM 2.0 security chip (most Windows 11 PCs), Jasna then works offline.
Elsewhere it needs internet while it uses supporter models. Details and help:
[Activate supporter models](docs/en/gui.md#activate-supporter-models). Rented
GPU: see [Cloud GPUs](docs/en/cloud.md).

Using a License code means you accept the
[supporter license terms](SUPPORTER_TERMS.md).

## Advanced usage

- [App guide](docs/en/gui.md) · [Models and speed](docs/en/models.md) · [VRAM and GPU usage](docs/en/tuning.md)
- [Segment Editor](docs/en/segments.md) · [VR180](docs/en/vr180.md) · [Video and output settings](docs/en/advanced_processing.md)
- [Command line](docs/en/cli.md) · [Cloud GPUs](docs/en/cloud.md) · [Streaming](docs/en/streaming.md) · [Benchmarks](benchmarks/)
- [Run from source](docs/en/development.md) with free BasicVSR++. Supporter models require the official release.

## Licensing

Jasna's public application source is AGPL-3.0. Models and bundled dependencies
keep their own terms. See [licensing and source availability](LICENSING.md),
[model notices](assets/THIRD_PARTY_MODELS.md) and the
[release source correspondence](RELEASE_SOURCES.md).

## Acknowledgments

- **Lada**: Jasna is inspired
  by Lada and in some places based on it. The `mosaic_restoration_1.2` model
  used by Jasna was trained by ladaapp, the author of Lada.
- **ZeLeFans**: for the VR detection model and the detailed analysis of mosaic
  shapes and VR projection.
