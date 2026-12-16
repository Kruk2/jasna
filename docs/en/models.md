# Choosing Models

## Detection model

The detection model finds the mosaics in each frame.

- **`rfdetr-v6`** (default, included): fast and good for most videos. Use
  this one if you are not sure.
- **`rfdetr-v6-large`**: better detection, but slower. Can be better for 4K.
  It is a separate download. Take the file for your GPU and put it in
  `model_weights/`. Jasna finds it automatically.
  - NVIDIA:
    [rfdetr-v6-large.onnx](https://github.com/Kruk2/jasna/releases/download/0.1/rfdetr-v6-large.onnx)
  - AMD:
    [rfdetr-v6-large.pt](https://github.com/Kruk2/jasna/releases/download/0.1/rfdetr-v6-large.pt)
- **`rfdetr-vr-v1`** (included): best for VR180 videos.
- **`zelefans-vr-yolo-v2`** (separate download): another VR180 model.
- **Lada YOLO** models: can be better for 2D animation.

On AMD, RF-DETR is slower than on NVIDIA. If speed is more important than
detection quality, use `lada-yolo-v4`.

Each model uses its own best threshold. Lower **Detection Threshold** (in the
**Detection** tab, or `--detection-score-threshold`) if mosaics are missed;
raise it if normal areas get restored.

```bash
jasna --input input.mp4 --output output.mkv --detection-model rfdetr-v6
```

In the [Segment Editor](segments.md) you can choose another detection model
for each video.

## Restoration model

| | **BasicVSR++** (default) | **LTX** |
| --- | --- | --- |
| Speed | Fast | Slower, depending on the video and GPU |
| Quality | Good | More detail, more natural |
| GPU | Every supported GPU | NVIDIA or supported AMD GPUs (Windows AMD LTX: beta) |
| Cost | Free | For supporters ([Supporting the project](../../README.md#supporting-the-project)) |

LTX estimates what the mosaic hides, so fine details and brief movements can
look different or disappear. To check which areas Jasna detected,
[scan the video](segments.md#mosaic-scanning) and turn on **Show masks in preview**.

Use LTX for the videos or scenes you care about most. Before you choose it, run
**Trial mode** to see if your PC can run it and how long it takes. Pick it in the
**Model** tab, or:

```bash
jasna --input input.mp4 --output output.mkv --restoration-model-name ltx
```

### What LTX needs

- **License**: a License code that includes LTX ($25 USD, also gives UNet 4x and SD 1.5, see
  [Supporting the project](../../README.md#supporting-the-project)). Without
  one, the app offers **Trial mode** instead (see below); the CLI stops with
  an error.
- **GPU**: NVIDIA RTX 30, 40 or 50-series. RTX 20-series should work, but
  only the RTX 2080 Ti was tested. GTX 16-series works, but very slowly.
  DGX Spark (GB10) runs LTX on Ubuntu 24.04 with the `linux-arm64-nvidia` build.
  AMD Radeon RX 7000/9000 and Radeon AI PRO R9700 work on Linux; on Windows
  AMD is in **beta**. AMD integrated GPUs are untested. See the
  [AMD GPU table](../../README.md#what-you-need).
- **VRAM**: 6 GB minimum. More VRAM is faster: on smaller cards parts of the
  model are kept in system RAM.
- **System RAM**: 16 GB minimum (LTX uses about 10 GB).
- **Linux**: kernel 5.8 or newer (`uname -r` shows it). Older systems, such as
  some NAS systems, can't run LTX.
- **WSL2**: experimental on NVIDIA GPUs. Extract Jasna to the Linux filesystem,
  for example `~/jasna`. Trial mode can work even if LTX restoration fails.
- **Disk**: the model is not bundled. Jasna asks before downloading it the
  first time you start an LTX job, and downloads only the model you picked:

  | Model | Download |
  | --- | ---: |
  | Standard Quality (default) | about 15 GB |
  | Fast mode | about 9 GB |
  | Good Quality or a v1 model, on top | about 13 GB more each |

  If Hugging Face can't be reached (for example in China), Jasna uses
  hf-mirror.com automatically. If the download stops, start it again: it
  continues where it stopped. Download still fails? See
  [Downloading LTX yourself](#downloading-ltx-yourself).

LTX does not work with streaming. Denoising is
turned off with LTX, and of the secondary restorations only RTX Super Res works.
With **LTX only for big mosaics** (`--ltx-auto-split`), denoising works on
the smaller mosaics that BasicVSR++ restores.

### Pause and continue

Press **Ⅱ** to pause LTX or most range jobs. Press **▶** to continue, even
after restarting Jasna. If the video is missing from the queue, add it again
with the same output and settings. In the CLI, repeat the same command.

If you see **■** instead, stopping means starting over. This includes some
[BasicVSR++ range jobs](segments.md#working-directory).

When you resume, Jasna checks the saved LTX results first. **Checking saved work** shows how far this check has progressed. On long videos it can take a few minutes.

If you pause during **step 4 (Saving)**, Jasna keeps the results of steps 1–3.
For a whole video, step 4 restarts from the first frame. With ranges, Jasna
keeps finished parts and starts the unfinished part over.

If you changed the input or settings, or updated Jasna, it asks before
starting over (in the app, see
**Outdated Progress** in [the queue](gui.md#the-queue)). Changing only codec,
quality, color LUT or sharpening keeps the saved LTX work and redoes the rest.
BasicVSR++ jobs without ranges do not resume.

### Downloading LTX yourself

<details>
<summary>Show files and download links</summary>

If the download in Jasna keeps failing, get the files in your browser from
[huggingface.co/Kruk2/ltx-restore](https://huggingface.co/Kruk2/ltx-restore/tree/0.13.0)
(or [hf-mirror.com](https://hf-mirror.com/Kruk2/ltx-restore/tree/0.13.0)).
For Jasna 0.12, use the `0.12.1` branch; for 0.11.3 or older, the `main` branch.
You need the file of the model you picked plus its VAE files (4 files for Basic Quality v1, 3 for the
others).

| You picked | Files |
| --- | --- |
| Standard Quality | `ltx-restore-alpha2-distill2-int8.safetensors.enc` |
| Standard Quality + Fast mode | `ltx-restore-alpha2-distill2-nvfp4.safetensors.enc` |
| Good Quality | `ltx-restore-alpha2-distill4-int8.safetensors.enc` |
| Good Quality + Fast mode | `ltx-restore-alpha2-distill4-nvfp4.safetensors.enc` |
| Standard or Good Quality v1 | the same name with `alpha1` instead of `alpha2` |
| Basic Quality v1 | `ltx-restore-alpha1-distill1-int8.safetensors.enc` |
| Basic Quality v1 + Fast mode | `ltx-restore-alpha1-distill1-nvfp4.safetensors.enc` |
| High Quality v1 | `ltx-restore-alpha1-distill8-int8.safetensors.enc` |
| High Quality v1 + Fast mode | `ltx-restore-alpha1-distill8-nvfp4.safetensors.enc` |
| Top Quality v1 | `ltx-restore-alpha1-int8.safetensors.enc` |
| Top Quality v1 + Fast mode | `ltx-restore-alpha1-nvfp4.safetensors.enc` |
| VAE, Basic Quality v1 | `vae.safetensors.enc`, `vae-encoder-half.safetensors.enc` and `vae-decoder-max.safetensors.enc` |
| VAE, any other model | `vae.safetensors.enc` and `vae-decoder-full.safetensors.enc` |

Picked another **LTX Encoder** or **LTX Decoder**? Get `vae-encoder-half`, `vae-encoder-max`
(Full is `vae.safetensors.enc`) or `vae-decoder-full`, `vae-decoder-half`, `vae-decoder-max`
(`.safetensors.enc`) to match.

Put them all in `model_weights/ltx-restore` inside your Jasna folder (create the
`ltx-restore` folder if it is missing). Keep the file names exactly as they are,
including `.enc`. Start the LTX job again; Jasna will not ask to download.

</details>

### LTX options

- Under **Model**, start with **v2 Standard** (Standard Quality, the default). The menu compares
  each model's speed with this one. **v2 Good** (Good Quality) adds a little detail and takes
  about 1.5 times as long. Use `--restoration-model-name ltx` for Standard or `ltx-4step` for Good.

  The older **v1** models appear below the line. Most videos look better with v2.
  **Advanced** adds **v1 Basic**, about 1.7x faster but softer. **Expert** adds **v1 Standard**
  and **v1 Good** (same speed as their v2 versions), **v1 High** (about 2.5x slower than v2 Standard)
  and **v1 Top** (about 5x slower). Their CLI names in order are `ltx-basic`, `ltx-v1`,
  `ltx-4step-v1`, `ltx-8step` and `ltx-undistilled`.
- **Fast mode** (RTX 50-series and DGX Spark) speeds up the LTX step and uses a smaller download. You may lose a little detail. Use `--ltx-fast`.
- **Sharper large mosaics**: more detail on big mosaics (close-ups, 4K).
  Most videos have some, so a whole video can take up to about 3x longer. Needs about 9 GB of free VRAM, so 12 GB cards can use it;
  otherwise Jasna restores them normally. CLI: `--ltx-large-canvas`.
- **LTX Overlap** (**Expert** view): frames shared between the chunks LTX
  restores, `17` by default. Fewer is faster when a mosaic stays on screen for
  more than 4 seconds; `33` is the older mode with more overlap. CLI:
  `--ltx-overlap 33`.
- **Seed** (**Expert** view): a different seed gives a slightly different result; the same seed
  gives the same result. CLI: `--ltx-seed 7`.
- **Trial mode**: runs LTX at full speed without the model or a license, so
  you can see how fast it is on your PC. The video is **not** restored.
  CLI: `--ltx-trial`.
- **LTX only for big mosaics**: big mosaics get LTX, the small ones the faster
  BasicVSR++. A mosaic is big when its longest side, at its biggest, is at least
  this share of the video height (a video taller than 1080p counts as 1080p, so
  BasicVSR++ only gets mosaics it restores at full detail). On by default at 9%. Saves time on videos with
  many small mosaics. CLI: `--ltx-auto-split 9`; `0` turns it off.
- **LTX Encoder** and **LTX Decoder** (**Expert** view): leave them on **Auto**. **Max** is
  faster but a little softer. If Basic Quality v1 looks too soft, set both to **Full**. Another
  choice is downloaded when you press Start. CLI: `--ltx-vae-encoder` and `--ltx-vae-decoder`.

To preview LTX, open the [Segment Editor](segments.md), select a range,
choose LTX and turn on **Restore preview**. The Video Player always uses
BasicVSR++.

### How long it takes

The [0.12.4 tests](../../benchmarks/2026-11-24_ltx_gpus_30min.md) used Standard Quality
on Linux. These estimates for **one hour of 1080p video** are based on a 30-minute
sample with mosaics visible about 60% of the time.

| GPU | Default | Sharper large mosaics | Fast mode |
| --- | ---: | ---: | ---: |
| RTX 5090 | about 40 min | about 50 min | about 35 min |
| RTX 5080 | about 1 h 5 min | about 1 h 25 min | about 55 min |
| RTX 4080 | about 1 h 15 min | about 1 h 40 min | not available |
| RTX 3090 | about 1 h 45 min | about 2 h 15 min | not available |

Fast mode cut the total time by about 10% on this sample. The first run
takes longer. Try **Trial mode** on your own video for a better estimate.

In a [separate 0.13.1 test](../../benchmarks/2026-12-13_ltx_linux_nvidia_0.13.0_vs_0.13.1.md),
four short videos took 28–55% less time than in 0.13.0 on one Linux RTX 5090.

### No restoration model

Pick **None** in the **Model** tab when you only want to improve the whole
video: frame generation, upscaling, a color LUT or sharpening. Jasna then
doesn't look for mosaics or restore them, so it loads no restoration model.

```bash
jasna --input input.mp4 --output output.mkv --restoration-model-name none --frame-generation 2x
```

Deinterlacing an interlaced video and 60 → 30 FPS count too. With none of
those on, Jasna only encodes the video again with your output settings: a quick
way to compare codecs and quality values. Ranges and streaming need a
restoration model.

A job that only upscales stops with "Nothing to do" when the video is already
as tall as the upscale height.

## Secondary restoration

Jasna restores each mosaic as a 256x256 picture. On big mosaics, close-ups and
4K video this can look blurry. A secondary model makes this picture bigger
(512x512 or 1024x1024) before it goes back into the frame, so the result is
sharper.

UNet 4x works on NVIDIA and supported AMD GPUs. RTX Super Res and Topaz TVAI
require NVIDIA.

- **UNet 4x** (for supporters): quality close to TVAI `iris-2`, and faster than
  TVAI. See
  [Supporting the project](../../README.md#supporting-the-project).
- **RTX Super Res** (free): very fast, nothing to install. Quality is
  OK. Some videos flicker, so test a short clip first.
- **Topaz TVAI**: similar to UNet 4x, but very slow. Needs
  [Topaz Video](https://www.topazlabs.com/topaz-video), which is paid and
  Windows only. Use the `iris-2` model.

With LTX, only RTX Super Res works, and only on large mosaics. Example:
`jasna --input input.mp4 --output output.mkv --restoration-model-name ltx --secondary-restoration rtx-super-res`

```bash
jasna --input input.mp4 --output output.mkv --secondary-restoration unet-4x
```

For TVAI, set the environment variables `TVAI_MODEL_DATA_DIR` and
`TVAI_MODEL_DIR` to your Topaz Video model folders, like below. `--tvai-args`
changes other Topaz settings.

<img width="505" height="37" alt="Topaz Video environment variables" src="https://github.com/user-attachments/assets/e19ced9d-d549-4e85-b20f-888e42466f1d" />

### Speed and VRAM comparison

Time and VRAM for two 1080p videos:

| Secondary type           | Sample 1 1080p    | Sample 2 1080p    |
| ------------------------ | -----------------:| -----------------:|
| No secondary             | 22s / 10.0 GB VRAM | 11s / 10.7 GB VRAM |
| UNet 4x                  | 29s / 12.5 GB VRAM | 14s / 12.6 GB VRAM |
| RTX Super Res            | 25s / 11.7 GB VRAM | 13s / 11.4 GB VRAM |
| TVAI (2 workers, Iris-2) | 52s / 12.1 GB VRAM | 24s / 12.4 GB VRAM |

## Still-image restoration (SD 1.5)

For images, Jasna uses a different model: a trained Stable Diffusion 1.5
model. Add an image to the queue (or give it to the CLI) and Jasna uses this
model automatically:

```bash
jasna --input photo.png --output restored.png
```

- For supporters. One License code can include SD 1.5, UNet 4x and LTX. See
  [Supporting the project](../../README.md#supporting-the-project).
- Not included in the download. It is about **6.9 GB**. Jasna asks before it
  downloads it from
  [huggingface.co/Kruk2/sd-15-jav](https://huggingface.co/Kruk2/sd-15-jav).
- Needs about **7 GB of VRAM**, a bit more for big 4K images.

This model is experimental. Results change a lot from image to image, but some
are very good. Make a few versions and keep the best one:

```bash
jasna --input photo.png --output restored.png --sd15-variants 4
```

To try seeds one by one in the GUI, use
[Process images interactively](gui.md#images-one-by-one). All options
(`--sd15-steps`, `--sd15-strength`, `--sd15-seed`, ...) are in the
[CLI reference](cli.md#sd-15-image-restoration).
