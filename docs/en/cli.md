# CLI Reference

The command line does almost everything the GUI does. Only the Video Player,
LTX seed previews, mask suggestions, interactive image mode, the job history
and a preset per queued video are GUI-only.
`jasna --help` always shows all options. This page explains them and gives
examples.

The first start after an install or update takes longer, because Jasna checks
its files first.

```bash
# Single video
jasna --input input.mp4 --output output.mkv

# Still image (routes to SD 1.5 automatically)
jasna --input photo.png --output restored.png

# Whole folder (images first, then videos)
jasna --input input_folder --output output_folder
```

On Windows the CLI is the same file as the app: `jasna.exe --input ...`.

## Windows temporary files

Jasna can keep its temporary files on a RAM disk, for example ImDisk (NTFS).
This spares your SSD. Set `TMP` and `TEMP` before starting Jasna:

```powershell
$env:TMP = 'Z:\Temp'
$env:TEMP = 'Z:\Temp'
.\jasna.exe --version
```

`--working-directory` sets the folder for range and LTX files separately.

## General

| Option | Default | Notes |
| ------ | ------- | ----- |
| `--version` | — | Print the Jasna version and exit. |
| `--update` | — | Install an available update after Jasna closes, or show where to download the full release. |
| `--input` | — | Video, image, or folder. |
| `--output` | — | Output file, or output folder when `--input` is a folder. `-` sends the video to another program; see [Piping to another encoder](#piping-to-another-encoder). |
| `--output-pattern` | `{original}_out` | Name for each output in a folder job; `{original}` is the input name. |
| `--device` | `cuda:0` | GPU selection. AMD cards use the same `cuda:N` names through ROCm. On NVIDIA, Jasna hides the other cards from everything it runs. |
| `--batch-size` | `4`, AMD `8` | Detection batch size. |
| `--fp16` / `--no-fp16` | on | Half precision: less VRAM, often faster, no visible quality loss. |
| `--log-level` | `error` | `debug`, `info`, `warning`, `error`. |
| `--no-progress` | off | Disable the progress bar. |

## Restoration

| Option | Default | Notes |
| ------ | ------- | ----- |
| `--restoration-model-name` | `basicvsrpp` | Video restoration model: `basicvsrpp` (fast), `ltx` (Standard Quality LTX: more detail, much slower; recommended), `ltx-4step` (Good Quality: a bit more detail than `ltx`, about 1.5x slower) or `none` (no mosaic restoration; only improves the whole video, see [No restoration model](models.md#no-restoration-model)). Older v1 LTX models: `ltx-basic` (Basic Quality v1: about 1.7x faster than `ltx`, softer), `ltx-v1` (Standard Quality v1), `ltx-4step-v1` (Good Quality v1), `ltx-8step` (High Quality v1: about 2.5x slower than `ltx`) and `ltx-undistilled` (Top Quality v1: about 5x slower). `ltx` and `ltx-4step` look better on most videos. See [Choosing models](models.md#restoration-model). |
| `--restoration-model-path` | `model_weights/lada_mosaic_restoration_model_generic_v1.2.pth`, or `model_weights/ltx-restore` for LTX | Restoration weights (a folder for LTX). |
| `--ltx-fast` / `--no-ltx-fast` | off | Speeds up the LTX step with slightly less detail. Available on RTX 50-series GPUs and DGX Spark. |
| `--ltx-large-canvas` / `--no-ltx-large-canvas` | off | LTX: more detail on large mosaics. Most videos have some, so a whole video can take up to about 3x longer. For the VRAM it needs, see [LTX options](models.md#ltx-options). |
| `--ltx-overlap` | `17` | LTX: frames shared between the chunks LTX restores: `17`, `25`, `33`, `41` or `49`. Fewer is faster when a mosaic stays on screen for more than 4 seconds; `33` is the older mode with more overlap. |
| `--ltx-vae-encoder` | `auto` | LTX: how LTX reads the video: `full` (sharpest, slowest), `half` (faster) or `max` (fastest, a little softer). `auto`: `half` for `ltx-basic`, `full` for the others. Same as **LTX Encoder** in the app. |
| `--ltx-vae-decoder` | `auto` | LTX: how LTX turns its result back into video: `full`, `half` or `max`, as above. `auto`: `max` for `ltx-basic`, `full` for the others. Same as **LTX Decoder** in the app. |
| `--ltx-seed` | `20260923` | LTX: another seed gives a slightly different result; the same seed repeats it. |
| `--ltx-trial` / `--no-ltx-trial` | off | LTX: test the speed without the model or a license. The video is not restored. |
| `--ltx-auto-split` | `9` | Use LTX when the longest side of a mosaic reaches this percentage of the video height. Count heights above 1080 as 1080. BasicVSR++ handles smaller mosaics. `0` restores every mosaic with LTX. `--denoise` works on the small ones. See [LTX options](models.md#ltx-options). |
| `--compile-basicvsrpp` / `--no-compile-basicvsrpp` | on | Prepares BasicVSR++ for your GPU: about 3x faster, almost no extra VRAM. The first run takes 15–60 minutes. NVIDIA only. See [Tuning](tuning.md). |
| `--max-clip-size` | `90` | Frames restored together. Bigger is steadier and faster but uses more VRAM. Use the biggest that fits. |
| `--temporal-overlap` | `8` | Frames shared by neighboring clips, to hide flicker where they meet. `8`–`20` works well; must be less than half of `--max-clip-size`. BasicVSR++ only. |
| `--denoise` | `none` | Removes noise in restored areas: `low`, `medium`, `high`. |

The `--ltx-*` options need an LTX model: `--restoration-model-name ltx-basic`, `ltx`, `ltx-v1`, `ltx-4step`,
`ltx-4step-v1`, `ltx-8step` or `ltx-undistilled`.
`--no-compile-basicvsrpp` works only with `basicvsrpp` or `--ltx-auto-split`.

## Detection

| Option | Default | Notes |
| ------ | ------- | ----- |
| `--detection-model` | `rfdetr-v6` | Installed models are discovered from `model_weights/`; `rfdetr-v6` (fast), `rfdetr-vr-v1` (VR180) and `lada-yolo-v4` are bundled; `rfdetr-v6-large` and `zelefans-vr-yolo-v2` are optional downloads. See [Models](models.md). |
| `--detection-model-path` | auto | Defaults to `model_weights/<detection-model>` with the right file type for your card: RF-DETR uses `.onnx` on NVIDIA and `.pt` on AMD; YOLO always uses `.pt`. |
| `--detection-score-threshold` | auto | From `0` to `1`. Defaults to the model's recommended value (`rfdetr-v6`: 0.35, `rfdetr-v6-large` and `rfdetr-vr-v1`: 0.40, YOLO models: 0.25). Lower it when mosaics are missed; raise it when normal areas get falsely detected. |
| `--max-detection-gap` | `2` | Fill detection dropouts up to N frames when the mosaic reappears at the same spot. `0` disables. LTX always fills dropouts of up to 3 frames; values above 3 apply to LTX too. |
| `--min-detection-duration` | `2` | Drop detections shorter than N frames as false positives; those frames stay unrestored. `0` disables. |
| `--scene-detection` | on | Detect hard scene cuts and end all tracked mosaic clips at the cut, so no clip spans two shots. Disable with `--no-scene-detection`. |

### Find mosaics without restoring

`--scan-output` writes mosaic times and positions to JSON without restoring
the video. It uses your detection model and `--detection-score-threshold`.
By default, it checks one frame per second. For brief appearances, try
`--scan-interval 0.25` to check every quarter second or `0` to check every frame.

```bash
jasna --input video.mp4 --scan-output video.scan.json --scan-interval 0.25
```

`--scan-interval` only works with `--scan-output`. Jasna rounds the interval
to the nearest whole number of frames (at least one) for each video.
The JSON field `interval` gives the resulting interval in seconds.

The file holds `jasna` (version), `input`, `duration`, `fps`, `width`, `height`,
`detection_model`, `detection_score_threshold`, `interval` (seconds between
checks), `samples` (each checked frame: time `t`, best `score`, and `size` of its
biggest mosaic as a share of the video height, one eye's height for VR) and `ranges` (`start` and `end` in
seconds, as `--segments` takes them, and `max_size`). Every sample keeps its
`score`, so you can try a higher threshold without scanning again. `size` and
`boxes` only count mosaics above the scan's `detection_score_threshold`, so scan
again to try a lower one.

Samples with detections also have `boxes`, ordered by longest side, largest
first. Each box is `[left, top, width, height]` as fractions of the full
frame, including both eyes in VR. The boxes come from a 160×90 scan mask,
so positions are approximate and touching areas can share a box.

```json
{"t": 13.013, "score": 0.93, "size": 0.2, "boxes": [[0.4, 0.5, 0.1, 0.2]]}
```

With a folder as `--input`, `--scan-output` is a folder that gets one
`<video name>.scan.json` per video; images are skipped. Not with `--output` or
restore options such as `--codec`, `--segments` or `--restoration-model-name`.

## Secondary restoration

| Option | Default | Notes |
| ------ | ------- | ----- |
| `--secondary-restoration` | `none` | `unet-4x` (NVIDIA or AMD), `tvai`, or `rtx-super-res` (NVIDIA). See [Models](models.md). |
| `--rtx-scale` | `4` | RTX Super Res upscale factor (`2` or `4`). BasicVSR++ only: LTX always uses `2`. |
| `--rtx-quality` | `high` | `low`, `medium`, `high`, `ultra`. |
| `--rtx-denoise` | `medium` | `none`, `low`, `medium`, `high`, `ultra`. |
| `--rtx-deblur` | `none` | `none`, `low`, `medium`, `high`, `ultra`. |
| `--tvai-ffmpeg-path` | Topaz default install path | Path to Topaz Video `ffmpeg.exe` (Windows only). |
| `--tvai-model` | `iris-2` | e.g. `iris-2`, `prob-4`, `iris-3`. |
| `--tvai-scale` | `4` | Output size is `256*scale`; `1` = no scale. |
| `--tvai-args` | see `--help` | Extra `tvai_up` parameters. |
| `--tvai-workers` | `2` | Parallel TVAI ffmpeg workers. |
| `--tvai-denoise` | off | Remove noise before the Topaz model runs. Slower, uses more VRAM. |

## Upscale whole video

| Option | Default | Notes |
| ------ | ------- | ----- |
| `--upscale` | `none` | `span` (fast, NVIDIA or AMD), `realplksr` (more detail, slower, NVIDIA or AMD), `rtx-super-res` (NVIDIA) or `dlss5` (Windows, RTX 40 or 50; RTX 30 works but is very slow; downloaded on first use). See [Advanced processing](advanced_processing.md#upscale-the-whole-video). |
| `--upscale-height` | `2160` | Any even height from `480` to `4320`, such as `1080`, `1440` or `2160`. Videos already this tall are not upscaled. |
| `--upscale-strength` | `1.0` | 0–1. Lower mixes in a plain resize. |
| `--upscale-rtx-quality` | `high` | `low`, `medium`, `high`, `ultra`. |
| `--upscale-rtx-denoise` | `none` | `none`, `low`, `medium`, `high`, `ultra`. |
| `--upscale-rtx-deblur` | `none` | `none`, `low`, `medium`, `high`, `ultra`. |
| `--upscale-dlss5-preset` | `m` | `default`, `j`, `k`, `l`, `m`: the DLSS upscaling model. |
| `--upscale-dlss5-style` | `default` | `default`, `natural`, `cinematic`. |
| `--upscale-dlss5-intensity` | `1.0` | How strongly DLSS 5 reworks lighting and surfaces, 0–2. |

## SD 1.5 image restoration

Still images route here automatically; `--restoration-model-name` is video-only.

| Option | Default | Notes |
| ------ | ------- | ----- |
| `--image-restoration-model-name` | `sd-15-jav` | Only current value. |
| `--sd15-steps` | `25` | How many times the picture is refined. More can add detail, but is slower. |
| `--sd15-strength` | `0.6` | How much the mosaic area is redrawn, up to `0.7`. Higher fixes heavy mosaics but may look less like the original. |
| `--sd15-freeu` / `--no-sd15-freeu` | on | Often makes shapes sharper. Turn off if you see harsh edges. |
| `--sd15-seed` | `0` | Seed. The same seed and settings repeat the same result. |
| `--sd15-variants` | `1` | Saves N versions as `name_v1` … `name_vN` (seeds `seed` … `seed+N-1`). Pick the best one yourself. |

## VR

| Option | Default | Notes |
| ------ | ------- | ----- |
| `--vr-mode` | `auto` | `auto`, `off`, `sbs`, `sbs-fisheye`, `tb`. See [VR180](vr180.md). |

## Continuing jobs

Repeat the same command to continue from saved work. LTX and most range jobs
can resume. See [Pause and continue](models.md#pause-and-continue).

## Encoding

| Option | Default | Notes |
| ------ | ------- | ----- |
| `--codec` | `hevc` | `hevc`, `h264`, `av1`, `ffv1` (lossless) or `prores` (ProRes 422 HQ) for offline output. HLS streaming always uses H.264. |
| `--video-encoder` | `gpu` | `gpu` encodes on the graphics card, or on the CPU when the card can't encode the codec. `cpu` always uses the CPU: slower, works on every PC. See [Video encoder](advanced_processing.md#video-encoder). |
| `--cq` | GPU/codec-specific | Video quality. Lower is better quality and a larger file. NVIDIA defaults: H.264 25, HEVC 28, AV1 35. AMD defaults: H.264 24, HEVC 25, AV1 16. CPU encoder: H.264 20, HEVC 22, AV1 30. |
| `--encoder-settings` | — | Advanced settings as a JSON object or comma-separated `key=value` pairs, e.g. `{"rc-lookahead":32}` or `rc-lookahead=32,bf=4`. See below. |
| `--split-encode` | off | Split each frame over the 2 or 3 video encoders of NVIDIA cards that have more than one (for example RTX 4090 and 5090). Much faster at 8K and other very large videos, slightly lower quality for the same file size. Only NVIDIA with HEVC or AV1; other encoders ignore it. Also in the app: **Split Encoding** in the **Output** tab (**Expert** view). See [Split encoding](advanced_processing.md#split-encoding). |
| `--lut` | — | `.cube` color LUT (1D or 3D) applied as the video is written. Also in the app: **Color LUT** in the **Output** tab. |
| `--sharpen` | `0` | Sharpen the picture before encoding, from `0` (off) to `1` (strongest). Matches ffmpeg's `cas` filter, so no second pass is needed. See [Advanced processing](advanced_processing.md). |
| `--deinterlace` | `off` | `fast` removes the comb lines of interlaced video while reading it; `double` also makes a frame of each field (smoother motion, twice the frames, about twice as long); `off` keeps them. Only interlaced videos are changed. Interlaced videos can't be restored in parts with `--segments`. See [Advanced processing](advanced_processing.md#interlaced-video). |
| `--retarget-high-fps` | auto | 60 → 30 FPS (and 59.94 → 29.97) by keeping every second frame. `auto`: only with LTX; `on`: every model; `off`: keep the full rate. Other rates unchanged; audio stays in sync. With `--segments`, `auto` keeps the full rate and `on` is not allowed. Not with `--stream`. |
| `--frame-generation` | `none` | `2x` doubles the frame rate for smoother motion with NVIDIA RTX Video Frame Generation. Needs an RTX 40-series or newer GPU. Audio and length stay the same. Not available with `--stream` or `--segments`. |
| `--fmp4` | off | Play `.mp4`/`.mov` output while it is still being made; it also survives an interrupted job. Not available with `--stream` or `--segments`. See [Advanced processing](advanced_processing.md). |
| `--segments` | — | Restore only these ranges of one video, in seconds or `mm:ss`, e.g. `10-25,01:10-01:30.5`. Cannot be combined with `--stream`, `--retarget-high-fps on`, `--fmp4`, `--frame-generation`, `--deinterlace double` or `--upscale`, or with image or folder input. `auto` scans videos or folders and skips videos when the scan finds no mosaics. Some settings restore the whole video. See [Segments](segments.md). |
| `--working-directory` | output dir | Where temporary files and saved progress are written. See [Segments](segments.md). |

### Choosing a codec

- **`hevc`** (default): good quality for the file size, 10-bit. Plays on most
  modern devices. Use this if you are not sure.
- **`h264`**: plays almost everywhere (old TVs, browsers, video editors).
  8-bit only, bigger files at the same quality. Streaming always uses it.
  On the GPU it stops at 4096 pixels per side, so pick HEVC or AV1 for bigger videos like 8K VR.
- **`av1`**: smallest files at the same quality, 10-bit. Needs a newer player.
  GPUs older than NVIDIA RTX 40-series or AMD RX 7000 encode it on the CPU, which is slower.
- **`ffv1`**: lossless, 8-bit, every frame a keyframe. Very big files, for
  editing or encoding again in other programs. Always encoded on the CPU and
  takes no `--cq`. Use an `.mkv` (or `.mp4`) output; `.mov` can't hold it.
- **`prores`**: ProRes 422 HQ, 10-bit, for video editors. Large files. Always
  encoded on the CPU and takes no `--cq`. Use a `.mov` (or `.mkv`) output;
  `.mp4` can't hold it.

With `--segments`, the output always has the codec of the input. A different
`--codec` stops with an error. `--cq` and `--encoder-settings` are used only
when `--codec` (default `hevc`) is the input codec.

### Encoder settings

`--cq` is the main quality setting. Lower means better quality and a bigger
file. When you change the codec, the number is not converted.

| GPU | H.264 default | HEVC default | AV1 default | Accepted range |
| --- | ---: | ---: | ---: | --- |
| NVIDIA | 25 | 28 | 35 | 1–51 for H.264/HEVC; 1–63 for AV1 |
| AMD | 24 | 25 | 16 | H.264/HEVC: 0–51; AV1: 1–51 |
| CPU encoder (CRF) | 20 | 22 | 30 | H.264/HEVC: 0–51; AV1: 1–63 |

On NVIDIA, CQ 0 means "automatic", so Jasna needs a value of 1 or more. The
GUI keeps a separate CQ value for each codec.

`--encoder-settings` changes other encoder options. Jasna checks every key.
A key the encoder doesn't know stops the job with an error that lists the
keys it accepts:

```bash
# Higher quality (bigger file): lower CQ.
jasna --input in.mp4 --output out.mkv --cq 22

# CQ plus advanced keys
jasna --input in.mp4 --output out.mkv --cq 22 --encoder-settings "rc-lookahead=32,bf=4"
```

`cq=22` inside `--encoder-settings` still works when you don't use `--cq`.
Setting CQ in both places is an error. In the GUI, CQ can be set only with the
CQ control, not in **Custom Args**.

<details>
<summary>NVIDIA (NVENC) keys, all codecs</summary>

| Key | What it does |
| --- | ------------ |
| `cq` | Target quality for VBR. Lower = better quality and bigger file. Range 1–51 for H.264/HEVC (defaults 25/28), 1–63 for AV1 (default 35). The automatic size ceiling can make nearby values behave alike. |
| `preset` | Speed/quality trade-off, `p1` (fastest) to `p7` (best). Default `p5`. |
| `tune` | `hq` (default), `ll`, `ull`, or `lossless`. |
| `rc` | Rate-control mode: `vbr` (default), `cbr`, `constqp`. |
| `qmin` / `qmax` | Quality floor/ceiling for VBR. Defaults 17/34 (H.264/HEVC only; AV1 uses a different 0–255 QP scale and leaves these unset). |
| `init_qpI` / `init_qpP` / `init_qpB` | Initial quantizer per frame type. Default 17 (H.264/HEVC). |
| `g` | Keyframe interval in frames. Default 250. Smaller = better seeking, bigger file. |
| `bf` | Max consecutive B-frames. Default 4. |
| `b_ref_mode` | Use B-frames as references: `disabled`, `each`, `middle` (default). |
| `b_adapt` | Adaptive B-frame placement. |
| `nonref_p` | Non-reference P-frames, enabled by default. |
| `spatial_aq` / `spatial-aq` | Spatial adaptive quantization: spends more bits where the eye notices. On by default. AV1 accepts only the hyphenated spelling. |
| `temporal-aq` | Temporal adaptive quantization. On by default. |
| `aq-strength` | AQ aggressiveness, 1–15. Default 8. |
| `rc-lookahead` | Frames analyzed ahead for rate control. Default 32. |
| `lookahead_level` | Lookahead quality, 0–3. HEVC/AV1 only. On H.264 it is ignored with a warning. |
| `maxrate` / `bufsize` | Bitrate cap and VBV buffer size, in bits per second. Jasna sets these automatically from the source bitrate (see below); setting `maxrate` yourself replaces that. |
| `multipass` | Two-pass encoding: `disabled`, `qres`, `fullres`. |
| `weighted_pred` | Weighted prediction. NVENC supports it only together with `bf=0`; otherwise (and always on AV1) it is ignored with a warning. |
| `tf_level` | Temporal filtering level. |

Per-codec extras:

| Codec | Extra keys |
| ----- | ---------- |
| `hevc` | `profile` (`main10` — default; `main` gives 8-bit video for older players and devices), `tier`, `split_encode_mode` |
| `h264` | `profile` (`baseline`, `main`, `high` — default `high`), `coder` (`cabac`/`cavlc`) |
| `av1` | `tier`, `tile-rows`, `tile-columns` (parallelize decode of large frames), `split_encode_mode` |

`split_encode_mode` (`disabled`, `auto`, `forced`, `2`, `3`) splits each frame over the card's video encoders; `--split-encode` sets `forced`.

</details>

<details>
<summary>Automatic output size ceiling</summary>

`cq` aims for a fixed quality, no matter how the source was encoded. A source
with low bitrate would then come out several times bigger. To stop that, Jasna
sets `maxrate` from the bitrate of the source video, and `bufsize` to twice
that:

| Case | Ceiling |
| ---- | ------- |
| NVIDIA H.264 output | 2.0 x source video bitrate |
| Other output from an HEVC source | 1.25 x source video bitrate |
| Other combinations | 1.0 x source video bitrate |

NVIDIA H.264 gets more room, because it needs more bits to keep the restored
detail. The limit matters only for sources with low bitrate. A source with high
bitrate stays below it anyway. When the limit is hit, close CQ values can give
the same file size.

Set your own `maxrate` to replace the limit, or a very high one to turn it off.
If the source has no bitrate information, Jasna logs a warning and uses no
limit. AMD uses constant QP by default and has no limit.

</details>

<details>
<summary>AMD (AMF) keys, all codecs</summary>

| Key | What it does |
| --- | ------------ |
| `cq` | Quality value for AMF, sent as constant QP (AV1 uses a finer internal scale, so CQ is multiplied by 5). With `rc=qvbr` on H.264 it sets the QVBR level instead. Lower = better. Defaults: H.264 24, HEVC 25, AV1 16. |
| `qvbr_quality_level` | Legacy CQ alias in CLI advanced settings when `--cq` is omitted; not accepted in the GUI custom-args field. |
| `usage` | Encoder usage profile. Default `high_quality`. |
| `quality` | Speed/quality preset: `speed`, `balanced`, `quality` (default). |
| `rc` | Rate-control mode. Default `cqp`. |
| `preset` | AMF preset. |
| `g` | Keyframe interval in frames. Default 250. |
| `bf` | Max consecutive B-frames. |
| `preanalysis` | Pre-analysis pass. Off by default. |
| `maxrate` / `bufsize` | Bitrate cap and VBV buffer size, in bits per second. Set automatically from the source bitrate except in CQP mode. |
| `profile` / `level` | Codec profile and level. |

Per-codec extras:

| Codec | Extra keys |
| ----- | ---------- |
| `hevc` | `tier`, `bitdepth` (default 10; `8` or `profile=main` gives 8-bit video), `vbaq` (off by default) |
| `h264` | `coder`, `bf_ref` (B-frame references), `pa_adaptive_mini_gop` (adaptive B-frame placement), `vbaq` (off by default) |
| `av1` | `bitdepth` (default 10; `8` gives 8-bit video), `aq_mode` (off by default) |

</details>

<details>
<summary>CPU encoder keys (`--video-encoder cpu`)</summary>

| Key | What it does |
| --- | ------------ |
| `cq` | CRF: target quality. Lower = better quality and bigger file. Defaults: H.264 20, HEVC 22, AV1 30. |
| `preset` | Speed/quality trade-off. x264/x265: `ultrafast` … `medium` (default) … `veryslow`. AV1: `0`–`13`, lower is slower and better (default `8`). |
| `g` | Keyframe interval in frames. |
| `maxrate` / `bufsize` | Bitrate cap, set automatically from the source bitrate (see above). |
| `tune`, `profile`, `bf` | H.264/HEVC only. |
| `x264-params` / `x265-params` / `svtav1-params` | Any option of the encoder itself, `key=value` pairs joined with `:`, e.g. `x265-params=aq-mode=3:psy-rd=2`. |
| FFV1 | Only `level`, `slices`, `slicecrc`, `context`, `coder` and `g` (keyframe interval, default 1). |
| ProRes | Only `profile` (`proxy`, `lt`, `standard` or `hq`, the default) and `vendor` (e.g. `apl0`). |

</details>

### Piping to another encoder

`--output -` sends the video uncompressed (Y4M) to another program instead of
saving a file, so you can encode it with your own x264, x265, SVT-AV1 or FFmpeg:

```bash
jasna --input in.mp4 --output - | x265 --y4m - -o out.hevc
```

The video keeps the frame rate, 8 or 10 bits and color range of the source.
Messages and progress still show in the terminal. Upscaling, frame generation,
LUT and sharpening still work.

The pipe carries no audio. To keep it, let FFmpeg take it from the source:

```bash
jasna --input in.mp4 --output - | ffmpeg -i - -i in.mp4 -map 0:v -map 1:a? -c:v libx265 -crf 20 -c:a copy out.mkv
```

Limits: constant frame rate videos only, one video file as input, and no
`--segments`, `--stream`, `--fmp4`, `--codec`,
`--video-encoder`, `--cq`, `--encoder-settings`, `--split-encode` or `--post-export-video-command`.
LTX keeps its saved work in the current folder, or in `--working-directory`,
named after the input video.

## Streaming

| Option | Default | Notes |
| ------ | ------- | ----- |
| `--stream` | off | HLS streaming mode, no file output. Always H.264 from the GPU encoder; needs a constant frame rate video. Not with `--codec`, `--video-encoder`, `--cq` or `--encoder-settings`. See [Streaming](streaming.md). |
| `--stream-host` | `0.0.0.0` | Address to listen on. `0.0.0.0` lets other devices on your network open the player; `127.0.0.1` allows only this PC. |
| `--stream-port` | `8765` | HTTP port. |
| `--stream-segment-duration` | `4.0` | HLS segment length in seconds. |
| `--no-browser` | off | Don't open a browser window. |

## Post-export

| Option | Default | Notes |
| ------ | ------- | ----- |
| `--post-export-action` | `none` | Runs after all videos finish. `shutdown` powers off the PC right away (no countdown, unlike the GUI); `command` runs `--post-export-command`. |
| `--post-export-command` | — | Shell command for `--post-export-action command`. |
| `--post-export-video-command` | — | Shell command run after each successful video. Supports `{input}`, `{output}`, `{output_dir}`, `{output_stem}`, and `{output_suffix}`. |

```bash
jasna --input input.mp4 --output output.mkv --post-export-action shutdown
jasna --input folder_in --output folder_out --post-export-action command --post-export-command "echo done"
jasna --input folder_in --output folder_out --post-export-video-command "ffmpeg -i {output} -map 0 -map_metadata 0 -map_chapters 0 -c copy -movflags +faststart {output_dir}/{output_stem}_remuxed{output_suffix}"
```

The last example keeps the original output and writes a second, remuxed file.
To replace the file, use a script with a temporary file. `ffmpeg` must be on
`PATH`, or write its full path.

## Activation

| Option | Notes |
| ------ | ----- |
| `--license-code CODE` | Activate, then exit (or keep going if you also give `--input`). PCs with a TPM 2.0 chip then work offline; others check online while supporter models run. `JASNA_LICENSE_CODE` works too and keeps the code out of the command line; Jasna uses it only on a PC that is not activated yet. |
| `--online` | With `--license-code` or `JASNA_LICENSE_CODE`: check the license online instead of working offline. Use it on rented or shared PCs, so they never keep one device of your License code. |
| `--activation-status` | Show whether Jasna is activated and which of your devices are in use, then exit. Exits with 1 when Jasna is not activated. |

```bash
jasna --license-code "YOUR_LICENSE_CODE"
jasna --license-code "YOUR_LICENSE_CODE" --input input.mp4 --output output.mkv
jasna --activation-status
```

- If Jasna works online, the message says why. On Linux it tells you when you
  need `sudo usermod -aG tss $USER` for offline use.
- Rented GPUs (RunPod, Vast): set `XDG_CONFIG_HOME` to a private folder that
  you keep. It holds your activation, so use the same folder every run:

  ```bash
  export XDG_CONFIG_HOME=/root/jasna-config
  ./jasna --license-code "YOUR_LICENSE_CODE"
  ```

  Don't use RunPod's `/workspace`. Full steps: [Cloud GPUs](cloud.md).
- Device slots and what to do when activation fails:
  [Activate supporter models](gui.md#activate-supporter-models).

## Benchmark

| Option | Notes |
| ------ | ----- |
| `--benchmark` | Run benchmarks instead of processing. |
| `--benchmark-filter` | Only benchmarks whose name contains this string. |
| `--benchmark-video` | Video path for the benchmark; can be repeated. |
