# CLI 参考

命令行几乎能做 GUI 能做的所有事。只有视频播放器、LTX 种子预览、遮罩建议、交互式图片处理、任务历史
和队列中每个视频的预设仅限 GUI。`jasna --help` 总是显示所有选项。本页解释这些选项并给出示例。

安装或更新后的首次启动需要更长时间，因为 Jasna 要先检查它的文件。

```bash
# 一个视频
jasna --input input.mp4 --output output.mkv

# 静态图片（自动使用 SD 1.5）
jasna --input photo.png --output restored.png

# 整个文件夹（先处理图片，再处理视频）
jasna --input input_folder --output output_folder
```

在 Windows 上，CLI 与应用是同一个文件：`jasna.exe --input ...`。

## Windows 临时文件

Jasna 可以把临时文件放在内存盘上，例如 ImDisk（NTFS）。这样可以减少 SSD 的写入。
启动 Jasna 前设置 `TMP` 和 `TEMP`：

```powershell
$env:TMP = 'Z:\Temp'
$env:TEMP = 'Z:\Temp'
.\jasna.exe --version
```

`--working-directory` 单独设置区间和 LTX 临时文件的文件夹。

## 通用

| 选项 | 默认值 | 说明 |
| ------ | ------- | ----- |
| `--version` | — | 打印 Jasna 版本并退出。 |
| `--update` | — | 如果支持直接更新，Jasna 关闭后会安装更新。否则显示完整版本的下载地址。 |
| `--input` | — | 视频、图片或文件夹。 |
| `--output` | — | 输出文件；当 `--input` 是文件夹时为输出文件夹。设为 `-` 时把视频交给另一个程序，见[交给其他编码器](#交给其他编码器)。 |
| `--output-pattern` | `{original}_out` | 文件夹任务中每个输出的名称；`{original}` 是输入文件名。 |
| `--device` | `cuda:0` | GPU 选择。AMD 显卡通过 ROCm 也使用相同的 `cuda:N` 名称。在 NVIDIA 上，Jasna 会对它运行的所有程序隐藏其他显卡。 |
| `--batch-size` | `4`，AMD 为 `8` | 检测批处理大小。 |
| `--fp16` / `--no-fp16` | 开启 | 半精度：占用更少显存，通常更快，看不出画质损失。 |
| `--log-level` | `error` | `debug`、`info`、`warning`、`error`。 |
| `--no-progress` | 关闭 | 禁用进度条。 |

## 修复

| 选项 | 默认值 | 说明 |
| ------ | ------- | ----- |
| `--restoration-model-name` | `basicvsrpp` | 视频修复模型：`basicvsrpp`（快）、`ltx`（标准画质 LTX：细节更多，慢很多；推荐）、`ltx-4step`（良好画质：细节比 `ltx` 稍多，慢约 1.5 倍）或 `none`（不修复马赛克，只改善整个视频，见[不使用修复模型](models.md#不使用修复模型)）。旧的 v1 LTX 模型：`ltx-basic`（基础画质 v1：比 `ltx` 快约 1.7 倍，画面更柔和）、`ltx-v1`（标准画质 v1）、`ltx-4step-v1`（良好画质 v1）、`ltx-8step`（高画质 v1：比 `ltx` 慢约 2.5 倍）和 `ltx-undistilled`（顶级画质 v1：慢约 5 倍）。大多数视频用 `ltx` 和 `ltx-4step` 效果更好。见[选择模型](models.md#修复模型)。 |
| `--restoration-model-path` | `model_weights/lada_mosaic_restoration_model_generic_v1.2.pth`，LTX 为 `model_weights/ltx-restore` | 修复模型权重（LTX 为文件夹）。 |
| `--ltx-fast` / `--no-ltx-fast` | 关闭 | 加快 LTX 步骤，细节略少。适用于 RTX 50 系列和 DGX Spark。 |
| `--ltx-large-canvas` / `--no-ltx-large-canvas` | 关闭 | LTX：大马赛克细节更多。大多数视频都有大马赛克，整个视频可能慢到约 3 倍。所需显存见 [LTX 选项](models.md#ltx-选项)。 |
| `--ltx-overlap` | `17` | LTX：LTX 修复的各段之间共享的帧数（`17`、`25`、`33`、`41` 或 `49`）。马赛克持续超过 4 秒时，越少越快；`33` 是重叠更多的旧模式。 |
| `--ltx-vae-encoder` | `auto` | LTX：LTX 读取视频的方式：`full`（最清晰、最慢）、`half`（更快）或 `max`（最快，画面稍柔和）。`auto`：`ltx-basic` 用 `half`，其他用 `full`。与应用里的 **LTX 编码器**相同。 |
| `--ltx-vae-decoder` | `auto` | LTX：LTX 把结果转回视频的方式：`full`、`half` 或 `max`，同上。`auto`：`ltx-basic` 用 `max`，其他用 `full`。与应用里的 **LTX 解码器**相同。 |
| `--ltx-seed` | `20260923` | LTX：换一个种子，结果会略有不同；同一个种子会重复同样的结果。 |
| `--ltx-trial` / `--no-ltx-trial` | 关闭 | LTX：不需要模型和许可证即可测试速度。视频不会被修复。 |
| `--ltx-auto-split` | `9` | LTX：大马赛克（达到视频高度的这个百分比，高度最多按 1080 像素计算）用 LTX，较小的用 BasicVSR++。`0` 表示全部用 LTX。`--denoise` 作用于小马赛克。见[LTX 选项](models.md#ltx-选项)。 |
| `--compile-basicvsrpp` / `--no-compile-basicvsrpp` | 开启 | 为你的 GPU 准备 BasicVSR++：快约 3 倍，几乎不多占显存。首次运行需要 15–60 分钟。仅限 NVIDIA。见[调优](tuning.md)。 |
| `--max-clip-size` | `90` | 一起修复的帧数。越大越稳定、越快，但占用更多显存。在显存允许的范围内用最大的值。 |
| `--temporal-overlap` | `8` | 相邻片段共享的帧数，用于隐藏拼接处的闪烁。`8`–`20` 效果好；必须小于 `--max-clip-size` 的一半。仅用于 BasicVSR++。 |
| `--denoise` | `none` | 去除修复区域中的噪点：`low`、`medium`、`high`。 |

`--ltx-*` 选项需要 LTX 模型：`--restoration-model-name ltx-basic`、`ltx`、`ltx-v1`、`ltx-4step`、
`ltx-4step-v1`、`ltx-8step` 或 `ltx-undistilled`。
`--no-compile-basicvsrpp` 只能与 `basicvsrpp` 或 `--ltx-auto-split` 一起使用。

## 检测

| 选项 | 默认值 | 说明 |
| ------ | ------- | ----- |
| `--detection-model` | `rfdetr-v6` | 已安装模型从 `model_weights/` 中发现；`rfdetr-v6`（快速）、`rfdetr-vr-v1`（VR180）和 `lada-yolo-v4` 已内置，`rfdetr-v6-large` 和 `zelefans-vr-yolo-v2` 为可选下载。见[模型](models.md)。 |
| `--detection-model-path` | 自动 | 默认为 `model_weights/<detection-model>`，并使用适合你显卡的文件类型：RF-DETR 在 NVIDIA 上用 `.onnx`，在 AMD 上用 `.pt`；YOLO 始终用 `.pt`。 |
| `--detection-score-threshold` | 自动 | 取值 `0` 到 `1`。默认使用所选模型的推荐值（`rfdetr-v6`：0.35，`rfdetr-v6-large` 和 `rfdetr-vr-v1`：0.40，YOLO 模型：0.25）。漏检马赛克时调低；正常区域被误检时调高。 |
| `--max-detection-gap` | `2` | 当马赛克在相同位置重新出现时，填补最多 N 帧的检测中断。`0` 表示禁用。LTX 始终填补不超过 3 帧的中断；大于 3 的值对 LTX 同样生效。 |
| `--min-detection-duration` | `2` | 丢弃持续少于 N 帧的检测（视为误检，相应帧保持原样）。`0` 表示禁用。 |
| `--scene-detection` | 开 | 检测硬切镜头并在切换点结束所有跟踪中的马赛克片段，使片段不会跨越两个镜头。使用 `--no-scene-detection` 关闭。 |

### 只查找马赛克，不修复

`--scan-output` 只查找马赛克，并把位置写入 JSON 文件，不做修复。它用你的检测模型和
`--detection-score-threshold`，默认每秒检查一帧。要找到一闪而过的马赛克，
可用 `--scan-interval 0.25` 每 0.25 秒检查一次，或设为 `0` 逐帧检查。

```bash
jasna --input video.mp4 --scan-output video.scan.json --scan-interval 0.25
```

`--scan-interval` 只能与 `--scan-output` 一起使用。Jasna 会根据每个视频的帧率，
将间隔换算为最接近的整数帧数（至少一帧）。JSON 中的 `interval` 记录实际间隔，单位为秒。

文件包含：`jasna`（版本）、`input`、`duration`、`fps`、`width`、`height`、
`detection_model`、`detection_score_threshold`、`interval`（检查间隔，秒）、
`samples`（每个检查帧的时间 `t`、最高 `score`，以及最大马赛克的 `size`，即占视频高度的比例，VR 为单眼高度）
和 `ranges`（以秒为单位的 `start` 和 `end`，与 `--segments` 的格式相同，以及 `max_size`）。
每个样本都保留 `score`，因此无需重新扫描就能试用更高的阈值。`size` 和 `boxes`
只统计高于扫描时 `detection_score_threshold` 的马赛克，要试用更低的阈值需要重新扫描。

检测到马赛克的样本还包含 `boxes`，按边界框的最长边从大到小排列。
每个框的 `[左边距, 上边距, 宽度, 高度]` 都以整个画面的宽度或高度为基准，
用比例表示。VR 视频以包含双眼的完整画面为准。边界框来自 160×90 的扫描遮罩，
位置为近似值，相接的区域可能合并到同一个框中。

```json
{"t": 13.013, "score": 0.93, "size": 0.2, "boxes": [[0.4, 0.5, 0.1, 0.2]]}
```

当 `--input` 是文件夹时，`--scan-output` 也是文件夹，每个视频写一个
`<视频名>.scan.json`；图片会被跳过。不能与 `--output` 或 `--codec`、`--segments`、
`--restoration-model-name` 等修复选项一起使用。

## 二次修复

| 选项 | 默认值 | 说明 |
| ------ | ------- | ----- |
| `--secondary-restoration` | `none` | `unet-4x`（NVIDIA 或 AMD）、`tvai` 或 `rtx-super-res`（NVIDIA）。见[模型](models.md)。 |
| `--rtx-scale` | `4` | RTX Super Res 放大倍数（`2` 或 `4`）。仅用于 BasicVSR++：LTX 始终使用 `2`。 |
| `--rtx-quality` | `high` | `low`、`medium`、`high`、`ultra`。 |
| `--rtx-denoise` | `medium` | `none`、`low`、`medium`、`high`、`ultra`。 |
| `--rtx-deblur` | `none` | `none`、`low`、`medium`、`high`、`ultra`。 |
| `--tvai-ffmpeg-path` | Topaz 默认安装路径 | Topaz Video `ffmpeg.exe` 的路径（仅限 Windows）。 |
| `--tvai-model` | `iris-2` | 例如 `iris-2`、`prob-4`、`iris-3`。 |
| `--tvai-scale` | `4` | 输出尺寸为 `256*scale`；`1` = 不放大。 |
| `--tvai-args` | 见 `--help` | 额外的 `tvai_up` 参数。 |
| `--tvai-workers` | `2` | 并行的 TVAI ffmpeg 工作进程数。 |
| `--tvai-denoise` | 关闭 | 在 Topaz 模型运行前去除噪点。更慢，占用更多显存。 |

## 放大整个视频

| 选项 | 默认值 | 说明 |
| ------ | ------- | ----- |
| `--upscale` | `none` | `span`（快速，NVIDIA 或 AMD）、`realplksr`（细节更多、较慢，NVIDIA 或 AMD）、`rtx-super-res`（NVIDIA）或 `dlss5`（Windows，RTX 40 或 50；RTX 30 也能用但非常慢；首次使用时下载）。见[高级处理](advanced_processing.md)。 |
| `--upscale-height` | `2160` | `480` 到 `4320` 之间的任意偶数，例如 `1080`、`1440` 或 `2160`。已经达到这个高度的视频不会放大。 |
| `--upscale-strength` | `1.0` | 0–1。调低后会混入普通缩放。 |
| `--upscale-rtx-quality` | `high` | `low`、`medium`、`high`、`ultra`。 |
| `--upscale-rtx-denoise` | `none` | `none`、`low`、`medium`、`high`、`ultra`。 |
| `--upscale-rtx-deblur` | `none` | `none`、`low`、`medium`、`high`、`ultra`。 |
| `--upscale-dlss5-preset` | `m` | `default`、`j`、`k`、`l`、`m`：DLSS 放大模型。 |
| `--upscale-dlss5-style` | `default` | `default`、`natural`、`cinematic`。 |
| `--upscale-dlss5-intensity` | `1.0` | DLSS 5 重绘光照和材质的强度，0–2。 |

## SD 1.5 图片修复

静态图片会自动使用这里的设置；`--restoration-model-name` 仅用于视频。

| 选项 | 默认值 | 说明 |
| ------ | ------- | ----- |
| `--image-restoration-model-name` | `sd-15-jav` | 目前唯一的值。 |
| `--sd15-steps` | `25` | 图片被细化的次数。越多细节可能越多，但更慢。 |
| `--sd15-strength` | `0.6` | 马赛克区域被重绘的程度，最大 `0.7`。越高越能处理重马赛克，但可能不太像原图。 |
| `--sd15-freeu` / `--no-sd15-freeu` | 开启 | 通常能让形状更清晰。出现生硬边缘时关闭。 |
| `--sd15-seed` | `0` | 种子。同样的种子和设置会得到同样的结果。 |
| `--sd15-variants` | `1` | 保存 N 个版本，命名为 `name_v1` … `name_vN`（种子 `seed` … `seed+N-1`）。由你自己挑选最好的。 |

## VR

| 选项 | 默认值 | 说明 |
| ------ | ------- | ----- |
| `--vr-mode` | `auto` | `auto`、`off`、`sbs`、`sbs-fisheye`、`tb`。见 [VR180](vr180.md)。 |

## 继续任务

重新运行同一命令可从保存的进度继续。LTX 和大多数区间任务支持续跑。
见[暂停与继续](models.md#暂停与继续)。

## 编码

| 选项 | 默认值 | 说明 |
| ------ | ------- | ----- |
| `--codec` | `hevc` | 离线输出可选 `hevc`、`h264`、`av1`、`ffv1`（无损）或 `prores`（ProRes 422 HQ）。HLS 流媒体始终使用 H.264。 |
| `--video-encoder` | `gpu` | `gpu` 用显卡编码，显卡无法编码该编解码器时改用 CPU。`cpu` 始终用 CPU：较慢，但任何电脑都能用。见[视频编码器](advanced_processing.md#视频编码器)。 |
| `--cq` | 根据 GPU/编解码器 | 视频质量。越低质量越好、文件越大。NVIDIA 默认值：H.264 25、HEVC 28、AV1 35；AMD 默认值：H.264 24、HEVC 25、AV1 16；CPU 编码器：H.264 20、HEVC 22、AV1 30。 |
| `--encoder-settings` | — | JSON 对象或逗号分隔的高级 `key=value` 设置，例如 `{"rc-lookahead":32}` 或 `rc-lookahead=32,bf=4`。见下文。 |
| `--split-encode` | 关闭 | 在有 2 或 3 个视频编码器的 NVIDIA 显卡上（例如 RTX 4090 和 5090），把每一帧分给它们同时编码。8K 等超大视频快很多，但同样文件大小下画质略低。仅用于 NVIDIA 的 HEVC 或 AV1，其他编码器会忽略它。也可在应用的**输出**标签页中设置**分割编码**（**专家**视图）。见[分割编码](advanced_processing.md#分割编码)。 |
| `--lut` | — | `.cube` 色彩 LUT（1D 或 3D），在写入视频时应用。也可在应用的**输出**标签页中设置**色彩 LUT (.cube)**。 |
| `--sharpen` | `0` | 编码前锐化画面，取值 `0`（关闭）到 `1`（最强）。与 ffmpeg 的 `cas` 滤镜一致，无需二次转码。见[高级处理](advanced_processing.md)。 |
| `--deinterlace` | `off` | `fast` 在读取时去掉隔行视频的梳状条纹；`double` 还会把每一场变成一帧（动作更流畅，帧数翻倍，耗时约为两倍）；`off` 保留条纹。只处理隔行视频。隔行视频不能用 `--segments` 只修复部分区间。见[高级处理](advanced_processing.md#隔行视频)。 |
| `--retarget-high-fps` | auto | 每两帧保留一帧，实现 60 → 30 FPS（以及 59.94 → 29.97）。`auto`：仅在使用 LTX 时；`on`：所有模型；`off`：保持原帧率。其他帧率不变；音频保持同步。使用 `--segments` 时，`auto` 保持原帧率，不能用 `on`。不能与 `--stream` 同时使用。 |
| `--frame-generation` | `none` | `2x` 用 NVIDIA RTX Video Frame Generation 把帧率翻倍，画面更流畅。需要 RTX 40 系列或更新的显卡。音频和时长不变。不能与 `--stream` 或 `--segments` 同时使用。 |
| `--fmp4` | 关闭 | `.mp4`/`.mov` 输出在生成过程中即可播放，任务中断后仍可播放。不能与 `--stream` 或 `--segments` 同时使用。见[高级处理](advanced_processing.md)。 |
| `--segments` | — | 只修复一个视频中的这些区间，单位为秒或 `mm:ss`，例如 `10-25,01:10-01:30.5`。不能与 `--stream`、`--retarget-high-fps on`、`--fmp4`、`--frame-generation`、`--deinterlace double` 或 `--upscale` 同时使用，也不能用于图片或文件夹输入。`auto` 扫描视频或文件夹，跳过扫描未找到马赛克的视频。部分设置会改为修复整个视频。见[区间说明](segments.md)。 |
| `--working-directory` | 输出目录 | 临时文件和保存进度的写入位置。见[区间](segments.md)。 |

### 选择编解码器

- **`hevc`**（默认）：相对文件大小质量好，10-bit。大多数现代设备都能播放。
  不确定时就用它。
- **`h264`**：几乎到处都能播放（老电视、浏览器、视频剪辑软件）。仅 8-bit，
  相同质量下文件更大。流媒体总是使用它。
  在 GPU 上宽高最多 4096 像素，8K VR 等更大的视频请选 HEVC 或 AV1。
- **`av1`**：相同质量下文件最小，10-bit。需要较新的播放器。比 NVIDIA RTX 40
  系列或 AMD RX 7000 更旧的显卡会改用 CPU 编码，速度较慢。
- **`ffv1`**：无损，8-bit，每一帧都是关键帧。文件非常大，适合在其他软件中继续
  编辑或重新编码。始终用 CPU 编码，不接受 `--cq`。输出请用 `.mkv`（或 `.mp4`），
  `.mov` 无法容纳。
- **`prores`**：ProRes 422 HQ，10-bit，适合视频剪辑软件。文件较大。始终用 CPU 编码，
  不接受 `--cq`。输出请用 `.mov`（或 `.mkv`），`.mp4` 无法容纳。

使用 `--segments` 时，输出总是使用输入的编解码器。指定不同的 `--codec` 会报错停止。
只有当 `--codec`（默认 `hevc`）与输入的编解码器相同时，才会使用 `--cq` 和
`--encoder-settings`。

### 编码器设置

`--cq` 是主要的质量设置。数值越低，质量越好，文件越大。更换编解码器时，数值不会被换算。

| GPU | H.264 默认值 | HEVC 默认值 | AV1 默认值 | 允许范围 |
| --- | ---: | ---: | ---: | --- |
| NVIDIA | 25 | 28 | 35 | H.264/HEVC 为 1–51；AV1 为 1–63 |
| AMD | 24 | 25 | 16 | H.264/HEVC 为 0–51；AV1 为 1–51 |
| CPU 编码器（CRF） | 20 | 22 | 30 | H.264/HEVC 为 0–51；AV1 为 1–63 |

在 NVIDIA 上，CQ 0 表示“自动”，所以 Jasna 需要 1 或更大的值。GUI 会为每个
编解码器分别保存 CQ 值。

`--encoder-settings` 用于修改其他编码器选项。Jasna 会检查每个参数。编码器不认识的
参数会让任务报错停止，错误信息会列出它接受的参数：

```bash
# 更高质量（文件更大）：降低 CQ。
jasna --input in.mp4 --output out.mkv --cq 22

# CQ 加高级参数
jasna --input in.mp4 --output out.mkv --cq 22 --encoder-settings "rc-lookahead=32,bf=4"
```

不使用 `--cq` 时，`--encoder-settings` 中的 `cq=22` 仍然有效。两处同时设置 CQ 会
报错。在 GUI 中，CQ 只能通过 CQ 控件设置，不能写在**自定义参数**中。

<details>
<summary>NVIDIA (NVENC) 参数，所有编解码器</summary>

| 参数 | 作用 |
| --- | ------------ |
| `cq` | VBR 的目标质量。越低 = 质量越好、文件越大。H.264/HEVC 的范围为 1–51（默认 25/28），AV1 为 1–63（默认 35）。输出体积自动上限可能让相近的数值得到相同结果。 |
| `preset` | 速度/质量权衡，从 `p1`（最快）到 `p7`（最佳）。默认 `p5`。 |
| `tune` | `hq`（默认）、`ll`、`ull` 或 `lossless`。 |
| `rc` | 码率控制模式：`vbr`（默认）、`cbr`、`constqp`。 |
| `qmin` / `qmax` | VBR 的质量下限/上限。默认 17/34（仅 H.264/HEVC；AV1 使用不同的 0–255 QP 范围，不设置这两项）。 |
| `init_qpI` / `init_qpP` / `init_qpB` | 各帧类型的初始量化值。默认 17（H.264/HEVC）。 |
| `g` | 关键帧间隔（帧数）。默认 250。越小 = 跳转越流畅，文件越大。 |
| `bf` | 最大连续 B 帧数。默认 4。 |
| `b_ref_mode` | 把 B 帧用作参考帧：`disabled`、`each`、`middle`（默认）。 |
| `b_adapt` | 自适应 B 帧放置。 |
| `nonref_p` | 非参考 P 帧，默认开启。 |
| `spatial_aq` / `spatial-aq` | 空间自适应量化：把更多码率花在肉眼更敏感的区域。默认开启。AV1 只接受带连字符的写法。 |
| `temporal-aq` | 时间自适应量化。默认开启。 |
| `aq-strength` | AQ 强度，1–15。默认 8。 |
| `rc-lookahead` | 码率控制的前瞻分析帧数。默认 32。 |
| `lookahead_level` | 前瞻质量，0–3。仅 HEVC/AV1。在 H.264 上会被忽略并警告。 |
| `maxrate` / `bufsize` | 码率上限和 VBV 缓冲区大小（比特/秒）。Jasna 会根据源码率自动设置（见下文）；自行指定 `maxrate` 则以你的值为准。 |
| `multipass` | 两遍编码：`disabled`、`qres`、`fullres`。 |
| `weighted_pred` | 加权预测。NVENC 仅在 `bf=0` 时支持；否则（以及 AV1 上始终）会被忽略并警告。 |
| `tf_level` | 时间滤波级别。 |

各编解码器额外参数：

| 编解码器 | 额外参数 |
| ----- | ---------- |
| `hevc` | `profile`（默认 `main10`；`main` 输出 8-bit 视频，适合老播放器和设备）、`tier`、`split_encode_mode` |
| `h264` | `profile`（`baseline`、`main`、`high` — 默认 `high`）、`coder`（`cabac`/`cavlc`） |
| `av1` | `tier`、`tile-rows`、`tile-columns`（并行解码大分辨率画面）、`split_encode_mode` |

`split_encode_mode`（`disabled`、`auto`、`forced`、`2`、`3`）把每一帧分给显卡的多个视频编码器；`--split-encode` 会设置为 `forced`。

</details>

<details>
<summary>输出体积自动上限</summary>

`cq` 追求固定的质量，不管源视频是怎么编码的。这样，低码率的源输出后会变大好几倍。
为避免这种情况，Jasna 会根据源视频的码率设置 `maxrate`，并把 `bufsize` 设为它的
两倍：

| 情况 | 上限 |
| ---- | ---- |
| NVIDIA H.264 输出 | 源视频码率的 2.0 倍 |
| 其他输出，HEVC 源 | 源视频码率的 1.25 倍 |
| 其他组合 | 源视频码率的 1.0 倍 |

NVIDIA H.264 的余量更大，因为它需要更多码率来保留修复后的细节。这个上限只对低码率的
源有影响。高码率的源本来就低于上限。达到上限时，相近的 CQ 值可能得到相同的文件大小。

自己设置 `maxrate` 可替换这个上限，设一个很大的值则相当于关闭。如果源没有码率信息，
Jasna 会记录警告，并且不设上限。AMD 默认使用固定 QP，没有上限。

</details>

<details>
<summary>AMD (AMF) 参数，所有编解码器</summary>

| 参数 | 作用 |
| --- | ------------ |
| `cq` | AMF 的质量值，作为固定 QP 传入（AV1 内部刻度更细，CQ 会乘以 5 后传入）。H.264 设置 `rc=qvbr` 时改为 QVBR 质量等级。越低越好；默认值：H.264 24、HEVC 25、AV1 16。 |
| `qvbr_quality_level` | 旧版 CQ 别名。省略 `--cq` 时可用于 CLI 高级设置；GUI 自定义参数中不接受。 |
| `usage` | 编码器用途配置。默认 `high_quality`。 |
| `quality` | 速度/质量预设：`speed`、`balanced`、`quality`（默认）。 |
| `rc` | 码率控制模式。默认 `cqp`。 |
| `preset` | AMF 预设。 |
| `g` | 关键帧间隔（帧数）。默认 250。 |
| `bf` | 最大连续 B 帧数。 |
| `preanalysis` | 预分析。默认关闭。 |
| `maxrate` / `bufsize` | 码率上限和 VBV 缓冲区大小（比特/秒）。除 CQP 模式外，会根据源码率自动设置。 |
| `profile` / `level` | 编解码器 profile 和 level。 |

各编解码器额外参数:

| 编解码器 | 额外参数 |
| ----- | ---------- |
| `hevc` | `tier`、`bitdepth`（默认 10；`8` 或 `profile=main` 输出 8-bit 视频）、`vbaq`（默认关闭） |
| `h264` | `coder`、`bf_ref`（B 帧引用）、`pa_adaptive_mini_gop`（自适应 B 帧排列）、`vbaq`（默认关闭） |
| `av1` | `bitdepth`（默认 10；`8` 输出 8-bit 视频）、`aq_mode`（默认关闭） |

</details>

<details>
<summary>CPU 编码器参数（`--video-encoder cpu`）</summary>

| 参数 | 作用 |
| --- | ------------ |
| `cq` | CRF：目标质量。越低质量越好、文件越大。默认值：H.264 20、HEVC 22、AV1 30。 |
| `preset` | 速度与质量的平衡。x264/x265：`ultrafast` … `medium`（默认）… `veryslow`。AV1：`0`–`13`，越低越慢、质量越好（默认 `8`）。 |
| `g` | 关键帧间隔（帧数）。 |
| `maxrate` / `bufsize` | 码率上限，根据源视频码率自动设置（见上文）。 |
| `tune`、`profile`、`bf` | 仅 H.264/HEVC。 |
| `x264-params` / `x265-params` / `svtav1-params` | 编码器自身的任意选项，`key=value` 用 `:` 连接，例如 `x265-params=aq-mode=3:psy-rd=2`。 |
| FFV1 | 仅支持 `level`、`slices`、`slicecrc`、`context`、`coder` 和 `g`（关键帧间隔，默认 1）。 |
| ProRes | 仅支持 `profile`（`proxy`、`lt`、`standard` 或默认的 `hq`）和 `vendor`（例如 `apl0`）。 |

</details>

### 交给其他编码器

`--output -` 不保存文件，而是把未压缩的视频（Y4M）交给另一个程序，
这样你可以用自己的 x264、x265、SVT-AV1 或 FFmpeg 编码：

```bash
jasna --input in.mp4 --output - | x265 --y4m - -o out.hevc
```

视频保持源视频的帧率、8 位或 10 位以及色彩范围。消息和进度仍显示在终端里。
放大、补帧、LUT 和锐化仍然可用。

管道里没有音频。要保留音频，让 FFmpeg 从源视频取：

```bash
jasna --input in.mp4 --output - | ffmpeg -i - -i in.mp4 -map 0:v -map 1:a? -c:v libx265 -crf 20 -c:a copy out.mkv
```

限制：只支持恒定帧率的视频，输入只能是一个视频文件，不能使用 `--segments`、
`--stream`、`--fmp4`、`--codec`、`--video-encoder`、`--cq`、
`--encoder-settings`、`--split-encode` 或 `--post-export-video-command`。LTX 的已保存进度以输入视频命名，放在当前文件夹，
或 `--working-directory` 中。

## 流媒体

| 选项 | 默认值 | 说明 |
| ------ | ------- | ----- |
| `--stream` | 关闭 | HLS 流媒体模式，不输出文件。始终用 GPU 编码器输出 H.264，需要固定帧率的视频。不能与 `--codec`、`--video-encoder`、`--cq` 或 `--encoder-settings` 一起使用。见[流媒体](streaming.md)。 |
| `--stream-host` | `0.0.0.0` | 监听的地址。`0.0.0.0` 让同一网络中的其他设备也能打开播放器；`127.0.0.1` 只允许本机。 |
| `--stream-port` | `8765` | HTTP 端口。 |
| `--stream-segment-duration` | `4.0` | HLS 分段长度（秒）。 |
| `--no-browser` | 关闭 | 不打开浏览器窗口。 |

## 导出后操作

| 选项 | 默认值 | 说明 |
| ------ | ------- | ----- |
| `--post-export-action` | `none` | 所有视频完成后运行。`shutdown` 会立即关机（与 GUI 不同，没有倒计时）；`command` 运行 `--post-export-command`。 |
| `--post-export-command` | — | `--post-export-action command` 使用的 shell 命令。 |
| `--post-export-video-command` | — | 每个视频成功导出后运行的 shell 命令。支持 `{input}`、`{output}`、`{output_dir}`、`{output_stem}` 和 `{output_suffix}`。 |

```bash
jasna --input input.mp4 --output output.mkv --post-export-action shutdown
jasna --input folder_in --output folder_out --post-export-action command --post-export-command "echo done"
jasna --input folder_in --output folder_out --post-export-video-command "ffmpeg -i {output} -map 0 -map_metadata 0 -map_chapters 0 -c copy -movflags +faststart {output_dir}/{output_stem}_remuxed{output_suffix}"
```

最后一个示例会保留原输出，并另写一个重新封装的文件。要替换原文件，请用脚本配合临时文件。
`ffmpeg` 必须在 `PATH` 中，或写出它的完整路径。

## 激活

| 选项 | 说明 |
| ------ | ----- |
| `--license-code CODE` | 激活后退出（同时指定 `--input` 时会继续处理）。有 TPM 2.0 芯片的电脑之后可离线使用；其他电脑在使用支持者模型时在线核验。也可以用 `JASNA_LICENSE_CODE`，这样许可证码不会出现在命令行里；Jasna 只在尚未激活的电脑上使用它。 |
| `--online` | 与 `--license-code` 或 `JASNA_LICENSE_CODE` 一起使用：不离线使用，改为在线核验许可证。在租用或共用的电脑上使用，这样不会一直占用许可证码的设备名额。 |
| `--activation-status` | 显示 Jasna 是否已激活以及正在使用的设备及其 ID，然后退出。未激活时以 1 退出。 |

```bash
jasna --license-code "YOUR_LICENSE_CODE"
jasna --license-code "YOUR_LICENSE_CODE" --input input.mp4 --output output.mkv
jasna --activation-status
```

- 在线使用时，提示会说明原因。在 Linux 上需要运行 `sudo usermod -aG tss $USER` 时，Jasna 会提示。
- 租用的 GPU（RunPod、Vast）：把 `XDG_CONFIG_HOME` 设为一个你会保留的私有文件夹。
  它保存你的激活，所以每次运行都要用同一个文件夹：

  ```bash
  export XDG_CONFIG_HOME=/root/jasna-config
  ./jasna --license-code "YOUR_LICENSE_CODE"
  ```

  不要使用 RunPod 的 `/workspace`。完整步骤：[云 GPU](cloud.md)。
- 设备名额，以及激活失败时怎么办：[激活支持者模型](gui.md#激活支持者模型)。

## 基准测试

| 选项 | 说明 |
| ------ | ----- |
| `--benchmark` | 运行基准测试而不是处理。 |
| `--benchmark-filter` | 只运行名称包含此字符串的基准测试。 |
| `--benchmark-video` | 基准测试使用的视频路径；可重复指定。 |
