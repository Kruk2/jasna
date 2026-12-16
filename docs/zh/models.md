# 选择模型

## 检测模型

检测模型负责在每一帧中找到马赛克。

- **`rfdetr-v6`**（默认，已内置）：速度快，适合大多数视频。不确定时就用它。
- **`rfdetr-v6-large`**：检测更好，但更慢。4K 视频可能更适合。
  它需要单独下载。请按显卡选择文件，放入 `model_weights/`。Jasna 会自动找到它。
  - NVIDIA：
    [rfdetr-v6-large.onnx](https://github.com/Kruk2/jasna/releases/download/0.1/rfdetr-v6-large.onnx)
  - AMD：
    [rfdetr-v6-large.pt](https://github.com/Kruk2/jasna/releases/download/0.1/rfdetr-v6-large.pt)
- **`rfdetr-vr-v1`**（已内置）：最适合 VR180 视频。
- **`zelefans-vr-yolo-v2`**（单独下载）：另一个 VR180 模型。
- **Lada YOLO** 模型：在 2D 动画上可能更好。

在 AMD 上，RF-DETR 比在 NVIDIA 上慢。如果速度比检测质量更重要，请用
`lada-yolo-v4`。

每个模型都使用自己最合适的阈值。漏掉马赛克时，调低**检测阈值**（在**检测**标签页，
或用 `--detection-score-threshold`）；没有马赛克的地方也被修复时，就调高它。

```bash
jasna --input input.mp4 --output output.mkv --detection-model rfdetr-v6
```

在[区间编辑器](segments.md)中，可以为每个视频选择不同的检测模型。

## 修复模型

| | **BasicVSR++**（默认） | **LTX** |
| --- | --- | --- |
| 速度 | 快 | 较慢，取决于视频和显卡 |
| 质量 | 好 | 细节更多，更自然 |
| GPU | 所有支持的 GPU | NVIDIA 或兼容的 AMD 显卡（Windows AMD LTX 为测试版） |
| 费用 | 免费 | 支持者专享（[支持本项目](../../README.zh.md#支持本项目)） |

LTX 会推测马赛克遮住的内容，因此细节和短暂的动作可能与原画面不同，甚至消失。
要检查 Jasna 检测到了哪些区域，请先[扫描视频](segments.md#马赛克扫描)，再开启**在预览中显示遮罩**。

把 LTX 用在你最在意的视频或场景上。选择之前，先运行**试用模式（速度测试）**，看看你的电脑能不能运行它、需要多长时间。
在**模型**标签页选择它，或使用：

```bash
jasna --input input.mp4 --output output.mkv --restoration-model-name ltx
```

### LTX 需要什么

- **许可证**：包含 LTX 的许可证码（25 美元，同时包含 UNet 4x 和 SD 1.5，见
  [支持本项目](../../README.zh.md#支持本项目)）。没有的话，应用会改为提供
  **试用模式（速度测试）**（见下文）；CLI 会报错停止。
- **GPU**：NVIDIA RTX 30、40 或 50 系列。RTX 20 系列应该可以用，但只测试过
  RTX 2080 Ti。GTX 16 系列可以用，但非常慢。
  DGX Spark（GB10，Ubuntu 24.04）可使用 `linux-arm64-nvidia` 版运行 LTX。
  AMD Radeon RX 7000/9000 和 Radeon AI PRO R9700
  可在 Linux 上使用；Windows AMD 为**测试版**。AMD 核显未测试。
  见 [AMD 显卡表](../../README.zh.md#要求)。
- **显存**：至少 6 GB。显存越大越快：显存较小的显卡会把模型的一部分放在系统
  内存中。
- **系统内存**：至少 16 GB（LTX 约占用 10 GB）。
- **Linux**：内核 5.8 或更新（用 `uname -r` 查看）。较旧的系统（例如部分 NAS）无法运行 LTX。
- **WSL2**：仅对 NVIDIA 显卡提供实验性支持。请把 Jasna 解压到 Linux 文件系统中，
  例如 `~/jasna`。即使试用模式可以运行，LTX 修复仍可能失败。
- **磁盘**：模型不随 Jasna 附带。第一次开始 LTX 任务时，Jasna 会先询问再下载，只下载你选的模型：

  | 模型 | 下载大小 |
  | --- | ---: |
  | 标准画质（默认） | 约 15 GB |
  | 快速模式 | 约 9 GB |
  | 良好画质或 v1 模型，额外 | 每个再加约 13 GB |

  如果无法访问 Hugging Face（例如在中国），Jasna 会自动使用 hf-mirror.com。
  下载中断后再次开始，会从中断处继续。
  仍然下载失败？见[手动下载 LTX](#手动下载-ltx)。

LTX 不支持流媒体。使用 LTX 时降噪会关闭，二次修复只能用 RTX Super Res。使用**仅大马赛克用 LTX**（`--ltx-auto-split`）时，降噪作用于由 BasicVSR++ 修复的较小马赛克。

### 暂停与继续

LTX 和大多数区间任务可以用 **Ⅱ** 暂停。按 **▶** 继续。重新打开 Jasna 后队列会自动恢复。只有视频不在队列里时，才需要用相同的输出路径和设置重新添加。命令行中重新运行同一命令即可。

如果看到的是 **■**，停止后需要从头开始。部分 [BasicVSR++ 区间任务](segments.md#工作目录)也属于这种情况。

继续任务时，Jasna 会先检查已保存的 LTX 处理结果。**正在检查已保存的进度** 旁的百分比表示检查的完成程度。长视频可能需要几分钟。

在**第 4 步（正在保存）**暂停时，Jasna 会保留第 1 至 3 步的结果。
处理整个视频时，第 4 步会从视频开头重新开始。分区间处理时，已保存的片段会保留，
只有尚未保存完的片段需要从头开始。

如果改了输入或设置，或更新了 Jasna，
重新开始前会先询问（应用中请参阅[队列](gui.md#队列)里的**过时的进度**）。只改编码、画质、颜色 LUT 或锐化会保留已保存的 LTX 进度，其余部分重新处理。
没有区间的 BasicVSR++ 任务不支持续跑。

### 手动下载 LTX

<details>
<summary>查看文件和下载链接</summary>

如果在 Jasna 里下载一直失败，可以用浏览器从
[hf-mirror.com](https://hf-mirror.com/Kruk2/ltx-restore/tree/0.13.0)
（或 [huggingface.co/Kruk2/ltx-restore](https://huggingface.co/Kruk2/ltx-restore/tree/0.13.0)）
下载。需要你所选模型的文件和它的 VAE 文件（基础画质 v1 共 4 个文件，其他共 3 个）。
Jasna 0.12 请使用 `0.12.1` 分支，0.11.3 或更早版本请使用 `main` 分支。

| 你选的模型 | 文件 |
| --- | --- |
| 标准画质 | `ltx-restore-alpha2-distill2-int8.safetensors.enc` |
| 标准画质 + 快速模式 | `ltx-restore-alpha2-distill2-nvfp4.safetensors.enc` |
| 良好画质 | `ltx-restore-alpha2-distill4-int8.safetensors.enc` |
| 良好画质 + 快速模式 | `ltx-restore-alpha2-distill4-nvfp4.safetensors.enc` |
| 标准画质 v1 或良好画质 v1 | 把上面文件名里的 `alpha2` 换成 `alpha1` |
| 基础画质 v1 | `ltx-restore-alpha1-distill1-int8.safetensors.enc` |
| 基础画质 v1 + 快速模式 | `ltx-restore-alpha1-distill1-nvfp4.safetensors.enc` |
| 高画质 v1 | `ltx-restore-alpha1-distill8-int8.safetensors.enc` |
| 高画质 v1 + 快速模式 | `ltx-restore-alpha1-distill8-nvfp4.safetensors.enc` |
| 顶级画质 v1 | `ltx-restore-alpha1-int8.safetensors.enc` |
| 顶级画质 v1 + 快速模式 | `ltx-restore-alpha1-nvfp4.safetensors.enc` |
| VAE（基础画质 v1） | `vae.safetensors.enc`、`vae-encoder-half.safetensors.enc` 和 `vae-decoder-max.safetensors.enc` |
| VAE（其他模型） | `vae.safetensors.enc` 和 `vae-decoder-full.safetensors.enc` |

选了别的 **LTX 编码器**或 **LTX 解码器**？请下载对应的 `vae-encoder-half`、`vae-encoder-max`
（完整是 `vae.safetensors.enc`）或 `vae-decoder-full`、`vae-decoder-half`、`vae-decoder-max`
（`.safetensors.enc`）。

把这些文件都放到 Jasna 文件夹里的 `model_weights/ltx-restore`（没有
`ltx-restore` 文件夹就新建一个）。文件名保持原样，包括 `.enc`。重新开始 LTX
任务，Jasna 就不会再要求下载。

</details>

### LTX 选项

- 在**模型**中，建议先用默认的 **v2 标准画质**。列表中的速度都以它为基准。
  **v2 良好画质**的细节稍多，耗时约为前者的 1.5 倍。
  命令行使用 `--restoration-model-name ltx`（标准）或 `ltx-4step`（良好）。

  分隔线下方是旧版 **v1** 模型。大多数视频用 v2 效果更好。**v1 基础画质**（**高级**视图）的处理速度约为
  v2 标准画质的 1.7 倍，画面更柔和。**专家**视图还有 **v1 标准画质** 和 **v1 良好画质**（与各自的 v2 版本速度相同）、
  **v1 高画质** 和 **v1 顶级画质**（耗时分别约为 v2 标准画质的 2.5 倍和 5 倍）。
  命令行名称依次为 `ltx-basic`、`ltx-v1`、`ltx-4step-v1`、`ltx-8step` 和 `ltx-undistilled`。
- **快速模式**（RTX 50 系列和 DGX Spark）可加快 LTX 步骤，下载更小，细节可能略少。命令行使用 `--ltx-fast`。
- **大马赛克更清晰**：大马赛克（特写、4K）细节更多。大多数视频都有大马赛克，整个视频可能慢到约 3 倍。
  需要约 9 GB 空闲显存，12 GB 显卡也能用；否则 Jasna 会
  按普通方式修复它们。CLI：`--ltx-large-canvas`。
- **LTX 重叠**（**专家**视图）：LTX 修复的各段之间共享的帧数，默认 `17`。马赛克持续超过 4 秒时，
  越少越快；`33` 是重叠更多的旧模式。CLI：`--ltx-overlap 33`。
- **种子**（**专家**视图）：换一个种子，结果会略有不同；同一个种子得到同样的结果。
  CLI：`--ltx-seed 7`。
- **试用模式（速度测试）**：不需要模型和许可证，以全速运行 LTX，让你看看它在
  你的电脑上有多快。视频**不会**被修复。CLI：`--ltx-trial`。
- **仅大马赛克用 LTX**：大马赛克用 LTX，小马赛克用更快的 BasicVSR++。马赛克最大时的
  最长边达到视频高度的这个比例即算大。高于 1080p 的视频按 1080p 计算。默认开启，为 9%。小马赛克多的视频能省时间。
  CLI：`--ltx-auto-split 9`（`0` 为关闭）。
- **LTX 编码器**和 **LTX 解码器**（**专家**视图）：保持**自动**即可。**极速**更快，但画面稍柔和。
  如果基础画质 v1 看起来太柔和，两个都选**完整**。选了别的选项，点击开始时会下载它。
  CLI：`--ltx-vae-encoder`、`--ltx-vae-decoder`。

要预览 LTX，请打开[区间编辑器](segments.md)，选择一个区间，选 LTX，再打开
**修复预览**。视频播放器总是使用 BasicVSR++。

### 需要多长时间

[0.12.4 测试](../../benchmarks/2026-11-24_ltx_gpus_30min.md)使用 Linux 和标准画质。下表根据一段约 60% 的时间有马赛克的 30 分钟样片，估算处理 **1 小时 1080p 视频**的时间。

| GPU | 默认 | 大马赛克更清晰 | 快速模式 |
| --- | ---: | ---: | ---: |
| RTX 5090 | 约 40 分钟 | 约 50 分钟 | 约 35 分钟 |
| RTX 5080 | 约 1 小时 5 分钟 | 约 1 小时 25 分钟 | 约 55 分钟 |
| RTX 4080 | 约 1 小时 15 分钟 | 约 1 小时 40 分钟 | 不可用 |
| RTX 3090 | 约 1 小时 45 分钟 | 约 2 小时 15 分钟 | 不可用 |

这段样片使用快速模式后，总耗时减少约 10%。首次运行需要额外的准备时间。用自己的视频运行**试用模式**，估计会更准。

在[另一组 0.13.1 测试](../../benchmarks/2026-12-13_ltx_linux_nvidia_0.13.0_vs_0.13.1.md)中，使用配备 RTX 5090 的 Linux 电脑处理 4 段短视频，耗时比 0.13.0 减少了 28–55%。

### 不使用修复模型

只想改善整个视频（补帧、放大、色彩 LUT 或锐化）时，在**模型**标签页选择**无**。
Jasna 不会查找或修复马赛克，也不会加载修复模型。

```bash
jasna --input input.mp4 --output output.mkv --restoration-model-name none --frame-generation 2x
```

隔行视频的去隔行和 60 → 30 FPS 也算。这些都没开时，Jasna 只按输出设置重新编码视频，适合快速比较编码器和画质参数。区间和串流需要修复模型。

只做放大的任务，如果视频已经达到放大高度，会以 "Nothing to do" 停止。

## 二次修复

Jasna 把每个马赛克修复成一张 256x256 的图。在大马赛克、特写和 4K 视频上，这可能
看起来模糊。二次模型会先把这张图放大（512x512 或 1024x1024），再放回画面，
所以结果更清晰。

UNet 4x 支持 NVIDIA 和兼容的 AMD 显卡。RTX Super Res 和 Topaz TVAI 需要 NVIDIA。

- **UNet 4x**（支持者专享）：质量接近 TVAI `iris-2`，比 TVAI 快。见
  [支持本项目](../../README.zh.md#支持本项目)。
- **RTX Super Res**（免费）：非常快，无需安装任何东西。质量尚可。部分视频
  会闪烁，请先用短片段测试。
- **Topaz TVAI**：和 UNet 4x 相近，但非常慢。需要
  [Topaz Video](https://www.topazlabs.com/topaz-video)，它是付费软件，且仅支持
  Windows。请使用 `iris-2` 模型。

使用 LTX 时只能用 RTX Super Res，且只用于大马赛克。示例：
`jasna --input input.mp4 --output output.mkv --restoration-model-name ltx --secondary-restoration rtx-super-res`

```bash
jasna --input input.mp4 --output output.mkv --secondary-restoration unet-4x
```

使用 TVAI 时，请把环境变量 `TVAI_MODEL_DATA_DIR` 和 `TVAI_MODEL_DIR` 设置为你的
Topaz Video 模型文件夹，如下图。`--tvai-args` 可修改 Topaz 的其他设置。

<img width="505" height="37" alt="Topaz Video environment variables" src="https://github.com/user-attachments/assets/e19ced9d-d549-4e85-b20f-888e42466f1d" />

### 速度与显存对比

两个 1080p 视频的耗时和显存：

| 二次修复类型 | 样例 1 1080p | 样例 2 1080p |
| ------------------------ | -----------------:| -----------------:|
| 无二次修复 | 22秒 / 10.0 GB VRAM | 11秒 / 10.7 GB VRAM |
| UNet 4x                  | 29秒 / 12.5 GB VRAM | 14秒 / 12.6 GB VRAM |
| RTX Super Res            | 25秒 / 11.7 GB VRAM | 13秒 / 11.4 GB VRAM |
| TVAI (2 workers, Iris-2) | 52秒 / 12.1 GB VRAM | 24秒 / 12.4 GB VRAM |

## 静态图片修复（SD 1.5）

对于图片，Jasna 使用另一个模型：训练过的 Stable Diffusion 1.5 模型。把图片加入
队列（或交给 CLI），Jasna 会自动使用这个模型：

```bash
jasna --input photo.png --output restored.png
```

- 支持者专享。一个许可证码可以同时包含 SD 1.5、UNet 4x 和 LTX。见
  [支持本项目](../../README.zh.md#支持本项目)。
- 不包含在下载包中。大小约 **6.9 GB**。Jasna 会先询问，再从
  [huggingface.co/Kruk2/sd-15-jav](https://huggingface.co/Kruk2/sd-15-jav) 下载。
- 需要约 **7 GB 显存**，较大的 4K 图片需要更多一点。

这个模型是实验性的。不同图片的效果差别很大，但有些非常好。多生成几个版本，
保留最好的：

```bash
jasna --input photo.png --output restored.png --sd15-variants 4
```

要在 GUI 中逐个尝试种子，请使用[交互式处理图片](gui.md#逐张处理图片)。所有选项
（`--sd15-steps`、`--sd15-strength`、`--sd15-seed` 等）都在
[CLI 参考](cli.md#sd-15-图片修复)中。
