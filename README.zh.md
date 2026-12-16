> **支持者模型的正版许可证码只能通过 [Ko-fi](https://ko-fi.com/kruk2)、[Unifans](https://app.unifans.io/c/kruk2) 或 [闲鱼](#在闲鱼购买) 获取。**

[English](README.md) | [日本語](README.ja.md) | [**中文**](README.zh.md)

# <img width="32" src="https://github.com/Kruk2/jasna/blob/main/assets/jasna-logo.png?raw=true" /> Jasna

Jasna 使用显卡修复视频和图片里的马赛克。使用 BasicVSR++ 修复视频是免费的。
LTX 和静态图片修复功能供支持者使用。

<img width="1280" height="820" alt="Jasna main window" src="assets/jasna-main-window.png" />

## 要求

- **NVIDIA** GTX 16 系列 / RTX 20 系列或更新，并使用较新的驱动
  （Windows 610 或更新，Linux 580 或更新）。GTX 10 系列及更旧的显卡无法使用。
- **NVIDIA DGX Spark**（GB10，Ubuntu 24.04）请下载 `linux-arm64-nvidia`。
  Spark 不支持 RTX 超分辨率和帧生成。
- **AMD** Radeon RX 6000 或更新（实验性）。已测试 RX 7000/9000；
  RX 6000 未测试。
- 本地磁盘上的一个文件夹，路径中不能有中文、日文、带重音的字母或其他非英文字符。

<details>
<summary>更多细节</summary>

- NVIDIA：你的 GPU 在 NVIDIA 的 [GPU 表格](https://developer.nvidia.com/cuda/gpus)
  中需要计算能力 7.5 或更高。A100、H100、B200 等数据中心 GPU 无法使用。
- AMD：见下表。支持 UNet 4x 二次修复。
- CPU：需要支持 AES 指令（AES-NI）。近十年的 CPU 基本都支持。在虚拟机中，请把 CPU 类型
  设为 `host`。
- 磁盘格式：Windows 用 NTFS；Linux 用 ext4、Btrfs、XFS 或 ZFS。不支持网络磁盘。请使用
  固态硬盘（SSD）；在机械硬盘（HDD）上 Jasna 启动和加载模型都很慢。
- LTX 支持 NVIDIA GTX 16 系列（非常慢）、RTX、DGX Spark 和 AMD Radeon RX 7000/9000。
  AMD 核显尚未测试。至少需要 6 GB 显存和 16 GB 内存。Linux 上需要 5.8 或更新的内核。
  WSL2 下的 LTX 仅对 NVIDIA 显卡提供实验性支持。见
  [LTX 需要什么](docs/zh/models.md#ltx-需要什么)。

| AMD 显卡 | Jasna | LTX |
| --- | --- | --- |
| Radeon RX 9060/9070、Radeon AI PRO R9700 | 支持 | 支持（Windows 为测试版） |
| Radeon RX 7600–7900、Radeon PRO W7000 | 支持 | 支持（Windows 为测试版） |
| Radeon 740M/760M/780M/880M/890M、Ryzen AI Max（8050S/8060S） | 支持（未测试） | 支持（未测试） |
| Radeon RX 6000、Radeon PRO W6000 | 支持（未测试） | 不支持 |
| Radeon 610M/660M/680M/820M/840M/860M | 支持（未测试） | 不支持 |
| Radeon RX 5000、Radeon PRO W5000、RX Vega、RX 500 及更早 | 不支持 | 不支持 |

</details>

## 快速开始

1. 根据操作系统和显卡型号[下载 Jasna](https://github.com/Kruk2/jasna/releases/latest)，将**所有分卷**放在同一个文件夹里。
2. 在 Windows 上用 7-Zip 打开 `.7z.001`，解压到新的空文件夹，例如 `C:\Jasna`。
   如果使用 [AMD 显卡或 Linux](docs/zh/gui.md#amd-和-linux-设置)，请先查看额外的设置步骤。
3. 在 Windows 上双击 `jasna.exe`。添加视频，保留默认的 **BasicVSR++**，点击 **▶**。
4. 输出文件 `Sample 1_restored.mp4` 会保存在 `Sample 1.mp4` 旁边。

**首次处理较慢。** NVIDIA 显卡首次准备模型需要 15–60 分钟，期间请关闭其他使用显卡的应用。AMD 显卡只有首次使用 UNet 4x 时需要准备。

已在使用 Jasna？请查看[更新方法](docs/zh/gui.md#更新)。

## 选择模型

- **BasicVSR++** 免费、速度快，建议先试用它。
- **LTX** 细节更多，但耗时更长。支持者可以用它修复全部马赛克，也可以只修复较大的马赛克。
  建议先用 [**v2 标准画质**](docs/zh/models.md#ltx-选项)。
- **试用模式** 可以免费测试 LTX 的速度，不会修复视频。

[比较模型和处理时间](docs/zh/models.md#需要多长时间) · [LTX 需要什么](docs/zh/models.md#ltx-需要什么)

## Jasna 能做什么

- [手动选择修复区间](docs/zh/segments.md)、[只扫描所选区间](docs/zh/segments.md#马赛克扫描)，或[自动查找有马赛克的场景](docs/zh/segments.md#只修复有马赛克的场景)。
  长时间没有马赛克的片段可以直接复制，保留原始画质。
- 用 `--scan-output` [将马赛克出现的时间和边界框导出为 JSON](docs/zh/cli.md#只查找马赛克不修复)，用 `--scan-interval` 设置检查间隔。
- [将视频加入队列](docs/zh/gui.md#队列)，为每个视频选择预设。每个预设都可以保存自己的[文件名模板](docs/zh/gui.md#输出设置)。
- 处理较长的 LTX 任务时，可以[暂停后继续](docs/zh/models.md#暂停与继续)。处理整个视频时，如果在第 4 步暂停，继续时会重做第 4 步。
- [放大、锐化或调色](docs/zh/advanced_processing.md)，也可以跳过马赛克修复。
- 使用 RTX 40 或 50 系列显卡[将帧率加倍](docs/zh/gui.md#补帧)，让动作更流畅。
- 修复 [VR180 视频](docs/zh/vr180.md)和[静态图片](docs/zh/models.md#静态图片修复sd-15)。
- 在[应用](docs/zh/gui.md)或[浏览器](docs/zh/streaming.md)中边修复边观看。

## 帮助和社区

- [应用指南](docs/zh/gui.md)：队列、预设、输出文件名、视频播放器和激活。
- 遇到问题？点击应用底部的**日志**，再点击**导出**保存日志文件。求助时请附上它。

## 支持本项目

Jasna 是免费的。你的支持用于训练新模型，主要是租用 GPU。支持者会获得支持者模型的
许可证码：

| 支持 | 模型 |
| --- | --- |
| 累计 **15 美元**（Ko-fi：**14 欧元**）或以上 | **UNet 4x**：让修复区域更清晰。<br>**SD 1.5**：用于静态图片的实验性模型。 |
| **25 美元**（Ko-fi：**23 欧元**） | **UNet 4x** 和 **SD 1.5**，再加上<br>**LTX**：比 BasicVSR++ 慢很多，但细节更多。包含这个 LTX 模型以后的更新。 |

**截至 2026 年 10 月 14 日（含当天）**累计支持 **15 美元或以上**的支持者可免费获得 LTX。

**选择 LTX 之前：**

- 在你的电脑上用**试用模式（速度测试）**运行 LTX。它是免费的，可以看出你的 GPU 能否运行 LTX、
  需要多长时间。视频不会被修复。见
  [LTX 需要什么](docs/zh/models.md#ltx-需要什么)。

### 在哪里支持

许可证码**只**能从这里获得：

- [Ko-fi](https://ko-fi.com/kruk2)
- [Unifans](https://app.unifans.io/c/kruk2)
- 中国用户：[闲鱼 (Xianyu)](#在闲鱼购买)，见下文

#### 在闲鱼购买

国内用户可以直接在闲鱼购买，得到的许可证码和其他渠道一样。闲鱼使用单独的人民币本地价格，以商品页面为准。

1. 用闲鱼 App 扫描下面的二维码，会打开卖家的闲鱼主页，在主页上购买。
2. 下单后，卖家会发给你**许可证码**。
3. 按照下面的[如何激活](#如何激活)在 Jasna 中激活。

<img width="200" alt="闲鱼卖家二维码" src="assets/xianyu-qr.png" />

扫不了码？在手机上打开卖家的闲鱼链接：https://m.tb.cn/h.js9k53E?tk=Zd5w68GQLvi

只有这个闲鱼卖家是官方的。闲鱼上其他卖 Jasna 的人都不是官方卖家。

其他出售 Jasna、许可证码或修改版文件的人都是骗子：他们的密钥无法使用，他们的文件
可能在你的电脑上运行隐藏代码。请只从 GitHub 下载 Jasna。

### 如何激活

1. 在上面的任一页面支持。你会收到一个**许可证码**。
2. 在 Jasna 中打开**激活 Jasna**，输入许可证码，选择**我的电脑**或**租用或共用的电脑**，点击**激活**。

一个许可证码可**同时在 3 台设备上**使用。在你自己的、有 TPM 2.0 安全芯片的电脑上
（大多数 Windows 11 电脑），之后 Jasna 可以离线使用。其他情况下，使用支持者模型时需要联网。
详细说明和问题处理：[激活支持者模型](docs/zh/gui.md#激活支持者模型)。租用 GPU：见
[云 GPU](docs/zh/cloud.md)。

使用许可证码即表示你接受[支持者许可条款](SUPPORTER_TERMS.md)（英文）。

## 高级用法

- [应用指南](docs/zh/gui.md) · [模型和速度](docs/zh/models.md) · [显存与 GPU 占用](docs/zh/tuning.md)
- [区间编辑器](docs/zh/segments.md) · [VR180](docs/zh/vr180.md) · [视频与输出设置](docs/zh/advanced_processing.md)
- [命令行](docs/zh/cli.md) · [云 GPU](docs/zh/cloud.md) · [流媒体](docs/zh/streaming.md) · [基准测试](benchmarks/)
- [从源代码运行](docs/en/development.md)（英文）可使用免费的 BasicVSR++。支持者模型需要官方发行版。

## 许可证

Jasna 的公开应用程序源代码采用 AGPL-3.0。模型和捆绑依赖项保留各自的许可条款。
请参阅[许可与源代码范围](LICENSING.md)、
[模型声明](assets/THIRD_PARTY_MODELS.md)和
[发行版源代码对应表](RELEASE_SOURCES.md)。

## 致谢

- **Lada**：Jasna 受 Lada 启发，
  部分地方也基于 Lada。Jasna 使用的 `mosaic_restoration_1.2` 模型由 Lada 作者
  ladaapp 训练。
- **ZeLeFans**：感谢提供 VR 检测模型，以及对马赛克形状和 VR 投影的详细分析。
