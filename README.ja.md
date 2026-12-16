> **支援者向けモデルの正規ライセンスコードを入手できるのは、[Ko-fi](https://ko-fi.com/kruk2)、[Unifans](https://app.unifans.io/c/kruk2)、中国では[中国語版 README](README.zh.md#在闲鱼购买) の販売者だけです。**

[English](README.md) | [**日本語**](README.ja.md) | [中文](README.zh.md)

# <img width="32" src="https://github.com/Kruk2/jasna/blob/main/assets/jasna-logo.png?raw=true" /> Jasna

Jasna は GPU を使って動画や画像のモザイクを復元します。BasicVSR++ による動画の復元は無料です。
LTX と静止画の復元は支援者向けです。

<img width="1280" height="820" alt="Jasna main window" src="assets/jasna-main-window.png" />

## 必要なもの

- **NVIDIA** の GTX 16 シリーズ / RTX 20 シリーズ以降と、新しいドライバー
  （Windows で 610 以上、Linux で 580 以上）。GTX 10 シリーズ以前では動きません。
- **NVIDIA DGX Spark**（GB10、Ubuntu 24.04）では `linux-arm64-nvidia` をダウンロードしてください。
  Spark では RTX 超解像とフレーム生成は使えません。
- **AMD** Radeon RX 6000 以降（実験的）。検証済みは RX 7000/9000 で、
  RX 6000 は未検証です。
- ローカルディスク上のフォルダー。パスに日本語、中国語、アクセント付きの文字
  など、英語以外の文字を含まないこと。

<details>
<summary>詳細</summary>

- NVIDIA: NVIDIA の [GPU 一覧](https://developer.nvidia.com/cuda/gpus)で
  コンピュート能力が 7.5 以上である必要があります。A100、H100、B200 などの
  データセンター向け GPU では動きません。
- AMD: 下の表をご覧ください。UNet 4x の二次復元に対応しています。
- CPU: AES 命令（AES-NI）が必要です。ここ 10 年ほどの CPU ならほぼ対応しています。
  仮想マシンでは CPU の種類を `host` にしてください。
- ディスク形式: Windows では NTFS、Linux では ext4、Btrfs、XFS、ZFS。ネットワーク
  ディスクは非対応です。SSD を使ってください。ハードディスク（HDD）では起動と
  モデルの読み込みが遅くなります。
- LTX は NVIDIA GTX 16 シリーズ（とても遅い）、RTX、DGX Spark、AMD Radeon RX 7000/9000 で動作します。
  AMD 内蔵 GPU は未検証です。VRAM 6 GB 以上、RAM 16 GB 以上、Linux ではカーネル 5.8 以降が必要です。
  NVIDIA GPU を使った WSL2 での LTX の動作は実験段階です。
  [LTX に必要なもの](docs/ja/models.md#ltx-に必要なもの)をご覧ください。

| AMD GPU | Jasna | LTX |
| --- | --- | --- |
| Radeon RX 9060/9070、Radeon AI PRO R9700 | 対応 | 対応（Windows はベータ版） |
| Radeon RX 7600–7900、Radeon PRO W7000 | 対応 | 対応（Windows はベータ版） |
| Radeon 740M/760M/780M/880M/890M、Ryzen AI Max（8050S/8060S） | 対応（未検証） | 対応（未検証） |
| Radeon RX 6000、Radeon PRO W6000 | 対応（未検証） | 非対応 |
| Radeon 610M/660M/680M/820M/840M/860M | 対応（未検証） | 非対応 |
| Radeon RX 5000、Radeon PRO W5000、RX Vega、RX 500 以前 | 非対応 | 非対応 |

</details>

## クイックスタート

1. OS とグラフィックカードに合う [Jasna をダウンロード](https://github.com/Kruk2/jasna/releases/latest)し、**すべての分割ファイル**を同じフォルダーに保存します。
2. Windows では `.7z.001` を 7-Zip で開き、`C:\Jasna` などの新しい空のフォルダーに展開します。
   [AMD または Linux](docs/ja/gui.md#amd-と-linux-のセットアップ) の場合は、先に追加の手順を確認してください。
3. Windows では `jasna.exe` をダブルクリックします。動画を追加し、**BasicVSR++** のまま **▶** を押します。
4. `Sample 1.mp4` と同じフォルダーに `Sample 1_restored.mp4` が保存されます。

**最初の処理は時間がかかります。** NVIDIA ではモデルの準備に 15～60 分かかります。その間は GPU を使う他のアプリを閉じてください。AMD では UNet 4x の初回だけ準備が必要です。

すでに Jasna をお使いの方は[更新方法](docs/ja/gui.md#更新)をご覧ください。

## モデルの選び方

- **BasicVSR++** は無料で高速です。まずはこちらをお試しください。
- **LTX** は時間がかかりますが、細部まで復元できます。支援者はすべてのモザイクにも、大きなものだけにも使えます。
  まずは [**v2 標準画質**](docs/ja/models.md#ltx-のオプション) がおすすめです。
- **お試しモード** では無料で LTX の速度を測れます。動画は復元されません。

[モデルと所要時間の比較](docs/ja/models.md#所要時間) · [LTX に必要なもの](docs/ja/models.md#ltx-に必要なもの)

## Jasna でできること

- [復元する区間を自分で選ぶ](docs/ja/segments.md)、[選択した区間だけをスキャンする](docs/ja/segments.md#モザイクスキャン)、[モザイクのあるシーンを自動で探す](docs/ja/segments.md#モザイクのあるシーンだけ)。
  モザイクのない部分が長く続く場合は、元の画質のままコピーできます。
- `--scan-output` で[モザイクの時刻と位置を JSON に書き出す](docs/ja/cli.md#復元せずにモザイクを探す)。`--scan-interval` で調べる間隔を指定できます。
- [キュー](docs/ja/gui.md#キュー)に動画を追加し、動画ごとにプリセットを選ぶ。プリセットごとに[ファイル名のテンプレート](docs/ja/gui.md#出力設定)を保存できます。
- 長い LTX ジョブを[一時停止して再開する](docs/ja/models.md#一時停止と再開)。動画全体を処理する場合、ステップ4で一時停止すると、再開時にステップ4を最初からやり直します。
- モザイクを復元せずに[動画の拡大、シャープ化、色調整](docs/ja/advanced_processing.md)だけを行う。
- RTX 40・50 シリーズで[フレームレートを 2 倍にする](docs/ja/gui.md#フレーム生成)。
- [VR180 動画](docs/ja/vr180.md)や[静止画](docs/ja/models.md#静止画復元sd-15)を復元する。
- 復元しながら[アプリ](docs/ja/gui.md)や[ブラウザー](docs/ja/streaming.md)で見る。

## ヘルプとコミュニティ

- [アプリガイド](docs/ja/gui.md): キュー、プリセット、出力名、動画プレーヤー、
  有効化。
- 問題がある場合: アプリ下部の**ログ**を押し、**エクスポート**でログファイルを
  保存します。質問するときに添付してください。

## プロジェクトを支援する

Jasna は無料です。支援は新しいモデルの訓練に使われます。主に GPU レンタル代
です。支援者には支援者向けモデルのライセンスコードが届きます:

| 支援額 | モデル |
| --- | --- |
| **合計 15 USD**（Ko-fi は **14 EUR**）以上 | **UNet 4x**: 復元した部分をよりシャープにします。<br>**SD 1.5**: 静止画用の実験的なモデル。 |
| **25 USD**（Ko-fi は **23 EUR**） | **UNet 4x** と **SD 1.5**、さらに<br>**LTX**: BasicVSR++ よりずっと遅いですが、より細かく復元します。この LTX モデルの今後のアップデートも含みます。 |

**2026 年 10 月 14 日までに 15 USD 以上**支援した方は、LTX を無料で使えます。

**LTX を選ぶ前に:**

- PC で LTX を**お試しモード（速度テスト）**で動かしてください。無料で、お使いの GPU で
  LTX が動くか、どれくらい時間がかかるかが分かります。動画は復元されません。
  [LTX に必要なもの](docs/ja/models.md#ltx-に必要なもの)をご覧ください。

### 支援できる場所

ライセンスコードは次の場所で**のみ**入手できます:

- [Ko-fi](https://ko-fi.com/kruk2)
- [Unifans](https://app.unifans.io/c/kruk2)
- 中国の方: [中国語版 README](README.zh.md#在闲鱼购买) をご覧ください

それ以外で Jasna、コード、改変ファイルを販売している人は詐欺です。そのキーは
使えず、そのファイルは PC 上で隠れたコードを実行する可能性があります。Jasna は
GitHub からのみダウンロードしてください。

### 有効化の手順

1. 上のどれかで支援します。**ライセンスコード**が届きます。
2. Jasna で **Jasna を有効化**を開き、ライセンスコードを入力し、
   **自分のPC**か**レンタル・共用のPC**を選んで**有効化**を押します。

1 つのライセンスコードは**同時に 3 台**まで使えます。TPM 2.0 セキュリティチップの
ある自分の PC（多くの Windows 11 PC）では、その後オフラインで動きます。それ以外では、
支援者向けモデルを使う間インターネットが必要です。詳しい説明とトラブル対応:
[支援者向けモデルの有効化](docs/ja/gui.md#支援者向けモデルの有効化)。レンタル GPU:
[クラウド GPU](docs/ja/cloud.md) をご覧ください。

ライセンスコードを使うと、[支援者ライセンス規約](SUPPORTER_TERMS.md)（英語）に同意したことになります。

## 上級者向け

- [アプリガイド](docs/ja/gui.md) · [モデルと速度](docs/ja/models.md) · [VRAM と GPU 使用量の調整](docs/ja/tuning.md)
- [区間エディター](docs/ja/segments.md) · [VR180](docs/ja/vr180.md) · [動画と出力の設定](docs/ja/advanced_processing.md)
- [コマンドライン](docs/ja/cli.md) · [クラウド GPU](docs/ja/cloud.md) · [ストリーミング](docs/ja/streaming.md) · [ベンチマーク](benchmarks/)
- [ソースから実行](docs/en/development.md)（英語）すると無料の BasicVSR++ を使えます。支援者向けモデルには公式リリースが必要です。

## ライセンス

Jasna の公開アプリケーションソースは AGPL-3.0 です。モデルと同梱依存関係には、
それぞれのライセンスが適用されます。[ライセンスとソース公開範囲](LICENSING.md)、
[モデルの通知](assets/THIRD_PARTY_MODELS.md)、
[リリースソース対応表](RELEASE_SOURCES.md)をご覧ください。

## 謝辞

- **Lada**: Jasna は Lada に
  着想を得ており、一部は Lada をベースにしています。Jasna で使っている
  `mosaic_restoration_1.2` モデルは、Lada 作者の ladaapp によって訓練されました。
- **ZeLeFans**: VR 検出モデルと、モザイクの形状および VR 投影に関する詳細な
  分析に感謝します。
