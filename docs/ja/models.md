# モデルの選び方

## 検出モデル

検出モデルは各フレームのモザイクを見つけます。

- **`rfdetr-v6`**（デフォルト、同梱）: 高速で、ほとんどの動画に合います。迷ったら
  これを使ってください。
- **`rfdetr-v6-large`**: 検出は良くなりますが遅くなります。4K では良い場合が
  あります。別途ダウンロードです。お使いの GPU 用のファイルを
  `model_weights/` に置くと、Jasna が自動で見つけます。
  - NVIDIA:
    [rfdetr-v6-large.onnx](https://github.com/Kruk2/jasna/releases/download/0.1/rfdetr-v6-large.onnx)
  - AMD:
    [rfdetr-v6-large.pt](https://github.com/Kruk2/jasna/releases/download/0.1/rfdetr-v6-large.pt)
- **`rfdetr-vr-v1`**（同梱）: VR180 動画に最適です。
- **`zelefans-vr-yolo-v2`**（別途ダウンロード）: もう 1 つの VR180 用モデルです。
- **Lada YOLO** モデル: 2D アニメーションでは良い場合があります。

AMD では RF-DETR は NVIDIA より遅くなります。検出品質より速度を優先する
場合は `lada-yolo-v4` を使ってください。

各モデルはそれぞれに合ったしきい値を使います。モザイクを見逃すときは
**検出しきい値**（**検出**タブ、または `--detection-score-threshold`）を下げ、
モザイクのない部分まで復元されるときは上げてください。

```bash
jasna --input input.mp4 --output output.mkv --detection-model rfdetr-v6
```

[区間エディター](segments.md)では、動画ごとに別の検出モデルを選べます。

## 復元モデル

| | **BasicVSR++**（デフォルト） | **LTX** |
| --- | --- | --- |
| 速度 | 速い | 遅い（動画と GPU によります） |
| 品質 | 良い | より精細で自然 |
| GPU | 対応するすべての GPU | NVIDIA または対応 AMD GPU（Windows の AMD LTX はベータ版） |
| 料金 | 無料 | 支援者向け（[プロジェクトを支援する](../../README.ja.md#プロジェクトを支援する)） |

LTX はモザイクで隠れた部分を推測するため、細部や一瞬の動きが元と違って見えたり、
消えたりすることがあります。Jasna が検出した範囲を確認するには、
[動画をスキャン](segments.md#モザイクスキャン)して「**プレビューにマスクを表示**」をオンにしてください。

LTX は、特に大事な動画やシーンに使ってください。選ぶ前に
**お試しモード**で PC が LTX を動かせるか、どれくらい時間が
かかるかを確認してください。**モデル**タブで
選ぶか、次のように指定します。

```bash
jasna --input input.mp4 --output output.mkv --restoration-model-name ltx
```

### LTX に必要なもの

- **ライセンス**: LTX を含むライセンスコード（25 USD、UNet 4x と SD 1.5 も含む、
  [プロジェクトを支援する](../../README.ja.md#プロジェクトを支援する)を参照）。ない場合、アプリでは
  代わりに**お試しモード**を選べます（下記参照）。CLI はエラーで止まります。
- **GPU**: NVIDIA RTX 30、40、50 シリーズ。RTX 20 シリーズも動くはずですが、
  検証したのは RTX 2080 Ti だけです。GTX 16 シリーズも動きますが、とても遅いです。
  DGX Spark（GB10、Ubuntu 24.04）では `linux-arm64-nvidia` 版で LTX を使えます。
  AMD Radeon RX 7000/9000 と Radeon AI PRO R9700 は Linux で動作し、Windows の AMD は
  **ベータ版**です。AMD 内蔵 GPU は未検証です。
  [AMD GPU の表](../../README.ja.md#必要なもの)をご覧ください。
- **VRAM**: 最低 6 GB。VRAM が多いほど速くなります。少ないカードではモデルの
  一部をシステム RAM に置きます。
- **システム RAM**: 最低 16 GB（LTX は約 10 GB 使います）。
- **Linux**: カーネル 5.8 以降（`uname -r` で確認できます）。一部の NAS など、
  古いシステムでは LTX を使えません。
- **WSL2**: NVIDIA GPU で実験的に対応しています。Jasna は Linux 側のファイルシステム
  （例：`~/jasna`）に展開してください。お試しモードが動作しても、LTX による復元に失敗することがあります。
- **ディスク**: モデルは同梱されていません。初めて LTX のジョブを始めるとき、
  Jasna はダウンロード前に確認し、選んだモデルだけをダウンロードします。

  | モデル | ダウンロード |
  | --- | ---: |
  | 標準画質（デフォルト） | 約 15 GB |
  | 高速モード | 約 9 GB |
  | 良好画質・v1 モデル（追加） | それぞれさらに約 13 GB |

  Hugging Face に接続できない場合（中国など）は、自動で hf-mirror.com を
  使います。ダウンロードが止まったら、もう一度始めると続きから再開します。
  それでも失敗する場合は
  [LTX を手動でダウンロードする](#ltx-を手動でダウンロードする)を見てください。

LTX はストリーミングでは使えません。LTX では
ノイズ除去はオフになり、二次復元は RTX Super Res だけが使えます。**大きなモザイクだけ LTX**
（`--ltx-auto-split`）では、BasicVSR++ で復元する小さなモザイクにノイズ除去が使われます。

### 一時停止と再開

LTX とほとんどの区間ジョブは **Ⅱ** で一時停止できます。**▶** を押すと再開します。Jasna を開き直してもキューは戻ります。
動画がキューにない場合だけ、同じ出力先と設定で追加し直します。CLI では同じコマンドをもう一度実行します。

**■** が表示されるジョブは、停止すると最初からやり直します。[BasicVSR++ の区間ジョブ](segments.md#作業ディレクトリ)の一部も該当します。

再開すると、まず保存済みの LTX の処理結果を確認します。**保存した進捗を確認中** には確認の進み具合が表示されます。長い動画では数分かかることがあります。

**ステップ4（保存中）** で一時停止しても、ステップ1～3の結果は残ります。
動画全体を処理する場合は、ステップ4を動画の先頭からやり直します。
区間を指定した場合は、保存済みの部分を残し、保存途中だった部分の先頭から再開します。

入力や設定を変えた場合や
Jasna を更新した場合は、最初からやり直す前に確認します（アプリでは
[キュー](gui.md#キュー)の**古い進捗**を参照）。コーデック、画質、カラー LUT、
シャープ化だけを変えた場合は、保存済みの LTX の処理を使い、残りをやり直します。
区間のない BasicVSR++ のジョブは再開できません。

### LTX を手動でダウンロードする

<details>
<summary>ファイルとダウンロード先を表示</summary>

Jasna でのダウンロードが何度も失敗する場合は、ブラウザで
[huggingface.co/Kruk2/ltx-restore](https://huggingface.co/Kruk2/ltx-restore/tree/0.13.0)
（または [hf-mirror.com](https://hf-mirror.com/Kruk2/ltx-restore/tree/0.13.0)）から
ファイルを取得してください。必要なのは選んだモデルのファイルと、その VAE ファイルです（基本画質 v1 は 4 ファイル、
それ以外は 3 ファイル）。
Jasna 0.12 では `0.12.1` ブランチ、0.11.3 以前では `main` ブランチを使ってください。

| 選んだモデル | ファイル |
| --- | --- |
| 標準画質 | `ltx-restore-alpha2-distill2-int8.safetensors.enc` |
| 標準画質 + 高速モード | `ltx-restore-alpha2-distill2-nvfp4.safetensors.enc` |
| 良好画質 | `ltx-restore-alpha2-distill4-int8.safetensors.enc` |
| 良好画質 + 高速モード | `ltx-restore-alpha2-distill4-nvfp4.safetensors.enc` |
| 標準画質 v1・良好画質 v1 | 上の名前の `alpha2` を `alpha1` にしたもの |
| 基本画質 v1 | `ltx-restore-alpha1-distill1-int8.safetensors.enc` |
| 基本画質 v1 + 高速モード | `ltx-restore-alpha1-distill1-nvfp4.safetensors.enc` |
| 高画質 v1 | `ltx-restore-alpha1-distill8-int8.safetensors.enc` |
| 高画質 v1 + 高速モード | `ltx-restore-alpha1-distill8-nvfp4.safetensors.enc` |
| 最高画質 v1 | `ltx-restore-alpha1-int8.safetensors.enc` |
| 最高画質 v1 + 高速モード | `ltx-restore-alpha1-nvfp4.safetensors.enc` |
| VAE（基本画質 v1） | `vae.safetensors.enc`、`vae-encoder-half.safetensors.enc`、`vae-decoder-max.safetensors.enc` |
| VAE（それ以外のモデル） | `vae.safetensors.enc`、`vae-decoder-full.safetensors.enc` |

別の **LTX エンコーダー**や **LTX デコーダー**を選んだ場合は、それに合わせて `vae-encoder-half`、`vae-encoder-max`
（フルは `vae.safetensors.enc`）または `vae-decoder-full`、`vae-decoder-half`、`vae-decoder-max`
（`.safetensors.enc`）を取得してください。

すべて Jasna フォルダー内の `model_weights/ltx-restore` に置きます（`ltx-restore`
フォルダーがなければ作成）。ファイル名は `.enc` を含めてそのままにしてください。
LTX のジョブをもう一度始めると、ダウンロードの確認は出ません。

</details>

### LTX のオプション

- **モデル**では、まず **v2 標準画質**（デフォルト）がおすすめです。一覧の処理速度はこのモデルとの比較です。
  **v2 良好画質**は少し精細で、処理時間は約 1.5 倍です。
  CLI では標準に `--restoration-model-name ltx`、良好に `ltx-4step` を使います。

  区切り線の下は旧版の **v1** です。ほとんどの動画では v2 のほうがきれいです。**v1 基本画質**
  （**詳細**表示）は v2 標準画質より約 1.7 倍速く、やわらかい仕上がりです。**エキスパート**表示では
  **v1 標準画質** と **v1 良好画質**（それぞれ v2 と同じ速さ）、**v1 高画質**（処理時間は v2 標準画質の約 2.5 倍）、
  **v1 最高画質**（約 5 倍）も選べます。CLI では順に `ltx-basic`、`ltx-v1`、`ltx-4step-v1`、`ltx-8step`、`ltx-undistilled` です。
- **高速モード**（RTX 50 シリーズ、DGX Spark）は LTX の処理が速く、ダウンロードも小さくなります。細部は少し減ることがあります。CLI では `--ltx-fast` を使います。
- **大きなモザイクをより鮮明に**: 大きなモザイク（クローズアップ、4K）を
  より精細にします。ほとんどの動画に大きなモザイクがあるため、動画全体で最大約 3 倍時間がかかります。空き VRAM が約 9 GB
  必要で、12 GB のカードでも使えます。足りない場合は通常
  どおり復元します。CLI: `--ltx-large-canvas`。
- **LTX の重なり**（**エキスパート**表示）: LTX が復元する区間どうしで共有するフレーム数で、既定は `17` です。
  モザイクが 4 秒以上続く場面では少ないほど速くなります。`33` は重なりの多い従来のモードです。CLI:
  `--ltx-overlap 33`。
- **シード**（**エキスパート**表示）: シードを変えると結果が少し変わり、同じシードなら同じ結果に
  なります。CLI: `--ltx-seed 7`。
- **お試しモード**: モデルやライセンスなしで LTX を実際の速度で動かし、
  お使いの PC での速さを確認できます。動画は復元**されません**。
  CLI: `--ltx-trial`。
- **大きなモザイクだけ LTX**: 大きなモザイクは LTX、小さなものは高速な
  BasicVSR++ で復元します。最も大きいときの最も長い辺が動画の高さのこの割合以上なら
  大きいとみなします。1080p より縦に大きい動画は 1080p として数えます。初期設定はオンで 9% です。小さなモザイクが多い動画で
  時間を節約できます。CLI: `--ltx-auto-split 9`（`0` でオフ）。
- **LTX エンコーダー**と **LTX デコーダー**（**エキスパート**表示）: **自動**のままにしてください。
  **マックス**は速くなりますが、少しやわらかい仕上がりです。基本画質 v1 がやわらかすぎる場合は、
  両方を**フル**にします。別の選択肢は、開始を押したときにダウンロードされます。
  CLI: `--ltx-vae-encoder` と `--ltx-vae-decoder`。

LTX をプレビューするには、[区間エディター](segments.md)を開いて区間を選び、
LTX を選んで**復元プレビュー**をオンにします。動画プレーヤーは常に
BasicVSR++ を使います。

### 所要時間

[0.12.4 のテスト](../../benchmarks/2026-11-24_ltx_gpus_30min.md)は Linux で標準画質を使いました。
約 6 割の時間にモザイクがある 30 分の動画から、**1080p 動画 1 時間**の所要時間を見積もりました。

| GPU | デフォルト | 大きなモザイクをより鮮明に | 高速モード |
| --- | ---: | ---: | ---: |
| RTX 5090 | 約 40 分 | 約 50 分 | 約 35 分 |
| RTX 5080 | 約 1 時間 5 分 | 約 1 時間 25 分 | 約 55 分 |
| RTX 4080 | 約 1 時間 15 分 | 約 1 時間 40 分 | 使えません |
| RTX 3090 | 約 1 時間 45 分 | 約 2 時間 15 分 | 使えません |

この動画では高速モードで全体の時間が約 10% 短くなりました。初回は準備に時間がかかります。
自分の動画での目安は **お試しモード** で確認してください。

[0.13.1 の別のテスト](../../benchmarks/2026-12-13_ltx_linux_nvidia_0.13.0_vs_0.13.1.md)では、
Linux の RTX 5090 で短い動画 4 本を処理したところ、0.13.0 より所要時間が 28～55% 短くなりました。

### 復元モデルなし

動画全体だけを良くしたいとき（フレーム生成、アップスケール、カラー LUT、シャープネス）は、
**モデル**タブで**なし**を選びます。Jasna はモザイクを探さず、復元もしないので、
復元モデルを読み込みません。

```bash
jasna --input input.mp4 --output output.mkv --restoration-model-name none --frame-generation 2x
```

インターレース動画のインターレース解除と 60 → 30 FPS も含まれます。どれもオンでない場合、Jasna は出力設定で動画を再エンコードするだけです。コーデックや画質の値を手早く比べたいときに使えます。
区間とストリーミングには復元モデルが必要です。

アップスケールだけのジョブは、動画がすでにアップスケールの高さ以上なら「Nothing to do」で止まります。

## 二次復元

Jasna は各モザイクを 256x256 の画像として復元します。大きなモザイク、
クローズアップ、4K 動画では、ぼやけて見えることがあります。二次復元モデルは
この画像をフレームに戻す前に大きく（512x512 または 1024x1024）するので、
結果がよりシャープになります。

UNet 4x は NVIDIA と対応 AMD GPU で使えます。RTX Super Res と Topaz TVAI は
NVIDIA が必要です。

- **UNet 4x**（支援者向け）: 品質は TVAI `iris-2` に近く、
  TVAI より高速です。
  [プロジェクトを支援する](../../README.ja.md#プロジェクトを支援する)を
  ご覧ください。
- **RTX Super Res**（無料）: 非常に高速で、インストールは不要です。
  品質はまずまずです。一部の動画ではフリッカーが出るので、まず短いクリップで
  試してください。
- **Topaz TVAI**: UNet 4x と同程度ですが、非常に遅いです。
  [Topaz Video](https://www.topazlabs.com/topaz-video) が必要です（有料、
  Windows のみ）。`iris-2` モデルを使ってください。

LTX では RTX Super Res だけが、大きなモザイクにだけ使えます。例:
`jasna --input input.mp4 --output output.mkv --restoration-model-name ltx --secondary-restoration rtx-super-res`

```bash
jasna --input input.mp4 --output output.mkv --secondary-restoration unet-4x
```

TVAI では、環境変数 `TVAI_MODEL_DATA_DIR` と `TVAI_MODEL_DIR` を
Topaz Video のモデルフォルダーに、下のように設定してください。
`--tvai-args` で他の Topaz の設定を変えられます。

<img width="505" height="37" alt="Topaz Video environment variables" src="https://github.com/user-attachments/assets/e19ced9d-d549-4e85-b20f-888e42466f1d" />

### 速度と VRAM の比較

1080p 動画 2 本での時間と VRAM:

| 二次復元の種類           | サンプル 1 1080p  | サンプル 2 1080p  |
| ------------------------ | -----------------:| -----------------:|
| 二次復元なし             | 22秒 / 10.0 GB VRAM | 11秒 / 10.7 GB VRAM |
| UNet 4x                  | 29秒 / 12.5 GB VRAM | 14秒 / 12.6 GB VRAM |
| RTX Super Res            | 25秒 / 11.7 GB VRAM | 13秒 / 11.4 GB VRAM |
| TVAI (2 workers, Iris-2) | 52秒 / 12.1 GB VRAM | 24秒 / 12.4 GB VRAM |

## 静止画復元（SD 1.5）

画像では、Jasna は別のモデルを使います。訓練済みの Stable Diffusion 1.5
モデルです。キューに画像を追加する（または CLI で渡す）と、Jasna は自動で
このモデルを使います。

```bash
jasna --input photo.png --output restored.png
```

- 支援者向けです。1 つのライセンスコードに SD 1.5、UNet 4x、LTX を含められます。
  [プロジェクトを支援する](../../README.ja.md#プロジェクトを支援する)を
  ご覧ください。
- ダウンロードには含まれていません。約 **6.9 GB** です。Jasna は
  [huggingface.co/Kruk2/sd-15-jav](https://huggingface.co/Kruk2/sd-15-jav)
  からダウンロードする前に確認します。
- 約 **7 GB の VRAM** が必要です。大きな 4K 画像ではもう少し必要です。

このモデルは実験的です。結果は画像ごとに大きく変わりますが、とても良く
なるものもあります。いくつか作って、最も良いものを残してください。

```bash
jasna --input photo.png --output restored.png --sd15-variants 4
```

GUI でシードを 1 つずつ試すには、
[画像を対話的に処理](gui.md#画像を-1-枚ずつ処理)を使ってください。すべての
オプション（`--sd15-steps`、`--sd15-strength`、`--sd15-seed` など）は
[CLI リファレンス](cli.md#sd-15-画像復元)にあります。
