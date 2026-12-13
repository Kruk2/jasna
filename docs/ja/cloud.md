# クラウド GPU (RunPod、Vast、Docker)

レンタルした GPU でも、Linux NVIDIA 版をコマンドラインで使えます。ライセンスコードも
そのまま使えます。コンテナーや仮想マシンの中では Jasna は常にオンラインで動くため、
そのマシンが 3 台の枠の 1 つに数えられるのは Jasna を動かしている
間だけで、支援者向けモデルを使う間はインターネット接続が必要です。GitHub のソース版
では支援者向けモデルを使えません。

## 必要なもの

- ドライバー **580 以降**の NVIDIA GPU と、**80 GB** 以上のディスク。
  RTX カード（例: RTX 4090、RTX 5090、RTX A6000、L40S）を借りてください。
  A100、H100、B200 などのデータセンター向け GPU では動きません。
- テンプレートかインスタンスの設定に `NVIDIA_DRIVER_CAPABILITIES=all`。
  これがないと動画を読み込めず、保存もできません。Vast では Docker
  オプションに `-e NVIDIA_DRIVER_CAPABILITIES=all` を追加します。
- `root` でログイン。RunPod と Vast は最初からそうなっています。
- LTX は RunPod と Vast で使えます。今のところ Modal では LTX が使えません
  （BasicVSR++ は使えます）。
- Docker: コンテナーを `--pid=host` で起動しないでください。
- LTX には実際の GPU か GPU パススルーが必要です。すべてのプログラムに独自のライブラリを追加する仮想 GPU サービス（`/etc/ld.so.preload`）では起動しません。

## インストール

借りたマシンのターミナルに次の行を貼り付けます。最新の Jasna を `/root` に
ダウンロードします:

```bash
apt-get update && apt-get install -y curl zstd wget libgl1 libglib2.0-0

cd /root
curl -s https://api.github.com/repos/Kruk2/jasna/releases/latest | grep -o 'https://[^"]*jasna-linux-nvidia-[^"]*part[0-9]*' | sort -u | xargs -n1 wget
cat jasna-linux-nvidia-*.part* | zstd -dc | tar -xpf - --same-owner
cd jasna-linux-nvidia-*/
```

Jasna はマシン自身のディスクに置いてください。`/workspace`、ネットワークドライブ、
ネットワークボリュームからは起動できません。

## 動画エンコーダーを確認

レンタルマシンの中には、GPU の動画エンコーダーが動かないものがあります。
有効化の前に確認してください。1 秒で終わります:

```bash
./tools/ffmpeg -loglevel error -f lavfi -i testsrc2=duration=1:size=1280x720 -c:v hevc_nvenc -f null - && echo OK
```

`OK` が出ない場合、ファイルへの出力には `--video-encoder cpu` を試してください。
自動で CPU に切り替わる場合もあります。遅くなるので、延長する前に短い動画で試してください。

## 有効化

```bash
export XDG_CONFIG_HOME=/root/jasna-config
./jasna --license-code YOUR-LICENSE-CODE
```

`installation verified` の後、最大 1 分ほど止まって見えることがあります。
Ctrl+C は押さずに待ってください。

Jasna を起動する前に毎回 `export` を実行してください。`jasna-config` がなくなった
場合（新しいマシンなど）は、もう一度有効化するだけです。RunPod の `/workspace` には
置かず、人にも渡さないでください。持っている人は誰でもあなたの有効化を使えてしまいます。

## 動画を復元する

```bash
export XDG_CONFIG_HOME=/root/jasna-config
./jasna --input /root/video.mp4 --output /root/video-restored.mp4 --restoration-model-name ltx
```

最初の 1 回だけ LTX モデル (15 GB) のダウンロードを聞かれます。`y` を入力します。

RTX 50 シリーズでは `--ltx-fast` で LTX の処理が速くなります。動画全体の短縮幅は
それより小さくなります。[所要時間](models.md#所要時間)をご覧ください。

動画のアップロードと結果のダウンロードは、レンタル先のファイル画面を使うか、
PC で次を実行します:

```bash
scp -P PORT video.mp4 root@HOST:/root/
scp -P PORT root@HOST:/root/video-restored.mp4 .
```
