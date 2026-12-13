# Cloud GPUs (RunPod, Vast, Docker)

You can run Jasna on a rented GPU with the Linux NVIDIA version, from the
command line. Your License code works there. In a container or virtual machine
Jasna always works online, so the machine counts as one of your 3 devices only
while Jasna runs, and it needs internet while you use supporter models. GitHub source checkouts can't use supporter models.

## What you need

- An NVIDIA GPU with driver **580 or newer**, and at least **80 GB** of disk.
  Rent an RTX card (for example RTX 4090, RTX 5090, RTX A6000 or L40S).
  Data-center GPUs like A100, H100 and B200 don't work.
- `NVIDIA_DRIVER_CAPABILITIES=all` in your template or instance settings, or
  Jasna can't read or save videos. On Vast, add
  `-e NVIDIA_DRIVER_CAPABILITIES=all` to the Docker options.
- Log in as `root`. RunPod and Vast do this by default.
- LTX works on RunPod and Vast. It doesn't work on Modal for now; BasicVSR++
  does.
- Docker: don't start the container with `--pid=host`.
- LTX needs a real GPU or GPU passthrough. It doesn't start on virtual GPU services that
  add their own libraries to every program (`/etc/ld.so.preload`).

## Install

Paste these lines into the terminal of your rented machine. They download the
newest Jasna into `/root`:

```bash
apt-get update && apt-get install -y curl zstd wget libgl1 libglib2.0-0

cd /root
curl -s https://api.github.com/repos/Kruk2/jasna/releases/latest | grep -o 'https://[^"]*jasna-linux-nvidia-[^"]*part[0-9]*' | sort -u | xargs -n1 wget
cat jasna-linux-nvidia-*.part* | zstd -dc | tar -xpf - --same-owner
cd jasna-linux-nvidia-*/
```

Keep Jasna on the machine's own disk. It won't start from `/workspace`, a
network drive or a network volume.

## Check the video encoder

Some rented machines have a GPU whose video encoder doesn't work. Check it
before you activate; it takes a second:

```bash
./tools/ffmpeg -loglevel error -f lavfi -i testsrc2=duration=1:size=1280x720 -c:v hevc_nvenc -f null - && echo OK
```

No `OK`? Try `--video-encoder cpu` for file exports. Jasna can also switch to CPU
encoding automatically. It is slower, so test a short video before renting more time.

## Activate

```bash
export XDG_CONFIG_HOME=/root/jasna-config
./jasna --license-code YOUR-LICENSE-CODE
```

After `installation verified` it can look stuck for up to a minute. Just
wait, don't press Ctrl+C.

Run the `export` line every time before starting Jasna. If `jasna-config` is
gone (for example on a new machine), just activate again. Don't put it in
RunPod's `/workspace`, and don't share it: anyone who has it can use your
activation.

## Restore a video

```bash
export XDG_CONFIG_HOME=/root/jasna-config
./jasna --input /root/video.mp4 --output /root/video-restored.mp4 --restoration-model-name ltx
```

The first time, Jasna asks to download the LTX model (15 GB). Type `y`.

On RTX 50-series cards, `--ltx-fast` speeds up the LTX step. The saving
for the whole video is smaller. See [processing times](models.md#how-long-it-takes).

To send a video up and get the result back, use your provider's file
manager, or run this on your PC:

```bash
scp -P PORT video.mp4 root@HOST:/root/
scp -P PORT root@HOST:/root/video-restored.mp4 .
```
