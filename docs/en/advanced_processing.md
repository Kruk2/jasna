# Advanced Processing

Extra features for special cases. Everything here works in the GUI (each
setting has a tooltip) and in the CLI.

## Denoising

Restored areas can have some noise. **Denoise Strength**
(`--denoise low|medium|high`) cleans only the restored areas. The rest of the
frame is not changed. Start with `low`, and go higher only if the noise is
still visible.

With LTX it only works on the small mosaics of **LTX only for big mosaics**.

## Detection stability

Detection is not perfect from frame to frame. A mosaic can disappear for one
or two frames. Then the clip is cut in pieces, with a visible seam and one
frame not restored. A false detection on a single frame starts a restore that
is not needed.

- **Max Detection Gap** (`--max-detection-gap`, default `2`): fills gaps up to
  N frames when the mosaic comes back at the same place. LTX always fills gaps
  of up to 3 frames; values above 3 apply to LTX too.
- **Min Detection Duration** (`--min-detection-duration`, default `2`): drops
  detections shorter than N frames. Those frames stay as they are. Works the
  same with LTX.

Keep both small, so real short mosaics are not affected. `0` turns either one
off.

## Scene cut detection

Without it, a mosaic can be tracked across a hard cut, and the restorer mixes
two different shots. **Scene Cut Detection** (`--scene-detection`, on by
default) finds hard cuts and ends every clip there. It runs on the GPU and
costs almost nothing.

Turn it off (`--no-scene-detection`, or the switch in the **Detection** tab, **Expert** view) only if
clips are split where there is no real cut.

## 60 FPS to 30 FPS

For 60 (or 59.94) FPS video, **Reduce 60 FPS to 30 FPS**
(`--retarget-high-fps`) processes every second frame and saves 30 (or 29.97)
FPS. That is half the work. Audio and speed stay correct. Other frame rates
are not changed.

- **Auto** (`auto`, default): only with LTX, where it saves the most time.
- **Always** (`on`): with every model.
- **Never** (`off`): keep the full frame rate.

```bash
jasna --input input.mp4 --output output.mp4 --retarget-high-fps off
```

With [selected ranges](segments.md), Auto keeps the
full frame rate and Always can't be used. Not with streaming. Double frame rate
[deinterlacing](#interlaced-video) keeps all its frames.

## Playable While Processing (fMP4)

A normal MP4 opens only after the job is done. With **Playable While
Processing** (`--fmp4`) you can play the output while it is still being made,
for example to check quality early. If the job stops in the middle, the file
still plays.

```bash
jasna --input input.mp4 --output output.mp4 --fmp4
```

The video grows a few seconds at a time, and players can show the wrong
length until the job ends. Works only for `.mp4` and `.mov` output. Not
available with streaming or [selected ranges](segments.md).

## Interlaced video

Old TV, camcorder and DVD recordings are often interlaced: moving things show
thin comb lines. Set **Deinterlace** in the **Model** tab (Advanced view,
`--deinterlace`) to `Fast` for these videos. Jasna then looks at the picture to
find them, also when the file says it is progressive, and removes the lines
while it reads them, so detection and restoration see a clean picture. It is
`Off` by default.

```bash
jasna --input old_tape.mkv --output out.mkv --deinterlace fast
```

`Fast, double frame rate` (`double`) turns each half-picture (field) into a
frame of its own: motion looks smoother, the video gets twice the frames (25 fps becomes 50 fps)
and the job takes about twice as long. It can't be used with
[selected ranges](segments.md).

Normal (progressive) videos are not changed. With `Fast` the frame rate stays
the same. Checking the picture adds a second or two before a job starts. Computer
graphics with thin moving lines can be taken for interlaced video; set `Off`
for those. Interlaced videos can't be restored in [selected ranges](segments.md).

## Color LUT

Apply a `.cube` color LUT (1D or 3D) to the output, for color grading. Set
**Color LUT** in the **Output** tab, or use `--lut path/to/look.cube`.
It is applied as the video is written, so it is almost free. With
[selected ranges](segments.md), the parts between them are encoded again
instead of copied, so the LUT covers the whole video.

## Sharpening

Restored video can look a bit soft. **Sharpening** in the **Output** tab
(`--sharpen`) makes edges and small details sharper while the video is saved.
No second tool is needed.

```bash
jasna --input in.mp4 --output out.mkv --sharpen 0.5
```

`0` is off, `0.2`–`0.5` is a small boost, `1` is the strongest and can look
too hard. A sharper picture needs more bits. If the result looks worse, also
lower CQ. The preview does not show sharpening. With
[selected ranges](segments.md), the parts between them are encoded again
instead of copied, so sharpening covers the whole video.

## Upscale the whole video

**Upscale Video** in the **Upscale** tab (`--upscale`) makes the whole saved
video bigger and sharper, not only the restored areas. Pick the output height
(`--upscale-height`: 1080p, 1440p, 4K, or **Custom…** for any even height from
480 to 4320); the width keeps the picture's shape. Videos that are already this
tall are not upscaled.

- **SPAN** (`span`): a fast AI upscaler. NVIDIA and AMD. On NVIDIA it is
  prepared once for each new video size, which takes about half a minute.
- **RealPLKSR** (`realplksr`): slower, keeps more fine detail and cleans
  compression. NVIDIA and AMD. Long videos take a while.
- **RTX Super Res** (`rtx-super-res`): NVIDIA only, very fast. It can also
  remove noise or blur first (`--upscale-rtx-denoise`, `--upscale-rtx-deblur`).
- **DLSS 5** (`dlss5`): Windows, RTX 40 or 50 (RTX 30 works but is very slow).
  It also changes lighting and skin, so colors can look different. Jasna
  downloads it the first time (467 MB). Options: model
  (`--upscale-dlss5-preset`), look (`--upscale-dlss5-style`) and strength
  (`--upscale-dlss5-intensity`, 0–2).

```bash
jasna --input in.mp4 --output out.mp4 --restoration-model-name ltx --upscale span --upscale-height 2160
```

**Strength** (`--upscale-strength`, 0–1) mixes in a plain resize for a softer,
more natural look. Works with BasicVSR++ and LTX. The whole video is restored,
so it is not available with [selected ranges](segments.md) or streaming. The
preview does not show it.

## Video encoder

**Video Encoder** (**Advanced** view, `--video-encoder`) picks where the video is
encoded. **GPU** is fast. When the graphics card can't encode the chosen codec,
Jasna uses the CPU instead and says so in the log. **CPU** (x264, x265, SVT-AV1)
is slower but works on every PC.

```bash
jasna --input in.mp4 --output out.mkv --video-encoder cpu
```

With the CPU encoder, [selected ranges](segments.md) re-encode the whole video,
and LTX ranges can't be used. Custom Args written for the GPU encoder are not
used when Jasna falls back to the CPU.

## Encoder quality and custom settings

**CQ** (`--cq`) sets the quality. Lower means better quality and a bigger
file. Jasna also limits the output size, and when that limit is hit,
close CQ values can give the same file.

```bash
jasna --input in.mp4 --output out.mkv --cq 22
```

**Custom Args** (**Expert** view, `--encoder-settings`) is for other encoder options,
for example bitrate limits or keyframe interval. CQ can't be set there in the
GUI; use the CQ control. All keys, ranges and defaults are in the
[CLI reference](cli.md#encoding).

## Split encoding

Some NVIDIA cards have 2 or 3 video encoders (for example RTX 4090 and 5090).
**Split Encoding** (**Expert** view, `--split-encode`) makes them share every
frame, so 8K and other very large videos are written much faster. The quality
is slightly lower for the same file size.

```bash
jasna --input in.mp4 --output out.mkv --codec hevc --split-encode
```

Only for NVIDIA with HEVC or AV1; H.264, AMD and the CPU encoder ignore it.
Cards with one encoder gain nothing. `split_encode_mode` in Custom Args
replaces it.

## Settings saved in the video

Jasna writes the settings it used into the output's **Comment** tag: the
model, the LTX seed, the detection and encoder settings, and so on. It is one
line of text. You can see it in MediaInfo, in VLC (**Tools → Media Information**)
or with:

```bash
ffprobe -v error -show_entries format_tags=comment out.mkv
```

A comment the source video had is kept in that line as `source_comment`.

## After the queue is done

Run something when the whole queue is finished: **Shutdown PC** or a
**Custom Command** (for example a script that sends you a message, **Expert**
view only). Set it with **When Queue Is Done** in the **Output** tab or in the CLI:

```bash
jasna --input input.mp4 --output output.mkv --post-export-action shutdown
jasna --input folder_in --output folder_out --post-export-action command --post-export-command "echo done"
```

You can change or turn off this action while jobs are running. Before
**Shutdown PC**, the GUI counts down 60 seconds. Press **Cancel** to keep the
PC on. The CLI shuts down right away.

To run a command after each finished video, use **Command After Each Video**
(**Expert** view) or `--post-export-video-command`. Jasna waits until it ends. If the command
fails, that video is marked as failed. The command runs in the output folder.

Placeholders: `{input}`, `{output}`, `{output_dir}`, `{output_stem}`,
`{output_suffix}`. They are already quoted. There is an example in the
[CLI reference](cli.md#post-export).

In the GUI, `{log}` is a file with that video's log, saved next to the output
as `<output name>.log`. Copy or move it wherever you want, for example
`copy {log} D:\logs`.
