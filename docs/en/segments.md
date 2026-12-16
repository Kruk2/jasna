# Restoring Only Parts of a Video

You don't have to restore the whole video. Choose only the scenes with mosaics.
Jasna copies the other parts at their original quality. The output is still the full video.
With a [Color LUT](advanced_processing.md#color-lut) or
[Sharpening](advanced_processing.md#sharpening), the rest is encoded again
instead, so they cover the whole video. This takes longer.

## Only the Scenes With Mosaics

Turn on **Restore only scenes with mosaics** under the restoration model
when long stretches of the video have no mosaics. Jasna selects the scenes
for each video in the queue. On the command line, use `--segments auto`.

```bash
jasna --input videos/ --output restored/ --segments auto
```

**What changes?** Normally Jasna restores only the mosaic areas but re-encodes
the whole video. If only the second half has mosaics, this option lets Jasna
copy the first half, restore the second and join them in one file. It may
re-encode a few seconds near the join.

**Why does LTX still run Step 1?** The extra scan checks every frame to find
**when** mosaics appear. It saves only the time ranges, just as if you had
selected them in the editor. Step 1 finds **where** each mosaic is in those
frames so LTX knows which areas to restore.

If mosaics appear throughout the video, there's little to copy and the extra
scan can make the job slower.

- If the scan finds no mosaics, Jasna skips the video. Your own ranges take priority.
- In the GUI, the found ranges stay with the video in the queue, so you can
  check them in the editor and the next run uses them again.
- Jasna can skip the scan and restore the whole video if it cannot copy
  the other scenes. This happens with CPU encoding, a color LUT, sharpening
  or some H.264 files. The log shows why.
- With ranges, LTX keeps 60 FPS. Restoring the whole video can reduce it to 30 FPS.

## Segment Editor (GUI)

<img width="822" alt="Segment editor" src="https://github.com/user-attachments/assets/c67939a9-37de-46ae-b722-20c6a0933df7" />

Open it with the scissors button on a video in the queue.

- Select the ranges to restore, accurate to the frame. With no ranges, the
  whole video is restored.
- **Restore with** sets the model for each range: BasicVSR++ or
  [LTX](models.md#restoration-model).
- **Restore preview** shows the restored picture before you start the job.
  - BasicVSR++ ranges show it at once.
  - LTX ranges must be rendered first. Click **Render LTX seed N**; the button
    shows how long it takes (often a few minutes). Jasna asks before long
    renders.
  - To compare LTX seeds: choose another seed and render again. Tried seeds
    are listed under **Tried**. Click one to see it, then **Use this seed** to
    keep it.
- Zoom with **− / +** or the mouse wheel, and drag the picture to move it.
  **Reset view** goes back.
- With ranges selected, the output keeps the codec of the source video. The
  **Codec** setting in the **Output** tab is not used, because the parts between
  ranges are copied. If another codec is chosen there, its CQ and custom
  encoder settings are not used either. If a video can't be processed in
  parts, the editor tells you at once.
- A BasicVSR++ range and an LTX range need some space between them. If they
  are too close, the editor tells you.

### Mosaic scanning

The editor can find the mosaic scenes for you.

1. Choose a detection model. Check every frame for the most accuracy or
   every 0.25–2 seconds for a faster scan.
2. To check one scene, select its purple range on the timeline and click
   **Scan selected range**. To check the whole video, click **Scan video**.
3. Review the amber marks. Move **Detection threshold** to adjust the results.
4. After a range scan, **Keep detected parts** replaces only the selected
   range. Each part keeps the original model and seed. Press **Ctrl+Z** to
   undo the change. After a whole-video scan, **Add all ranges** adds the
   detected scenes to your selection.

Stopping a range scan or finding no mosaics leaves the selected range intact.

- **Show masks in preview** draws the found mosaics in red, with their size
  (longest side as % of the video height).

The detection model and detection threshold are saved for this video and used for the
final job. Other videos keep their own settings.

### Suggest a better mask

If a detection is wrong, you can help train better models. Pause on the
frame, click **Suggest better mask** and draw around each mosaic. The editor
shows you how. If the mosaic has soft or blurry edges, include them too.

Jasna uploads the frame and your mask **anonymously**. The data is encrypted
on your PC before upload. Only the app version, detection model name and
frame size are sent with it. No file names, no times, nothing about you.

## CLI: `--segments`

The same as the editor, from the command line. Times are in seconds or
`HH:MM:SS.s`:

```bash
jasna --input input.mp4 --output output.mp4 --segments "10-25,01:10-01:30.5"
```

Jasna restores the listed ranges and copies the rest. A few seconds around
each range are encoded again (but not restored), because the video can only
be cut at some frames.

Limits:

- Works on NVIDIA and AMD.
- One video at a time (`--segments auto` also takes a folder). No images or
  streaming.
- Input must be 4:2:0 H.264 (8-bit), HEVC or AV1. Save as MP4, MOV or MKV.
- The output codec is always the input codec. `--cq` and `--encoder-settings`
  are used only when `--codec` (default `hevc`) is the input codec.
- With the [CPU encoder](advanced_processing.md#video-encoder) or some H.264
  files, BasicVSR++ restores your ranges but encodes the whole video again.
  These jobs start over if stopped. LTX ranges are unavailable in these cases.
- With `--restoration-model-name ltx`, every range uses LTX.
- Cannot be used with `--retarget-high-fps on`, `--fmp4`, `--frame-generation`, `--deinterlace double` or `--upscale`.
- Interlaced videos can't be used.

If the input can't be used, Jasna stops with an error before it starts.

## Working Directory

For jobs you can pause, Jasna keeps finished parts in a hidden folder
next to the output, such as `.Sample 1_restored.jasna-resume`. The folder can take
several GB. Jasna deletes it when the video finishes.
If the job is paused or fails, the parts stay, so the next run with the same
settings continues. To use another disk (faster or bigger), set
**Working Directory** in the **Output** tab (**Expert** view), or:

```bash
jasna --input input.mp4 --output output.mp4 --segments "10-25" --working-directory /fast/scratch
```

To continue a paused or failed job, keep the same Working Directory.
