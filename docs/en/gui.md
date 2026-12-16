# Using the GUI

Every setting has a tooltip. Move the mouse over the ⓘ icon next to it.

The first start after an install or update takes longer. A loading window shows
the installation check before the main window opens. If the check fails, the
error stays on screen.

Install Jasna on a local disk (NTFS on Windows; ext4, Btrfs, XFS or ZFS on Linux),
in a folder whose path has no Chinese, Japanese, accented or other
non-English characters. Network disks
are not supported. Use an SSD: on a hard disk (HDD) Jasna starts and loads
models slowly, and it warns you at startup.

## AMD and Linux setup

- Windows with AMD requires
  [AMD's driver for ROCm 10.1](https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-ROCM-10-01.html)
  (**26.10.41.05**, [download .exe](https://drivers.amd.com/drivers/amd-software-adrenalin-edition-26.10.41.05-win11-b-204865.exe))
  and a restart. You don't need to install ROCm.
- On Linux, put all parts of one release in a new, empty folder on a local disk.
  In that folder, run `cat jasna-*.tar.zst.part* | zstd -dc | tar -xpf -`.
- On Linux with NVIDIA, run `./jasna` in the extracted folder. For DGX Spark (GB10, Ubuntu 24.04),
  download `linux-arm64-nvidia`. This build has no RTX Super Resolution
  or frame generation.
- On Linux with AMD, install the AMF video runtime once. We tested
  [AMF 26.20](https://repo.radeon.com/amf/26.20/).

  ```bash
  curl -fLO https://repo.radeon.com/amf/26.20/amf_installer_26.20.zip
  unzip amf_installer_26.20.zip
  sudo bash amf_installer_26.20.sh
  ```

  Accept AMD's license when prompted, then run `run_jasna_amd.sh`.
  If using Distrobox, install AMF inside the same container as Jasna.

## The queue

- Add videos or images with **Add files**, or with the folder icon next to it
  for a whole folder. You can also drag and drop files onto the queue.
- Drag an item by its handle to change the order. Jasna processes the queue
  from top to bottom.
- With more than 20 items, use the arrows below the queue to change the page.
  All pages are processed in order. Dragging works only inside one page.
- Buttons on each video:
  - **Scissors** opens the [Segment Editor](segments.md).
  - **Play** opens the video in the Video Player, paused.
  - **Three dots** (or right-click): **Open containing folder**, **Copy path**,
    **Open restored output**, and **Requeue**, which puts a finished, failed or
    skipped item back at the end of the queue.
  - **Cross** removes the item.
- During processing, each item shows progress, FPS and time left.
- **Restore only scenes with mosaics** shows the ranges it finds. If the scan
  finds nothing, Jasna skips that video. Some settings make Jasna restore
  the whole video without scanning. See
  [Only the scenes with mosaics](segments.md#only-the-scenes-with-mosaics).
- **▶** (start) continues a paused queue from its pending items. Finished items
  stay finished. After the queue finishes, press ▶ to process everything again
  with your current settings.
- **Ⅱ** pauses LTX and most range jobs. Press **▶** to continue.
  If you pause during [step 4 of LTX](models.md#pause-and-continue), the confirmation shows which part will restart.
  If the video, settings or Jasna version changed, Jasna asks before it starts
  over (set a fixed answer with **Outdated Progress** in the **Output** tab,
  Advanced view).
- **■** stops other jobs. They start over next time; **File Conflict** decides
  what happens to any unfinished output.
- Closing the window while a video is processing asks first: **Minimize** keeps
  it running, **Stop and quit** ends it.
- **Clear done** removes finished items. **Clear** removes everything.
- **History** lists the last 500 finished, failed or skipped videos, newest first,
  with start and end time, processing time (pauses not counted), preset and the
  error, if any. **Open folder**, **Open log** (only when the video wrote a log) and
  **Queue again** work from there. Clearing the queue keeps the history; **Clear
  history** empties it.
- When you reopen Jasna, pending and failed jobs return with their ranges
  and presets. Press **▶** to continue. Finished and skipped jobs stay out
  of the queue, as do files you moved or deleted.
  Only the first open Jasna window keeps the queue; a second window starts empty.

## Output settings

- **Same as input** saves each result next to its original file.
- Type a folder path or use the folder button to save somewhere else. This
  turns off **Same as input**. Click **Same as input** to turn it back on.
- **Default output pattern** under the queue sets the filename. `{original}`
  stands for the input name without its extension.
- To give a preset its own names, enter a **Preset filename pattern** in
  **Output** and save the preset. For example, `{original}_good.mp4` turns
  `Sample 1.mkv` into `Sample 1_good.mp4`. Leave the field blank to use the
  queue default. The queue marks files whose output already exists.
- **File Conflict** (in the **Output** tab) decides what to do when the
  output file already exists: **Auto-Rename** (default), **Overwrite** or
  **Skip**.

## Simple, Advanced and Expert

The switch under the preset bar picks how much you see, in the same tabs.
**Simple** shows the main choices: restoration model, upscaling, file
conflict, codec, quality and what to do when the queue is done. **Advanced**
shows more settings and adds the Detection tab. **Expert** adds speed and
troubleshooting options most people never need. Settings you can't see still
apply, and Jasna remembers your choice.

## Presets

The bar at the top of the settings saves all settings under one name. Make one
preset for each type of video, for example "1080p fast" and "4K best quality",
and switch with one click. Jasna remembers the last preset after a restart.

Each video in the queue has its own preset menu. **Current settings** (the
default) uses the settings panel. Pick a preset and that video uses the preset
as last saved, whatever the panel shows, for example one video with LTX and the
next with BasicVSR++. Right-click a video to set a preset for all pending
videos. The output folder setting applies to the whole queue. To resume a
paused job, keep the same output folder and filename pattern.

## Per-video settings

The detection model and detection threshold you set in the [Segment Editor](segments.md)
are saved for that one video. Other videos in the queue keep their own.

## Frame generation

Set **Frame Generation** (in the **Output** tab, Advanced view) to **2x** for
smoother motion, for example 30 → 60 FPS. NVIDIA RTX Video Frame Generation
adds a new frame between every two. Audio and length stay the same.

- It needs an NVIDIA RTX 40-series or newer GPU. On other GPUs it is greyed out.
- The whole video is restored: it doesn't work with ranges from the Segment
  Editor or with **Restore only scenes with mosaics**.

## Video Player

Click **Video Player** in the header to watch a video while Jasna restores it.
No output file is created.

1. Choose the detection model, detection threshold and, if you want, a
   secondary restoration (**RTX Super Res** or **UNet 4x**).
2. Click **Choose video**.
3. Press play.

- **Space**: play or pause. **Left/Right**: jump 30 seconds.
- In full screen, move the mouse to the bottom edge to show the controls.
- If you change the model, detection threshold or secondary restoration, playback
  restarts from the same position.
- The status shows how many seconds are restored ahead. If it drops to zero
  again and again, your GPU is too slow for real time with these settings.
  Audio waits until more frames are ready.
- The player always uses BasicVSR++, not LTX.
- It works only when the queue and the **Restore preview** are not running.

## Images, one by one

For still images, **Process images interactively** (in the **Images** tab)
opens a side-by-side view. Go through your images, try other seeds, compare
original, mask and result, and save only the results you like. This is much
faster than running the whole job again for each try.

## System check

On the first start of each version, Jasna checks FFprobe, the GPU, the driver
and the install path. You can run it again from the header, for example after a driver
update.

On AMD it also checks the AMD driver and AMD's AMF video runtime, which Jasna
needs to read and write videos. If the driver is older than tested or its
version can't be read, you get a warning and can still continue. If videos then
fail, install the driver and AMF from [AMD and Linux setup](#amd-and-linux-setup).

## Other settings

- **Language**: the first start uses your system language. Change it in the
  header. Restart Jasna to change all texts.
- **Logs**: the Logs button in the bottom bar shows live logs. **Export** saves
  the last 5000 lines. Please attach it when you report a problem.
- **System stats**: the bottom bar shows GPU, VRAM, RAM and CPU use during
  processing.
- **Tray**: click the gear in the header and turn on **Minimize to tray** or
  **Close to tray** to keep Jasna running without a taskbar button. Click the
  tray icon to open it again; on Windows, right-click it to quit. On Linux it
  needs a tray that shows app icons (KDE, Ubuntu); **Close to tray** is
  Windows only.
- **GPU**: on a PC with two or more NVIDIA cards, click the gear in the header,
  pick the card under **GPU** and restart Jasna. **Automatic** lets the system
  choose, usually the fastest card. A window keeps its card until you close it,
  and the gear shows which card it uses. For two videos on two cards at once:
  pick the first card and open Jasna, then pick the second card and open Jasna
  again. DLSS 5 and Topaz Video may still use the first card.

## Updates

Jasna checks for updates about once a day. Click **New version** in the header.
If **Update now** is available, wait for the queue to finish and click it.
Jasna downloads the update and restarts.

- Otherwise, open **Release notes**. For a full download, extract all parts
  into a new, empty folder. Copy your old `model_weights` folder there to
  reuse prepared models. Jasna may ask to download some models again.
- Only use an update ZIP if the release notes list your installed version
  and GPU. Close Jasna, then follow the instructions for that ZIP.
- The first LTX job after an update can take longer, even if you already have the model.
- From the command line, run `jasna --update`. If no in-place update is
  available, Jasna shows the download page address.
- The check sends no personal data. To turn it off, click the gear in the
  header and turn off **Check for updates**.

## Activate supporter models

Supporter models (UNet 4x, SD 1.5, LTX) need activation. Open **Activate Jasna** in
the header.

Enter your **License code**, choose **This is my PC** (default) or **Rented or
shared PC**, and click **Activate**:

- **This is my PC**, with a TPM 2.0 security chip (most Windows 11 PCs): Jasna
  works offline from then on and keeps one of your 3 slots for good. On Windows, a permission prompt may appear once; this
  is a one-time license check for offline use. If you decline it, Jasna checks
  online instead; enter your License code again to switch to offline.
- **Rented or shared PC**, PCs without a chip, and Linux in a container
  (Docker, distrobox) or virtual machine: Jasna uses a slot only while it runs.
  Pick this for a PC you will wipe or give back. Jasna checks your license online every few minutes while
  it uses supporter models. A video that is already running always finishes, and a drop that is over
  does no harm. The next video in the queue does not start only if the PC is still offline at that
  moment and has been offline for more than about 10 minutes; start the queue again once you are
  back online.

Good to know:

- The header shows **Active (offline)** or **Active (online)**.
- One License code works on **3 devices at the same time**. Activating the
  same PC again does not use a new slot.
- Reopen **Activate Jasna** to see **Devices in use**: offline PCs plus
  devices running supporter models online right now, with **(this PC)** next
  to the one you're on.
- Offline PCs keep their slot. Reinstalling the system or changing the GPU,
  disk or RAM keeps it; a new motherboard or CPU, a BIOS update or security
  chip reset counts as a new PC.
- Online devices count only while Jasna runs, and each open Jasna counts.
  "In use on all its devices"? Close Jasna on another device and start again. If
  Jasna crashed or was force-closed, wait up to 15 minutes.

### If activation fails

- Send a screenshot of the **Activate Jasna** window to where you got your
  License code.
- If Jasna works online on a PC with a security chip, the activation message
  says why.
- Linux with a security chip: Jasna asks you to run
  `sudo usermod -aG tss $USER`. Restart the PC and activate again to work
  offline. On NixOS, first add `security.tpm2.enable = true;` and put your
  user in the `tss` group in `configuration.nix`.
- "No maker certificate" on an AMD PC: update the BIOS. Older AMD security chip
  firmware often has no certificate. If that does not help, Jasna works online.
- Moved from an older Jasna? Your activation carries over on the first job. If
  it says the activation moved, enter your License code again. Jasna 0.11 keeps
  working on the same PC.
- Have an email and key from Jasna 0.10? That key no longer works. Get a new
  License code from where you bought it.

License codes come only from
[Ko-fi](https://ko-fi.com/kruk2),
[Unifans](https://app.unifans.io/c/kruk2) and, for China, the Xianyu seller in the
[Chinese README](../../README.zh.md#在闲鱼购买). Support tiers: see
[Supporting the project](../../README.md#supporting-the-project).
