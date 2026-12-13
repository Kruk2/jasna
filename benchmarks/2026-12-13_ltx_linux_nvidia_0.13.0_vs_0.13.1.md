# LTX on Linux NVIDIA · 0.13.0 vs 0.13.1

The 0.13.1 beta completed these four whole-video jobs in **28–55% less time** than 0.13.0.
Peak memory use across the card rose by **624–2,078 MiB**. These measurements cover the default
Standard Quality workflow on a 32 GB RTX 5090. They do not predict performance on a smaller card.

| Sample | Displayed frames | 0.13.0 (s) | 0.13.1 (s) | Time saved |
|---|---:|---:|---:|---:|
| M024 typical, first 10 s | 303 | 48.82 | 25.02 | 48.8% |
| M024 busy | 5,398 | 132.57 | 60.08 | 54.7% |
| M024 typical | 5,398 | 154.70 | 111.45 | 28.0% |
| M821 | 5,399 | 281.60 | 179.67 | 36.2% |

LTX can denoise several tracks together. Short clips skip the speed test.
On the busy sample, 0.13.1 sent 42 of 67 tracks to BasicVSR++ under the default size rule.
LTX performed 54 denoising steps across the remaining windows, down from 138 in 0.13.0.
On M024 typical, only one of 23 tracks went to BasicVSR++.

## Comparison with the previous beta

The four mean times add up to 376.21 s for this build and 375.88 s for the
[previous beta](2026-12-12_ltx_linux_nvidia_0.13.0_vs_0.13.1.md) on the same PC.
The difference was +0.09%. Individual samples ranged from 1.31% faster to 0.90% slower.
The published 0.13.0 control varied by +0.22% across the two sessions.
These comparisons use unrounded means.

## Mean time by stage

Each pair shows 0.13.0 → 0.13.1 in seconds. Wall time also includes startup and shutdown.

| Sample | Scan | Encode | Denoise | Compose |
|---|---:|---:|---:|---:|
| M024 typical, first 10 s | 14.65 → 1.10 | 7.25 → 6.40 | 14.80 → 7.00 | 5.60 → 4.85 |
| M024 busy | 21.30 → 7.80 | 23.30 → 11.80 | 60.55 → 17.85 | 20.80 → 17.00 |
| M024 typical | 21.45 → 8.45 | 27.55 → 17.50 | 66.10 → 48.75 | 32.85 → 30.20 |
| M821 | 21.75 → 8.35 | 43.60 → 33.10 | 156.55 → 85.75 | 53.10 → 46.70 |

## Peak memory

Each pair shows the highest sample from the two measured runs in MiB. GPU readings from
`nvidia-smi` include the desktop and all other processes on the card. RAM sums anonymous resident
memory across the application process tree. It excludes file-backed pages. Both were sampled
about every 250 ms, so brief peaks may be missed.

| Sample | GPU · 0.13.0 → 0.13.1 | RAM · 0.13.0 → 0.13.1 |
|---|---:|---:|
| M024 typical, first 10 s | 15,990 → 16,614 | 4,071 → 3,942 |
| M024 busy | 15,992 → 18,040 | 4,231 → 4,508 |
| M024 typical | 16,452 → 18,530 | 4,275 → 4,491 |
| M821 | 16,386 → 17,670 | 4,284 → 4,572 |

## Method and output checks

- Tested 13 December 2026 on Nobara Linux, NVIDIA driver 620.85.02, RTX 5090 32 GB at 575 W,
  Core i9-13900K. The GPU also drove the desktop. A system backup was active during testing.
- Used the published v0.13.0 archive and the 0.13.1 beta built from `c79fc0e1`. Each command
  started a fresh process with `--restoration-model-name ltx --codec hevc` and the default
  Standard Quality INT8 model. All four [samples](2026-12-05_ltx_release_cloud.md) are 29.97 fps.
  M024 is 1920×1080 and M821 is 856×480.
- Each version had one warm-up per sample. The first measured pass ran 0.13.1 first for each
  pair. The second ran 0.13.0 first. Times are the means of the two measured runs.
  The [CSV](2026-12-13_ltx_linux_nvidia_0.13.0_vs_0.13.1.csv) includes all 24 runs.
- Both versions kept every displayed frame. The M024 cuts have hidden lead-in packets, so the
  logged frame count exceeds the displayed count. All displayed timestamps matched the input.
  The short HEVC cut reports a duration of 10.1101 s in both outputs, with a final frame at
  10.2102 s after a gap. All 303 frames decoded.
- On M821, both versions preserved the audio payload. In 0.13.1, the constant-duration pacing
  correction moved the final frame from 180.1800 s to 180.1146 s. The input reports a duration
  of 180.1466 s. All other timestamps matched. These tests did not use segment selection.
