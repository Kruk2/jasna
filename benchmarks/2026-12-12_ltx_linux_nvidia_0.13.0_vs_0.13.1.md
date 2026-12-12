# LTX on Linux NVIDIA · 0.13.0 vs 0.13.1

The 0.13.1 beta completed these four whole-video jobs in **28–53% less time** than 0.13.0.
Peak memory use across the card rose by **624–2,078 MiB**. These measurements cover the default
Standard Quality workflow on a 32 GB RTX 5090. They do not predict performance on a smaller card.

| Sample | Displayed frames | 0.13.0 (s) | 0.13.1 (s) | Time saved |
|---|---:|---:|---:|---:|
| M024 typical, first 10 s | 303 | 50.04 | 25.31 | 49.4% |
| M024 busy | 5,398 | 129.69 | 60.88 | 53.1% |
| M024 typical | 5,398 | 153.93 | 110.45 | 28.2% |
| M821 | 5,399 | 282.64 | 179.24 | 36.6% |

On the busy sample, 0.13.1 sent 42 of 67 tracks to BasicVSR++ under the default size rule.
LTX performed 54 denoising steps across the remaining windows, down from 138 in 0.13.0.
On M024 typical, only one of 23 tracks went to BasicVSR++.

## Mean time by stage

Each pair shows 0.13.0 → 0.13.1 in seconds. Wall time also includes startup and shutdown.

| Sample | Scan | Encode | Denoise | Compose |
|---|---:|---:|---:|---:|
| M024 typical, first 10 s | 14.20 → 1.10 | 8.15 → 6.40 | 14.50 → 7.10 | 5.85 → 4.90 |
| M024 busy | 21.40 → 7.80 | 21.75 → 11.75 | 59.45 → 17.90 | 20.75 → 16.90 |
| M024 typical | 21.85 → 8.50 | 26.80 → 17.05 | 66.15 → 48.45 | 32.70 → 30.15 |
| M821 | 21.75 → 8.30 | 43.30 → 32.75 | 158.35 → 85.85 | 52.80 → 46.25 |

## Peak memory

Each pair shows the highest sample from the two measured runs in MiB. GPU readings from
`nvidia-smi` include the desktop and all other processes on the card. RAM sums anonymous resident
memory across the application process tree. It excludes file-backed pages. Both were sampled
about every 250 ms, so brief peaks may be missed.

| Sample | GPU · 0.13.0 → 0.13.1 | RAM · 0.13.0 → 0.13.1 |
|---|---:|---:|
| M024 typical, first 10 s | 15,959 → 16,583 | 4,044 → 3,942 |
| M024 busy | 15,961 → 18,009 | 4,196 → 4,494 |
| M024 typical | 16,421 → 18,499 | 4,239 → 4,463 |
| M821 | 16,355 → 17,639 | 4,250 → 4,558 |

## Method and output checks

- Tested 12 December 2026 on Nobara Linux, NVIDIA driver 620.85.02, RTX 5090 32 GB at 575 W,
  Core i9-13900K. The desktop was idle during the timing runs.
- Used the published v0.13.0 archive and the 0.13.1 beta built from `9f0c9681`. Each command
  started a fresh process with `--restoration-model-name ltx --codec hevc` and the default
  Standard Quality INT8 model. All four [samples](2026-12-05_ltx_release_cloud.md) are 29.97 fps.
  M024 is 1920×1080 and M821 is 856×480.
- Each version had one warm-up per sample. The first measured pass ran 0.13.1 first for each
  pair. The second ran 0.13.0 first. Times are the means of the two measured runs.
  The [CSV](2026-12-12_ltx_linux_nvidia_0.13.0_vs_0.13.1.csv) includes all 24 runs.
- Both versions kept every displayed frame. The M024 cuts have hidden lead-in packets, so the
  logged frame count exceeds the displayed count. All displayed timestamps matched the input.
  The short HEVC cut reports a duration of 10.1101 s in both outputs, with a final frame at
  10.2102 s after a gap. All 303 frames decoded.
- On M821, both versions preserved the audio payload. In 0.13.1, the constant-duration pacing
  correction moved the final frame from 180.1800 s to 180.1146 s. The input reports a duration
  of 180.1466 s. All other timestamps matched. These tests did not use segment selection.
