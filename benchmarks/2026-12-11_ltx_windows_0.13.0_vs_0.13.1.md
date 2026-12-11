# LTX on Windows: 0.13.0 vs 0.13.1 release builds (2026-12-11)

The release builds of 0.13.0 (GitHub release v0.13.0) and 0.13.1 (release build of main `a7fa5131`), on one
Windows 11 desktop with an RTX 5090 32 GB and a Core i9-13900K. Standard Quality, HEVC output, default settings,
command line, whole job in seconds, lower is better. Each build had one warm-up job per sample first; the two builds
ran in turn (0.13.0, 0.13.1, 0.13.1, 0.13.0) so a change in background load hits both. Raw data:
`2026-12-11_ltx_windows_0.13.0_vs_0.13.1.csv`.

| Sample | Video |
|---|---|
| M024 typical, first 10 s | 1080p, 29.97 fps |
| M024 busy | 1080p, 29.97 fps, mosaics come and go a lot |
| M024 typical | 1080p, 29.97 fps |
| M821 | 856x480, 29.97 fps, mosaic found in many short pieces |

The samples are the ones in `2026-12-05_ltx_release_cloud.md`.

## PC unused

Nobody used the PC during these runs; other programs used 0.3-0.5 CPU cores. Mean of two runs, each within 3 s of
the other; 0.13.0 on M821 ran once.

| Sample | 0.13.0 | 0.13.1 |
|---|---|---|
| M024 typical, first 10 s | 58.4 | **41.2 (-29 %)** |
| M024 busy | 122.6 | **79.2 (-35 %)** |
| M024 typical | 163.6 | **128.1 (-22 %)** |
| M821 | 272.5 | **201.1 (-26 %)** |

Where the time went, same runs:

| Sample | Encode | Denoise | Compose |
|---|---|---|---|
| M024 typical, first 10 s | 23.6 → 15.4 | 13.2 → 7.7 | 6.4 → 5.7 |
| M024 busy | 30.4 → 19.7 | 44.3 → 18.9 | 23.4 → 19.3 |
| M024 typical | 36.6 → 22.8 | 66.2 → 50.1 | 35.6 → 33.1 |
| M821 | 51.2 → 37.0 | 137.1 → 89.8 | 58.2 → 51.5 |

- App start to the first job: about 12.3 s → 10.2 s. LTX transformer load: 10.5-15.2 s → 5.1-5.3 s.
- On M024 busy most of the denoise gain comes from small mosaics going to BasicVSR++ by default in 0.13.1
  ("LTX only for big mosaics").

## PC in use

The same samples while someone worked in a web browser in front of Jasna; other programs used 1.1-2.9 CPU cores.
Mean of two runs.

| Sample | 0.13.0 | 0.13.1 |
|---|---|---|
| M024 typical, first 10 s | 63.9 | **45.0 (-30 %)** |
| M024 busy | 175.4 | **85.8 (-51 %)** |
| M024 typical | 194.3 | **138.7 (-29 %)** |
| M821 | 328.2 | **208.2 (-37 %)** |

Windows slows down programs that run in the background on CPUs with fast and slow cores; 0.13.1 asks Windows to keep
its processes at full speed. 0.13.0 with that switched on from outside, PC in use: 60.5, 123.7, 162.2 and 273.1 s,
the same as its PC-unused times. 0.13.1 is 4-9 % slower in use than unused, 0.13.0 9-43 %.

## First run after the update

The first job of each sample after installing, PC in use. Jasna prepares GPU code for a new version once; it is
spread over the first jobs, so these depend on the order the samples ran in (10 s, busy, typical, M821). The first
10 s job of both builds also built the detection engine.

| Sample | 0.13.0 | 0.13.1 |
|---|---|---|
| M024 typical, first 10 s | 277.7 | 159.0 |
| M024 busy | 524.4 | 140.6 |
| M024 typical | 216.9 | 151.4 |
| M821 | 329.3 | 248.4 |

## Limits

- One PC, one GPU, Windows only. Linux and AMD builds of 0.13.1 were not measured here.
- Peak VRAM: 16.4-18.3 GB on 0.13.0, 16.5-19.0 GB on 0.13.1.
