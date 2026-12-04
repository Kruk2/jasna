# LTX: 0.12.4 vs 0.13.0 release builds on rented GPUs (2026-12-05)

The same five 3-minute samples as `2026-12-04_ltx_0.12.4_vs_main.md`, now with the real release builds of both
versions, on rented Linux boxes with different GPUs and CPUs. Standard Quality, HEVC output, whole job in seconds,
lower is better. Each box first ran one warm-up job (licence, model download, engine build); the tables show the
next run of each sample.

| Sample | Video |
|---|---|
| M024 busy | 1080p, mosaics come and go a lot |
| M024 typical | 1080p |
| M343 typical | 1080p |
| M630 | 800x450, 24 fps |
| M821 | 856x480, mosaic found in many short pieces |

"Another tool" is a different AI video restoration program, its newest version on 2026-12-04 with its LTX model,
default settings and HEVC output. The two programs do not find the same mosaics and their output is not the same,
so that column compares time only.

## Results

### RTX 5070 12 GB, Ryzen 9 5950X

| Sample | 0.12.4 | 0.13.0 | Another tool |
|---|---|---|---|
| M024 busy | 565 | **290 (-49 %)** | 192 |
| M024 typical | 449 | **390 (-13 %)** | 519 |
| M343 typical | 343 | **306 (-11 %)** | 422 |
| M630 | 644 | **510 (-21 %)** | 593 |
| M821 | 1389 | **773 (-44 %)** | 842 |
| **Sum** | **3391** | **2269 (-33 %)** | **2567** |

### RTX 4090 24 GB, Ryzen 5 3600

| Sample | 0.12.4 | 0.13.0 | Another tool |
|---|---|---|---|
| M024 busy | - | - | 131 |
| M024 typical | - | - | 297 |
| M343 typical | - | - | 229 |
| M630 | - | - | 321 |
| M821 | - | - | 519 |

### RTX 4060 8 GB, Ryzen 7 3700X

| Sample | 0.12.4 | 0.13.0 | Another tool |
|---|---|---|---|
| M024 busy | 1152 | **485 (-58 %)** | 276 |
| M024 typical | 930 | **787 (-15 %)** | 879 |
| M343 typical | 695 | **587 (-16 %)** | 702 |
| M630 | 1282 | **1002 (-22 %)** | 1064 |
| M821 | 2870 | - | 1415 |

### RTX 3060 Ti 8 GB, Core i7-7700

| Sample | 0.12.4 | 0.13.0 | Another tool |
|---|---|---|---|
| M024 busy | 1021 | - | 291 |
| M024 typical | 866 | **762 (-12 %)** | 871 |
| M343 typical | 655 | **572 (-13 %)** | 701 |
| M630 | 1240 | - | 1039 |
| M821 | 2630 | - | 1418 |

## Notes

- A dash means the run is not finished yet or failed (see the CSV).
- Rented boxes share hosts with other renters, so single numbers can be a few percent off.
