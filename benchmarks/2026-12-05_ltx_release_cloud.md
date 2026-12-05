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

### RTX 5090 32 GB, Core i9-13900K (desktop)

| Sample | 0.12.4 | 0.13.0 | Another tool |
|---|---|---|---|
| M024 busy | 214 | **131 (-39 %)** | - |
| M024 typical | 176 | **160 (-9 %)** | - |
| M343 typical | 143 | **136 (-5 %)** | - |
| M630 | 234 | **200 (-15 %)** | - |
| M821 | 474 | **287 (-39 %)** | - |
| S610 4K | 365 | **332 (-9 %)** | - |
| **Sum (five 3-minute samples)** | **1242** | **914 (-26 %)** | - |

### RTX 5070 12 GB, Ryzen 9 5950X

| Sample | 0.12.4 | 0.13.0 | Another tool |
|---|---|---|---|
| M024 busy | 565 | **290 (-49 %)** | 192 |
| M024 typical | 449 | **390 (-13 %)** | 519 |
| M343 typical | 343 | **306 (-11 %)** | 422 |
| M630 | 644 | **510 (-21 %)** | 593 |
| M821 | 1389 | **773 (-44 %)** | 842 |
| **Sum (five 3-minute samples)** | **3391** | **2269 (-33 %)** | **2567** |

### RTX 4090 24 GB, Ryzen 5 3600

| Sample | 0.12.4 | 0.13.0 | Another tool |
|---|---|---|---|
| M024 busy | 472 | **308 (-35 %)** | 131 |
| M024 typical | 346 | **282 (-18 %)** | 297 |
| M343 typical | 269 | **237 (-12 %)** | 229 |
| M630 | 458 | **376 (-18 %)** | 321 |
| M821 | 988 | **651 (-34 %)** | 519 |
| **Sum (five 3-minute samples)** | **2532** | **1853 (-27 %)** | **1497** |

### RTX 4060 8 GB, Ryzen 7 3700X

| Sample | 0.12.4 | 0.13.0 | Another tool |
|---|---|---|---|
| M024 busy | 1152 | **485 (-58 %)** | 276 |
| M024 typical | 930 | **787 (-15 %)** | 879 |
| M343 typical | 695 | **587 (-16 %)** | 702 |
| M630 | 1282 | **1002 (-22 %)** | 1064 |
| M821 | 2870 | **1459 (-49 %)** | 1415 |
| **Sum (five 3-minute samples)** | **6930** | **4321 (-38 %)** | **4336** |

### RTX 3060 Ti 8 GB, Core i7-7700

| Sample | 0.12.4 | 0.13.0 | Another tool |
|---|---|---|---|
| M024 busy | 1021 | **480 (-53 %)** | 291 |
| M024 typical | 866 | **762 (-12 %)** | 871 |
| M343 typical | 655 | **572 (-13 %)** | 701 |
| M630 | 1240 | **1000 (-19 %)** | 1039 |
| M821 | 2630 | **1441 (-45 %)** | 1418 |
| **Sum (five 3-minute samples)** | **6413** | **4255 (-34 %)** | **4320** |

### RTX 5080 16 GB, Xeon E5-2690 v4 (2016 server CPU)

| Sample | 0.12.4 | 0.13.0 | Another tool |
|---|---|---|---|
| M024 busy | 480 | **334 (-30 %)** | 219 |
| M024 typical | 371 | **331 (-11 %)** | 402 |
| M343 typical | 289 | **274 (-5 %)** | 359 |
| M630 | 503 | **413 (-18 %)** | 508 |
| M821 | 1047 | **658 (-37 %)** | 739 |
| **Sum (five 3-minute samples)** | **2690** | **2009 (-25 %)** | **2226** |

### Good and Basic Quality, RTX 5090, Core i9-13900K (desktop)

Same release builds, each model warmed up on a 20-second clip first.

| Model | Sample | 0.12.4 | 0.13.0 |
|---|---|---|---|
| Good Quality | M024 busy | 311 | **172 (-45 %)** |
| Good Quality | M024 typical | 242 | **216 (-11 %)** |
| Basic Quality | M024 busy | 146 | **108 (-26 %)** |
| Basic Quality | M024 typical | 123 | **117 (-5 %)** |

## Notes

- A dash means the run is not finished yet, failed (see the CSV) or was not run.
- The other tool was not run again on the home RTX 5090; its times on that PC are in `2026-12-04_ltx_0.12.4_vs_main.md`.
- A release build spends about a minute per job more than a source install (start-up, loading and unlocking the
  models). Both release versions pay about the same, so it weighs a lot on a 3-minute sample and little on a whole film.
- Rented boxes share hosts with other renters, so single numbers can be a few percent off.
