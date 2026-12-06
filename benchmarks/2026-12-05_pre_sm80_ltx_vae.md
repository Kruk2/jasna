# LTX VAE on older NVIDIA GPUs: RTX 20 and GTX 16 (2026-12-05)

Encode and decode speed of the LTX VAE on GPUs below SM 8.0 after four changes:

- RTX 20 decode sums its fp16 matrix products in fp16.
- GTX 16 encodes in fp32 chunks and decodes with fp32 math.
- The pure-torch neighborhood attention these GPUs run gathers each call's tiles in one copy.
- That attention uses smaller query tiles.

All runs are on rented Linux boxes with torch 2.12.1 (CUDA 13), the real VAE files, and a 512 canvas (one window is 121 frames). Accuracy numbers use 57 real latent windows from one test sample. Raw data: `2026-12-05_pre_sm80_ltx_vae.csv`.

Some numbers come from side-branch builds with the same LTX VAE code as the listed main commit. GPUs from SM 8.0 up decode and encode bit-identically before and after every change (checked on an RTX 5090).

## RTX 2080 Ti 11 GB (Threadripper 2970WX)

Decode, seconds per window, lower is better:

| Change | Full decoder | Max decoder |
|---|---|---|
| Before (`1ed86474`) | 7.36 | 2.43 |
| fp16 sums (`30d9eef9`) | 7.07 | 2.31 |
| One gather per attention call (`dc80059f`) | 5.58 | 1.67 |
| 8x4x4 query tiles (`a7f53e10`) | **5.22 (-29 %)** | **1.50 (-38 %)** |

With fp16 sums, the decode moves from 69.4 to 65.9 dB away from an fp32 decoder (mean of 8 windows). That is still closer than an RTX 5090's shipped decode, which sits at 63.1 dB. All 57 windows stayed finite.

comfy-kitchen's attention ran at half the speed (11.22 s full), so it is not used.

This card later turned out to give occasional wrong results under load. Its speed numbers hold. The accuracy runs were repeated until clean, and the bit-identity checks of the gather change were also run on another GPU.

## GTX 1660 Ti 6 GB (Xeon E5-2673 v4)

| Stage | Before (`30d9eef9`) | After (`782d21d0`, `f717235b`) |
|---|---|---|
| Encode, s/window | 72.3 | **17.6** |
| Decode (full, 3 GiB budget), s/window | 262.7 | **93.3** |
| LTX pass of a 2 s CLI trial job, s | 403.5 | **200.8** |

- The chunked fp32 encode gives the same latents as a whole-window fp32 encode.
- The decoder's distance from an fp32 decoder is unchanged (69.57 → 69.58 dB, 5 windows).
- The lowest free VRAM during decode in the trial job went from 2.29 to 1.07 GiB.

## GTX 1660 SUPER 6 GB (Xeon E5-2673 v3), 2026-12-06

Decode with fp32 math, 4 GiB budget (what a real job gets on this card), seconds per window:

| Change | Full decoder | Max decoder |
|---|---|---|
| Before (`f717235b`) | 94.8 | 20.5 |
| One gather + cached plans (`fb82e894`) | 89.3 | 19.2 |
| 8x4x4 query tiles (`a7f53e10`) | 80.8 | 17.1 |
| 4x4x4 query tiles in fp32 (`367c7924`) | **78.0 (-18 %)** | **16.7 (-19 %)** |

- The cached attention plans stay in VRAM: 271-388 MiB with the old tiles, 11-12 MiB with 4x4x4.
- With the new tiles the output stays within 1 level of 255 of the before output (74.5-77.4 dB).
- Four identical decodes were bit-identical, so this card was not faulty.
- The 4x4x4 row was measured on `a7f53e10`'s code with the tile set to 4x4x4, which is what `367c7924` runs in fp32.
