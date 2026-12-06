# LTX denoise on GTX 16: fp32 attention (2026-12-06)

GTX 16 cards have no tensor cores, so their fp16 math runs slower than fp32. From `8c01d878`, the LTX denoise on
these cards runs its video self-attention and prompt cross-attention in fp32 (before: INT8 self-attention, fp16
cross-attention). Other GPUs run the same code as before; an RTX 5090 gives bit-identical output before and after.
Raw data: `2026-12-06_gtx16_ltx_denoise.csv`.

`scripts/benchmark_ltx_denoise.py` on a rented GTX 1660 6 GB (130 W, Linux, torch 2.12.1 CUDA 13), the 8-step
model's shapes with trial weights, canvas 512, 2 windows x 8 steps, STG off. Before is `d12500be`; after was measured
on a side-branch build with the same code as `8c01d878`. Two identical runs gave bit-identical output on each side,
so the card was not faulty.

| Path | Before, s per window step | After, s per window step | Peak VRAM |
|---|---|---|---|
| Native block (what releases run) | 56.35 | **45.45 (-19 %)** | 3.05 → 3.07 GiB |
| Torch path (runs uncompiled on this card) | 57.01 | **45.89 (-20 %)** | 3.05 → 3.07 GiB |

- Attention GPU time per window step went from 32.3 s (INT8 self 25.4 + fp16 cross 6.9) to 20.6 s.
- The INT8 matrix products (22.5 s) are now the biggest cost.
- Only 6 of 48 blocks fit in VRAM on this 6 GB card, before and after.

Accuracy, measured on an RTX 5090 forced onto the GTX 16 path with the real model weights and real latents:
a 3-window, 2-step chain moved from 37.16 to 37.80 dB away from exact fp64 attention (torch path), and to 37.70 dB
on the native block. All outputs stayed finite. The gain is small because the INT8 matrix products cause most of
the remaining error.

Not measured: GTX 1660 Ti / SUPER and MX / T-series cards (only a plain GTX 1660 was available), and a full job on
a release build.
