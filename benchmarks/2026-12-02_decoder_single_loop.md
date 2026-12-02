# Decoder: one frame loop vs separate loops (2026-12-02)

Decode-only speed of `VideoReader.frames()` before and after the decoder kept one frame loop for every
backend. Before: `2422894b` (separate hardware, software and deinterlace loops). After: `d4eeeb97`.
RTX 5090, NVIDIA driver 620.70.06, CUDA 13.0, PyAV 18.1.0. Batch 4, frames read and discarded, median of 3
runs after a warmup run, one process per side. `fast` deinterlacing is forced on these progressive clips, so it
measures the deinterlace path, not picture quality. 6056 frames per clip.

| Clip | Deinterlace | vali fps | pyav-hw fps | pyav-sw fps |
|---|---|---|---|---|
| S610 1080p h264 8bit | off | 2748 → 2791 | 2339 → 2372 | 802 → 1574 |
| S610 1080p h264 8bit | fast | 2753 → 2791 | 2405 → 2387 | 1670 → 1668 |
| S610 2160p hevc 10bit | off | 605 → 607 | 538 → 539 | 141 → 199 |
| S610 2160p hevc 10bit | fast | 604 → 606 | 531 → 558 | 224 → 217 |

Raw data: `2026-12-02_decoder_single_loop.csv`.

vali and pyav-hw stay within run-to-run noise (−0.7 % to +5 %). Treat the pyav-sw `off` gains as noise or
CPU contention, not as a speedup: the old software loop swung between about 190 and 800 fps at 1080p across
repeated runs on the same code. pyav-sw with deinterlacing moved −0.1 % and −3.1 %, close to its own
spread (the old code ran 217-224 fps at 2160p and 1586-1670 fps at 1080p across repeated runs).
The end-to-end restoration benchmark (`scripts/benchmark_decode_backends.py`) was not repeated after the
change, so this file has no end-to-end numbers.
