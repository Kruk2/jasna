# Release source correspondence

This file records the custom and patched inputs selected for the next
v0.13.1 packages. Already published packages keep their original inputs.
Native build receipts identify the exact native sources and
toolchains. Windows freeze receipts identify the frozen application inputs;
Linux builds require a fresh application freeze. Qualification reports bind
the packaged executable and native libraries to their source revisions.
Do not infer binary correspondence from the version number alone.
Release packages also include `LICENSE`, `LICENSING.md`, `NOTICE`, the third-party
notices, and full license texts.

## Source revisions

| Component | Revision or source |
| --- | --- |
| Jasna | `0.13.1` source checkout; exact packaged inputs are recorded in build receipts |
| Protection component | Private gitlink plus receipt-bound native sources; source is not published |
| PyAV | `av` 18.1.1 (source build on Linux ARM64, PyPI elsewhere), tag [`v18.1.1`](https://github.com/PyAV-Org/PyAV/commit/d12635cad7465c12c16f6b9755800c6c6cc32ae6) |
| VALI | [`fc39271be92ece6d2b3fd043367aa235f0b73366`](https://codeberg.org/Kruk2/vali/commit/fc39271be92ece6d2b3fd043367aa235f0b73366) in the public Kruk2 fork |
| RF-DETR | [`1.8.3` / `3bd6bffbcb13cac3a5b1c37da5a0fd5453b50c86`](https://github.com/roboflow/rf-detr/commit/3bd6bffbcb13cac3a5b1c37da5a0fd5453b50c86) |

The VALI fork contains the complete modified source, including Jasna's decode
status, corrupt-packet handling, timestamp, decoder-construction, and negative
preroll seek changes.
It is licensed under Apache-2.0.

## FFmpeg in the PyAV and VALI wheels

The PyAV wheels and the Linux VALI wheel link against the
[`pyav-ffmpeg` 8.1.3-1](https://github.com/PyAV-Org/pyav-ffmpeg/releases/tag/8.1.3-1)
build of FFmpeg 8.1.3. The source is FFmpeg tag `n8.1.3`, commit
[`1041abdc962f4cc4f394aa8de9dc5236c0c3b9e7`](https://github.com/FFmpeg/FFmpeg/commit/1041abdc962f4cc4f394aa8de9dc5236c0c3b9e7).
The base build scripts are in the pyav-ffmpeg tag. They request x264/x265 and
`--enable-version3`; because the wheel vendors and links the GPL-licensed x264
library, Jasna distributes the combined wheel payload under GPLv3. FFmpeg's
own runtime metadata identifies its libraries as LGPLv3-or-later.

Linux x86-64 vendor archive:

```text
https://github.com/PyAV-Org/pyav-ffmpeg/releases/download/8.1.3-1/ffmpeg-manylinux-x86_64.tar.gz
SHA-256 4d59bd414a731e2876c0b4cc88f5435385904727d47b0b7da5c5530048423099
```

On Linux ARM64 both wheels use the same local build of
[`pyav-ffmpeg` 8.1.3-1](https://github.com/PyAV-Org/pyav-ffmpeg/commit/11aa2e28d0f07657da5f7256ba59e1e9214f9009)
with the upstream [ARM64 NVENC and NVDEC change](https://github.com/PyAV-Org/pyav-ffmpeg/commit/cfdc3142a0fb955be904d8ba6315b49953cd3d50)
applied to `scripts/build-ffmpeg.py`. The build runs the package commands in Bash
and defers annotation evaluation in `scripts/grab.py` for Python 3.13.

## Bundled FFmpeg command-line tools

Linux releases use the BtbN `linux64-gpl-8.1` or `linuxarm64-gpl-8.1` build
`ffmpeg-n8.1.2-34-g9b6c8969e0`. Its FFmpeg source is commit
[`9b6c8969e05b4f0b29f0f85cd501be6b3e582e6b`](https://github.com/FFmpeg/FFmpeg/commit/9b6c8969e05b4f0b29f0f85cd501be6b3e582e6b).
The BtbN GPL variant uses `--enable-gpl --enable-version3 --disable-debug`;
the complete build scripts are in
[BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds).

```text
https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-07-31-14-10/ffmpeg-n8.1.2-34-g9b6c8969e0-linux64-gpl-8.1.tar.xz
SHA-256 09fc77be269c7053e438b7e96548e4af97604faf96a42c4a3c56a1ad74c22c0a
```

```text
https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-07-31-14-10/ffmpeg-n8.1.2-34-g9b6c8969e0-linuxarm64-gpl-8.1.tar.xz
SHA-256 177e40c91564dec3840096f3bf1ffe696b94330585972462cfc739fa29fe0e1a
```

Windows packages use the GPLv3 FFmpeg 8 installation selected by the release
builder. Before publishing, its `ffmpeg -version` output, source revision,
configure line, and archive hash must be added to the release notes if they
differ from the Linux build above.

## Python and build environment

Linux releases build CPython 3.13.14 from the official source archive:

```text
https://www.python.org/ftp/python/3.13.14/Python-3.13.14.tar.xz
SHA-256 639e43243c620a308f968213df9e00f2f8f62332f7adbaa7a7eeb9783057c690
```

The application dependencies and exact direct version constraints are in
`pyproject.toml`. Binary packages copy the license files from every installed
Python distribution into `licenses/python-packages/`.

## Reproducibility limit

The public tag contains Jasna's public application source, public patches, and
the source correspondence above. The final whole-application build driver and
the protection implementation remain in the private protection project.
Therefore a public checkout can reproduce the free workflows but cannot
reproduce the supporter-enabled official executable bit for bit.
