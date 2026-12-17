#!/usr/bin/env python3
# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Build the native LTX block once and keep it where every later run loads it.

A source run builds the native block (``jasna/ltx/native``) on first use, which on Windows works
only from a Visual Studio developer shell and fails there on two points (below). Without it the
sampler runs the slower torch.compile path. This script builds it for this machine's GPU and
copies it to ``jasna/ltx/native/prebuilt/`` (git-ignored), from where ``jasna.ltx.native`` loads
it without looking for a compiler. Run it with the venv's interpreter, from any shell::

    .venv\\Scripts\\python scripts\\build_ltx_native.py       # Windows
    .venv/bin/python scripts/build_ltx_native.py            # Linux (not needed: gcc builds it on first use)

What it works around on Windows:

- ``cl`` is not on PATH in a plain shell: the environment of ``vcvars64.bat`` (found with
  ``vswhere``, or given with ``--vcvars``) is read into this process.
- ``nvcc`` refuses the MSVC of Visual Studio 2026: the newest Visual Studio 2019 or 2022 is taken,
  also when a newer one is installed beside it.
- A localized ``cl`` prints its banner in a code page ``torch.utils.cpp_extension`` does not
  decode (UTF-8 Japanese against the ``oem`` codec): compiler output is decoded as UTF-8 with
  replacement, which keeps the version number torch reads from it.
- CUDA 13.2's CCCL headers refuse MSVC's traditional preprocessor in ``glue.cu``:
  ``/Zc:preprocessor`` is passed to nvcc's host compiler through ``NVCC_APPEND_FLAGS``.

The block is built for the GPU, the torch and the sources of the moment; ``prebuilt/`` also gets
``jasna_ltx_native.build.json`` recording them. Run the script again after updating the code or
torch, or changing the GPU. ``--status`` says whether the record still matches, without building.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1] / "jasna" / "ltx" / "native"
PREBUILT = NATIVE / "prebuilt"
EXTENSION_NAME = "jasna_ltx_native"
RECORD_NAME = f"{EXTENSION_NAME}.build.json"
SOURCE_SUFFIXES = {".cpp", ".cu", ".h", ".hip", ".hpp", ".cuh"}
VC_TOOLS = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
NVCC_VISUAL_STUDIO_MAJORS = (16, 17)  # CUDA 13's nvcc takes the MSVC of VS 2019 and 2022 and refuses VS 2026's
PREPROCESSOR_FLAGS = "-Xcompiler /Zc:preprocessor"
_DUMP_ENVIRONMENT = "--dump-environment"


def source_digest(native: Path = NATIVE) -> str:
    """SHA-256 over the names and bytes of every C++/CUDA source of the native block."""
    digest = hashlib.sha256()
    for path in sorted(native.rglob("*")):
        relative = path.relative_to(native)
        if path.is_file() and path.suffix in SOURCE_SUFFIXES and relative.parts[0] not in ("prebuilt", "__pycache__"):
            digest.update(relative.as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def prebuilt_extension(prebuilt: Path = PREBUILT) -> Path | None:
    suffix = ".pyd" if os.name == "nt" else ".so"
    return next(iter(sorted(prebuilt.glob(f"{EXTENSION_NAME}*{suffix}"))), None)


def stale_reasons(record: dict[str, object], current: dict[str, object]) -> list[str]:
    """Why a block built as ``record`` says no longer fits ``current``; empty when it does."""
    reasons = []
    if record.get("sources") != current.get("sources"):
        reasons.append("the native sources changed")
    for key, label in (("torch", "torch"), ("gpu", "the GPU architecture")):
        if record.get(key) != current.get(key):
            reasons.append(f"{label} is {current.get(key)}, built for {record.get(key)}")
    return reasons


def prebuilt_status(prebuilt: Path, current: dict[str, object]) -> tuple[str, str]:
    """(``absent`` / ``current`` / ``stale`` / ``unknown``, detail) of the block in ``prebuilt``."""
    extension = prebuilt_extension(prebuilt)
    if extension is None:
        return "absent", "no prebuilt native block"
    record_path = prebuilt / RECORD_NAME
    if not record_path.is_file():
        return "unknown", f"{extension.name} has no build record"
    reasons = stale_reasons(json.loads(record_path.read_text(encoding="utf-8")), current)
    if reasons:
        return "stale", f"{extension.name}: " + "; ".join(reasons)
    return "current", f"{extension.name} matches the sources, torch {current.get('torch')} and SM {current.get('gpu')}"


def current_build() -> dict[str, object]:
    """What a block built now would be built for."""
    import torch

    capability = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    return {
        "sources": source_digest(),
        "torch": torch.__version__,
        "gpu": ".".join(map(str, capability)) if capability else None,
    }


def newest_nvcc_visual_studio(installations: list[dict]) -> Path | None:
    """Folder of the newest listed Visual Studio whose MSVC ``nvcc`` accepts."""
    accepted = [
        (tuple(int(part) for part in found["installationVersion"].split(".")), found["installationPath"])
        for found in installations
        if int(found["installationVersion"].split(".")[0]) in NVCC_VISUAL_STUDIO_MAJORS
    ]
    return Path(max(accepted)[1]) if accepted else None


def find_vcvars() -> Path | None:
    """``vcvars64.bat`` of the newest Visual Studio (or Build Tools) with x64 C++ tools ``nvcc`` accepts."""
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    found = subprocess.run(
        [str(vswhere), "-all", "-products", "*", "-requires", VC_TOOLS, "-format", "json", "-utf8"],
        capture_output=True,
    )
    listed = found.stdout.decode("utf-8", "replace").strip()
    studio = newest_nvcc_visual_studio(json.loads(listed)) if listed else None
    vcvars = studio / "VC" / "Auxiliary" / "Build" / "vcvars64.bat" if studio is not None else None
    return vcvars if vcvars is not None and vcvars.is_file() else None


def vcvars_environment(vcvars: Path) -> dict[str, str]:
    """The environment ``vcvars`` sets up. This interpreter prints it from inside that
    environment as JSON, so no value passes through the console's code page."""
    command = f'cmd.exe /d /s /c ""{vcvars}" >nul 2>&1 && "{sys.executable}" "{Path(__file__).resolve()}" {_DUMP_ENVIRONMENT}"'
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(f"{vcvars} did not set up a build environment (exit {result.returncode})")
    return json.loads(result.stdout.decode("ascii"))


def append_flags(existing: str | None, flags: str) -> str:
    """``existing`` followed by ``flags`` unless it already holds them."""
    if not existing:
        return flags
    return existing if flags in existing else f"{existing} {flags}"


def prepare_windows(vcvars: Path | None) -> None:
    """Put MSVC on PATH and apply the two workarounds of the module docstring."""
    from torch.utils import cpp_extension

    if vcvars is not None or shutil.which("cl") is None:
        vcvars = vcvars or find_vcvars()
        if vcvars is None:
            raise RuntimeError(
                "cl is not on PATH and no Visual Studio 2019 or 2022 with the x64 C++ tools was found; "
                "install the Visual Studio 2022 Build Tools with the x64 C++ tools or pass --vcvars"
            )
        os.environ.update(vcvars_environment(vcvars))
        print(f"MSVC environment from {vcvars}")
    if shutil.which("cl") is None:
        raise RuntimeError("cl is still not on PATH after loading the Visual Studio environment")
    cpp_extension.SUBPROCESS_DECODE_ARGS = ("utf-8", "replace")
    os.environ["NVCC_APPEND_FLAGS"] = append_flags(os.environ.get("NVCC_APPEND_FLAGS"), PREPROCESSOR_FLAGS)


def build() -> Path:
    """Build the block for this GPU in a fresh directory and install it, with its record, in ``PREBUILT``."""
    from jasna.ltx import native

    current = current_build()
    if current["gpu"] is None:
        raise RuntimeError("torch sees no CUDA device; the block is built for this machine's GPU")
    # a fresh directory: cpp_extension renames a rebuilt module (jasna_ltx_native_v1), which PREBUILT cannot load
    work = Path(tempfile.mkdtemp(prefix="jasna-ltx-native-"))
    module = native._build_extension(work / "build")
    built = Path(module.__file__)
    PREBUILT.mkdir(parents=True, exist_ok=True)
    for old in PREBUILT.glob(f"{EXTENSION_NAME}*{built.suffix}"):
        old.unlink()  # fails while a running jasna has it loaded: stop that run first
    target = PREBUILT / built.name
    shutil.copy2(built, target)
    (PREBUILT / RECORD_NAME).write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    if os.name != "nt":  # Windows keeps the loaded .pyd locked until this process exits
        shutil.rmtree(work, ignore_errors=True)
    return target


def main() -> int:
    if sys.argv[1:] == [_DUMP_ENVIRONMENT]:
        sys.stdout.write(json.dumps(dict(os.environ)))
        return 0
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--status", action="store_true", help="say whether the prebuilt block is current, and build nothing")
    parser.add_argument("--vcvars", type=Path, help="vcvars64.bat to take the MSVC environment from (Windows; default: found with vswhere)")
    args = parser.parse_args()
    if args.status:
        status, detail = prebuilt_status(PREBUILT, current_build())
        print(f"{status}: {detail}")
        return 0 if status == "current" else 1
    try:
        if os.name == "nt":
            prepare_windows(args.vcvars)
        target = build()
    except Exception as error:
        output = getattr(error, "output", None) or getattr(error, "stderr", None)
        if isinstance(output, bytes):
            print(output.decode("utf-8", "replace"), file=sys.stderr)
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    print(f"Built {target}")
    print("LTX runs load it without a compiler (the log no longer says 'LTX native blocks off').")
    print("Run this again after updating the code or torch, or changing the GPU.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
