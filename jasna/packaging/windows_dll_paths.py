# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import os
import sys
from pathlib import Path

from jasna._frozen import is_frozen
from jasna.os_utils import install_dir


_WINDOWS_PATHSEP = ";"
_ADDED_DLL_DIR_HANDLES: list[object] = []


def _norm(p: str) -> str:
    p = p.strip().strip('"').strip()
    if p == "":
        return ""
    return os.path.normcase(os.path.normpath(p)).lower()


def _split_path(path_value: str) -> list[str]:
    if not path_value:
        return []
    return [p for p in path_value.split(_WINDOWS_PATHSEP) if p.strip() != ""]


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        k = _norm(item)
        if k == "" or k in seen:
            continue
        seen.add(k)
        out.append(item)
    return out


def _is_under_root(path_entry: str, root: str) -> bool:
    p = _norm(path_entry)
    r = _norm(root)
    if p == "" or r == "":
        return False
    if p == r:
        return True
    sep = "\\" if ("\\" in r or ":" in r) else os.sep
    prefix = r + sep
    return p.startswith(prefix)


def sanitize_windows_path_for_cuda(path_value: str, *, preferred_dirs: list[str], cuda_roots: list[str]) -> str:
    preferred = [p for p in preferred_dirs if p and p.strip() != ""]
    blocked_roots = [r for r in cuda_roots if r and r.strip() != ""]

    keep: list[str] = []
    for entry in _split_path(path_value):
        entry_norm = _norm(entry)
        if entry_norm == "":
            continue

        if "nvidia gpu computing toolkit\\cuda" in entry_norm.replace("/", "\\"):
            continue
        if any(_is_under_root(entry, r) for r in blocked_roots):
            continue
        keep.append(entry)

    merged = _dedupe_keep_order(preferred + keep)
    return _WINDOWS_PATHSEP.join(merged)


# Packaged DLL folders outside the dist root. Every bundled DLL lives exactly once, in the
# folder its package loads it from; these folders make each one reachable by name too.
FROZEN_PACKAGE_DLL_DIRECTORIES = (
    "torch/lib", "tensorrt_libs", "nvvfx", "nvvfx/libs", "torch_tensorrt/lib", "tools", "vlc",
)


def frozen_dll_directories(root: Path) -> list[Path]:
    """The frozen app's DLL search folders: the dist root, its ``*.libs`` folders and the package folders."""
    if not root.is_dir():
        return []
    out: list[Path] = [root]
    out += sorted(child for child in root.iterdir() if child.is_dir() and child.name.lower().endswith(".libs"))
    out += [root / name for name in FROZEN_PACKAGE_DLL_DIRECTORIES if (root / name).is_dir()]
    return out


def dll_names_in_several(root: Path, directories: list[Path]) -> list[str]:
    """DLL names that more than one of ``directories`` (folders under ``root``) provides."""
    providers = {}
    for directory in directories:
        for path in directory.glob("*.dll"):
            providers.setdefault(path.name.casefold(), []).append(path.relative_to(root).as_posix())
    return sorted(" = ".join(sorted(names)) for names in providers.values() if len(names) > 1)


def ambiguous_dll_names(root: Path) -> list[str]:
    """DLL names that more than one DLL search folder provides; the loader would pick either.
    A release has none, so in an installed release they are files an older version left behind."""
    return dll_names_in_several(root, frozen_dll_directories(root))


def configure_windows_dll_search_paths() -> None:
    if sys.platform != "win32" or not is_frozen():
        return

    # Nuitka standalone keeps every lib at the dist root next to the binary — no
    # PyInstaller _internal/ subdir and no _MEIPASS.
    app_dir = install_dir()

    preferred_dirs: list[str] = [str(p) for p in frozen_dll_directories(app_dir)]

    cuda_roots: list[str] = []
    for key in ["CUDA_PATH", "CUDA_HOME"]:
        v = os.environ.get(key)
        if v:
            cuda_roots.append(v)
    for k, v in list(os.environ.items()):
        if k.upper().startswith("CUDA_PATH_V") and v:
            cuda_roots.append(v)

    for k in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT", "CUDA_TOOLKIT_ROOT_DIR"]:
        os.environ.pop(k, None)
    for k in list(os.environ.keys()):
        if k.upper().startswith("CUDA_PATH_V"):
            os.environ.pop(k, None)

    os.environ["PATH"] = sanitize_windows_path_for_cuda(
        os.environ.get("PATH", ""),
        preferred_dirs=preferred_dirs,
        cuda_roots=cuda_roots,
    )

    for d in _dedupe_keep_order(preferred_dirs):
        p = Path(d)
        if p.is_dir():
            _ADDED_DLL_DIR_HANDLES.append(os.add_dll_directory(str(p)))
