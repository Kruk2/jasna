# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The pure parts of scripts/build_ltx_native.py (the prebuilt native LTX block of a source setup)."""
import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "build_ltx_native", Path(__file__).resolve().parents[1] / "scripts" / "build_ltx_native.py"
)
builder = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(builder)

CURRENT = {"sources": "abc", "torch": "2.12.1+cu130", "gpu": "12.0"}
SUFFIX = ".pyd" if builder.os.name == "nt" else ".so"


def _native_tree(root: Path) -> Path:
    (root / "sage_attention").mkdir(parents=True)
    (root / "glue.cu").write_text("glue")
    (root / "block.h").write_text("block")
    (root / "sage_attention" / "quant.cu").write_text("quant")
    return root


def test_the_source_digest_follows_the_sources_and_nothing_else(tmp_path):
    native = _native_tree(tmp_path / "native")
    digest = builder.source_digest(native)

    (native / "__init__.py").write_text("flags")
    (native / "prebuilt").mkdir()
    (native / "prebuilt" / "stale.h").write_text("built")
    (native / "__pycache__").mkdir()
    assert builder.source_digest(native) == digest

    (native / "sage_attention" / "quant.cu").write_text("quant 2")
    assert builder.source_digest(native) != digest


def test_a_renamed_source_changes_the_digest(tmp_path):
    native = _native_tree(tmp_path / "native")
    digest = builder.source_digest(native)

    (native / "glue.cu").rename(native / "glue2.cu")

    assert builder.source_digest(native) != digest


def test_the_shipped_sources_have_a_digest():
    assert len(builder.source_digest()) == 64
    assert {"glue.cu", "block.cpp", "module.cpp"} <= {path.name for path in builder.NATIVE.iterdir()}


@pytest.mark.parametrize(
    ("record", "reasons"),
    [
        (CURRENT, []),
        ({**CURRENT, "sources": "old"}, ["the native sources changed"]),
        ({**CURRENT, "torch": "2.11.0+cu130"}, ["torch is 2.12.1+cu130, built for 2.11.0+cu130"]),
        ({**CURRENT, "gpu": "8.9"}, ["the GPU architecture is 12.0, built for 8.9"]),
    ],
)
def test_a_block_is_stale_when_sources_torch_or_gpu_differ(record, reasons):
    assert builder.stale_reasons(record, CURRENT) == reasons


def test_the_prebuilt_status_reads_the_block_and_its_record(tmp_path):
    assert builder.prebuilt_status(tmp_path, CURRENT)[0] == "absent"

    (tmp_path / f"jasna_ltx_native{SUFFIX}").touch()
    assert builder.prebuilt_status(tmp_path, CURRENT)[0] == "unknown"

    record = tmp_path / builder.RECORD_NAME
    record.write_text(json.dumps(CURRENT))
    assert builder.prebuilt_status(tmp_path, CURRENT)[0] == "current"

    record.write_text(json.dumps({**CURRENT, "sources": "old"}))
    status, detail = builder.prebuilt_status(tmp_path, CURRENT)
    assert status == "stale" and "the native sources changed" in detail


def _studio(version: str) -> dict:
    return {"installationPath": f"C:/vs/{version}", "installationVersion": version}


@pytest.mark.parametrize(
    "versions, chosen",
    [
        (["17.14.37628.2", "18.9.12128.139"], "17.14.37628.2"),
        (["16.11.5.1", "17.2.0.0", "17.14.1.0"], "17.14.1.0"),
        (["17.9.0.0", "17.10.0.0"], "17.10.0.0"),
        (["18.9.12128.139"], None),
        ([], None),
    ],
)
def test_the_newest_visual_studio_nvcc_accepts_is_chosen(versions, chosen):
    found = builder.newest_nvcc_visual_studio([_studio(version) for version in versions])

    assert found == (Path(f"C:/vs/{chosen}") if chosen else None)


def test_the_preprocessor_flags_are_appended_once():
    flags = builder.PREPROCESSOR_FLAGS

    assert builder.append_flags(None, flags) == flags
    assert builder.append_flags("", flags) == flags
    assert builder.append_flags("-Wno-deprecated-gpu-targets", flags) == f"-Wno-deprecated-gpu-targets {flags}"
    assert builder.append_flags(f"-w {flags}", flags) == f"-w {flags}"


def test_the_block_is_named_as_the_native_loader_looks_for_it():
    from jasna.ltx import native

    assert builder.EXTENSION_NAME == native.EXTENSION_NAME
    assert builder.PREBUILT == native.PREBUILT
