# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import logging
import os
import sys
import types
from pathlib import Path

import pytest
import torch


@pytest.fixture(autouse=True)
def _ada_gpu(cuda_capability):
    cuda_capability((8, 9))


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")


def test_compile_yolo_to_tensorrt_engine_exports_when_missing(monkeypatch, tmp_path: Path) -> None:
    from ultralytics.utils.torch_utils import select_device

    def reject_gpu_enumeration():
        raise ImportError("unverified runtime library", path="libnvidia-ml.so.1")

    monkeypatch.setattr(torch.cuda, "device_count", reject_gpu_enumeration)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model_weights").mkdir(parents=True, exist_ok=True)

    pt = Path("model_weights") / "lada_mosaic_detection_model_v4_fast.pt"
    _touch(pt)

    calls = {"export": 0}

    class _FakeYOLO:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def export(self, **_kwargs):
            export_device = _kwargs.get("device")
            assert select_device("cpu" if export_device is None else export_device) == torch.device("cpu")
            calls["export"] += 1
            onnx = pt.with_suffix(".onnx")
            _touch(onnx)
            return str(onnx)

    ultra = types.ModuleType("ultralytics")
    ultra.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    ultra_utils = types.ModuleType("ultralytics.utils")
    ultra_utils.nms = types.ModuleType("nms")
    ultra_utils.ops = types.ModuleType("ops")
    ultra_utils.LOGGER = logging.getLogger("ultralytics")
    monkeypatch.setitem(sys.modules, "ultralytics", ultra)
    monkeypatch.setitem(sys.modules, "ultralytics.utils", ultra_utils)

    import jasna.trt as jt

    def _fake_compile(onnx_path, device, *, batch_size=None, fp16=True, **_kwargs):
        assert device == torch.device("cuda:0")
        engine = jt.get_onnx_tensorrt_engine_path(onnx_path, gpu="sm89", batch_size=batch_size, fp16=fp16)
        _touch(engine)
        return engine

    monkeypatch.setattr(jt, "compile_onnx_to_tensorrt_engine", _fake_compile)

    from jasna.mosaic.yolo_tensorrt_compilation import compile_yolo_to_tensorrt_engine, get_yolo_tensorrt_engine_path

    expected = get_yolo_tensorrt_engine_path(pt, gpu="sm89", batch_size=8, fp16=True)
    engine_path = compile_yolo_to_tensorrt_engine(pt, batch=8, fp16=True, imgsz=640, device=torch.device("cuda:0"))
    assert engine_path == expected
    assert engine_path.is_file()
    assert calls["export"] == 1


def test_compile_yolo_to_tensorrt_engine_skips_when_present(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model_weights").mkdir(parents=True, exist_ok=True)

    pt = Path("model_weights") / "lada_mosaic_detection_model_v4_fast.pt"
    _touch(pt)

    ultra = types.ModuleType("ultralytics")
    ultra_utils = types.ModuleType("ultralytics.utils")
    ultra_utils.nms = types.ModuleType("nms")
    ultra_utils.ops = types.ModuleType("ops")
    ultra_utils.LOGGER = logging.getLogger("ultralytics")

    class _NeverCalled:
        def __init__(self, *_args, **_kwargs) -> None:
            raise AssertionError("YOLO constructor should not be called when engine exists")

    ultra.YOLO = _NeverCalled  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", ultra)
    monkeypatch.setitem(sys.modules, "ultralytics.utils", ultra_utils)

    from jasna.mosaic.yolo_tensorrt_compilation import get_yolo_tensorrt_engine_path, compile_yolo_to_tensorrt_engine
    engine = get_yolo_tensorrt_engine_path(pt, gpu="sm89", batch_size=8, fp16=True)
    _touch(engine)


    out = compile_yolo_to_tensorrt_engine(pt, batch=8, fp16=True, imgsz=640, device=torch.device("cuda:0"))
    assert out == engine


def test_compile_yolo_restores_cuda_visible_devices(monkeypatch, tmp_path: Path) -> None:
    # Ultralytics' ONNX export sets CUDA_VISIBLE_DEVICES="" and never restores it,
    # which hides every GPU from the subsequent in-process TensorRT builder.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model_weights").mkdir(parents=True, exist_ok=True)

    pt = Path("model_weights") / "lada_mosaic_detection_model_v4_fast.pt"
    _touch(pt)

    class _PoisoningYOLO:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def export(self, **_kwargs):
            os.environ["CUDA_VISIBLE_DEVICES"] = ""  # mimic ultralytics
            onnx = pt.with_suffix(".onnx")
            _touch(onnx)
            return str(onnx)

    ultra = types.ModuleType("ultralytics")
    ultra.YOLO = _PoisoningYOLO  # type: ignore[attr-defined]
    ultra_utils = types.ModuleType("ultralytics.utils")
    ultra_utils.LOGGER = logging.getLogger("ultralytics")
    monkeypatch.setitem(sys.modules, "ultralytics", ultra)
    monkeypatch.setitem(sys.modules, "ultralytics.utils", ultra_utils)

    import jasna.trt as jt

    def _fake_compile(onnx_path, device, *, batch_size=None, fp16=True, **_kwargs):
        engine = jt.get_onnx_tensorrt_engine_path(onnx_path, gpu="sm89", batch_size=batch_size, fp16=fp16)
        _touch(engine)
        return engine

    monkeypatch.setattr(jt, "compile_onnx_to_tensorrt_engine", _fake_compile)

    from jasna.mosaic.yolo_tensorrt_compilation import compile_yolo_to_tensorrt_engine

    # Case 1: var was unset before -> must be unset after.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    compile_yolo_to_tensorrt_engine(pt, batch=8, fp16=True, imgsz=640, device=torch.device("cuda:0"))
    assert "CUDA_VISIBLE_DEVICES" not in os.environ

    # Case 2: var had a value before -> must be restored to that value.
    (pt.with_suffix(".onnx")).unlink()
    from jasna.mosaic.yolo_tensorrt_compilation import get_yolo_tensorrt_engine_path
    get_yolo_tensorrt_engine_path(pt, gpu="sm89", batch_size=8, fp16=True).unlink()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    compile_yolo_to_tensorrt_engine(pt, batch=8, fp16=True, imgsz=640, device=torch.device("cuda:0"))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"


def test_yolo_engine_built_for_another_batch_size_is_missing(monkeypatch, tmp_path: Path) -> None:
    # The exported ONNX has a fixed batch, so an engine built at one batch size cannot run another.
    pt = tmp_path / "lada_mosaic_detection_model_v4_fast.pt"
    _touch(pt)

    class _FakeYOLO:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def export(self, **_kwargs):
            onnx = pt.with_suffix(".onnx")
            _touch(onnx)
            return str(onnx)

    ultra = types.ModuleType("ultralytics")
    ultra.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    ultra_utils = types.ModuleType("ultralytics.utils")
    ultra_utils.LOGGER = logging.getLogger("ultralytics")
    monkeypatch.setitem(sys.modules, "ultralytics", ultra)
    monkeypatch.setitem(sys.modules, "ultralytics.utils", ultra_utils)

    import jasna.trt as jt

    def _fake_compile(onnx_path, device, *, batch_size=None, fp16=True, **_kwargs):
        engine = jt.get_onnx_tensorrt_engine_path(onnx_path, gpu="sm89", batch_size=batch_size, fp16=fp16)
        _touch(engine)
        return engine

    monkeypatch.setattr(jt, "compile_onnx_to_tensorrt_engine", _fake_compile)

    from jasna.engine_compiler import _detection_engine_exists
    from jasna.mosaic.yolo_tensorrt_compilation import compile_yolo_to_tensorrt_engine

    compile_yolo_to_tensorrt_engine(pt, batch=4, fp16=True, imgsz=640, device=torch.device("cuda:0"))

    assert _detection_engine_exists("lada-yolo-v4", str(pt), 4, True, "sm89") is True
    assert _detection_engine_exists("lada-yolo-v4", str(pt), 8, True, "sm89") is False


def test_compile_yolo_exports_onnx_without_onnxruntime(monkeypatch, tmp_path: Path) -> None:
    # Release builds bundle neither onnxruntime nor onnxslim; a missing requirement makes
    # Ultralytics run pip through the frozen executable.
    from ultralytics import YOLO
    import ultralytics.engine.exporter as exporter

    def reject_unbundled_requirements(requirements, *_args, **_kwargs):
        assert "onnxruntime" not in str(requirements)
        assert "onnxslim" not in str(requirements)
        return True

    monkeypatch.setattr(exporter, "check_requirements", reject_unbundled_requirements)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    monkeypatch.setitem(sys.modules, "onnxslim", None)

    pt = tmp_path / "tiny-seg.pt"
    YOLO("yolov8n-seg.yaml", task="segment").save(str(pt))

    import jasna.trt as jt

    exported_onnx = []

    def _fake_compile(onnx_path, device, *, batch_size=None, fp16=True, **_kwargs):
        exported_onnx.append(Path(onnx_path))
        engine = jt.get_onnx_tensorrt_engine_path(onnx_path, gpu="sm89", batch_size=batch_size, fp16=fp16)
        _touch(engine)
        return engine

    monkeypatch.setattr(jt, "compile_onnx_to_tensorrt_engine", _fake_compile)

    from jasna.mosaic.yolo_tensorrt_compilation import compile_yolo_to_tensorrt_engine

    engine_path = compile_yolo_to_tensorrt_engine(pt, batch=1, fp16=True, imgsz=64, device=torch.device("cuda:0"))
    assert engine_path.is_file()
    assert exported_onnx == [pt.with_suffix(".onnx")]
    assert exported_onnx[0].stat().st_size > 0
