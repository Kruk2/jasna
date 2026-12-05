from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from jasna import accelerator
from jasna.accelerator import KernelBackend, kernel_backend, load_gpu_libraries_ahead


@pytest.mark.parametrize(("hip", "triton", "capability", "expected"), [
    (None, True, (12, 0), KernelBackend.NVIDIA),
    (None, True, (8, 0), KernelBackend.NVIDIA),
    (None, True, (7, 5), KernelBackend.NVIDIA_PRE_SM80),
    ("7.15", True, (12, 0), KernelBackend.AMD_TRITON),
    ("7.15", False, (12, 0), KernelBackend.AMD_PREBUILT),
])
def test_each_gpu_resolves_to_one_kernel_backend(monkeypatch, hip, triton, capability, expected):
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.version, "cuda", None if hip else "13.0")
    monkeypatch.setattr(accelerator, "has_triton", lambda: triton)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)

    backend = kernel_backend(torch.device("cuda"))

    assert backend is expected
    assert backend.is_amd == (hip is not None)


def test_the_cpu_has_no_gpu_kernels():
    assert kernel_backend(torch.device("cpu")) is KernelBackend.CPU


def test_packaged_amd_keeps_prebuilt_kernels_without_importing_triton(monkeypatch, amd_gpu):
    """A release ships Triton only for UNet 4x; LTX runs on prebuilt kernels without importing it."""
    from jasna import tensor_utils

    amd_gpu()
    monkeypatch.setattr(accelerator, "has_triton", lambda: pytest.fail("a packaged AMD LTX run imported Triton"))
    monkeypatch.setattr(accelerator, "is_frozen", lambda: True)
    assert kernel_backend(torch.device("cuda")) is KernelBackend.AMD_PREBUILT
    assert not tensor_utils.compiles(torch.device("cuda"), torch.float16)


def test_gpu_libraries_load_ahead_only_on_a_gpu(monkeypatch):
    monkeypatch.setattr(accelerator.F, "linear", lambda *_args: pytest.fail("no GPU library to load on the CPU"))
    load_gpu_libraries_ahead(torch.device("cpu"), torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gpu_libraries_load_ahead_on_another_thread(dtype):
    with ThreadPoolExecutor(1) as worker:
        assert worker.submit(load_gpu_libraries_ahead, torch.device("cuda"), dtype).result() is None


@pytest.mark.parametrize(("name", "capability", "expected"), [
    ("NVIDIA GeForce GTX 1660 Ti", (7, 5), True),
    ("NVIDIA GeForce GTX 1650", (7, 5), True),
    ("NVIDIA GeForce MX450", (7, 5), True),
    ("NVIDIA T1000 8GB", (7, 5), True),
    ("NVIDIA GeForce RTX 2080 Ti", (7, 5), False),
    ("Tesla T4", (7, 5), False),
    ("Quadro RTX 4000", (7, 5), False),
    ("NVIDIA GeForce GTX 1080", (6, 1), False),
])
def test_only_turing_gpus_without_tensor_cores_lack_them(name, capability, expected):
    assert accelerator.lacks_tensor_cores(name, capability) is expected


@pytest.mark.parametrize(("name", "capability", "expected"), [
    ("NVIDIA GeForce RTX 2080 Ti", (7, 5), True),
    ("NVIDIA GeForce RTX 2060", (7, 5), True),
    ("NVIDIA GeForce GTX 1660 Ti", (7, 5), False),
    ("NVIDIA TITAN RTX", (7, 5), False),
    ("Quadro RTX 4000", (7, 5), False),
    ("Tesla T4", (7, 5), False),
    ("NVIDIA GeForce RTX 3090", (8, 6), False),
])
def test_only_geforce_rtx_20_is_geforce_rtx_20(name, capability, expected):
    assert accelerator.is_geforce_rtx_20(name, capability) is expected
