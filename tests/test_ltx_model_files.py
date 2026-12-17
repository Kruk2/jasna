# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import hashlib
import io
import os
import ssl
import sys
import urllib.error
import urllib.response
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from factories import session_config, write_sparse_file
from jasna import cli_downloads, downloads
from jasna.ltx import downloads as ltx_downloads
from jasna.ltx import model_files
from jasna.ltx.model_files import LtxModelFiles, bundle_names, open_tensors


def test_source_model_bundle_and_reader(tmp_path):
    value = torch.arange(6).reshape(2, 3)
    for name in bundle_names("distilled", fast=False):
        save_file({"weight": value}, str(tmp_path / name), metadata={"config": "example"})
    files = LtxModelFiles.from_dir(tmp_path, "distilled", fast=False)
    with open_tensors(files.transformer) as handle:
        assert list(handle.keys()) == ["weight"]
        assert handle.metadata() == {"config": "example"}
        assert torch.equal(handle.get_tensor("weight"), value)


def test_every_model_choice_has_its_own_transformer_file():
    transformers = {bundle_names(model, fast=fast)[0] for model in model_files.LTX_MODELS for fast in (False, True)}
    assert len(transformers) == 10
    assert all(name in model_files.LTX_DOWNLOADS for name in transformers)
    assert bundle_names("undistilled", fast=True)[1:] == bundle_names("distilled", fast=False)[1:]


@pytest.mark.parametrize("model", model_files.LTX_MODELS)
@pytest.mark.parametrize("fast", [False, True])
def test_previous_models_swap_only_the_2_and_4_step_transformers(model, fast):
    current = bundle_names(model, fast=fast)
    previous = bundle_names(model, fast=fast, previous=True)

    assert previous[1:] == current[1:]
    assert (previous[0] != current[0]) is (model in ("distilled2", "distilled4"))
    assert (previous[0] != current[0]) is (model in model_files.MODELS_WITH_PREVIOUS_RELEASE)
    assert previous[0] in model_files.LTX_DOWNLOADS
    placeholder = LtxModelFiles.placeholder(model, fast=fast, previous=True)
    assert placeholder.transformer_name == previous[0]


def test_previous_models_are_downloaded_only_when_chosen(tmp_path):
    for name in bundle_names("distilled4", fast=False):
        (tmp_path / name).touch()

    assert model_files.missing_downloads(tmp_path, "distilled4", fast=False) == []
    assert [f.name for f in model_files.missing_downloads(tmp_path, "distilled4", fast=False, previous=True)] == [
        bundle_names("distilled4", fast=False, previous=True)[0] + ".enc"
    ]


def test_every_model_has_a_default_vae_and_a_choice_overrides_it():
    transformer = bundle_names("distilled1", fast=False)[0]
    assert set(model_files.DEFAULT_VAES) == set(model_files.LTX_MODELS)

    assert bundle_names("distilled1", fast=False, encoder="full", decoder="half") == (
        transformer, "vae.safetensors", "vae-decoder-half.safetensors")
    assert bundle_names("distilled1", fast=False, encoder="max")[2:] == (
        "vae-decoder-max.safetensors", "vae-encoder-max.safetensors")
    assert bundle_names("distilled", fast=False, decoder="max")[1:] == ("vae.safetensors", "vae-decoder-max.safetensors")
    names = bundle_names("distilled1", fast=False, encoder="max", decoder="half")
    assert LtxModelFiles(*map(Path, names)).video_encoder.name == "vae-encoder-max.safetensors"


def test_every_vae_choice_is_a_published_download():
    for name in (*model_files.VAE_ENCODERS.values(), *model_files.VAE_DECODERS.values()):
        assert name in model_files.LTX_DOWNLOADS


def test_installed_checks_the_chosen_model_only(tmp_path):
    for name in bundle_names("undistilled", fast=True):
        (tmp_path / name).touch()
    assert model_files.missing_downloads(tmp_path, "undistilled", fast=True) == []
    assert [f.name for f in model_files.missing_downloads(tmp_path, "distilled", fast=True)] == [
        "ltx-restore-alpha1-distill8-nvfp4.safetensors.enc"
    ]


@pytest.mark.parametrize("old_size", [64, 96])
def test_outdated_encrypted_model_is_missing_until_verified_download_replaces_it(tmp_path, monkeypatch, old_size):
    protected_tensors = pytest.importorskip("jasna.protection.protected_tensors")

    names = bundle_names("distilled2", fast=False)
    current = b"m" * 80
    entries = {name: replace(model_files.LTX_DOWNLOADS[name], size_bytes=len(current),
                            sha256=hashlib.sha256(current).hexdigest()) for name in names}
    monkeypatch.setattr(model_files, "LTX_DOWNLOADS", {**model_files.LTX_DOWNLOADS, **entries})
    monkeypatch.setattr(model_files, "LTX_DOWNLOAD_HEADS",
                        {**model_files.LTX_DOWNLOAD_HEADS, **{name: hashlib.sha256(current).hexdigest() for name in names}})
    monkeypatch.setattr(model_files, "is_frozen", lambda: True)
    monkeypatch.setattr("jasna.license_api.require_protection", lambda: None)
    checked = Mock()
    monkeypatch.setattr(protected_tensors, "check_ltx_license", checked)
    for name in names:
        (tmp_path / (name + ".enc")).write_bytes(current)
    transformer = tmp_path / (names[0] + ".enc")
    transformer.write_bytes(b"o" * old_size)
    needed = model_files.missing_downloads(tmp_path, "distilled2", fast=False)
    assert needed == [replace(entries[names[0]], name=transformer.name)]
    with pytest.raises(FileNotFoundError, match="missing or outdated"):
        LtxModelFiles.from_dir(tmp_path, "distilled2", fast=False)
    assert checked.call_count == 1
    monkeypatch.setattr(downloads.urllib.request, "urlopen", lambda request, **k: _response(request, current))
    downloads.download_files(tmp_path, needed, None, sources=ltx_downloads.ltx_sources(False))
    assert transformer.read_bytes() == current
    assert model_files.missing_downloads(tmp_path, "distilled2", fast=False) == []
    assert LtxModelFiles.from_dir(tmp_path, "distilled2", fast=False).transformer == transformer


def test_an_older_file_of_the_same_size_needs_updating(tmp_path, monkeypatch):
    name = "vae.safetensors"
    current, older = b"new" * 30, b"old" * 30
    monkeypatch.setitem(model_files.LTX_DOWNLOADS, name, replace(model_files.LTX_DOWNLOADS[name], size_bytes=len(current)))
    monkeypatch.setitem(model_files.LTX_DOWNLOAD_HEADS, name, hashlib.sha256(current).hexdigest())
    path = tmp_path / (name + ".enc")

    path.write_bytes(older)
    assert [f.name for f in model_files.missing_downloads(tmp_path, "distilled2", fast=False) if f.name == path.name]
    path.write_bytes(current)
    os.utime(path, ns=(1, 1))
    assert not [f.name for f in model_files.missing_downloads(tmp_path, "distilled2", fast=False) if f.name == path.name]


def test_download_verifies_and_replaces_atomically(tmp_path, monkeypatch):
    source = tmp_path / "published"
    source.mkdir()
    good, bad = b"model bytes", b"tampered"
    (source / "a.safetensors.enc").write_bytes(good)
    (source / "b.safetensors.enc").write_bytes(bad)
    monkeypatch.setattr(ltx_downloads, "LTX_DOWNLOAD_URL", source.as_uri())
    target = tmp_path / "models"
    progress = []
    ok = downloads.DownloadableFile("a.safetensors.enc", len(good), hashlib.sha256(good).hexdigest())
    downloads.download_files(target, [ok], lambda done, total: progress.append((done, total)), sources=ltx_downloads.ltx_sources(False))
    assert (target / "a.safetensors.enc").read_bytes() == good and progress[-1] == (len(good), len(good))
    wrong = downloads.DownloadableFile("b.safetensors.enc", len(bad), hashlib.sha256(good).hexdigest())
    with pytest.raises(RuntimeError, match="checksum") as failure:
        downloads.download_files(target, [wrong], None, sources=ltx_downloads.ltx_sources(False))
    assert f"{source.as_uri()}/b.safetensors.enc" in str(failure.value)
    assert sorted(p.name for p in target.iterdir()) == ["a.safetensors.enc"]


def _response(request, content: bytes, status: int = 200, start: int | None = None):
    headers = {} if start is None else {"Content-Range": f"bytes {start}-{start + len(content) - 1}/*"}
    return urllib.response.addinfourl(io.BytesIO(content), headers, request.full_url, code=status)


@pytest.mark.parametrize(("status", "served"), [(206, b"tail"), (200, b"head+tail")])
def test_download_resumes_its_partial_file(tmp_path, monkeypatch, status, served):
    content = b"head+tail"
    file = downloads.DownloadableFile("model.enc", len(content), hashlib.sha256(content).hexdigest())
    (tmp_path / "model.enc.part").write_bytes(b"head+" if status == 206 else b"junk!")
    ranges = []

    def open_url(request, **kwargs):
        ranges.append(request.get_header("Range"))
        return _response(request, served, status, 5 if status == 206 else None)

    monkeypatch.setattr(downloads.urllib.request, "urlopen", open_url)
    progress = []
    downloads.download_files(tmp_path, [file], lambda done, total: progress.append(done), sources=ltx_downloads.ltx_sources(False))
    assert ranges == ["bytes=5-"]
    assert (tmp_path / "model.enc").read_bytes() == content and progress[-1] == len(content)
    assert not (tmp_path / "model.enc.part").exists()


@pytest.mark.parametrize(("partial", "range_start"), [(b"HEAD+", 5), (b"head+", 3)])
def test_bad_resume_restarts_from_the_first_byte(tmp_path, monkeypatch, partial, range_start):
    content = b"head+tail"
    file = downloads.DownloadableFile("model.enc", len(content), hashlib.sha256(content).hexdigest())
    (tmp_path / "model.enc.part").write_bytes(partial)
    ranges = []

    def open_url(request, **kwargs):
        ranges.append(request.get_header("Range"))
        if request.get_header("Range"):
            return _response(request, content[range_start:], 206, range_start)
        return _response(request, content)

    monkeypatch.setattr(downloads.urllib.request, "urlopen", open_url)
    downloads.download_files(tmp_path, [file], None, sources=ltx_downloads.ltx_sources(False))
    assert ranges == ["bytes=5-", None]
    assert (tmp_path / "model.enc").read_bytes() == content and not (tmp_path / "model.enc.part").exists()


def test_failed_download_keeps_its_partial_file_and_names_the_direct_link(tmp_path, monkeypatch):
    content = b"model bytes"
    file = downloads.DownloadableFile("model.enc", len(content), hashlib.sha256(content).hexdigest())
    (tmp_path / "model.enc.part").write_bytes(b"model")

    def unreachable(request, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(downloads.urllib.request, "urlopen", unreachable)
    with pytest.raises(RuntimeError) as failure:
        downloads.download_files(tmp_path, [file], None, sources=ltx_downloads.ltx_sources(False))
    assert f"{ltx_downloads.LTX_DOWNLOAD_URL}/model.enc" in str(failure.value) and str(tmp_path) in str(failure.value)
    assert (tmp_path / "model.enc.part").read_bytes() == b"model"


def test_download_stops_once_it_gets_more_than_the_file_holds(tmp_path, monkeypatch):
    content = b"model"
    file = downloads.DownloadableFile("model.enc", len(content), hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(
        downloads.urllib.request, "urlopen", lambda request, **kwargs: _response(request, bytes(12 << 20))
    )
    progress = []
    with pytest.raises(RuntimeError, match="corrupted"):
        downloads.download_files(
            tmp_path, [file], lambda done, total: progress.append(done), sources=ltx_downloads.ltx_sources(False)
        )
    assert max(progress, default=0) <= len(content)
    assert not list(tmp_path.iterdir())


def _published(directory, content: bytes) -> str:
    directory.mkdir()
    (directory / "model.enc").write_bytes(content)
    return directory.as_uri()


def test_download_falls_back_to_the_other_source(tmp_path, monkeypatch):
    content = b"model bytes"
    file = downloads.DownloadableFile("model.enc", len(content), hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(ltx_downloads, "LTX_DOWNLOAD_URL", (tmp_path / "unreachable").as_uri())
    monkeypatch.setattr(ltx_downloads, "LTX_MIRROR_URL", _published(tmp_path / "mirror", content))
    downloads.download_files(tmp_path / "a", [file], None, sources=ltx_downloads.ltx_sources(False))
    assert (tmp_path / "a" / "model.enc").read_bytes() == content

    monkeypatch.setattr(ltx_downloads, "LTX_DOWNLOAD_URL", _published(tmp_path / "main", content))
    monkeypatch.setattr(ltx_downloads, "LTX_MIRROR_URL", (tmp_path / "unreachable").as_uri())
    downloads.download_files(tmp_path / "b", [file], None, sources=ltx_downloads.ltx_sources(True))
    assert (tmp_path / "b" / "model.enc").read_bytes() == content


@pytest.mark.parametrize("mirror_first", [False, True])
def test_download_uses_bundled_ca_for_primary_and_fallback_with_empty_system_trust(tmp_path, monkeypatch, mirror_first):
    real_create_context = ssl.create_default_context
    monkeypatch.setattr(ssl.SSLContext, "load_default_certs", lambda *args, **kwargs: None)
    empty_default_context = real_create_context()
    assert empty_default_context.cert_store_stats()["x509_ca"] == 0
    requests = []
    content = b"model bytes"
    files = [downloads.DownloadableFile(name, len(content), hashlib.sha256(content).hexdigest())
             for name in ("first.enc", "second.enc")]

    def open_url(request, *, timeout, context=None):
        requests.append((request.full_url, timeout, context or empty_default_context))
        if len(requests) == 1:
            raise urllib.error.URLError("primary unavailable")
        return _response(request, content)

    monkeypatch.setattr(downloads.urllib.request, "urlopen", open_url)
    target = tmp_path / "models"
    downloads.download_files(target, files, None, sources=ltx_downloads.ltx_sources(mirror_first))
    primary, fallback = ((ltx_downloads.LTX_MIRROR_URL, ltx_downloads.LTX_DOWNLOAD_URL) if mirror_first
                         else (ltx_downloads.LTX_DOWNLOAD_URL, ltx_downloads.LTX_MIRROR_URL))
    assert [url for url, _, _ in requests] == [f"{primary}/first.enc", f"{fallback}/first.enc", f"{primary}/second.enc"]
    for _, _, context in requests:
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname
        assert context.cert_store_stats()["x509_ca"] > 0
    assert all(context is requests[0][2] for _, _, context in requests)
    assert all((target / file.name).read_bytes() == content for file in files)
    assert not list(target.glob("*.part"))


@pytest.mark.parametrize(("language", "mirror_first"), [("zh", True), ("en", False), ("ja", False)])
def test_only_the_chinese_ui_prefers_the_mirror(user_config_dir, language, mirror_first):
    from jasna.user_settings import update_settings

    update_settings(language=language)
    assert downloads.mirror_preferred() is mirror_first


def test_mirror_first_tries_the_mirror_before_the_main_source(tmp_path, monkeypatch):
    mirrored = b"mirror bytes"
    monkeypatch.setattr(ltx_downloads, "LTX_DOWNLOAD_URL", _published(tmp_path / "main", b"main bytes"))
    monkeypatch.setattr(ltx_downloads, "LTX_MIRROR_URL", _published(tmp_path / "mirror", mirrored))
    file = downloads.DownloadableFile("model.enc", len(mirrored), hashlib.sha256(mirrored).hexdigest())
    downloads.download_files(tmp_path / "models", [file], None, sources=ltx_downloads.ltx_sources(True))
    assert (tmp_path / "models" / "model.enc").read_bytes() == mirrored
    with pytest.raises(RuntimeError, match="checksum"):
        downloads.download_files(tmp_path / "models", [file], None, sources=ltx_downloads.ltx_sources(False))


@pytest.fixture
def download_prompt(monkeypatch):
    """``prompt(answer, tty=...)``: the CLI's download question gets ``answer`` (an exception is
    raised instead) on a terminal or not; returns the list of questions asked."""
    asked = []

    def prompt(answer="n", *, tty=True):
        def reply(question):
            asked.append(question)
            if isinstance(answer, BaseException):
                raise answer
            return answer

        monkeypatch.setattr("builtins.input", reply)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: tty)
        monkeypatch.setattr("jasna.license_api.require_protection", lambda: None)
        return asked

    return prompt


def test_cli_offers_the_missing_model_only_when_ltx_runs(tmp_path, monkeypatch, nvidia_vendor, download_prompt):
    asked = download_prompt("n", tty=False)
    cli_downloads.ensure_ltx_model(session_config(restoration_model_name="basicvsrpp"), None)
    assert asked == []

    ltx = session_config(restoration_model_name="ltx", restoration_model_path=tmp_path)
    with pytest.raises(SystemExit, match="Run jasna in a terminal"):
        cli_downloads.ensure_ltx_model(ltx, None)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    with pytest.raises(SystemExit, match="missing"):
        cli_downloads.ensure_ltx_model(ltx, None)
    assert "GB" in asked[0] and "ltx-restore-alpha1-distill8-int8" in asked[0]


def test_cli_offers_the_previous_model_only_when_chosen(tmp_path, nvidia_vendor, download_prompt):
    asked = download_prompt()
    previous_name = bundle_names("distilled2", fast=False, previous=True)[0]
    config = session_config(restoration_model_name="ltx", restoration_model_path=tmp_path, ltx_model="distilled2")

    with pytest.raises(SystemExit, match="missing"):
        cli_downloads.ensure_ltx_model(config, None)
    with pytest.raises(SystemExit, match="missing"):
        cli_downloads.ensure_ltx_model(replace(config, ltx_previous_models=True), None)

    assert previous_name not in asked[0] and previous_name in asked[1]


def test_cli_without_input_to_read_explains_the_download_instead_of_failing(tmp_path, nvidia_vendor, download_prompt):
    download_prompt(EOFError())
    ltx = session_config(restoration_model_name="ltx", restoration_model_path=tmp_path)

    with pytest.raises(SystemExit, match="^Error: .*Run jasna in a terminal"):
        cli_downloads.ensure_ltx_model(ltx, None)


def test_cli_offers_only_the_fast_models_files(tmp_path, cuda_capability, download_prompt):
    asked = download_prompt()
    cuda_capability((12, 0))
    fast = session_config(restoration_model_name="ltx", restoration_model_path=tmp_path, ltx_fast=True)

    with pytest.raises(SystemExit, match="missing"):
        cli_downloads.ensure_ltx_model(fast, None)

    assert "ltx-restore-alpha1-distill8-nvfp4" in asked[0] and "int8" not in asked[0]
    assert "9.2 GB" in asked[0]


@pytest.mark.parametrize("interactive", [False, True])
def test_cli_explains_models_copied_from_older_release_need_updating(
    tmp_path, monkeypatch, nvidia_vendor, interactive, sparse_ltx_downloads, download_prompt
):
    monkeypatch.setattr(model_files, "is_frozen", lambda: True)
    asked = download_prompt(tty=interactive)
    names = bundle_names("distilled2", fast=False)
    for index, name in enumerate(names):
        write_sparse_file(tmp_path / (name + ".enc"), 13_368_048_749 if index == 0 else model_files.LTX_DOWNLOADS[name].size_bytes)
    config = session_config(restoration_model_name="ltx", restoration_model_path=tmp_path, ltx_model="distilled2")

    with pytest.raises(SystemExit) as error:
        cli_downloads.ensure_ltx_model(config, None)
    message = asked[0] if interactive else str(error.value)
    assert "need updating" in message and "older Jasna" in message
    assert "License code still works" in message
    assert names[0] in message and names[1] not in message and names[2] not in message
    assert (tmp_path / (names[0] + ".enc")).stat().st_size == 13_368_048_749
    if not interactive:
        assert asked == [] and "Run jasna in a terminal" in message


@pytest.mark.parametrize("nvidia", [False, True], ids=["amd", "older-nvidia"])
@pytest.mark.parametrize("trial", [False, True])
def test_cli_fast_ltx_checks_hardware_before_models_or_downloads(tmp_path, monkeypatch, nvidia, trial):
    from jasna import accelerator

    monkeypatch.setattr(accelerator, "is_nvidia_device", lambda device: nvidia)
    monkeypatch.setattr(accelerator, "is_amd_device", lambda device: not nvidia)
    def capability(device):
        assert nvidia, "AMD capability aliases cannot establish NVIDIA FP4 support"
        return (8, 9)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(model_files, "missing_downloads", lambda *args, **kwargs: pytest.fail("checked/downloaded incompatible files"))
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("offered an incompatible download"))
    config = session_config(restoration_model_name="ltx", restoration_model_path=tmp_path,
                            ltx_fast=True, ltx_trial=trial)
    with pytest.raises(SystemExit, match="Blackwell"):
        cli_downloads.ensure_ltx_model(config, None)


@pytest.mark.parametrize("trial", [False, True])
def test_cli_refuses_an_amd_gpu_ltx_cannot_run_on_before_models_or_downloads(tmp_path, monkeypatch, trial):
    from jasna import accelerator

    monkeypatch.setattr(accelerator, "is_amd_device", lambda device=None: True)
    monkeypatch.setattr(accelerator, "amd_gpu_architecture", lambda device: "gfx1030")
    monkeypatch.setattr(model_files, "missing_downloads", lambda *args, **kwargs: pytest.fail("checked/downloaded incompatible files"))
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("offered an incompatible download"))
    config = session_config(restoration_model_name="ltx", restoration_model_path=tmp_path, ltx_trial=trial)

    with pytest.raises(SystemExit, match=r"^Error: LTX can't run on this AMD GPU \(gfx1030\)"):
        cli_downloads.ensure_ltx_model(config, None)


def test_licensed_amd_reaches_the_normal_model_preflight(tmp_path, monkeypatch):
    from jasna import accelerator, session_factory

    monkeypatch.setattr(accelerator, "is_amd_device", lambda device=None: True)
    monkeypatch.setattr(accelerator, "amd_gpu_architecture", lambda device: "gfx1201")
    monkeypatch.setattr(model_files, "missing_downloads", Mock(side_effect=RuntimeError("normal download preflight")))
    monkeypatch.setattr("jasna.ltx.transformer.require_kernels", Mock(side_effect=RuntimeError("normal kernel preflight")))
    config = session_config(restoration_model_name="ltx", restoration_model_path=tmp_path)
    with pytest.raises(RuntimeError, match="normal download preflight"):
        cli_downloads.ensure_ltx_model(config, None)
    with pytest.raises(RuntimeError, match="normal kernel preflight"):
        session_factory._ltx_model_files(config, torch.device("cuda:0"))


def test_cli_does_not_offer_ltx_when_every_range_uses_basicvsrpp(tmp_path, nvidia_vendor, download_prompt):
    from jasna.segments import SegmentRange, SegmentRestoration

    asked = download_prompt()
    ltx = session_config(restoration_model_name="ltx", restoration_model_path=tmp_path)

    cli_downloads.ensure_ltx_model(ltx, (SegmentRange(0, 1, SegmentRestoration("basicvsrpp", None)),))

    assert asked == []


def test_cli_names_a_driver_mismatch_before_offering_the_download(tmp_path, monkeypatch, nvidia_vendor, download_prompt):
    from jasna.license_api import DriverLibraryMismatch

    asked = download_prompt("y")
    compat = "/usr/local/cuda-13.4/compat/lib.real/libnvidia-ptxjitcompiler.so.615.65.02"
    monkeypatch.setattr("jasna.license_api.ltx_driver_mismatch",
                        lambda: DriverLibraryMismatch(compat, "615.65.02", "610.57.04"))

    with pytest.raises(SystemExit, match=f"^Error: LTX can't use {compat}: .* 615.65.02, .* 610.57.04"):
        cli_downloads.ensure_ltx_model(session_config(restoration_model_name="ltx", restoration_model_path=tmp_path), None)
    assert asked == []
