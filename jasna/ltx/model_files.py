"""LTX model bundle discovery, tensor access and install state (downloads: ``downloads.py``).

A bundle is one transformer file (the model choice x the precision, and for the 2- and 4-step
models the current or the previous release) plus the shared VAE,
its video encoder and its decoder. Every file name is unique, so all variants can sit in one
folder.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

from jasna._frozen import is_frozen
from jasna.session_config import LtxModelName, LtxVaeName

LTX_MODELS: tuple[LtxModelName, ...] = get_args(LtxModelName)

# The Hugging Face branch holding the files of LTX_DOWNLOADS; bump both together.
LTX_MODEL_BRANCH = "0.12.1"


@dataclass(frozen=True)
class DownloadableFile:
    name: str
    size_bytes: int
    sha256: str


_TRANSFORMER_NAMES: dict[tuple[LtxModelName, bool], str] = {
    ("distilled1", False): "ltx-restore-alpha1-distill1-int8.safetensors",
    ("distilled1", True): "ltx-restore-alpha1-distill1-nvfp4.safetensors",
    ("distilled2", False): "ltx-restore-alpha2-distill2-int8.safetensors",
    ("distilled2", True): "ltx-restore-alpha2-distill2-nvfp4.safetensors",
    ("distilled4", False): "ltx-restore-alpha2-distill4-int8.safetensors",
    ("distilled4", True): "ltx-restore-alpha2-distill4-nvfp4.safetensors",
    ("distilled", False): "ltx-restore-alpha1-distill8-int8.safetensors",
    ("distilled", True): "ltx-restore-alpha1-distill8-nvfp4.safetensors",
    ("undistilled", False): "ltx-restore-alpha1-int8.safetensors",
    ("undistilled", True): "ltx-restore-alpha1-nvfp4.safetensors",
}
# The models these replaced, kept for users who prefer their look ("previous models").
_PREVIOUS_TRANSFORMER_NAMES: dict[tuple[LtxModelName, bool], str] = {
    ("distilled2", False): "ltx-restore-alpha1-distill2-int8.safetensors",
    ("distilled2", True): "ltx-restore-alpha1-distill2-nvfp4.safetensors",
    ("distilled4", False): "ltx-restore-alpha1-distill4-int8.safetensors",
    ("distilled4", True): "ltx-restore-alpha1-distill4-nvfp4.safetensors",
}
_VAE_NAME = "vae.safetensors"


def transformer_name(model: LtxModelName, *, fast: bool, previous: bool) -> str:
    """The transformer file of ``model``; ``previous`` picks the previous release where one exists."""
    if previous and (model, fast) in _PREVIOUS_TRANSFORMER_NAMES:
        return _PREVIOUS_TRANSFORMER_NAMES[(model, fast)]
    return _TRANSFORMER_NAMES[(model, fast)]

# Video encoders: the VAE's own, or one distilled from it with about half / a third of its residual
# blocks (encode -45 % / -63 % on an RTX 5090).
VAE_ENCODERS = {"full": _VAE_NAME, "half": "vae-encoder-half.safetensors", "max": "vae-encoder-max.safetensors"}
# Decoders: the tuned decoder (8 stage-5 blocks), or one distilled from it with 4 / 2 of them
# (decode -41 % / -61 %).
VAE_DECODERS = {"full": "vae-decoder-full.safetensors", "half": "vae-decoder-half.safetensors",
                "max": "vae-decoder-max.safetensors"}
# (encoder, decoder) per model. In human A/Bs on real clips the full VAE is slightly sharper than the half encoder
# with the max decoder, which saves 14-29 % of a 1-step job but only 8-14 % of a 4-step one: Basic, the speed
# choice, takes the distilled VAE, the others the full one (benchmarks/2026-10-28_ltx_vae_choices.md).
DEFAULT_VAES: dict[LtxModelName, tuple[str, str]] = {
    "distilled1": ("half", "max"),
    "distilled2": ("full", "full"),
    "distilled4": ("full", "full"),
    "distilled": ("full", "full"),
    "undistilled": ("full", "full"),
}

# The published files (``.enc`` in releases): size for the download prompt and sha256.
LTX_DOWNLOADS: dict[str, DownloadableFile] = {
    name: DownloadableFile(name, size, checksum)
    for name, size, checksum in (
        ("ltx-restore-alpha1-distill1-int8.safetensors", 13_368_048_765, "2ab106a9306e55307bbd63b2b72cb962cf543217724297769d883b0b97330892"),
        ("ltx-restore-alpha1-distill1-nvfp4.safetensors", 7_733_295_013, "3f01016845d7a0d0b923ec5ab25da73e6c641552aab99cb9ed464db70202b0f9"),
        ("ltx-restore-alpha1-distill2-int8.safetensors", 13_368_048_765, "139d4f6e8a7d2eb3638615ebf96e587ad96fde9cd21e12715413acee9ac32e2f"),
        ("ltx-restore-alpha1-distill2-nvfp4.safetensors", 7_733_295_013, "74e0a6d987eef35f7b1de3a0c97f4d09056b8d2a0a4a846d5675f15dab6c998a"),
        ("ltx-restore-alpha1-distill4-int8.safetensors", 13_368_048_765, "17e1729b8078593ee55990a7483a88f97706a6f9828e8cb6009381b8fcae0d47"),
        ("ltx-restore-alpha1-distill4-nvfp4.safetensors", 7_733_295_013, "cb9c37fa6c352e1f323a5e1631181967812cb2fa92cc7a30ef4e225decf418d5"),
        ("ltx-restore-alpha1-distill8-int8.safetensors", 13_368_048_765, "68c2edec533ab2c4c6ce5651fec8f001efd405f30bd81cb2c01ef1e97f1afb50"),
        ("ltx-restore-alpha1-distill8-nvfp4.safetensors", 7_733_295_013, "a93f80d8a7d916493992c8284d57e5777e7ab549093da783ccd2bf8d0d2bf150"),
        ("ltx-restore-alpha1-int8.safetensors", 13_368_048_765, "503bc26b9342ff85a5883273d5d7911f439fc006edef736c9b89b128301a821d"),
        ("ltx-restore-alpha1-nvfp4.safetensors", 7_733_295_013, "974e2566800304799d12a05a8f52511b8441fed8bd560d1c1fe09de4e5db8ee5"),
        ("ltx-restore-alpha2-distill2-int8.safetensors", 13_368_048_765, "739cf51a3a5c24353e4b6125e0d4ad7f8df109f78121986484a81f733a5e7883"),
        ("ltx-restore-alpha2-distill2-nvfp4.safetensors", 7_733_295_013, "371b8e03a981ca128b9ed88fe9aa83d34ba79ef4eae90cdeb71e8f0e07cb57ba"),
        ("ltx-restore-alpha2-distill4-int8.safetensors", 13_368_048_765, "2d92081858cf817317af2bb20764e0305254a05bbc199f240fadce19f5b3cb97"),
        ("ltx-restore-alpha2-distill4-nvfp4.safetensors", 7_733_295_013, "60865387fb95538756cbf87217afd7b2ea8233a45b61e4d723a9c37444166955"),
        ("vae.safetensors", 1_472_223_815, "f2f5caaa7ae049ae1dc272f7823170594c7c6c9dd9a18073bf2fb6ebe8737efc"),
        ("vae-decoder-full.safetensors", 38_718_609, "b43cf6a510d5eb36830d5aae472981f5b223d3907cd8e7e4a95406bfc5aef570"),
        ("vae-decoder-half.safetensors", 29_768_681, "b248bee4fd4fc9c1b22aaa8f9d41451ab1c3d268cf020696fdffa1992b9a103a"),
        ("vae-decoder-max.safetensors", 25_293_713, "19b587f22fc40227fc006e8f227772a88d8649dcbf269bea9021acdbd2938795"),
        ("vae-encoder-half.safetensors", 329_975_931, "399a3c90686c1dda8c5a2b9e5418dcafdf99f317dd06942aa9409a6a497ab39f"),
        ("vae-encoder-max.safetensors", 292_811_931, "983149318673b2295b722046f5f5229a85a1ad04060873ba0e6aed35eafc70cf"),
    )
}


# sha256 of the first MiB of each published file: tells a current file from an older one of
# the same size without reading it all.
LTX_DOWNLOAD_HEADS: dict[str, str] = {
    "ltx-restore-alpha1-distill1-int8.safetensors": "6dd88569ca8d2773591e568dc3305db864ad736abe28327360cbbf500be4403d",
    "ltx-restore-alpha1-distill1-nvfp4.safetensors": "66c4fd32794a6160f11035e7a424f54ab91d05c4f8434585b93ac164d39255ed",
    "ltx-restore-alpha1-distill2-int8.safetensors": "d96790d336b19b624a74e671720d43d692d249e53a434f1168daf0000dd81b0c",
    "ltx-restore-alpha1-distill2-nvfp4.safetensors": "af5bc00e70ad1fe09f4ccd97c916e1dc7be7ccd33b8437377241a7d852b2a944",
    "ltx-restore-alpha1-distill4-int8.safetensors": "4fc10042dd4c2e098e28583c463a07ba7e9451c470b6408a9537512a7843e0fd",
    "ltx-restore-alpha1-distill4-nvfp4.safetensors": "3692f84ce36f19643fea5f5fb00acac75acff9669e37df9265d8cbefed7b7dc6",
    "ltx-restore-alpha1-distill8-int8.safetensors": "fe678750c5a235306cf56bbbf131f4e5ead5dd56235fd121f589695fa456d4c7",
    "ltx-restore-alpha1-distill8-nvfp4.safetensors": "e2c4b60688bfb7991ab9f5134ebfdbda32ad8fd7fdb9dbd56d402faa73c7a6eb",
    "ltx-restore-alpha1-int8.safetensors": "f3732d232eee3f9112aa2bced3d6892519b0ba5cfffde0022ff610a6d0c759b6",
    "ltx-restore-alpha1-nvfp4.safetensors": "8ab9df4f7af892c6c25278c42cc4d90c638f36293dfbe2dbaa485624b8d12b27",
    "ltx-restore-alpha2-distill2-int8.safetensors": "2c1c198d13857930e087dde5ec1e780ac089ad6616c33cfef90e3fae5995f5e3",
    "ltx-restore-alpha2-distill2-nvfp4.safetensors": "31aed068b62b5f5704814171a6f8a8c0e2ca78e5b1ee601b3db9ed5a82813bb9",
    "ltx-restore-alpha2-distill4-int8.safetensors": "a833228e1ed6391c5aa8c0997d399df65cd21a8de20cd668fd14f710a7b0d7aa",
    "ltx-restore-alpha2-distill4-nvfp4.safetensors": "60e1817093c54032abbab30d480d1f4e67a6b824f517976858dbf58cf2e512e6",
    "vae.safetensors": "ee56475c4bed4112bbacfa8d87db98a1cd6ec50b4c48b0eb9d9a2f582b373f71",
    "vae-decoder-full.safetensors": "04de49f6f3c9750a6b76e490cca10a31850ad033ff7cfe85084694dfca56410b",
    "vae-decoder-half.safetensors": "5c10323bff768516cf4f88bdddbac416fb6fc04dc8cc337695178e95b954d14c",
    "vae-decoder-max.safetensors": "aefc56cb94fa3fe5b94f55cde54ee000da409a0069447ccb632d70934b6bdb1d",
    "vae-encoder-half.safetensors": "55c14375c069750188e27200203c3ec98b5302e4d6e5e7c7e1a5c9669feb3afb",
    "vae-encoder-max.safetensors": "84268a6ab38886096df8f1b9a19ccd82c7955b9ec6cb038974a3160a3c4d3b25",
}
_HEAD_BYTES = 1 << 20


@dataclass(frozen=True)
class PlaceholderTensors:
    """The trial's stand-in for one model file: the real tensor names, shapes and dtypes,
    filled with random values. ``part`` is ``int8``/``nvfp4`` (the transformer of
    ``model``) or a VAE file's stem (``vae``, ``vae-decoder-max``, ...)."""

    part: str
    model: LtxModelName
    previous: bool = False


LTX_TRIAL_NOTICE = "LTX trial mode: output is not restored. Speed matches a real run, except model loading."

# Chosen so a random INT8 / FP4 weight comes out near 1/sqrt(4096), like a trained one.
_PLACEHOLDER_SCALES = {".scales": 2e-4, ".weight_scale_2": 5e-3, ".weight_scale": 1.0}
_TORCH_DTYPES = {
    "BOOL": "bool", "U8": "uint8", "I8": "int8", "I16": "int16", "I32": "int32", "I64": "int64",
    "F16": "float16", "BF16": "bfloat16", "F32": "float32", "F64": "float64",
    "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
}


def _fill_tensor_groups(reader, group_names, groups) -> None:
    for names, destinations in zip(group_names, groups, strict=True):
        if tuple(destinations) != tuple(names):
            raise ValueError("tensor group does not match its declared names")
        for name, destination in destinations.items():
            reader.get_tensor_into(name, destination)


class _PlaintextHandle:
    def __init__(self, path: Path) -> None:
        from safetensors import safe_open
        self._source = safe_open(str(path), framework="pt", device="cpu")

    def __enter__(self):
        self._source.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._source.__exit__(*exc)

    def keys(self):
        return self._source.keys()

    def offset_keys(self):
        return self._source.offset_keys()

    def metadata(self):
        return self._source.metadata()

    def get_tensor(self, name: str):
        return self._source.get_tensor(name)

    def tensor_specs(self):
        import torch
        result = {}
        for name in self.keys():
            tensor = self._source.get_slice(name)
            result[name] = (getattr(torch, _TORCH_DTYPES[tensor.get_dtype()]), tuple(tensor.get_shape()))
        return result

    def get_tensor_into(self, name: str, destination) -> None:
        destination.copy_(self._source.get_tensor(name))

    def read_tensors_into(self, group_names, groups) -> None:
        _fill_tensor_groups(self, group_names, groups)


class PlaceholderHandle:
    """``safe_open``-like reader of placeholder tensors. Every tensor of one dtype is a
    fresh copy of the same seeded random pool, so it costs what reading the file costs in
    RAM, not what generating 13 GB of random numbers would."""

    def __init__(self, source: PlaceholderTensors) -> None:
        from jasna.ltx import trial_shapes as S

        if source.part in S.TRANSFORMER:
            parts = S.TRANSFORMER[source.part]
            self._specs = dict(parts["top"])
            for index in range(S.BLOCKS):
                self._specs.update({f"blocks.{index}.{name}": spec for name, spec in parts["block"].items()})
            steps, stg = S.STEPS[source.model]
            self._metadata = {
                "sigmas": json.dumps([round(1 - step / steps, 6) for step in range(steps + 1)]),
                "stg_scale": "1.0" if stg else "0.0",
            }
        elif source.part == "vae":
            self._specs, self._metadata = dict(S.VAE), {"config": json.dumps(S.VAE_CONFIG)}
        else:
            self._specs, self._metadata = dict(getattr(S, source.part.upper().replace("-", "_"))), {}
        self._pools: dict = {}

    def __enter__(self) -> PlaceholderHandle:
        return self

    def __exit__(self, *exc) -> None:
        self._pools.clear()

    def metadata(self) -> dict[str, str]:
        return self._metadata

    def keys(self) -> list[str]:
        return list(self._specs)

    def offset_keys(self) -> list[str]:
        return list(self._specs)

    def tensor_specs(self):
        import torch
        return {name: (getattr(torch, _TORCH_DTYPES[dtype]), tuple(shape))
                for name, (dtype, shape) in self._specs.items()}

    def get_tensor_into(self, name: str, destination) -> None:
        dtype, shape = self._specs[name]
        scale = next((value for suffix, value in _PLACEHOLDER_SCALES.items() if name.endswith(suffix)), None)
        if scale is not None:
            destination.fill_(scale)
        else:
            destination.copy_(self._pool(dtype)[:math.prod(shape)].view(shape))

    def get_tensor(self, name: str):
        import torch

        dtype, shape = self._specs[name]
        scale = next((value for suffix, value in _PLACEHOLDER_SCALES.items() if name.endswith(suffix)), None)
        if scale is not None:
            return torch.full(shape, scale).to(getattr(torch, _TORCH_DTYPES[dtype]))
        return self._pool(dtype)[: math.prod(shape)].view(shape).clone()

    def _pool(self, dtype: str):
        import torch

        if dtype not in self._pools:
            numel = max(math.prod(shape) for kind, shape in self._specs.values() if kind == dtype)
            generator = torch.Generator().manual_seed(0)
            torch_dtype = getattr(torch, _TORCH_DTYPES[dtype])
            if dtype in ("I8", "U8"):
                low, high = (-127, 128) if dtype == "I8" else (0, 256)
                self._pools[dtype] = torch.randint(low, high, (numel,), generator=generator, dtype=torch_dtype)
            else:
                self._pools[dtype] = (torch.randn(numel, generator=generator) * 0.02).to(torch_dtype)
        return self._pools[dtype]

    def read_tensors_into(self, group_names, groups) -> None:
        _fill_tensor_groups(self, group_names, groups)


def open_tensors(path: Path | PlaceholderTensors):
    if isinstance(path, PlaceholderTensors):
        return PlaceholderHandle(path)
    if not is_frozen() and path.suffix != ".enc" and path.is_file():
        return _PlaintextHandle(path)
    from jasna.license_api import require_protection

    require_protection()
    from jasna.protection.protected_tensors import open_ltx_tensors
    return open_ltx_tensors(path)


def resolved_vaes(model: LtxModelName, encoder: LtxVaeName, decoder: LtxVaeName) -> tuple[str, str]:
    """The (encoder, decoder) sizes a job runs with: "auto" is the model's ``DEFAULT_VAES``."""
    default_encoder, default_decoder = DEFAULT_VAES[model]
    return (default_encoder if encoder == "auto" else encoder, default_decoder if decoder == "auto" else decoder)


def bundle_names(
    model: LtxModelName,
    *,
    fast: bool,
    previous: bool = False,
    encoder: LtxVaeName = "auto",
    decoder: LtxVaeName = "auto",
) -> tuple[str, ...]:
    """(transformer, vae, decoder[, video encoder]) file names of one model choice; the encoder is
    named only when it is not the VAE's own."""
    encoder, decoder = resolved_vaes(model, encoder, decoder)
    encoder_name = VAE_ENCODERS[encoder]
    return (
        transformer_name(model, fast=fast, previous=previous), _VAE_NAME, VAE_DECODERS[decoder],
        *((encoder_name,) if encoder_name != _VAE_NAME else ()),
    )


def bundle_paths(
    directory: Path,
    model: LtxModelName,
    *,
    fast: bool,
    previous: bool = False,
    encoder: LtxVaeName = "auto",
    decoder: LtxVaeName = "auto",
) -> list[Path]:
    names = bundle_names(model, fast=fast, previous=previous, encoder=encoder, decoder=decoder)
    paths = [directory / name for name in names]
    return [path.with_name(path.name + ".enc") if is_frozen() or not path.is_file() else path for path in paths]


def needs_license(
    directory: Path,
    model: LtxModelName,
    *,
    fast: bool,
    previous: bool = False,
    encoder: LtxVaeName = "auto",
    decoder: LtxVaeName = "auto",
) -> bool:
    """Whether this model choice runs from the protected (``.enc``) files, which need a license."""
    return any(
        path.suffix == ".enc"
        for path in bundle_paths(directory, model, fast=fast, previous=previous, encoder=encoder, decoder=decoder)
    )


def _current_model_file(path: Path) -> bool:
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    if not stat.S_ISREG(info.st_mode):
        return False
    if path.suffix != ".enc":
        return True
    # Size and the first MiB detect outdated downloads cheaply; native loading authenticates their bytes.
    name = path.name.removesuffix(".enc")
    return info.st_size == LTX_DOWNLOADS[name].size_bytes and (
        _head_digest(path, info.st_size, info.st_mtime_ns) == LTX_DOWNLOAD_HEADS[name]
    )


@functools.lru_cache(maxsize=64)
def _head_digest(path: Path, size: int, mtime_ns: int) -> str:
    """sha256 of the first MiB; ``size`` and ``mtime_ns`` key the cache to this version of the file."""
    with open(path, "rb") as file:
        return hashlib.sha256(file.read(_HEAD_BYTES)).hexdigest()


@dataclass(frozen=True)
class LtxModelFiles:
    transformer: Path | PlaceholderTensors
    vae: Path | PlaceholderTensors
    tuned_decoder: Path | PlaceholderTensors
    encoder: Path | PlaceholderTensors | None = None
    """The video encoder's file; ``None`` is the VAE's own."""

    @property
    def video_encoder(self) -> Path | PlaceholderTensors:
        return self.vae if self.encoder is None else self.encoder

    @property
    def transformer_name(self) -> str:
        """The transformer's published file name (it names the model and precision); a
        trial's placeholder gets the name of the file it stands in for."""
        if isinstance(self.transformer, PlaceholderTensors):
            source = self.transformer
            return transformer_name(source.model, fast=source.part == "nvfp4", previous=source.previous)
        return self.transformer.name.removesuffix(".enc")

    @classmethod
    def placeholder(
        cls,
        model: LtxModelName,
        *,
        fast: bool,
        previous: bool = False,
        encoder: LtxVaeName = "auto",
        decoder: LtxVaeName = "auto",
    ) -> LtxModelFiles:
        """Random weights shaped like ``model``'s files, for the trial: runs every pass at
        full cost with no model files and no license, and restores nothing."""
        names = bundle_names(model, fast=fast, previous=previous, encoder=encoder, decoder=decoder)[1:]
        return cls(
            PlaceholderTensors("nvfp4" if fast else "int8", model, previous),
            *(PlaceholderTensors(name.removesuffix(".safetensors"), model) for name in names),
        )

    @classmethod
    def from_dir(
        cls,
        directory: Path,
        model: LtxModelName,
        *,
        fast: bool,
        previous: bool = False,
        encoder: LtxVaeName = "auto",
        decoder: LtxVaeName = "auto",
    ) -> LtxModelFiles:
        """The bundle of ``model``; ``fast`` picks its NVFP4 transformer over the INT8 one."""
        paths = bundle_paths(directory, model, fast=fast, previous=previous, encoder=encoder, decoder=decoder)
        if any(path.suffix == ".enc" for path in paths):
            from jasna.license_api import require_protection

            require_protection()
            from jasna.protection.protected_tensors import check_ltx_license
            check_ltx_license()
        missing = [str(path) for path in paths if not _current_model_file(path)]
        if missing:
            raise FileNotFoundError(f"LTX model files missing or outdated: {', '.join(missing)}")
        return cls(*paths)


def model_installed(directory: Path, model: LtxModelName, *, fast: bool, previous: bool = False) -> bool:
    """Whether this model's files are present, with current encrypted sizes; checks no license."""
    return all(_current_model_file(path) for path in bundle_paths(directory, model, fast=fast, previous=previous))


def bundle_present(directory: Path) -> bool:
    """Whether any LTX model can run from ``directory``; checks no license."""
    return any(
        model_installed(directory, model, fast=fast, previous=previous)
        for model in LTX_MODELS for fast in (False, True) for previous in (False, True)
    )


def missing_downloads(
    directory: Path,
    model: LtxModelName,
    *,
    fast: bool,
    previous: bool = False,
    encoder: LtxVaeName = "auto",
    decoder: LtxVaeName = "auto",
) -> list[DownloadableFile]:
    """The files this model choice still needs, as published (``.enc`` in releases)."""
    missing = []
    for path in bundle_paths(directory, model, fast=fast, previous=previous, encoder=encoder, decoder=decoder):
        if not _current_model_file(path):
            entry = LTX_DOWNLOADS[path.name.removesuffix(".enc")]
            missing.append(DownloadableFile(path.name, entry.size_bytes, entry.sha256))
    return missing

