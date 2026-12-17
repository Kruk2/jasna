# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""User encoder settings: supported keys per vendor/codec, parsing, validation, and CQ ranges."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

from jasna.accelerator import AcceleratorVendor
from jasna.media.probe import UnsupportedVideoError


@dataclass(frozen=True)
class EncoderCqSpec:
    default: int
    minimum: int
    maximum: int


_ENCODER_CQ_SPECS: dict[
    AcceleratorVendor,
    dict[str, EncoderCqSpec],
] = {
    AcceleratorVendor.NVIDIA: {
        "h264": EncoderCqSpec(default=25, minimum=1, maximum=51),
        "hevc": EncoderCqSpec(default=28, minimum=1, maximum=51),
        "av1": EncoderCqSpec(default=35, minimum=1, maximum=63),
    },
    AcceleratorVendor.AMD: {
        "h264": EncoderCqSpec(default=24, minimum=0, maximum=51),
        "hevc": EncoderCqSpec(default=25, minimum=0, maximum=51),
        "av1": EncoderCqSpec(default=16, minimum=1, maximum=51),
    },
    # CRF of libx264, libx265 and libsvtav1.
    AcceleratorVendor.CPU: {
        "h264": EncoderCqSpec(default=20, minimum=0, maximum=51),
        "hevc": EncoderCqSpec(default=22, minimum=0, maximum=51),
        "av1": EncoderCqSpec(default=30, minimum=1, maximum=63),
    },
}


# The smallest frame (width, height) each AMF encoder opens on an R9700 (AMF 26.20).
# Smaller frames fail with an FFmpeg "Internal bug" error, or hang the encoder.
AMF_MIN_SIZE = {"h264": (96, 38), "hevc": (384, 128), "av1": (320, 128)}
# NVENC and AMF open no frame wider or taller than this.
GPU_MAX_SIDE = {"h264": 4096, "hevc": 8192, "av1": 8192}
CODEC_NAMES = {"h264": "H.264", "hevc": "HEVC", "av1": "AV1", "ffv1": "FFV1", "prores": "ProRes"}


def _fits(codec: str, width: int, height: int) -> bool:
    min_width, min_height = AMF_MIN_SIZE[codec]
    return width >= min_width and height >= min_height


def require_encodable_size(vendor: AcceleratorVendor, codec: str, width: int, height: int) -> None:
    max_side = GPU_MAX_SIDE.get(codec)
    if vendor is not AcceleratorVendor.CPU and max_side is not None and max(width, height) > max_side:
        raise UnsupportedVideoError(
            f"{CODEC_NAMES[codec]} on the GPU stops at {max_side} pixels, and the output is {width}x{height}. "
            + ("Pick HEVC or AV1, or the CPU encoder." if codec == "h264" else "Pick a lower upscale height, or the CPU encoder.")
        )
    if vendor is not AcceleratorVendor.AMD or _fits(codec, width, height):
        return
    min_width, min_height = AMF_MIN_SIZE[codec]
    message = (
        f"The AMD video encoder can't make {CODEC_NAMES[codec]} videos smaller than "
        f"{min_width}x{min_height} pixels, and this video is {width}x{height}."
    )
    fitting = [CODEC_NAMES[other] for other in AMF_MIN_SIZE if _fits(other, width, height)]
    if fitting:
        message += f" Choose {' or '.join(fitting)} instead."
    raise UnsupportedVideoError(message)


def encoder_cq_spec(
    codec: str,
    vendor: AcceleratorVendor | str,
) -> EncoderCqSpec:
    resolved_vendor = AcceleratorVendor(str(vendor))
    try:
        by_codec = _ENCODER_CQ_SPECS[resolved_vendor]
    except KeyError as exc:
        raise ValueError(
            f"CQ controls are not supported on {resolved_vendor.value}"
        ) from exc
    try:
        return by_codec[codec]
    except KeyError as exc:
        raise ValueError(f"Unsupported codec: {codec}") from exc


def validate_encoder_cq(
    value: object,
    *,
    codec: str,
    vendor: AcceleratorVendor | str,
) -> int | float:
    spec = encoder_cq_spec(codec, vendor)
    resolved_vendor = AcceleratorVendor(str(vendor))
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"CQ must be a number for {codec} on {resolved_vendor.value.upper()}"
        )
    if not spec.minimum <= value <= spec.maximum:
        raise ValueError(
            f"CQ for {codec} on {resolved_vendor.value.upper()} must be in "
            f"{spec.minimum}..{spec.maximum} (got {value})"
        )
    return value


def resolve_cq(cq: object, *, codec: str, vendor: AcceleratorVendor | str) -> int | float:
    """``cq`` checked against the codec's range, or the codec's default when it is None."""
    if cq is None:
        return encoder_cq_spec(codec, vendor).default
    return validate_encoder_cq(cq, codec=codec, vendor=vendor)


CQ_CONTROLS = ("cq", "qvbr_quality_level")
"""Encoder settings that set the CQ; only AMD reads ``qvbr_quality_level`` as one."""


def cq_controls(settings: Mapping[str, object], vendor: AcceleratorVendor | str) -> list[str]:
    """The CQ controls in ``settings`` for ``vendor``."""
    keys = CQ_CONTROLS if AcceleratorVendor(str(vendor)) is AcceleratorVendor.AMD else CQ_CONTROLS[:1]
    return [key for key in keys if key in settings]


def resolve_custom_encoder_settings(
    raw: str,
    *,
    cq: int | None,
    codec: str,
    vendor: AcceleratorVendor | str,
) -> dict[str, object]:
    """The user's custom encoder settings ``raw``, validated, with one CQ: the quality setting
    ``cq``, else at most one CQ control of their own."""
    settings = parse_encoder_settings(raw)
    controls = cq_controls(settings, vendor)
    if len(controls) > 1:
        raise ValueError(f"Custom encoder settings contain multiple CQ controls: {', '.join(controls)}; use only one")
    if cq is not None and controls:
        raise ValueError(f"The quality setting already sets the CQ; remove {', '.join(controls)} from the custom encoder settings")
    return resolve_encoder_settings(settings, cq=cq, codec=codec, vendor=vendor)


def resolve_encoder_settings(
    settings: Mapping[str, object],
    *,
    cq: int | None,
    codec: str,
    vendor: AcceleratorVendor | str,
) -> dict[str, object]:
    """Validated ``settings`` with one ``cq``: ``cq`` when given, else the CQ control in
    ``settings``, else the codec's default. Callers reject conflicting CQ controls first."""
    resolved = dict(settings)
    if codec in FIXED_QUALITY_CODECS:
        if cq is not None or cq_controls(resolved, vendor):
            raise ValueError(f"{CODEC_NAMES[codec]} has a fixed quality and takes no CQ")
        return validate_encoder_settings(resolved, codec=codec, vendor=vendor)
    if cq is None and (controls := cq_controls(resolved, vendor)):
        cq = resolved.pop(controls[0])
    resolved["cq"] = resolve_cq(cq, codec=codec, vendor=vendor)
    return validate_encoder_settings(resolved, codec=codec, vendor=vendor)


# ffmpeg *_nvenc option names shared by every codec
_COMMON_ENCODER_SETTINGS: frozenset[str] = frozenset(
    {
        "preset",
        "tune",
        "rc",
        "cq",
        "qmin",
        "qmax",
        "nonref_p",
        "g",
        "temporal-aq",
        "rc-lookahead",
        "lookahead_level",
        "aq-strength",
        "init_qpI",
        "init_qpP",
        "init_qpB",
        "bf",
        "b_ref_mode",
        "maxrate",
        "bufsize",
        "multipass",
        "b_adapt",
        "weighted_pred",
        "tf_level",
    }
)

SPLIT_ENCODE_MODE = "split_encode_mode"
"""NVENC split frame encoding: each frame in strips over the card's encoders. h264_nvenc has none."""

# hevc_nvenc/h264_nvenc accept both AQ spellings; av1_nvenc only the hyphen one.
SUPPORTED_ENCODER_SETTINGS_BY_CODEC: dict[str, frozenset[str]] = {
    "hevc": _COMMON_ENCODER_SETTINGS | {"profile", "tier", "spatial_aq", "spatial-aq", SPLIT_ENCODE_MODE},
    "h264": _COMMON_ENCODER_SETTINGS | {"profile", "coder", "spatial_aq", "spatial-aq"},
    "av1": _COMMON_ENCODER_SETTINGS | {"tier", "spatial-aq", "tile-rows", "tile-columns", SPLIT_ENCODE_MODE},
}

# User-facing AMF settings. ``cq`` is kept as a portable Jasna option; the
# encoder maps it to constant QP, or to the QVBR level with ``rc=qvbr``.
_COMMON_AMF_ENCODER_SETTINGS: frozenset[str] = frozenset(
    {
        "preset",
        "usage",
        "quality",
        "rc",
        "cq",
        "qvbr_quality_level",
        "g",
        "bf",
        "preanalysis",
        "maxrate",
        "bufsize",
        "profile",
        "level",
    }
)

AMF_SUPPORTED_ENCODER_SETTINGS_BY_CODEC: dict[str, frozenset[str]] = {
    "hevc": _COMMON_AMF_ENCODER_SETTINGS | {"tier", "bitdepth", "vbaq"},
    "h264": _COMMON_AMF_ENCODER_SETTINGS
    | {"coder", "bf_ref", "pa_adaptive_mini_gop", "vbaq"},
    "av1": _COMMON_AMF_ENCODER_SETTINGS | {"bitdepth", "aq_mode"},
}

FIXED_QUALITY_CODECS = frozenset({"ffv1", "prores"})
"""Codecs for editing (FFV1 lossless, ProRes 422 HQ): no CQ, no bitrate cap, and only the CPU encodes them."""

# ``cq`` is the CRF; the ``*-params`` keys pass the encoder's own options through.
_COMMON_CPU_ENCODER_SETTINGS: frozenset[str] = frozenset({"preset", "cq", "g", "maxrate", "bufsize"})

CPU_SUPPORTED_ENCODER_SETTINGS_BY_CODEC: dict[str, frozenset[str]] = {
    "hevc": _COMMON_CPU_ENCODER_SETTINGS | {"tune", "profile", "bf", "x265-params"},
    "h264": _COMMON_CPU_ENCODER_SETTINGS | {"tune", "profile", "bf", "x264-params"},
    "av1": _COMMON_CPU_ENCODER_SETTINGS | {"svtav1-params"},
    "ffv1": frozenset({"level", "slices", "slicecrc", "context", "coder", "g"}),
    "prores": frozenset({"profile", "vendor"}),
}

_SUPPORTED_ENCODER_SETTINGS_BY_VENDOR = {
    AcceleratorVendor.NVIDIA: SUPPORTED_ENCODER_SETTINGS_BY_CODEC,
    AcceleratorVendor.AMD: AMF_SUPPORTED_ENCODER_SETTINGS_BY_CODEC,
    AcceleratorVendor.CPU: CPU_SUPPORTED_ENCODER_SETTINGS_BY_CODEC,
}



def _parse_encoder_setting_scalar(value: str) -> object:
    v = value.strip()
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def parse_encoder_settings(value: str) -> dict[str, object]:
    value = (value or "").strip()
    if value == "":
        return {}

    if value.startswith("{"):
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("--encoder-settings JSON must be an object")
        return parsed

    settings: dict[str, object] = {}
    for part in value.split(","):
        part = part.strip()
        if part == "":
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --encoder-settings item: {part!r} (expected key=value)")
        k, v = part.split("=", 1)
        k = k.strip()
        if k == "":
            raise ValueError(f"Invalid --encoder-settings item: {part!r} (empty key)")
        settings[k] = _parse_encoder_setting_scalar(v)

    return settings


def validate_encoder_settings(
    settings: dict[str, object],
    *,
    codec: str,
    vendor: AcceleratorVendor | str,
) -> dict[str, object]:
    by_codec = _SUPPORTED_ENCODER_SETTINGS_BY_VENDOR[AcceleratorVendor(str(vendor))]
    if "spatial_aq" in settings and "spatial-aq" in settings:
        raise ValueError(
            "Conflicting encoder settings: spatial_aq and spatial-aq are aliases; use only one"
        )
    if codec not in by_codec:
        raise ValueError(f"Unsupported codec: {codec}")
    supported = by_codec[codec]
    invalid = sorted(set(settings.keys()) - set(supported))
    if invalid:
        raise ValueError(
            f"Unsupported encoder setting(s) for codec {codec}: "
            + ", ".join(invalid)
            + f". Supported for {codec}: "
            + ", ".join(sorted(supported))
        )
    return settings
