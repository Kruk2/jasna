"""ConvRot W4A4 linears on comfy-kitchen's int4 tensor-core GEMM.

The model files carry ConvRot W8A8 (``<name>.qdata`` int8 rotated codes, ``<name>.scales``). On the GPUs of
``kernel_policy.convrot_int4`` accepts (opt-in with ``JASNA_LTX_INT4=1``) a block's linears are re-quantized once at load to signed int4 with one scale
per output channel (``<name>.qdata4`` packed two codes per byte, ``<name>.scales4``) and run as
``comfy_kitchen.convrot_w4a4_linear``: the same 256-wide regular-Hadamard rotation as the int8 path, int4 codes
for both operands, int4 MMA. Half the weight bytes and activation bytes of int8, and twice the MMA rate of int8
on Ampere's tensor cores.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import torch

from jasna.ltx import kernel_policy

ROT_SIZE = 256
QUANT_GROUP = 64  # the int4 MMA's K group (comfy-kitchen's only supported value)
ENVIRONMENT_VARIABLE = "JASNA_LTX_INT4"

_op = None


def requested() -> bool:
    """``JASNA_LTX_INT4=1`` opts in to W4A4 linears (a GPU without the path then warns); unset or any other value keeps int8."""
    return os.environ.get(ENVIRONMENT_VARIABLE) == "1"


def supports(device: torch.device) -> bool:
    return device.type == "cuda" and kernel_policy.convrot_int4(kernel_policy.gpu_architecture(device))


def enabled(device: torch.device) -> bool:
    """Whether ``device`` runs int4 linears: its architecture has the path and ``JASNA_LTX_INT4=1`` is set."""
    return supports(device) and requested()


def _define_op():
    """``jasna::int4_convrot_linear`` as an opaque op, so ``torch.compile`` calls it instead of tracing
    comfy-kitchen's kernel selection."""
    global _op
    if _op is None:
        import comfy_kitchen

        @torch.library.custom_op("jasna::int4_convrot_linear", mutates_args=())
        def int4_convrot_linear(
            x: torch.Tensor, qdata: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor | None
        ) -> torch.Tensor:
            rows = x.reshape(-1, x.shape[-1])
            out = comfy_kitchen.convrot_w4a4_linear(rows, qdata, scales, bias, ROT_SIZE, QUANT_GROUP, "int4")
            return out.reshape(*x.shape[:-1], qdata.shape[0])

        @int4_convrot_linear.register_fake
        def _(x, qdata, scales, bias):
            return x.new_empty(*x.shape[:-1], qdata.shape[0])

        _op = int4_convrot_linear
    return _op


def int4_linear(
    x: torch.Tensor, qdata: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """``x @ W.T + bias`` for ConvRot W4A4 ``qdata`` ``(out, in // 2)`` and per-row ``scales``."""
    return _define_op()(x, qdata, scales, bias)


def convert_block(weights: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A copy of one block's weights whose int8 linears are replaced by ``qdata4`` / ``scales4``. The int8 rotated
    codes are rotated back to the original basis (the rotation is its own inverse), then comfy-kitchen rotates and
    quantizes them as it does for any ConvRot W4A4 weight. Other tensors are shared. The per-head gate logits
    (32 outputs) stay int8: their GEMM is negligible and too narrow for the int4 tiles."""
    import comfy_kitchen

    from jasna.ltx.transformer import LINEAR_NAMES, rotate

    converted = {key: tensor for key, tensor in weights.items()}
    for name in (name for name in LINEAR_NAMES if not name.endswith("to_gate_logits")):
        codes = converted.pop(f"{name}.qdata", None)
        if codes is None:
            continue
        scales = converted.pop(f"{name}.scales")
        original = rotate((codes.float() * scales.float().unsqueeze(1)))
        packed, row_scales = comfy_kitchen.quantize_convrot_w4a4_weight(
            original.to(torch.bfloat16).contiguous(), ROT_SIZE, QUANT_GROUP
        )
        converted[f"{name}.qdata4"] = packed
        converted[f"{name}.scales4"] = row_scales
    return converted
