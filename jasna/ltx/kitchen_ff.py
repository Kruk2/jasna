"""The feed-forward half of an INT8 block on comfy-kitchen's CUDA ConvRot int8 linear.

On the GPUs ``kernel_policy.kitchen_int8_ff`` accepts (``JASNA_LTX_KITCHEN_FF=0`` opts out) the up and down
projections run as ``comfy_kitchen.int8_linear(convrot=True)`` instead of jasna's Triton rotate-quantize + cuBLAS
``_int_mm`` + epilogue chain: kitchen's CUTLASS int8 GEMM is faster on the FF's wide shapes. The model files'
rotated int8 codes and per-row scales are kitchen's own ConvRot layout, so no weight is converted and the codes,
hence the output quality, stay those of the int8 path. The AdaLN modulation is kitchen's one-pass ``rms_adaln``,
the GELU rides in the down projection's activation quantizer and the gated residual in its epilogue.
"""

from __future__ import annotations

import os

import torch

from jasna.ltx import kernel_policy

ROT_SIZE = 256
ENVIRONMENT_VARIABLE = "JASNA_LTX_KITCHEN_FF"
EPS = 1e-6

_op = None


def opted_out() -> bool:
    return os.environ.get(ENVIRONMENT_VARIABLE) == "0"


def supports(device: torch.device) -> bool:
    return device.type == "cuda" and kernel_policy.kitchen_int8_ff(kernel_policy.gpu_architecture(device))


def enabled(device: torch.device) -> bool:
    """Whether ``device`` runs the INT8 feed-forward on kitchen: its architecture has the path and ``JASNA_LTX_KITCHEN_FF=0`` is not set."""
    return supports(device) and not opted_out()


def _define_op():
    """``jasna::kitchen_int8_feed_forward`` as an opaque op, so ``torch.compile`` calls it instead of tracing
    comfy-kitchen's kernel selection."""
    global _op
    if _op is None:
        import comfy_kitchen

        @torch.library.custom_op("jasna::kitchen_int8_feed_forward", mutates_args=())
        def kitchen_int8_feed_forward(
            x: torch.Tensor,
            shift: torch.Tensor,
            scale: torch.Tensor,
            gate: torch.Tensor,
            up_qdata: torch.Tensor,
            up_scales: torch.Tensor,
            up_bias: torch.Tensor | None,
            down_qdata: torch.Tensor,
            down_scales: torch.Tensor,
            down_bias: torch.Tensor | None,
        ) -> torch.Tensor:
            rows, width = x.shape
            half = rows // 2
            normed = comfy_kitchen.rms_adaln(
                x.view(2, half, width), scale[:, None].to(x.dtype).contiguous(), shift[:, None].to(x.dtype).contiguous(), EPS
            ).view(rows, width)
            hidden = comfy_kitchen.int8_linear(
                normed, up_qdata, up_scales, up_bias, convrot=True, convrot_groupsize=ROT_SIZE
            )
            out = torch.empty_like(x)
            for index in range(2):
                part = slice(index * half, (index + 1) * half)
                out[part] = comfy_kitchen.int8_linear(
                    hidden[part], down_qdata, down_scales, down_bias, convrot=True, convrot_groupsize=ROT_SIZE,
                    input_act="gelu_tanh", residual=x[part], residual_scale=gate[index].to(x.dtype).contiguous(),
                )
            return out

        @kitchen_int8_feed_forward.register_fake
        def _(x, shift, scale, gate, up_qdata, up_scales, up_bias, down_qdata, down_scales, down_bias):
            return torch.empty_like(x)

        _op = kitchen_int8_feed_forward
    return _op


def feed_forward(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    gate: torch.Tensor,
    up_qdata: torch.Tensor,
    up_scales: torch.Tensor,
    up_bias: torch.Tensor | None,
    down_qdata: torch.Tensor,
    down_scales: torch.Tensor,
    down_bias: torch.Tensor | None,
) -> torch.Tensor:
    """``x + gate[half] * down(gelu_tanh(up(modulate(rms_norm(x)))))`` for ``x`` ``[2n, D]`` (target half, then
    reference half) and ``shift`` / ``scale`` / ``gate`` ``[2, D]``, one row per half."""
    return _define_op()(x, shift, scale, gate, up_qdata, up_scales, up_bias, down_qdata, down_scales, down_bias)
