# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""RTX Super Res for LTX windows whose crop is larger than the model canvas.

Compose enlarges such a window back to its crop. With super resolution the window is
first upscaled 2x, so compose shrinks it to the crop, or enlarges it by the remainder
past 2x.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from jasna.ltx.camera import CropFrame
from jasna.ltx.windows import Window
from jasna.session_config import RtxLevelName, RtxQualityName
from jasna.upscale.nvvfx_effects import SuperResChain, on_default_stream

SUPER_RES_SCALE = 2


def enlarged_windows(windows: Sequence[Window]) -> set[int]:
    """Indices of the windows that compose enlarges on some frame."""
    return {window.index for window in windows if max(crop.side for crop in window.crops) > window.canvas}


def upscaled_crop(crop: CropFrame) -> CropFrame:
    """``crop`` as it lies on the canvas after a 2x upscale."""
    height, width = crop.resize_hw
    return CropFrame(
        crop_box=crop.crop_box,
        resize_hw=(height * SUPER_RES_SCALE, width * SUPER_RES_SCALE),
        pad=tuple(side * SUPER_RES_SCALE for side in crop.pad),
    )


class LtxSuperRes:
    """One RTX Super Res 2x chain per canvas size, made on first use."""

    def __init__(
        self, *, device: torch.device, quality: RtxQualityName, denoise: RtxLevelName, deblur: RtxLevelName
    ) -> None:
        self._device = device
        self._quality = quality
        self._denoise = denoise
        self._deblur = deblur
        self._chains: dict[int, SuperResChain] = {}

    def upscale(self, canvas: torch.Tensor) -> torch.Tensor:
        """uint8 ``[3, S, S]`` on the GPU to uint8 ``[3, 2S, 2S]``, ordered after the caller's stream."""
        with on_default_stream(self._device) as default:
            size = int(canvas.shape[-1])
            chain = self._chains.get(size)
            if chain is None:
                chain = SuperResChain(
                    self._device,
                    output_size=(size * SUPER_RES_SCALE, size * SUPER_RES_SCALE),
                    quality=self._quality,
                    denoise=self._denoise,
                    deblur=self._deblur,
                )
                self._chains[size] = chain
            upscaled = chain(canvas.float().div_(255.0), default.cuda_stream)
        upscaled.record_stream(torch.cuda.current_stream(self._device))
        return upscaled

    def close(self) -> None:
        for chain in self._chains.values():
            chain.close()
        self._chains.clear()
