# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Pixel value conversions shared by the restorers and the whole-frame effects."""

import torch


def to_uint8(x01: torch.Tensor) -> torch.Tensor:
    """Float pixels in ``[0, 1]`` as uint8, rounded to the nearest value; values outside are clamped."""
    return x01.clamp(0.0, 1.0).mul_(255.0).round_().to(torch.uint8)
