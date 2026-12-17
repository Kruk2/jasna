# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import torch

from jasna.pixels import to_uint8


def test_to_uint8_rounds_to_the_nearest_value_and_clamps():
    pixels = torch.tensor([10.4 / 255, 10.6 / 255, 254.5 / 255, -0.5, 1.5])

    assert to_uint8(pixels).tolist() == [10, 11, 254, 0, 255]
