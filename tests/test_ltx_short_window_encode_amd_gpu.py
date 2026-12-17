# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""AMD GPU check: the release encoder path encodes every short LTX window length.

Short windows are not in the shipped MIOpen tuning, so their first encode runs MIOpen's find.
Runs in a fresh process with an empty MIOpen user database, as a user's first job does."""
import json
import os
import subprocess
import sys

import pytest

from conftest import requires_amd
from jasna.ltx.windows import WINDOW_FRAMES, WINDOW_LENGTHS, latent_frames

pytestmark = [
    pytest.mark.slow,
    requires_amd,
]

PROGRAM = r'''
import json
import sys
import torch
from jasna import accelerator

accelerator.has_triton = lambda: False  # the kernels of every AMD release
accelerator.configure_rocm_process_env()
from jasna.ltx.model_files import PlaceholderTensors
from jasna.models.ltx_vae.loader import load_video_encoder
from jasna.tensor_utils import half_dtype

device = torch.device("cuda")
encoder = load_video_encoder(PlaceholderTensors("vae", "distilled2"), device)
shapes = {}
for frames in map(int, sys.argv[1:]):
    pixels = torch.rand(1, 3, frames, 512, 512, device=device).mul_(2).sub_(1).to(half_dtype(device))
    with torch.inference_mode():
        latent = encoder(pixels)
    torch.cuda.synchronize()
    assert latent.float().isfinite().all()
    shapes[frames] = list(latent.shape)
print(json.dumps(shapes))
'''


def test_every_short_window_encodes_on_a_fresh_miopen_database(tmp_path):
    lengths = [frames for frames in WINDOW_LENGTHS if frames < WINDOW_FRAMES]
    env = {**os.environ, "MIOPEN_USER_DB_PATH": str(tmp_path / "db"), "MIOPEN_CUSTOM_CACHE_DIR": str(tmp_path / "cache")}
    result = subprocess.run([sys.executable, "-c", PROGRAM, *map(str, lengths)], env=env, capture_output=True,
                            text=True, timeout=1800)
    assert result.returncode == 0, result.stderr[-4000:]
    shapes = json.loads(result.stdout.strip().splitlines()[-1])
    assert shapes == {str(frames): [1, 128, latent_frames(frames), 16, 16] for frames in lengths}
