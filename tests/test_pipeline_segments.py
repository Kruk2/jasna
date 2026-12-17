# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

from unittest.mock import patch

import pytest

from factories import make_pipeline, video_metadata
from jasna.ltx.model_files import LtxModelFiles
from jasna.pipeline import Pipeline

TRIAL_FILES = LtxModelFiles.placeholder("distilled2", fast=False)


pytestmark = pytest.mark.usefixtures("cpu_gpu_memory")


@pytest.mark.parametrize("cancelled", [False, True])
def test_pipeline_keeps_ltx_checkpoint_until_success(tmp_path, cancelled):
    source = tmp_path / "in.mp4"
    source.touch()
    pipeline = make_pipeline(
        input_video=source, output_video=tmp_path / "out.mp4", restoration_model_name="ltx", ltx_files=TRIAL_FILES
    )
    if cancelled:
        pipeline.cancel()
    with (
        patch("jasna.pipeline.restoration_metadata", return_value=video_metadata()),
        patch.object(Pipeline, "_run_ltx"),
    ):
        pipeline.run()
    assert pipeline.resume.root.exists() is cancelled
    assert pipeline.completed is not cancelled
