# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from pathlib import Path

import pytest

from factories import make_pipeline, video_metadata
from jasna.vr180 import StereoDetectionAdapter
from jasna.vr_projection import FisheyeProjector, GnomonicProjector


@pytest.mark.parametrize(
    ("config", "adds_work"),
    [
        ({}, False),
        ({"upscale_model": "realplksr", "upscale_height": 2160}, True),
        ({"upscale_model": "realplksr", "upscale_height": 1080}, False),
        ({"frame_generation": "2x"}, True),
    ],
    ids=["plain", "upscaled", "already-that-tall", "frame-generation"],
)
def test_frame_writer_adds_work_when_it_upscales_or_generates_frames(config, adds_work):
    pipeline = make_pipeline(**config)

    assert pipeline._frame_writer_adds_work(video_metadata(video_width=1920, video_height=1080)) is adds_work


@pytest.mark.parametrize(
    ("file_name", "projection_override", "projection", "projector"),
    [
        ("VRKM00002.mp4", "auto", "raw", type(None)),
        ("FSVSS00002.mp4", "auto", "fisheye", FisheyeProjector),
        ("VRPRD00002.mp4", "auto", "gnomonic", GnomonicProjector),
        ("VRKM00002.mp4", "fisheye", "fisheye", FisheyeProjector),
    ],
    ids=["direct-sbs", "fisheye-prefix", "gnomonic-prefix", "per-job-override"],
)
def test_configure_vr_detects_per_eye_and_builds_the_prefix_projector(
    file_name, projection_override, projection, projector
):
    pipeline = make_pipeline(input_video=Path(file_name), vr_mode="auto", vr_projection=projection_override)

    pipeline.configure_vr(video_metadata(video_width=200, video_height=100))

    assert pipeline.vr_resolution.resolved == "sbs"
    assert pipeline.vr_resolution.projection == projection
    assert isinstance(pipeline.job_detection_model, StereoDetectionAdapter)
    assert isinstance(pipeline.vr_projector, projector)
    if pipeline.vr_projector is not None:
        assert pipeline.vr_projector.eye_width == 100
