import logging

import pytest
import torch

from factories import run_sharpen_only_job, write_cut_short_source
from jasna.media.probe import get_video_meta_data
from jasna.pipeline import NoFramesWrittenError

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


def test_an_input_without_a_readable_frame_fails_the_job(tmp_path):
    source = write_cut_short_source(tmp_path / "source.mp4", kept_frame_data=0.0)
    output = tmp_path / "out.mp4"

    with pytest.raises(NoFramesWrittenError, match="No video frames could be read"):
        run_sharpen_only_job(source, output)

    assert not output.exists()


def test_an_input_cut_short_keeps_its_readable_frames_and_warns(tmp_path, caplog):
    source = write_cut_short_source(tmp_path / "source.mp4", kept_frame_data=0.5)
    output = tmp_path / "out.mp4"

    with caplog.at_level(logging.WARNING):
        pipeline = run_sharpen_only_job(source, output)

    written = get_video_meta_data(str(output)).num_frames
    assert pipeline.completed and 0 < written < 48
    assert f"Wrote {written} of 48 frames" in caplog.text


def test_a_whole_input_writes_every_frame_without_a_warning(tmp_path, caplog):
    source = write_cut_short_source(tmp_path / "source.mp4", kept_frame_data=1.0)
    output = tmp_path / "out.mp4"

    with caplog.at_level(logging.WARNING):
        run_sharpen_only_job(source, output)

    assert get_video_meta_data(str(output)).num_frames == 48
    assert "frames" not in caplog.text
