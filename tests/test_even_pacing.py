# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from fractions import Fraction


from conftest import requires_gpu
from factories import (
    run_sharpen_only_job,
    video_frame_times,
    write_stacked_timestamp_source,
    write_variable_frame_rate_source,
)

pytestmark = requires_gpu


def _frame_gaps(path) -> list[Fraction]:
    times = video_frame_times(path)
    return [later - earlier for earlier, later in zip(times, times[1:])]


def test_a_constant_duration_video_is_written_evenly_paced_where_its_timestamps_stack(tmp_path):
    source = write_stacked_timestamp_source(tmp_path)
    output = tmp_path / "out.mp4"
    frame = Fraction(1, 30)
    assert min(_frame_gaps(source)) < frame / 10

    run_sharpen_only_job(source, output)

    gaps = _frame_gaps(output)
    assert len(gaps) == 119
    assert frame * Fraction(98, 100) <= min(gaps) and max(gaps) <= frame * Fraction(102, 100)
    assert abs(video_frame_times(output)[-1] - video_frame_times(source)[-1]) < frame / 10


def test_a_variable_frame_rate_video_keeps_its_timestamps(tmp_path):
    source = write_variable_frame_rate_source(tmp_path / "source.mp4")
    output = tmp_path / "out.mp4"

    run_sharpen_only_job(source, output)

    assert video_frame_times(output) == video_frame_times(source)
