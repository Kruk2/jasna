import logging
from unittest.mock import MagicMock

import av
import pytest
import torch
from av.video.reformatter import Colorspace as AvColorspace

from factories import write_dated_source, yuv_to_rgb
from jasna.accelerator import AcceleratorVendor
from jasna.media import video_decoder
from jasna.media.probe import get_video_meta_data
from jasna.media.video_decoder import (
    CORRUPT_PACKET_TOLERANCE,
    VideoDecodeError,
)
from jasna.media.yuv_to_rgb import YuvToRgbConverter


def _source(tmp_path) -> video_decoder._PyAvFrameSource:
    path = str(write_dated_source(tmp_path / "broken.mp4"))
    return video_decoder._PyAvFrameSource(
        path, 1, torch.device("cuda:0"), get_video_meta_data(path), 1, AcceleratorVendor.NVIDIA, True, None
    )


def _corrupt_packet(pts: int = 0):
    packet = MagicMock(pts=pts)
    packet.decode.side_effect = av.error.InvalidDataError(
        1094995529, "Invalid data found when processing input"
    )
    return packet


def _good_packet():
    packet = MagicMock()
    packet.decode.return_value = [MagicMock()]
    return packet


def test_corrupt_packet_is_skipped_and_logged(caplog, tmp_path):
    source = _source(tmp_path)

    with caplog.at_level(logging.WARNING):
        frames, errors = source._decode_packet(_corrupt_packet(), 0)

    assert frames == []
    assert errors == 1
    assert "Recovered video corruption in" in caplog.text
    assert "broken.mp4" in caplog.text
    assert "Invalid data found when processing input" in caplog.text


def test_error_counter_resets_after_good_packet(tmp_path):
    source = _source(tmp_path)

    _, errors = source._decode_packet(_corrupt_packet(), 0)
    assert errors == 1
    frames, errors = source._decode_packet(_good_packet(), errors)
    assert len(frames) == 1
    assert errors == 0


def test_too_many_consecutive_corrupt_packets_raise(tmp_path):
    source = _source(tmp_path)

    errors = 0
    with pytest.raises(
        VideoDecodeError,
        match=r"broken\.mp4 near 00:00:01.*too many consecutive corrupt packets",
    ):
        for _ in range(CORRUPT_PACKET_TOLERANCE + 1):
            _, errors = source._decode_packet(_corrupt_packet(source.start_pts + round(1.5 / source.video_stream.time_base)), errors)


def test_other_ffmpeg_errors_raise_video_decode_error(tmp_path):
    source = _source(tmp_path)
    packet = MagicMock()
    packet.decode.side_effect = av.error.MemoryError(12, "Cannot allocate memory")

    with pytest.raises(VideoDecodeError, match=r"broken\.mp4"):
        source._decode_packet(packet, 0)


@pytest.mark.parametrize(
    ("decode_error", "expected", "warnings"),
    [
        (VideoDecodeError("decode failed"), "decode failed", ["Could not destroy the decode stream while handling another error"]),
        (None, "CUDA_ERROR_ILLEGAL_ADDRESS", []),
    ],
)
def test_failed_stream_teardown_keeps_the_error_in_flight(monkeypatch, caplog, decode_error, expected, warnings):
    def lost_context(_stream):
        raise RuntimeError("cuStreamDestroy failed: CUDA_ERROR_ILLEGAL_ADDRESS: an illegal memory access was encountered")

    monkeypatch.setattr(video_decoder, "destroy_stream", lost_context)

    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match=expected):
        try:
            if decode_error is not None:
                raise decode_error
        finally:
            video_decoder._destroy_decode_stream(1, error_in_flight=decode_error is not None)

    assert [record.getMessage() for record in caplog.records] == warnings


@pytest.mark.parametrize(
    ("last", "before", "expected"),
    [
        (7200, 3600, 10800),  # one more step of the last interval
        (3600, None, 5400),  # a lone frame: one frame interval from the metadata
    ],
)
def test_pts_after_the_last_frame(last, before, expected):
    assert video_decoder._pts_after_last_frame(last, before, frame_interval=1800) == expected


class _HostStream:
    device = torch.device("cpu")

    def synchronize(self) -> None:
        pass


@pytest.mark.parametrize(
    ("frame_count", "expected_batch_sizes"),
    [
        (0, []),
        (8, [4, 4]),
        (5, [4, 1]),
    ],
)
def test_rgb_batches_allocate_only_for_frames_that_arrive(frame_count, expected_batch_sizes):
    height, width = 4, 6
    converter = YuvToRgbConverter(height, width, AvColorspace.ITU709, False, False, torch.device("cpu"))
    planes = [
        (
            torch.full((height, width), 16 + 20 * index, dtype=torch.uint8),
            torch.full((height // 2, width), 128, dtype=torch.uint8),
            100 * index,
        )
        for index in range(frame_count)
    ]
    allocated: list[int] = []

    def new_batch(frames, batch_height, batch_width, device, stream):
        allocated.append(frames)
        return torch.empty((frames, 3, batch_height, batch_width), device=device, dtype=torch.uint8)

    batches = list(
        video_decoder._rgb_batches(iter(planes), converter, 4, torch.device("cpu"), _HostStream(), new_batch)
    )

    assert allocated == [4] * len(expected_batch_sizes)
    assert [len(pts) for _, pts in batches] == expected_batch_sizes
    assert [frame_pts for _, pts in batches for frame_pts in pts] == [100 * index for index in range(frame_count)]
    frames = [frame for batch, _ in batches for frame in batch]
    assert len(frames) == frame_count
    for frame, (y, uv, _) in zip(frames, planes):
        assert torch.equal(frame, yuv_to_rgb(converter, y, uv.view(height // 2, width // 2, 2)))
