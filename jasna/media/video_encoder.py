# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import functools
import heapq
import io
import logging
import queue
import threading
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import av
import numpy as np
import torch
from av.codec.hwaccel import HWAccel
from av.video.reformatter import ColorRange as AvColorRange

from jasna.accelerator import (
    AcceleratorVendor,
    current_stream,
    device_name,
    limit_amf_to_gpu,
    new_event,
    new_stream,
    set_device,
    stream_context,
    vendor_for_device,
)
from jasna.media.cas import GpuCasSharpener
from jasna.media.container_utils import (
    MOV_SUFFIXES,
    OUTPUT_MUXERS,
    output_creation_time,
    reencoded_stream_tags,
)
from jasna.media.encoder_options import SPECS_BY_ENCODER_VENDOR, EncoderSpec, resolve_encoder_options
from jasna.media.encoder_settings import (
    CODEC_NAMES,
    FIXED_QUALITY_CODECS,
    parse_encoder_settings,
    resolve_custom_encoder_settings,
)
from jasna.media.lut import CubeLut, GpuLutApplier
from jasna.media.probe import PACING_MAX_FRAMES_OFF, UnsupportedVideoError, VideoMetadata, color_space_of
from jasna.media.rgb_to_yuv import RgbToYuvConverter
from jasna.media.source_streams import SourceStreamCopier
from jasna.media.y4m import FRAME_MARKER, Y4mOutput, y4m_header
from jasna.session_config import VideoEncoderName
from jasna.settings_tag import settings_comment

logger = logging.getLogger(__name__)

# ITU-T H.273 primaries and transfer-characteristic code points of tagged sources.
_COLOR_PRIMARIES = {
    "bt709": 1,
    "bt470bg": 5,
    "smpte170m": 6,
    "bt2020": 9,
}
_COLOR_TRANSFERS = {
    "bt709": 1,
    "smpte170m": 6,
    "bt2020-10": 14,
    "smpte2084": 16,
    "arib-std-b67": 18,
}
_RANGE_NAMES = {AvColorRange.MPEG: "limited", AvColorRange.JPEG: "full"}

_NVENC_PITCH_ALIGNMENT = 16
ENCODE_BUFFER_SIZE = 8
HOST_ENCODE_BUFFERS = 2
_PLANAR_FORMATS = {"nv12": "yuv420p", "p010le": "yuv420p10le"}
_NO_420_ENCODER_FORMATS = {"prores_ks": "yuv422p10le"}
"""CPU encoders without 4:2:0, and the format PyAV upsamples the frames' chroma to for them."""


def nvenc_yuv_frame(height: int, width: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """A packed NV12/P010 frame whose rows start on the pitch NVENC accepts."""
    pitch_bytes = -(-width * dtype.itemsize // _NVENC_PITCH_ALIGNMENT) * _NVENC_PITCH_ALIGNMENT
    rows = torch.empty((height + height // 2, pitch_bytes // dtype.itemsize), dtype=dtype, device=device)
    return rows[:, :width]


def encoder_pix_fmt(encoder_vendor: AcceleratorVendor, spec: EncoderSpec) -> str:
    """The pixel format the encoder opens with for ``spec.frame_format`` input: NVENC takes
    CUDA frames, AMF the host frames as they are, and PyAV converts them to the CPU encoders'
    planar formats."""
    if encoder_vendor is AcceleratorVendor.NVIDIA:
        return "cuda"
    if encoder_vendor is AcceleratorVendor.CPU:
        return _NO_420_ENCODER_FORMATS.get(spec.encoder_name, _PLANAR_FORMATS[spec.frame_format])
    return spec.frame_format


def planar_frame(packed: torch.Tensor, height: int, frame_format: str) -> np.ndarray:
    """The Y, U and V planes of a host NV12/P010 frame, one after another: a Y4M frame's body."""
    frame = av.VideoFrame.from_dlpack([packed[:height], packed[height:]], format=frame_format)
    return frame.reformat(format=_PLANAR_FORMATS[frame_format]).to_ndarray()


def _hwaccel_kwargs(encoder_vendor: AcceleratorVendor, device: torch.device) -> dict[str, HWAccel]:
    if encoder_vendor is not AcceleratorVendor.AMD:
        return {}
    limit_amf_to_gpu(device)
    return {
        "hwaccel": HWAccel(
            "amf",
            device=str(device.index or 0),
            allow_software_fallback=False,
            is_hw_owned=False,
        )
    }


_PROBE_WIDTH = 640
_PROBE_HEIGHT = 360
"""Above every AMF minimum size (``encoder_settings.AMF_MIN_SIZE``)."""
_PROBE_FRAMES = 2


def _probe_frame(
    encoder_vendor: AcceleratorVendor, device: torch.device, frame_format: str, keep: list, *, width: int, height: int
):
    ten_bit = frame_format == "p010le"
    if encoder_vendor is AcceleratorVendor.NVIDIA:
        from av.video.frame import CudaContext

        # DLPack refuses the legacy default stream, so the frame is made on its own.
        cuda_stream = new_stream(device)
        with stream_context(cuda_stream):
            packed = nvenc_yuv_frame(height, width, torch.int16 if ten_bit else torch.uint8, device)
            packed.zero_()
        if ten_bit:
            packed = packed.view(torch.uint16)
        keep.append((cuda_stream, packed))  # NVENC still reads the frame after encode() returns
        stream = cuda_stream.cuda_stream
        return av.VideoFrame.from_dlpack(
            [packed[:height], packed[height:]],
            format=frame_format,
            stream=stream,
            cuda_context=CudaContext(
                device_id=device.index or 0, primary_ctx=False, current_ctx=True, cuda_stream=stream
            ),
        )
    host = torch.zeros((height + height // 2, width), dtype=torch.uint16 if ten_bit else torch.uint8)
    return av.VideoFrame.from_dlpack([host[:height], host[height:]], format=frame_format)


_working_gpu_encoders: set[tuple[str, str]] = set()


def gpu_encoder_failure(device: str, codec: str) -> str | None:
    """Why the GPU's own encoder cannot encode ``codec`` on ``device`` (missing from the bundled
    FFmpeg, no encoder on the card, frames it cannot take), or None when a short encode works.
    A missing encoder and a working one are remembered for the process. A failed encode is tried
    again for the next job, since a full GPU or NVENC's session limit passes."""
    if (device, codec) in _working_gpu_encoders:
        return None
    failure = _missing_gpu_encoder(device, codec)
    if failure is not None:
        return failure
    failure = _gpu_encode_failure(device, codec)
    if failure is None:
        _working_gpu_encoders.add((device, codec))
    return failure


@functools.cache
def _missing_gpu_encoder(device: str, codec: str) -> str | None:
    """Why ``device`` has no GPU encoder for ``codec`` at all; None when it has one."""
    vendor = vendor_for_device(torch.device(device))
    if vendor not in {AcceleratorVendor.NVIDIA, AcceleratorVendor.AMD}:
        failure = f"{vendor.value} has no GPU video encoder"
    else:
        encoder_name = SPECS_BY_ENCODER_VENDOR[vendor][codec].encoder_name
        try:
            av.Codec(encoder_name, "w")
            return None
        except ValueError:  # av.codec.codec.UnknownCodecError
            failure = f"{encoder_name} is missing from the bundled FFmpeg libraries"
    return failure


def _gpu_encode_failure(device: str, codec: str) -> str | None:
    resolved = torch.device(device)
    vendor = vendor_for_device(resolved)
    spec = SPECS_BY_ENCODER_VENDOR[vendor][codec]

    def probe_shape(stream: av.VideoStream) -> None:
        stream.width = _PROBE_WIDTH
        stream.height = _PROBE_HEIGHT
        stream.time_base = Fraction(1, 30)
        stream.codec_context.pix_fmt = encoder_pix_fmt(vendor, spec)

    return _short_encode_failure(resolved, vendor, spec, spec.default_options, probe_shape)


def fragment_encode_failure(
    device: torch.device,
    encoder_vendor: AcceleratorVendor,
    metadata: VideoMetadata,
    spec: EncoderSpec,
    options: Mapping[str, str],
) -> str | None:
    """Why a short encode fails with ``spec`` and ``options`` set up as for a smart-render fragment
    of ``metadata``'s video (size, rates, colors, closed GOPs), with FFmpeg's error lines; None when it works."""
    return _short_encode_failure(
        device, encoder_vendor, spec, options,
        lambda stream: _shape_video_stream(
            stream, metadata, encoder_pix_fmt(encoder_vendor, spec),
            output_fps=Fraction(metadata.video_fps_exact), time_base=metadata.time_base, closed_gop=True,
        ),
    )


def _short_encode_failure(
    device: torch.device,
    encoder_vendor: AcceleratorVendor,
    spec: EncoderSpec,
    options: Mapping[str, str],
    shape: Callable[[av.VideoStream], None],
) -> str | None:
    """Why encoding two black frames with ``spec`` and ``options`` fails on ``device``, with FFmpeg's
    error lines; None when it works. ``shape(stream)`` sets the stream's size and format."""
    set_device(device)
    output = av.open(io.BytesIO(), "w", format="nut")
    keep: list = []
    # A failure is an answer here, so FFmpeg's error lines go into the returned reason
    # (PyAV's "last error log") instead of the log.
    try:
        with av.logging.Capture():
            stream = output.add_stream(
                spec.encoder_name, rate=30, options=dict(options), **_hwaccel_kwargs(encoder_vendor, device)
            )
            shape(stream)
            for pts in range(_PROBE_FRAMES):
                frame = _probe_frame(
                    encoder_vendor, device, spec.frame_format, keep, width=stream.width, height=stream.height
                )
                frame.pts = pts
                frame.time_base = stream.time_base
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode(None):
                output.mux(packet)
    except av.FFmpegError as exc:
        return f"{spec.encoder_name}: {exc}"
    finally:
        output.close()
    return None


def resolve_encoder_vendor(choice: VideoEncoderName, device: torch.device | str, codec: str) -> AcceleratorVendor:
    """Whose encoder a job uses: the CPU's when chosen or for a codec only it encodes, else the GPU's,
    or the CPU's when the GPU cannot encode ``codec`` here (``log_cpu_fallback`` tells the user)."""
    if choice == "cpu" or codec in FIXED_QUALITY_CODECS:
        return AcceleratorVendor.CPU
    if gpu_encoder_failure(str(torch.device(device)), codec) is not None:
        return AcceleratorVendor.CPU
    return vendor_for_device(device)


def resolve_job_encoder(
    custom_settings: str,
    *,
    cq: int | None,
    codec: str,
    choice: VideoEncoderName,
    device: torch.device | str,
) -> tuple[AcceleratorVendor, dict[str, object]]:
    """A job's encoder and its validated settings. Custom settings name one encoder's own
    options, so a job that falls back to the CPU encoder drops them (``log_cpu_fallback`` tells
    the user); ``cq`` stays, since the CPU encoders' ranges hold every GPU encoder's."""
    encoder_vendor = resolve_encoder_vendor(choice, device, codec)
    if choice == "gpu" and codec not in FIXED_QUALITY_CODECS and encoder_vendor is AcceleratorVendor.CPU:
        custom_settings = ""
    return encoder_vendor, resolve_custom_encoder_settings(custom_settings, cq=cq, codec=codec, vendor=encoder_vendor)


def log_cpu_fallback(custom_settings: str, *, codec: str, choice: VideoEncoderName, device: torch.device | str) -> None:
    """Where a job starts: warn that it encodes on the CPU although the GPU encoder was chosen,
    and that its custom encoder settings are not used. Previews and checks resolve the same
    encoder many times, so the resolvers stay silent."""
    if choice != "gpu" or codec in FIXED_QUALITY_CODECS:
        return
    failure = gpu_encoder_failure(str(torch.device(device)), codec)
    if failure is None:
        return
    logger.warning(
        "The GPU video encoder cannot make %s video on this PC (%s); Jasna encodes on the CPU "
        "instead, which is slower",
        codec.upper(),
        failure,
    )
    if parse_encoder_settings(custom_settings):
        logger.warning("The custom encoder settings %r are for the GPU encoder; the CPU encoder does not use them", custom_settings)


def _file_type_holds(encoder_name: str, suffix: str) -> bool:
    probe = io.BytesIO()
    probe.name = f"probe{suffix}"
    with av.open(probe, "w") as container:
        try:
            container.add_stream(encoder_name)
        except ValueError:
            return False
    return True


def require_output_file_type(encoder_vendor: AcceleratorVendor, codec: str, output: Path) -> None:
    """Fails before any work when the output's file type can't hold ``codec`` video (ProRes in
    .mp4, FFV1 in .mov), instead of when the encoder opens, which LTX does only after denoising."""
    encoder_name = SPECS_BY_ENCODER_VENDOR[encoder_vendor][codec].encoder_name
    if _file_type_holds(encoder_name, output.suffix):
        return
    fitting = [suffix for suffix in OUTPUT_MUXERS if _file_type_holds(encoder_name, suffix)]
    raise UnsupportedVideoError(
        f"A {output.suffix} file can't hold {CODEC_NAMES[codec]} video. Save it as {' or '.join(fitting)} instead."
    )


def _mov_container_options(suffix: str, *, fmp4: bool) -> dict[str, str]:
    if suffix.lower() not in MOV_SUFFIXES:
        return {}
    # A fragmented MP4 writes a sample-free moov up front and one moof+mdat per
    # keyframe, so the growing file stays playable; +faststart instead relocates
    # a single moov at close, leaving the file unreadable until then. The two
    # are mutually exclusive. +delay_moov holds the moov until the first
    # fragment, because the MP4 sample entry for copied AC-3/E-AC-3 needs
    # header fields parsed from the first audio packet.
    flags = "+frag_keyframe+empty_moov+delay_moov" if fmp4 else "+faststart"
    return {"movflags": flags}


# An evenly paced frame moves this share of the way from its slot to its own timestamp.
_EVEN_PACE_PULL = 50


def evened_pts(previous: int, pts: int, frame_ticks: int) -> int | None:
    """The PTS of the frame stamped ``pts`` after one written at ``previous``, in a video whose
    frames all last ``frame_ticks``: its slot one frame on, pulled a little toward ``pts`` so
    the pace stays even and still follows the timestamps' clock. A timestamp within a tick of
    the slot is kept as it is. None when it is more than ``PACING_MAX_FRAMES_OFF`` frames from
    the slot: the video is not paced by its frame duration there."""
    slot = previous + frame_ticks
    late_by = pts - slot
    if abs(late_by) <= 1:
        return pts
    if abs(late_by) > PACING_MAX_FRAMES_OFF * frame_ticks:
        return None
    return slot + round(late_by / _EVEN_PACE_PULL)


class EncodeOrder:
    """Pairs frames, in arrival order, with the smallest PTS still waiting once more than
    ``hold`` frames wait. A repeated PTS moves up by one and handed-out PTS always increase.
    With ``frame_ticks`` (``VideoMetadata.constant_frame_ticks``, times the frame stride) the
    frames come out evenly paced (``evened_pts``) until a timestamp leaves that pace; from
    there on, and with None, they keep their own timestamps."""

    def __init__(self, *, hold: int, pts_origin: int, frame_ticks: int | None):
        self._hold = hold
        self._pts_origin = pts_origin
        self._frame_ticks = frame_ticks
        self._frames: deque = deque()
        self._pts_heap: list[int] = []
        self._pts_waiting: set[int] = set()
        self._last_pts: int | None = None

    def __len__(self) -> int:
        return len(self._frames)

    def push(self, frame, pts: int) -> None:
        pts = int(pts) - self._pts_origin
        while pts in self._pts_waiting:
            pts += 1
        heapq.heappush(self._pts_heap, pts)
        self._frames.append(frame)
        self._pts_waiting.add(pts)

    def pop(self, *, flush: bool) -> tuple[object, int] | None:
        """The next frame and its PTS, or ``None`` while it should wait for more frames."""
        if len(self._frames) <= self._hold and not (flush and self._frames):
            return None
        pts = heapq.heappop(self._pts_heap)
        self._pts_waiting.remove(pts)
        if self._frame_ticks is not None and self._last_pts is not None:
            evened = evened_pts(self._last_pts, pts, self._frame_ticks)
            if evened is None:
                self._frame_ticks = None
            else:
                pts = evened
        if self._last_pts is not None and pts <= self._last_pts:
            pts = self._last_pts + 1
        self._last_pts = pts
        return self._frames.popleft(), pts


class SlotHandoff:
    """Hands items on ``slots`` reusable buffers to ``consume(slot, item)`` on its own thread,
    in hand-off order. A slot is handed out again only after ``consume`` returned for it. Once
    ``consume`` raised, later items are dropped and ``acquire`` raises that error."""

    def __init__(self, slots: int, consume, *, name: str):
        self._consume = consume
        self._free: queue.Queue[int] = queue.Queue()
        for slot in range(slots):
            self._free.put(slot)
        self._ready: queue.Queue = queue.Queue()
        self.error: Exception | None = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def acquire(self) -> int:
        slot = self._free.get()
        if self.error is not None:
            self._free.put(slot)
            raise self.error
        return slot

    def hand_off(self, slot: int, item) -> None:
        self._ready.put((slot, item))

    def close(self) -> Exception | None:
        """Waits for every handed-off item and returns the first ``consume`` error."""
        self._ready.put(None)
        self._thread.join()
        return self.error

    def _run(self) -> None:
        while (entry := self._ready.get()) is not None:
            slot, item = entry
            try:
                if self.error is None:
                    self._consume(slot, item)
            except Exception as exc:
                self.error = exc
                logger.exception("[%s] crashed", self._thread.name)
            finally:
                self._free.put(slot)


class _Y4mSink:
    """Host frames written uncompressed as Y4M (``y4m.Y4mOutput``)."""

    def __init__(self, output: Y4mOutput, metadata: VideoMetadata, fps: Fraction, frame_format: str):
        self._output = output
        self._height = metadata.video_height
        self._frame_format = frame_format
        self._header = y4m_header(
            metadata.video_width, metadata.video_height, fps, metadata.sample_aspect_ratio,
            ten_bit=frame_format == "p010le", full_range=metadata.color_range == AvColorRange.JPEG,
        )

    def open(self) -> None:
        self._output.write(self._header)

    def write_host_frame(self, host_yuv: torch.Tensor, pts: int) -> None:
        self._output.write(FRAME_MARKER, planar_frame(host_yuv, self._height, self._frame_format))

    def finish(self, *, flush_video: bool, copy_rest_of_source: bool) -> None:
        self._output.flush()

    def close(self) -> None:
        pass


def _shape_video_stream(
    stream: av.VideoStream, metadata: VideoMetadata, pix_fmt: str, *,
    output_fps: Fraction, time_base: Fraction, closed_gop: bool,
) -> None:
    """Gives the encoder ``stream`` the size, aspect ratio and colors of ``metadata``'s video, and its rates
    and pixel format; closed GOPs when ``closed_gop``."""
    stream.width = metadata.video_width
    stream.height = metadata.video_height
    stream.time_base = time_base
    ctx = stream.codec_context
    ctx.time_base = time_base
    ctx.framerate = output_fps
    ctx.pix_fmt = pix_fmt
    if closed_gop:
        from av.codec.context import Flags

        ctx.flags |= Flags.closed_gop
    if metadata.sample_aspect_ratio != 1:
        ctx.sample_aspect_ratio = metadata.sample_aspect_ratio
    color_space = color_space_of(metadata.color_space)
    ctx.color_range = int(metadata.color_range)
    ctx.colorspace = color_space.matrix
    ctx.color_primaries = _COLOR_PRIMARIES.get(metadata.color_primaries.lower(), color_space.primaries)
    ctx.color_trc = _COLOR_TRANSFERS.get(metadata.color_transfer.lower(), color_space.transfer)


class _ContainerSink:
    """Frames encoded and muxed into a video file, with the source's other streams copied beside
    them. Takes NVENC's device frames (``encode``) and the host frames of AMF and the CPU encoders."""

    def __init__(
        self,
        output_path: Path,
        *,
        device: torch.device,
        metadata: VideoMetadata,
        encoder_vendor: AcceleratorVendor,
        codec: str,
        spec: EncoderSpec,
        encoder_options: Mapping[str, str],
        output_fps: Fraction,
        time_base: Fraction,
        smart_fragment: bool,
        fmp4: bool,
        settings: Mapping[str, object] | None,
    ):
        self.output_path = output_path
        self.device = device
        self.metadata = metadata
        self.encoder_vendor = encoder_vendor
        self.codec = codec
        self.spec = spec
        self.encoder_name = spec.encoder_name
        self.encoder_options = encoder_options
        self.output_fps = output_fps
        self.time_base = time_base
        self.smart_fragment = smart_fragment
        self.fmp4 = fmp4
        self.settings = settings
        self._video_started = False
        self._options_validated = False

    def open(self) -> None:
        try:
            av.Codec(self.encoder_name, "w")
        except ValueError as exc:  # av.codec.codec.UnknownCodecError
            raise RuntimeError(
                f"Encoder {self.encoder_name} (codec {self.codec}) is not available in the "
                f"bundled FFmpeg libraries: {exc}"
            ) from exc
        with ExitStack() as opened:
            self._src = opened.enter_context(av.open(self.metadata.video_file, metadata_errors="replace"))
            in_v = self._src.streams.video[0]

            container_options = _mov_container_options(
                self.output_path.suffix, fmp4=self.fmp4
            )
            self.dst = opened.enter_context(av.open(str(self.output_path), "w", container_options=container_options))

            stream_kwargs = {
                "rate": self.output_fps,
                "options": dict(self.encoder_options),
            }
            stream_kwargs.update(_hwaccel_kwargs(self.encoder_vendor, self.device))
            pix_fmt = encoder_pix_fmt(self.encoder_vendor, self.spec)
            out_v = self.dst.add_stream(self.encoder_name, **stream_kwargs)
            if self.codec == "hevc" and self.output_path.suffix.lower() in MOV_SUFFIXES:
                out_v.codec_tag = "hvc1"
            _shape_video_stream(
                out_v, self.metadata, pix_fmt,
                output_fps=self.output_fps, time_base=self.time_base, closed_gop=self.smart_fragment,
            )
            creation_time = output_creation_time(datetime.now(timezone.utc))
            out_v.metadata.update(reencoded_stream_tags(in_v.metadata, creation_time))
            out_v.disposition = in_v.disposition
            self.out_stream = out_v

            comment = (
                None
                if self.settings is None
                else settings_comment(self.settings, encoder=self.encoder_name, options=self.encoder_options)
            )
            self._source_streams = SourceStreamCopier(
                self._src,
                self.dst,
                self.output_path,
                video_index=in_v.index,
                creation_time=creation_time,
                comment=comment,
                smart_fragment=self.smart_fragment,
            )
            opened.pop_all()

    def write_host_frame(self, host_yuv: torch.Tensor, pts: int) -> None:
        height = self.metadata.video_height
        frame = av.VideoFrame.from_dlpack([host_yuv[:height], host_yuv[height:]], format=self.spec.frame_format)
        # ProRes writes the frame's color tags into each frame, not the stream's.
        ctx = self.out_stream.codec_context
        frame.colorspace, frame.color_primaries, frame.color_trc = ctx.colorspace, ctx.color_primaries, ctx.color_trc
        self.encode(frame, pts)

    def encode(self, frame: av.VideoFrame, pts: int) -> None:
        frame.pts = pts
        frame.time_base = self.time_base
        try:
            packets = self.out_stream.encode(frame)
        except av.FFmpegError as exc:
            if not self._video_started:
                raise self._encoder_open_error(exc) from exc
            raise
        for packet in packets:
            self._mux_video(packet)

    def finish(self, *, flush_video: bool, copy_rest_of_source: bool) -> None:
        if not (flush_video and self.out_stream.codec_context.is_open):
            return
        for packet in self.out_stream.encode(None):
            self._mux_video(packet)
        if copy_rest_of_source:
            self._source_streams.drain()

    def close(self) -> None:
        self.dst.close()
        self._src.close()

    def _validate_encoder_options(self):
        leftover = dict(self.out_stream.codec_context.options)
        if leftover:
            raise ValueError(f"{self.encoder_name} did not accept encoder option(s): {sorted(leftover)}")
        self._options_validated = True

    def _mux_video(self, packet: av.Packet):
        threshold = (
            float(packet.dts * packet.time_base)
            if packet.dts is not None and packet.time_base is not None
            else None
        )
        try:
            self.dst.mux(packet)
        except av.FFmpegError as exc:
            raise RuntimeError(
                f"Failed to mux {self.codec} video into '{self.output_path.suffix}' output: {exc}"
            ) from exc
        self._video_started = True
        if not self._options_validated:
            self._validate_encoder_options()
        if threshold is not None:
            self._source_streams.pump(threshold)

    def _encoder_open_error(self, exc: Exception) -> RuntimeError:
        message = (
            f"Failed to open {self.codec} encoder ({self.encoder_name}) for "
            f"'{self.output_path.suffix}' output on {device_name(self.device)}: {exc}"
        )
        if self.codec == "av1" and self.encoder_vendor is not AcceleratorVendor.CPU:
            backend = "AMF" if self.encoder_vendor is AcceleratorVendor.AMD else "NVENC"
            message += (
                f". AV1 {backend} encoding requires a GPU/driver generation "
                "that provides it."
            )
        return RuntimeError(message)


class VideoEncoder:
    def __init__(
        self,
        file: str | Y4mOutput,
        device: torch.device,
        metadata: VideoMetadata,
        *,
        encoder_vendor: AcceleratorVendor,
        codec: str,
        encoder_settings: dict[str, object],
        lut: CubeLut | None = None,
        sharpen_strength: float = 0.0,
        output_fps: Fraction | None = None,
        pts_origin: int = 0,
        smart_fragment: bool = False,
        fmp4: bool = False,
        settings: Mapping[str, object] | None = None,
        frame_generation: bool = False,
        frame_ticks: int | None = None,
        resolved: tuple[EncoderSpec, dict[str, str]] | None = None,
        conversion_stream: torch.Stream | None = None,
    ):
        """``file`` is the output path, or a ``Y4mOutput`` that gets the frames uncompressed in the
        source's bit depth; that needs the CPU ``encoder_vendor`` and ignores ``codec`` and the
        settings. ``encoder_vendor`` is whose encoder runs: the GPU's (NVENC or AMF) or the CPU's
        (``resolve_encoder_vendor``). ``settings`` (from ``settings_tag.job_settings``) become
        the output's comment tag. ``frame_generation`` doubles ``output_fps`` and takes PTS in
        half the source time base (``jasna.frame_generation.FrameGenerationWriter``).
        ``frame_ticks`` paces the frames evenly (``EncodeOrder``); None keeps their timestamps.
        ``resolved`` is what ``resolve_encoder_options`` already gave for this output; None
        resolves it from ``encoder_settings``."""
        self.device = torch.device(device)
        self.vendor = vendor_for_device(self.device)
        if self.vendor not in {AcceleratorVendor.NVIDIA, AcceleratorVendor.AMD}:
            raise RuntimeError(
                f"GPU video encoding is not supported on {self.vendor.value}"
            )
        if encoder_vendor not in {self.vendor, AcceleratorVendor.CPU}:
            raise ValueError(f"A {self.vendor.value} GPU cannot run the {encoder_vendor.value} encoder")
        self.encoder_vendor = encoder_vendor
        self.stream = conversion_stream
        if isinstance(file, Y4mOutput):
            spec = EncoderSpec("rawvideo", "p010le" if metadata.is_10bit else "nv12", MappingProxyType({}))
            self.encoder_options = {}
        elif resolved is not None:
            spec, self.encoder_options = resolved
        else:
            spec, self.encoder_options = resolve_encoder_options(
                encoder_vendor, codec, metadata, encoder_settings, smart_fragment=smart_fragment,
                frame_generation=frame_generation,
            )
        color_variant = f"{color_space_of(metadata.color_space).name}_{_RANGE_NAMES[metadata.color_range]}"
        pixel_format = "p010" if spec.ten_bit else "nv12"
        self.metadata = metadata
        self.spec = spec
        self.encoder_name = spec.encoder_name
        self.pts_origin = int(pts_origin)
        self._frame_ticks = frame_ticks
        self.output_fps = Fraction(
            metadata.video_fps_exact if output_fps is None else output_fps
        ) * (2 if frame_generation else 1)
        self.time_base = metadata.time_base / 2 if frame_generation else metadata.time_base
        self._sink = (
            _Y4mSink(file, metadata, self.output_fps, spec.frame_format)
            if isinstance(file, Y4mOutput)
            else _ContainerSink(
                Path(file), device=self.device, metadata=metadata, encoder_vendor=encoder_vendor,
                codec=codec, spec=spec, encoder_options=self.encoder_options, output_fps=self.output_fps,
                time_base=self.time_base, smart_fragment=bool(smart_fragment), fmp4=bool(fmp4), settings=settings,
            )
        )

        self._lut_applier = None if lut is None else GpuLutApplier(lut, device)

        self._cas: GpuCasSharpener | None = None
        if sharpen_strength > 0.0:
            self._cas = GpuCasSharpener(
                sharpen_strength, ten_bit=spec.ten_bit, device=self.device
            )

        self._converter = RgbToYuvConverter(f"{pixel_format}_{color_variant}", device=self.device)

        # Only host encoders (AMF, CPU) reuse one packed frame (set in __enter__); NVENC
        # still holds its input frame after encode() returns, so it gets a new one per frame.
        self._packed: torch.Tensor | None = None
        self._cas_luma: torch.Tensor | None = None
        self.frames_encoded = 0

    def __enter__(self):
        self._sink.open()
        try:
            self._start_conversion()
        except BaseException:
            self._sink.close()
            raise
        return self

    def _start_conversion(self) -> None:
        # Wrap torch's already-current primary context.  FFmpeg's primary_ctx
        # mode tries to change its scheduling flags and fails once torch has
        # initialized it; current_ctx leaves the context and its flags alone.
        # Keeping conversion and NVENC in one context also avoids a ~500 MiB
        # secondary CUDA context and cross-context scheduling overhead.
        # Conversion runs on its own stream so it overlaps the rest of the
        # pipeline. The worker makes that stream wait for the producer's event
        # and records it on the input frame, and the AMD buffers below live for
        # the whole encode, so no block is recycled while a conversion still
        # reads it (issue #252). AMF and the CPU encoders read host frames.
        height = self.metadata.video_height
        width = self.metadata.video_width
        self._cuda_ctx = None
        self._host_yuv: list[torch.Tensor] = []
        self._host_ready: list = []
        self._host_handoff: SlotHandoff | None = None
        if self.stream is None:
            self.stream = new_stream(self.device)
        if self._cas is not None:
            with stream_context(self.stream):
                self._cas_luma = torch.empty((height, width), dtype=self._converter.sample_dtype, device=self.device)
        if self.encoder_vendor is AcceleratorVendor.NVIDIA:
            from av.video.frame import CudaContext

            self._cuda_ctx = CudaContext(
                device_id=self.device.index or 0,
                primary_ctx=False,
                current_ctx=True,
                cuda_stream=self.stream.cuda_stream,
            )
        else:
            with stream_context(self.stream):
                self._packed = torch.empty(
                    (height + height // 2, width),
                    dtype=self._converter.sample_dtype,
                    device=self.device,
                )
            # The copy of the next frame into one pinned buffer overlaps encoding
            # the last one from the other.
            self._host_yuv = [
                torch.empty(
                    (height + height // 2, width),
                    dtype=torch.uint16 if self.spec.ten_bit else torch.uint8,
                    pin_memory=True,
                )
                for _ in range(HOST_ENCODE_BUFFERS)
            ]
            self._host_ready = [new_event(self.device) for _ in self._host_yuv]
            self._host_handoff = SlotHandoff(
                len(self._host_yuv), self._encode_host_frame, name="HostEncodeWorker"
            )
        self._order = EncodeOrder(
            hold=ENCODE_BUFFER_SIZE // 2, pts_origin=self.pts_origin, frame_ticks=self._frame_ticks
        )
        self._worker_error: Exception | None = None

        self._stop_sentinel = object()
        self._encode_queue: queue.Queue = queue.Queue(maxsize=ENCODE_BUFFER_SIZE)
        self._encode_thread = threading.Thread(target=self._encode_worker, name="VideoEncoderWorker", daemon=True)
        self._encode_thread.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self._close(flush_video=exc_type is None, copy_rest_of_source=exc_type is None)

    def abort(self) -> None:
        """Close an unfinished output after the frames given so far, without the rest of the
        source's audio and subtitles, so its length shows how far the job got."""
        self._close(flush_video=True, copy_rest_of_source=False)

    def _close(self, *, flush_video: bool, copy_rest_of_source: bool) -> None:
        try:
            if flush_video:
                while self._order:
                    self._process_buffer(flush_all=True)
            self._encode_queue.join()
            self._encode_queue.put(self._stop_sentinel)
            self._encode_thread.join()
            if self._host_handoff is not None:
                host_error = self._host_handoff.close()
                if self._worker_error is None:
                    self._worker_error = host_error
            self._sink.finish(
                flush_video=flush_video and self._worker_error is None, copy_rest_of_source=copy_rest_of_source
            )
        finally:
            self._sink.close()
            # Freed here: at interpreter exit PyAV can no longer free it cleanly.
            self._cuda_ctx = None
        if copy_rest_of_source and self._worker_error is not None:
            raise self._worker_error

    def _encode_worker(self):
        set_device(self.device)

        while True:
            item = self._encode_queue.get()
            try:
                if item is self._stop_sentinel:
                    return
                if self._worker_error is None:
                    frame, pts, ready_event = item
                    self.stream.wait_event(ready_event)
                    frame.record_stream(self.stream)
                    self._encode_frame(frame, pts)
            except Exception as exc:
                self._worker_error = exc
                logger.exception("[encoder-worker] crashed")
            finally:
                self._encode_queue.task_done()

    def _build_encode_item(
        self,
        frame: torch.Tensor,
        pts: int,
    ) -> tuple[torch.Tensor, int, object]:
        producer_stream = current_stream(self.device)
        ready_event = new_event(self.device)
        producer_stream.record_event(ready_event)
        return frame, pts, ready_event

    def _process_buffer(self, flush_all=False):
        ready = self._order.pop(flush=flush_all)
        if ready is not None:
            self._encode_queue.put(self._build_encode_item(*ready))

    def _packed_frame(self, height: int, width: int) -> torch.Tensor:
        # NVENC takes the device frame by pointer and still owns it after
        # encode() returns, so it gets a fresh one every time. AMF and the CPU
        # encoders have no zero-copy path: the host branch copies this buffer into
        # pinned host memory on the same stream, so one buffer serves every frame.
        if self._packed is not None:
            return self._packed
        return nvenc_yuv_frame(height, width, self._converter.sample_dtype, self.device)

    def _to_yuv(self, frame: torch.Tensor, height: int) -> torch.Tensor:
        packed = self._packed_frame(height, frame.shape[2])
        if self._cas is None:
            self._converter.convert_into(frame, packed[:height], packed[height:])
            return packed
        # CAS is a 3x3 stencil, so it cannot run in place: the conversion writes
        # luma to a scratch plane and sharpening reads from there into the frame
        # the encoder receives, instead of copying a whole plane back.
        self._converter.convert_into(frame, self._cas_luma, packed[height:])
        self._cas.sharpen_into(self._cas_luma, packed[:height])
        return packed

    def _encode_frame(self, frame: torch.Tensor, pts: int):
        height = self.metadata.video_height
        with stream_context(self.stream):
            if self._lut_applier is not None:
                frame = self._lut_applier.apply(frame)
            packed = self._to_yuv(frame, height)
            if self.encoder_vendor is AcceleratorVendor.NVIDIA:
                if self.spec.frame_format == "p010le":
                    planes = [
                        packed[:height].view(torch.uint16),
                        packed[height:].view(torch.uint16),
                    ]
                else:
                    planes = [packed[:height], packed[height:]]
                hw_frame = av.VideoFrame.from_dlpack(
                    planes,
                    format=self.spec.frame_format,
                    stream=self.stream.cuda_stream,
                    cuda_context=self._cuda_ctx,
                )
            else:
                slot = self._host_handoff.acquire()
                self._host_yuv[slot].copy_(
                    packed.view(torch.uint16) if self.spec.ten_bit else packed,
                    non_blocking=True,
                )
                self._host_ready[slot].record(self.stream)
                self._host_handoff.hand_off(slot, pts)
                return
        self._sink.encode(hw_frame, pts)

    def _encode_host_frame(self, slot: int, pts: int):
        # The encoder reads host planes, and AMF reading them while the copy was
        # still in flight corrupted frames (issue #252).
        self._host_ready[slot].synchronize()
        self._sink.write_host_frame(self._host_yuv[slot], pts)

    def encode(self, frame: torch.Tensor, pts: int):
        if self._worker_error is not None:
            raise self._worker_error
        self._order.push(frame, pts)
        self.frames_encoded += 1
        self._process_buffer()
