import itertools
import logging
import math
import threading
from collections import deque
from fractions import Fraction
from queue import Full, Queue
from typing import Callable, Iterator, Literal, TypeVar

import av
import torch
from av.codec.hwaccel import HWAccel
from av.video.reformatter import ColorRange as AvColorRange, VideoReformatter

from jasna.accelerator import (
    AcceleratorVendor,
    current_stream,
    new_event,
    new_stream,
    set_device,
    stream_context,
    vendor_for_device,
)
from jasna.media.container_utils import demux_video, idle_decoder_threads, keyframe_seek_pts
from jasna.media.deinterlace import Deinterlacer
from jasna.media.probe import FieldOrder, VideoMetadata, resolve_video_start_pts
from jasna.media.cuda_kernel import create_stream, destroy_stream
from jasna.media.yuv_to_rgb import YuvToRgbConverter
from jasna.segments import format_timestamp
from jasna.session_config import DecodeBackendName, DeinterlaceName

log = logging.getLogger(__name__)

CORRUPT_PACKET_TOLERANCE = 10

# Decode backends (`SessionConfig.decode_backend`):
# - "auto":    NVIDIA tries VALI first and falls back to PyAV hwaccel, then PyAV
#              software, when VALI cannot open or decode the first frame. AMD
#              keeps its AMF -> software escalation.
# - "vali":    VALI only; any failure raises (NVIDIA only).
# - "pyav-hw": skip VALI, use the PyAV hwaccel path with its software fallback.
# - "pyav-sw": force FFmpeg software decoding with GPU upload on every vendor.
# PyAV's avcodec_find_decoder returns libdav1d for AV1, which carries no NVDEC
# hwaccel config, so av.open silently decodes AV1 in software. Force the native
# FFmpeg av1 decoder, which does carry the CUDA hwaccel config. Keyed by codec
# name whose default PyAV decoder lacks NVDEC (only AV1 today).
_NVDEC_DECODER_OVERRIDES = {"av1": "av1"}
_NVDEC_MIN_CODED_SIZE = {"av1": (128, 128)}

# VALI hands VC-1 to NVIDIA's own parser, which drops every frame before the
# first keyframe and, outside ASF, replaces missing pts with a 30 fps count
# from 0. FFmpeg's VC-1 decoder with the NVDEC hwaccel shows a stale or green
# picture for a skipped frame (a 1-byte "repeat the previous picture" packet).
# FFmpeg's software VC-1 decoder gets all three right.
_CODECS_DECODED_IN_SOFTWARE_ON_NVIDIA = frozenset({"vc1"})

DecodePath = Literal["vali", "pyav-hw", "pyav-sw"]


def _decode_path(backend: DecodeBackendName, codec_name: str, vendor: AcceleratorVendor) -> DecodePath:
    """The decoder ``VideoReader`` opens first; "pyav-hw" is AMF on AMD, and a
    failing VALI open under "auto" still falls back to "pyav-hw"."""
    if backend != "auto":
        return backend
    if vendor is not AcceleratorVendor.NVIDIA:
        return "pyav-hw"
    if codec_name in _CODECS_DECODED_IN_SOFTWARE_ON_NVIDIA:
        return "pyav-sw"
    return "vali"


class VideoDecodeError(RuntimeError):
    pass


def _cuda_hwaccel(device: torch.device) -> HWAccel:
    hwaccel = HWAccel(
        "cuda",
        device=str(device.index or 0),
        allow_software_fallback=True,
        is_hw_owned=True,
    )
    # Reuse torch's current primary context without changing its scheduling flags.
    hwaccel.options["primary_ctx"] = "0"
    hwaccel.options["current_ctx"] = "1"
    return hwaccel


def _create_blocking_cuda_stream(device: torch.device) -> tuple[int, torch.cuda.ExternalStream]:
    # cuStreamCreate needs a current CUDA context; threads other than the one
    # torch initialized on have none until torch binds them to the device.
    torch.cuda.set_device(device)
    handle = create_stream()
    return handle, torch.cuda.ExternalStream(handle, device=device)


def _empty_batch(frames: int, height: int, width: int, device: torch.device, writer) -> torch.Tensor:
    """A uint8 RGB batch that ``writer`` fills. Its memory comes from the caller's stream, whose
    queued work may still use it, so ``writer`` waits for that work first."""
    batch = torch.empty((frames, 3, height, width), device=device, dtype=torch.uint8)
    writer.wait_stream(current_stream(device))
    return batch


def _empty_batch_on(
    frames: int, height: int, width: int, device: torch.device, stream
) -> torch.Tensor:
    """A uint8 RGB batch owned by ``stream``'s allocator pool; every consumer stream must
    ``record_stream`` it before the caching allocator may hand the block back to ``stream``."""
    with stream_context(stream):
        return torch.empty((frames, 3, height, width), device=device, dtype=torch.uint8)


_PREFETCH_DONE = object()


T = TypeVar("T")


def _shown_frames(
    decoded: Iterator[T], pts_of: Callable[[T], int | None], first_pts: int, frame_stride: int
) -> Iterator[T]:
    """Every ``frame_stride``th frame from ``first_pts`` on. A decoder starts at the keyframe
    before a seek target, and frames before the stream start are the hidden lead-in of an MP4
    cut mid-GOP: the demuxer marks them discard, but VALI and the AMF decoders still return them."""
    index = 0
    for frame in decoded:
        pts = pts_of(frame)
        if pts is not None and pts < first_pts:
            continue
        if index % frame_stride == 0:
            yield frame
        index += 1


def _shown_frames_led_by_the_one_before(
    decoded: Iterator[T], pts_of: Callable[[T], int | None], start_pts: int, first_pts: int
) -> Iterator[T]:
    """The frames from ``first_pts`` on, led by the last one from ``start_pts`` on that comes
    before them: after a seek, deinterlacing reads it as the first shown frame's previous one."""
    before = None
    for frame in _shown_frames(decoded, pts_of, start_pts, 1):
        pts = pts_of(frame)
        if pts is not None and pts < first_pts:
            before = frame
            continue
        if before is not None:
            yield before
            before = None
        yield frame


def _first_shown_pts(seek_ts: float | None, start_pts: int, time_base: Fraction) -> int:
    """The pts ``frames(seek_ts)`` starts at: ``seek_ts`` seconds past the stream start."""
    if seek_ts is None:
        return start_pts
    return start_pts + max(0, round(seek_ts / time_base))


def _position_in_file(pts: int | None, start_pts: int, time_base: Fraction) -> str:
    """`` near HH:MM:SS`` for a decode error, so users can check or cut that part; "" when unknown."""
    if pts is None:
        return ""
    return f" near {format_timestamp(float((pts - start_pts) * time_base), milliseconds=False)}"


def _vali_seek_seconds(seek_ts: float, start_pts: int, time_base: Fraction) -> float:
    """The seconds to hand VALI so it starts decoding at or before the target. VALI seeks the file
    to those seconds plus the stream start, then skips frames whose pts is below those seconds
    alone. A stream starting late (start > 0) gets the seconds past its start: the file seek lands
    on the target and the skip stops before it. A stream starting early gets absolute seconds: the
    file seek lands earlier and the skip stops on the target. The caller drops what comes before
    the target. VALI rounds to whole microseconds, so floor to one: rounding up past a frame on a
    finer time base skipped it (issue #709)."""
    return math.floor((seek_ts + float(min(start_pts, 0) * time_base)) * 1_000_000) / 1_000_000


def _device_plane(ptr: int, rows: int, columns: int, pitch: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """A view of a decoder-owned device plane: ``rows`` x ``columns`` samples, rows ``pitch`` bytes apart."""
    item = torch.empty((), dtype=dtype).element_size()
    plane = type("DevicePlane", (), {})()
    plane.__cuda_array_interface__ = {
        "data": (ptr, False),
        "shape": (rows, columns),
        "strides": (pitch, item),
        "typestr": "<u2" if item == 2 else "|u1",
        "version": 3,
    }
    return torch.as_tensor(plane, device=device)


def _write_planes(slot: torch.Tensor, height: int, y: torch.Tensor, uv: torch.Tensor) -> None:
    slot[:height].copy_(y)
    slot[height:].copy_(uv)


def _pts_after_last_frame(last: int, before: int | None, frame_interval: int) -> int:
    """FFmpeg's next pts after the last frame: one more step of the last interval; after a lone
    frame, one ``frame_interval``."""
    return last + (frame_interval if before is None else last - before)


def _coded_frame_interval(metadata: VideoMetadata) -> int:
    """One frame of the file, in its own time base."""
    coded_fps = metadata.video_fps_exact / 2 if metadata.field_rate else metadata.video_fps_exact
    return round(1 / (coded_fps * metadata.coded_time_base))


def _deinterlaced_batches(
    written_pts: Iterator[int],
    first_pts: int,
    deinterlacer: Deinterlacer,
    converter: YuvToRgbConverter,
    batch_size: int,
    frame_stride: int,
    metadata: VideoMetadata,
    device: torch.device,
    stream,
    new_batch,
) -> Iterator[tuple[torch.Tensor, list[int]]]:
    """RGB batches of the deinterlaced frames from ``first_pts`` on. ``written_pts`` writes every
    decoded frame into ``deinterlacer.slot()`` on ``stream`` and then yields its pts; frames before
    ``first_pts`` (from a seek's keyframe on) only fill the ring, so the first shown frame is
    filtered as in a pass from the start. Every ``frame_stride``th shown frame is rebuilt and
    converted, one frame behind the decoder. At field rate each field is a frame of its own, at
    FFmpeg's ``send_field`` pts in half the time base: ``2 * pts``, then the sum of the frame's and
    the next frame's pts, so the last field ends where the source does."""
    height, width = deinterlacer.height, deinterlacer.width
    field_rate = metadata.field_rate
    output_index = 0

    def rebuilt(pts: int, next_pts: int) -> Iterator[int]:
        nonlocal output_index
        for field, field_pts in enumerate((2 * pts, pts + next_pts) if field_rate else (pts,)):
            if output_index % frame_stride == 0:
                with stream_context(stream):
                    deinterlacer.rebuild(field)
                yield field_pts
            output_index += 1

    def shown_pts() -> Iterator[int]:
        before = previous = None
        for pts in written_pts:
            with stream_context(stream):
                ready = deinterlacer.push()
            if ready and previous >= first_pts:
                yield from rebuilt(previous, pts)
            before, previous = previous, pts
        if deinterlacer.finish() and previous >= first_pts:
            yield from rebuilt(previous, _pts_after_last_frame(previous, before, _coded_frame_interval(metadata)))

    shown = shown_pts()
    output = deinterlacer.output
    y, uv = output[:height], output[height:].view(height // 2, width // 2, 2)
    while True:
        batch = new_batch(batch_size, height, width, device, stream)
        pts: list[int] = []
        for frame_pts in itertools.islice(shown, batch_size):
            with stream_context(stream):
                converter.convert_into(y, uv, batch[len(pts)])
            pts.append(frame_pts)
        if not pts:
            return
        stream.synchronize()
        yield batch[: len(pts)], pts


class BatchPrefetcher:
    """Runs a batch generator on its own thread so decoding overlaps the consumer.

    Batches are fully synchronized before hand-off (every decode path waits for its conversion
    on the host). A device batch is recorded on the consumer's current stream, so its block is
    not reused for a later batch while work the consumer queued may still read it (issue #252).
    """

    def __init__(self, batches: Iterator[tuple[torch.Tensor, list[int]]], device: torch.device):
        self._batches = batches
        self._device = device
        self._queue: Queue = Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._produce, name="DecodePrefetch", daemon=True)
        self._thread.start()

    def _produce(self) -> None:
        try:
            set_device(self._device)
            for item in self._batches:
                if not self._put(item):
                    return
            self._put(_PREFETCH_DONE)
        except BaseException as exc:
            self._put(exc)
        finally:
            self._batches.close()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except Full:
                continue
        return False

    def __iter__(self) -> Iterator[tuple[torch.Tensor, list[int]]]:
        while True:
            item = self._queue.get()
            if item is _PREFETCH_DONE:
                return
            if isinstance(item, BaseException):
                raise item
            batch, pts = item
            if self._device.type != "cpu":
                batch.record_stream(current_stream(self._device))
            yield batch, pts

    def close(self) -> None:
        self._stop.set()
        self._thread.join()


_VALI_OPTIONS = {
    # VALI aborts open/reads after 3 s by default; a spun-down HDD needs longer to wake.
    "timeout": "60000",
    # cuvid keeps 3 spare surfaces but holds up to 4 frames for display; an H.264
    # SPS without a reorder limit then lets a later frame overwrite a waiting one.
    "extra_hw_frames": "1",
    # cuvid sizes its surfaces from the first SPS and keeps them when a later SPS of the same size
    # (joined recordings) needs a deeper DPB; every few frames then show a later one (#857). 20 is
    # the largest H.264/HEVC DPB (16) plus the 4 frames cuvid holds for display.
    "surfaces": "20",
}


class _ValiFrameSource:
    """NVDEC decoding through python_vali, converted by the shared CUDA kernel.

    Construction is the whole VALI viability check: it opens the decoder and
    decodes the first frame, so any container/codec VALI cannot handle raises
    here, before the caller commits to this backend. Corrupt packets after that
    are skipped inside the VALI fork (up to its internal consecutive-packet
    tolerance) and surface only as recovery messages; exceeding the tolerance
    raises VideoDecodeError like the PyAV path.
    """

    def __init__(
        self,
        file: str,
        batch_size: int,
        device: torch.device,
        metadata: VideoMetadata,
        frame_stride: int,
        field_order: FieldOrder | None,
    ):
        import python_vali as vali

        if not hasattr(vali.PyDecoder, "DecodeSingleSurfaceAsyncDetailed"):
            raise VideoDecodeError(
                "python_vali build lacks DecodeSingleSurfaceAsyncDetailed; "
                "the corruption-tolerant fork is required"
            )
        self._vali = vali
        self.file = file
        self.batch_size = batch_size
        self.device = device
        self.metadata = metadata
        self.frame_stride = frame_stride
        self.field_order = field_order
        self.start_pts = metadata.coded_start_pts
        self._last_pts: int | None = None
        self.decoder = None
        self.surface = None
        self._raw_stream, self.stream = _create_blocking_cuda_stream(device)
        try:
            self.decoder = vali.PyDecoder(
                file,
                _VALI_OPTIONS,
                gpu_id=device.index or 0,
                stream=self.stream.cuda_stream,
            )
            if not self.decoder.IsAccelerated:
                raise VideoDecodeError(f"VALI decoder for {file} is not hardware accelerated")
            fmt = self.decoder.Format
            if fmt == vali.PixelFormat.NV12:
                self.is_10bit = False
            elif fmt == vali.PixelFormat.P10:
                self.is_10bit = True
            else:
                raise VideoDecodeError(
                    f"VALI surface format {fmt.name} of {file} has no CUDA conversion"
                )
            self.width = self.decoder.Width
            self.height = self.decoder.Height
            self.surface = vali.Surface.Make(
                format=fmt, width=self.width, height=self.height, gpu_id=device.index or 0
            )
            plane = self.surface.Planes[0]
            self._pitch = plane.Pitch
            self._y_ptr = plane.GpuMem
            self._uv_ptr = plane.GpuMem + plane.Pitch * self.height
            self._pkt_data = vali.PacketData()
            self._first_pts = self._decode_next(None)
        except BaseException:
            self.close()
            raise

    def _decode_next(self, seek_ctx) -> int | None:
        success, details = self.decoder.DecodeSingleSurfaceAsyncDetailed(
            self.surface, self._pkt_data, seek_ctx
        )
        if seek_ctx is not None:
            self._last_pts = None
        if success:
            if details.message:
                log.warning("Recovered video corruption in %s: %s", self.file, details.message)
            self._last_pts = self._pkt_data.pts
            return self._last_pts
        if details.info == self._vali.TaskExecInfo.END_OF_STREAM:
            return None
        position = _position_in_file(self._last_pts, self.start_pts, self.metadata.coded_time_base)
        raise VideoDecodeError(
            f"Failed to decode {self.file}{position} ({details.info.name}): "
            f"{details.message or details.info.name}"
        )

    def frames(self, seek_ts: float | None) -> Iterator[tuple[torch.Tensor, list[int]]]:
        converter = YuvToRgbConverter(
            self.height,
            self.width,
            self.metadata.color_space,
            self.metadata.color_range == AvColorRange.JPEG,
            self.is_10bit,
            self.device,
        )
        if self.field_order is not None:
            yield from self._deinterlaced_frames(seek_ts, converter)
            return
        shown = self._shown_pts(seek_ts, self.frame_stride)
        exhausted = False
        while not exhausted:
            batch = _empty_batch(self.batch_size, self.height, self.width, self.device, self.stream)
            pts: list[int] = []
            while len(pts) < self.batch_size:
                frame_pts = next(shown, None)
                if frame_pts is None:
                    exhausted = True
                    break
                converter.convert_surface_into(
                    self._y_ptr,
                    self._uv_ptr,
                    self._pitch,
                    batch[len(pts)],
                    self.stream.cuda_stream,
                )
                pts.append(frame_pts)
            if pts:
                self.stream.synchronize()
                yield batch[: len(pts)], pts

    def _deinterlaced_frames(self, seek_ts: float | None, converter: YuvToRgbConverter):
        with stream_context(self.stream):
            deinterlacer = Deinterlacer(self.height, self.width, self.is_10bit, self.field_order, self.device)
        dtype = torch.uint16 if self.is_10bit else torch.uint8
        y = _device_plane(self._y_ptr, self.height, self.width, self._pitch, dtype, self.device)
        uv = _device_plane(self._uv_ptr, self.height // 2, self.width, self._pitch, dtype, self.device)

        # VALI starts at the seek target itself, so the frame before it needs a seek one frame earlier.
        frame_seconds = float(_coded_frame_interval(self.metadata) * self.metadata.coded_time_base)
        lead_seek_ts = None if seek_ts is None else max(0.0, seek_ts - frame_seconds)

        def written_pts() -> Iterator[int]:
            for frame_pts in _shown_frames(self._decoded_pts_from(lead_seek_ts), lambda pts: pts, self.start_pts, 1):
                with stream_context(self.stream):
                    _write_planes(deinterlacer.slot(), self.height, y, uv)
                yield frame_pts

        first_pts = _first_shown_pts(seek_ts, self.start_pts, self.metadata.coded_time_base)
        yield from _deinterlaced_batches(
            written_pts(), first_pts, deinterlacer, converter, self.batch_size, self.frame_stride,
            self.metadata, self.device, self.stream, _empty_batch,
        )

    def _shown_pts(self, seek_ts: float | None, frame_stride: int) -> Iterator[int]:
        """The pts of each shown frame while that frame is in ``self.surface``."""
        return _shown_frames(
            self._decoded_pts_from(seek_ts),
            lambda pts: pts,
            _first_shown_pts(seek_ts, self.metadata.coded_start_pts, self.metadata.coded_time_base),
            frame_stride,
        )

    def _decoded_pts_from(self, seek_ts: float | None) -> Iterator[int]:
        """The pts of each frame decoded from the keyframe before ``seek_ts`` on, while that frame
        is in ``self.surface``."""
        # VALI seeks in absolute stream seconds while the reader contract is
        # seconds past the stream start, so shift by the start offset. VALI's
        # own StartTime is unreliable (wrong scale), use the probed metadata.
        seek_ctx = None
        # Nothing is decoded past the first frame yet, so the start needs no seek.
        # VALI's own seek to 0 jumps to the next keyframe when the first one lies
        # before the stream start (an MP4 cut mid-GOP).
        if seek_ts == 0 and self._first_pts is not None:
            seek_ts = None
        if seek_ts is not None:
            start_pts, time_base = self.metadata.coded_start_pts, self.metadata.coded_time_base
            with av.open(self.file, metadata_errors="replace") as container:
                seek_pts = keyframe_seek_pts(
                    container, container.streams.video[0], _first_shown_pts(seek_ts, start_pts, time_base)
                )
            seek_ctx = self._vali.SeekContext(
                seek_ts=_vali_seek_seconds(float((seek_pts - start_pts) * time_base), start_pts, time_base)
            )
        return self._decoded_pts(seek_ctx)

    def _decoded_pts(self, seek_ctx) -> Iterator[int]:
        """The pts of each decoded frame, while that frame is in ``self.surface``."""
        if seek_ctx is None:
            if self._first_pts is None:
                return
            first_pts, self._first_pts = self._first_pts, None
            yield first_pts
        else:
            self._first_pts = None
        while (frame_pts := self._decode_next(seek_ctx)) is not None:
            seek_ctx = None
            yield frame_pts

    def close(self) -> None:
        self.decoder = None
        self.surface = None
        if self._raw_stream is None:
            return
        raw_stream, self._raw_stream = self._raw_stream, None
        destroy_stream(raw_stream)


class _PyAvFrameSource:
    """FFmpeg decoding through PyAV, converted by the shared GPU kernel: NVDEC through the CUDA
    hwaccel on NVIDIA, the AMF decoders on AMD, software decoding uploaded to the GPU otherwise
    or with ``software_only``."""

    def __init__(
        self,
        file: str,
        batch_size: int,
        device: torch.device,
        metadata: VideoMetadata,
        frame_stride: int,
        vendor: AcceleratorVendor,
        software_only: bool,
        field_order: FieldOrder | None,
    ):
        self.file = file
        self.batch_size = batch_size
        self.device = device
        self.metadata = metadata
        self.frame_stride = frame_stride
        self.vendor = vendor
        self._software_only = software_only
        self.field_order = field_order
        self._decoder_ctx = None
        self._raw_stream: int | None = None
        try:
            if not software_only and vendor is AcceleratorVendor.NVIDIA:
                self.container = av.open(file, hwaccel=_cuda_hwaccel(device), metadata_errors="replace")
            else:
                self.container = av.open(file, metadata_errors="replace")
            self.video_stream = self.container.streams.video[0]
        except av.FFmpegError as e:
            raise VideoDecodeError(f"Failed to open {file}: {e}") from e

        ctx = self.video_stream.codec_context
        if software_only:
            ctx.thread_type = "AUTO"
        elif vendor is AcceleratorVendor.AMD:
            self._setup_amf_decoder(ctx)
        elif not ctx.is_hwaccel:
            if vendor is AcceleratorVendor.NVIDIA:
                self._setup_nvdec_decoder(ctx)
            else:
                # Definite software decode: let FFmpeg pick frame/slice threading.
                # CUDA contexts must keep their default threading configuration.
                ctx.thread_type = "AUTO"
        self.width = ctx.width
        self.height = ctx.height
        self._full_range = (
            ctx.color_range == int(AvColorRange.JPEG)
            or metadata.color_range == AvColorRange.JPEG
        )

    @property
    def start_pts(self) -> int:
        return resolve_video_start_pts(
            self.video_stream.start_time,
            self.metadata.coded_start_pts,
        )

    def _setup_amf_decoder(self, source_ctx) -> None:
        decoder_name = {
            "h264": "h264_amf",
            "hevc": "hevc_amf",
            "av1": "av1_amf",
        }.get(str(self.metadata.codec_name).lower())
        if decoder_name is None:
            source_ctx.thread_type = "AUTO"
            log.info("AMF has no %s decoder; decoding %s on the CPU", self.metadata.codec_name, self.file)
            return
        try:
            # Without an FFmpeg hwaccel the AMF decoder downloads each surface in
            # its own format. With one, FFmpeg 8.1 downloads 10-bit HEVC as NV12
            # and fails with EINVAL.
            decoder = av.CodecContext.create(decoder_name, "r")
            decoder.extradata = source_ctx.extradata
            decoder.width = source_ctx.width
            decoder.height = source_ctx.height
            # PyAV 18 rejects assigning time_base on a decoder ("Cannot access
            # 'time_base' as a decoder"); decoders take timing from packets.
            # PyAV returns None for unset SAR/framerate rationals (0/0, 0/1),
            # and its setter then crashes on None.numerator. Assigning None
            # would crash, so fall back to square pixels (1:1) for streams
            # without a declared sample aspect ratio.
            if source_ctx.framerate is not None:
                decoder.framerate = source_ctx.framerate
            if source_ctx.sample_aspect_ratio is not None:
                decoder.sample_aspect_ratio = source_ctx.sample_aspect_ratio
            else:
                decoder.sample_aspect_ratio = Fraction(1, 1)
            decoder.open(strict=False)
            self._decoder_ctx = decoder
            log.info("Using AMF hardware decoder %s for %s", decoder_name, self.file)
        except (ValueError, av.FFmpegError, RuntimeError) as exc:
            source_ctx.thread_type = "AUTO"
            log.warning(
                "AMF cannot decode %s (codec %s): %s; using FFmpeg software "
                "decoding and uploading frames to ROCm",
                self.file,
                self.metadata.codec_name,
                exc,
            )

    def _setup_nvdec_decoder(self, source_ctx) -> None:
        decoder_name = _NVDEC_DECODER_OVERRIDES.get(str(self.metadata.codec_name).lower())
        if decoder_name is None:
            source_ctx.thread_type = "AUTO"
            return
        min_width, min_height = _NVDEC_MIN_CODED_SIZE[decoder_name]
        if source_ctx.width < min_width or source_ctx.height < min_height:
            source_ctx.thread_type = "AUTO"
            log.info(
                "Skipping NVDEC decoder %s for %s: %dx%d is below its %dx%d minimum",
                decoder_name,
                self.file,
                source_ctx.width,
                source_ctx.height,
                min_width,
                min_height,
            )
            return
        try:
            decoder = av.CodecContext.create(
                decoder_name,
                "r",
                hwaccel=_cuda_hwaccel(self.device),
            )
            decoder.extradata = source_ctx.extradata
            decoder.width = source_ctx.width
            decoder.height = source_ctx.height
            if source_ctx.pix_fmt is not None:
                decoder.pix_fmt = source_ctx.pix_fmt
            decoder.profile = source_ctx.profile
            decoder.open(strict=False)
            self._decoder_ctx = decoder
            log.info("Using NVDEC decoder %s for %s", decoder_name, self.file)
        except (ValueError, av.FFmpegError, RuntimeError) as exc:
            source_ctx.thread_type = "AUTO"
            log.warning(
                "NVDEC decoder %s unavailable for %s (codec %s): %s; using FFmpeg "
                "software decoding and uploading frames to CUDA",
                decoder_name,
                self.file,
                self.metadata.codec_name,
                exc,
            )

    def close(self, error_in_flight: bool) -> None:
        idle_decoder_threads(self.video_stream.codec_context)
        self.container.close()
        self._decoder_ctx = None
        if self._raw_stream is None:
            return
        try:
            destroy_stream(self._raw_stream)
        except RuntimeError:
            if not error_in_flight:
                raise
            log.warning("Could not destroy the decode stream while handling another error", exc_info=True)

    def _decode_packet(self, packet, consecutive_errors: int) -> tuple[list, int]:
        try:
            frames = (
                self._decoder_ctx.decode(packet)
                if self._decoder_ctx is not None
                else packet.decode()
            )
        except av.error.InvalidDataError as e:
            consecutive_errors += 1
            if consecutive_errors > CORRUPT_PACKET_TOLERANCE:
                pts = packet.pts if packet.pts is not None else packet.dts
                position = _position_in_file(pts, self.start_pts, self.video_stream.time_base)
                raise VideoDecodeError(
                    f"Failed to decode {self.file}{position}: too many consecutive corrupt packets "
                    f"({consecutive_errors}): {e}"
                ) from e
            log.warning("Recovered video corruption in %s: %s", self.file, e)
            return [], consecutive_errors
        except av.FFmpegError as e:
            raise VideoDecodeError(f"Failed to decode {self.file}: {e}") from e
        if frames:
            consecutive_errors = 0
        return frames, consecutive_errors

    def _decoded_frames(self, seek_ts: float | None):
        if seek_ts is not None:
            target_pts = _first_shown_pts(seek_ts, self.start_pts, self.video_stream.time_base)
            self.container.seek(
                keyframe_seek_pts(self.container, self.video_stream, target_pts),
                stream=self.video_stream,
                backward=True,
            )
            if self._decoder_ctx is not None:
                self._decoder_ctx.flush_buffers()

        consecutive_errors = 0
        for packet in demux_video(self.container, self.video_stream):
            frames, consecutive_errors = self._decode_packet(packet, consecutive_errors)
            for frame in frames:
                # VC-1 NVDEC returns an empty frame for a stream starting on a P frame.
                if not frame.planes:
                    continue
                yield frame

    def _read_group(self, decoded) -> list:
        group = []
        while len(group) < self.batch_size:
            frame = next(decoded, None)
            if frame is None:
                break
            group.append(frame)
        return group

    def frames(self, seek_ts: float | None) -> Iterator[tuple[torch.Tensor, list[int]]]:
        if self.field_order is not None:
            yield from self._deinterlaced_frames(seek_ts)
            return
        # The first decoded frame's format is the final backend decision: a codec
        # can advertise a CUDA config and still fall back to software when
        # hardware initialization rejects a profile or pixel format. Dispatch
        # once here so neither per-frame loop carries a backend branch.
        decoded = _shown_frames(
            self._decoded_frames(seek_ts),
            lambda frame: frame.pts,
            _first_shown_pts(seek_ts, self.start_pts, self.video_stream.time_base),
            self.frame_stride,
        )
        group = self._read_group(decoded)
        if not group:
            return
        if self._is_hardware_frame(group[0]):
            backend = self._frames_hardware(decoded, group)
        else:
            backend = self._frames_software(decoded, group)

        # The backend generator now owns the first group. Drop this outer
        # reference before yielding: retaining four 4K P010 NVDEC surfaces here
        # for the reader's lifetime costs about 96 MiB of avoidable VRAM.
        del group
        yield from backend

    def _is_hardware_frame(self, frame) -> bool:
        if self.vendor is AcceleratorVendor.NVIDIA and frame.format.name == "cuda":
            return True
        if self.vendor is AcceleratorVendor.NVIDIA and not self._software_only:
            log.warning(
                "CUDA/NVDEC cannot decode %s (codec %s, %s); using FFmpeg "
                "software decoding and uploading frames to CUDA",
                self.file,
                self.metadata.codec_name,
                frame.format.name,
            )
        return False

    def _deinterlaced_frames(self, seek_ts: float | None) -> Iterator[tuple[torch.Tensor, list[int]]]:
        first_pts = _first_shown_pts(seek_ts, self.start_pts, self.video_stream.time_base)
        decoded = _shown_frames_led_by_the_one_before(
            self._decoded_frames(seek_ts), lambda frame: frame.pts, self.start_pts, first_pts
        )
        first = next(decoded, None)
        if first is None:
            return
        decoded = itertools.chain([first], decoded)
        height, width = self.height, self.width
        if self._is_hardware_frame(first):
            ten_bit = self.metadata.is_10bit
            dtype = torch.uint16 if ten_bit else torch.uint8
            if self._raw_stream is None:
                self._raw_stream, self.stream = _create_blocking_cuda_stream(self.device)
            stream = self.stream
            # A released NVDEC frame goes back to FFmpeg's pool for a later frame, so each one
            # is held until the copy out of it has run.
            copying: deque = deque()

            def planes(frame):
                y_plane, uv_plane = frame.planes
                return (
                    _device_plane(y_plane.buffer_ptr, height, width, y_plane.line_size, dtype, self.device),
                    _device_plane(uv_plane.buffer_ptr, height // 2, width, uv_plane.line_size, dtype, self.device),
                )

            def hold_until_copied(frame) -> None:
                copied = new_event(self.device)
                copied.record(stream)
                copying.append((frame, copied))
                while copying and copying[0][1].query():
                    copying.popleft()
        else:
            ten_bit, target_format = self._software_layout(first)
            dtype = torch.uint16 if ten_bit else torch.uint8
            stream = new_stream(self.device)
            reformatter = VideoReformatter()

            def planes(frame):
                return self._normalized_planes(reformatter, frame, target_format, dtype)

            def hold_until_copied(_frame) -> None:
                """The upload of a CPU frame finishes before it returns."""

        with stream_context(stream):
            converter = YuvToRgbConverter(
                height, width, self.metadata.color_space, self._full_range, ten_bit, self.device
            )
            deinterlacer = Deinterlacer(height, width, ten_bit, self.field_order, self.device)

        def written_pts() -> Iterator[int]:
            for frame in decoded:
                y, uv = planes(frame)
                with stream_context(stream):
                    _write_planes(deinterlacer.slot(), height, y, uv)
                hold_until_copied(frame)
                yield frame.pts

        new_batch = _empty_batch_on if self.vendor is AcceleratorVendor.AMD else _empty_batch
        yield from _deinterlaced_batches(
            written_pts(), first_pts, deinterlacer, converter, self.batch_size, self.frame_stride,
            self.metadata, self.device, stream, new_batch,
        )

    def _frames_hardware(self, decoded, group: list) -> Iterator[tuple[torch.Tensor, list[int]]]:
        # FFmpeg 8 maps NVDEC output on CUDA stream 0. Conversion runs in a
        # blocking stream in that same context, so legacy-default-stream ordering
        # makes the decoded writes visible before this kernel without a race.
        # Decode one group ahead while conversion runs; keep both groups' frame
        # references alive until conversion is synchronized so their mapped
        # surfaces cannot be recycled underneath queued work.
        converter = YuvToRgbConverter(
            self.height,
            self.width,
            self.metadata.color_space,
            self._full_range,
            self.metadata.is_10bit,
            self.device,
        )
        if self._raw_stream is None:
            self._raw_stream, self.stream = _create_blocking_cuda_stream(self.device)
        while group:
            batch = _empty_batch(len(group), self.height, self.width, self.device, self.stream)
            pts = [frame.pts for frame in group]
            with torch.cuda.stream(self.stream):
                converter.convert_frames_into(group, batch, self.stream.cuda_stream)

            next_group = self._read_group(decoded)
            self.stream.synchronize()
            group = next_group
            yield batch, pts

    def _software_layout(self, frame) -> tuple[bool, str]:
        """Whether CPU frames like ``frame`` upload as 10-bit, and the layout they upload in."""
        depth = max(
            (component.bits for component in frame.format.components if component.bits),
            default=10 if self.metadata.is_10bit else 8,
        )
        if depth > 10:
            log.warning(
                "Reducing %d-bit source %s to 10-bit P010 before CUDA upload", depth, self.file
            )
        return (True, "p010le") if depth > 8 else (False, "nv12")

    def _normalized_planes(
        self, reformatter: VideoReformatter, frame, target_format: str, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``frame`` as CPU luma and interleaved chroma planes in ``target_format``, cropped to
        the frame width. Only layout, subsampling and depth change: the matrix and range stay."""
        color_range = AvColorRange.JPEG if self._full_range else AvColorRange.MPEG
        try:
            normalized = reformatter.reformat(
                frame,
                width=self.width,
                height=self.height,
                format=target_format,
                src_colorspace=self.metadata.color_space,
                dst_colorspace=self.metadata.color_space,
                src_color_range=color_range,
                dst_color_range=color_range,
            )
        except av.FFmpegError as e:
            raise VideoDecodeError(f"Failed to decode {self.file}: {e}") from e
        bytes_per_sample = torch.empty((), dtype=dtype).element_size()
        y_plane, uv_plane = normalized.planes
        y = torch.frombuffer(y_plane, dtype=dtype).reshape(
            self.height, y_plane.line_size // bytes_per_sample
        )[:, : self.width]
        uv = torch.frombuffer(uv_plane, dtype=dtype).reshape(
            self.height // 2, uv_plane.line_size // bytes_per_sample
        )[:, : self.width]
        return y, uv

    def _frames_software(self, decoded, group: list) -> Iterator[tuple[torch.Tensor, list[int]]]:
        # Normalize CPU frames to the two layouts the CUDA conversion kernel
        # accepts (NV12 for <=8-bit sources, P010 above), keeping the resolved
        # matrix/range identical on both reformat sides so swscale changes only
        # layout/subsampling/depth. The one authoritative YUV->RGB conversion
        # stays in the CUDA kernel.
        ten_bit, target_format = self._software_layout(group[0])
        dtype = torch.uint16 if ten_bit else torch.uint8

        stream = new_stream(self.device)
        with stream_context(stream):
            converter = YuvToRgbConverter(
                self.height,
                self.width,
                self.metadata.color_space,
                self._full_range,
                ten_bit,
                self.device,
            )
        reformatter = VideoReformatter()
        H, W = self.height, self.width

        # AMD (issue #252): one device YUV plane per batch frame on a private stream;
        # each batch is allocated from that stream's pool, so the conversion never waits
        # for other threads' work, and the consumer records its own stream on it.
        # NVIDIA: one staging frame on a private stream (H2D+convert ordered so the next
        # overwrite starts only after the prior kernel consumed it); the batch comes from
        # the caller's stream.
        pinned = torch.empty((self.batch_size, H + H // 2, W), dtype=dtype, pin_memory=True)
        if self.vendor is AcceleratorVendor.AMD:
            with stream_context(stream):
                device_yuv = torch.empty(
                    (self.batch_size, H + H // 2, W), dtype=dtype, device=self.device
                )
            staging = None
            new_batch = _empty_batch_on
        else:
            device_yuv = None
            staging = torch.empty((H + H // 2, W), dtype=dtype, device=self.device)
            new_batch = _empty_batch

        while group:
            batch = new_batch(len(group), H, W, self.device, stream)
            pts = [frame.pts for frame in group]
            for i, frame in enumerate(group):
                y, uv = self._normalized_planes(reformatter, frame, target_format, dtype)
                pinned[i, :H].copy_(y)
                pinned[i, H:].copy_(uv)

            with stream_context(stream):
                # Shared copy/convert loop: AMD uses a per-frame plane from the
                # batch device buffer; NVIDIA reuses the single staging frame
                # (H2D + convert ordered on the private stream so the next
                # overwrite starts only after the prior kernel consumed it).
                for i in range(len(group)):
                    plane = staging if staging is not None else device_yuv[i]
                    plane.copy_(pinned[i], non_blocking=True)
                    converter.convert_into(
                        plane[:H],
                        plane[H:].view(H // 2, W // 2, 2),
                        batch[i],
                    )

            next_group = self._read_group(decoded)
            # Sync the private stream before yield so consumers never see in-flight planes.
            stream.synchronize()
            group = next_group
            yield batch, pts


class VideoReader:
    def __init__(
        self,
        file: str,
        batch_size: int,
        device: torch.device,
        metadata: VideoMetadata,
        *,
        frame_stride: int = 1,
        decode_backend: DecodeBackendName = "auto",
        deinterlace: DeinterlaceName,
    ):
        frame_stride = int(frame_stride)
        if frame_stride <= 0:
            raise ValueError("frame_stride must be > 0")
        self.device = device
        self.file = file
        self.batch_size = batch_size
        self.metadata = metadata
        self.frame_stride = frame_stride
        self.decode_backend = decode_backend
        self.field_order = None if deinterlace == "off" else metadata.interlaced_field_order
        self.vendor = vendor_for_device(device)
        self._source: _ValiFrameSource | _PyAvFrameSource | None = None
        self._prefetcher: BatchPrefetcher | None = None

    def __enter__(self):
        current_stream(self.device)
        backend = self.decode_backend
        path = _decode_path(backend, self.metadata.codec_name, self.vendor)
        if self.field_order is not None:
            log.info("Deinterlacing %s (%s)", self.file, self.field_order)
        if path == "vali":
            if self.vendor is AcceleratorVendor.NVIDIA:
                try:
                    self._source = _ValiFrameSource(
                        self.file,
                        self.batch_size,
                        self.device,
                        self.metadata,
                        self.frame_stride,
                        self.field_order,
                    )
                except (ImportError, RuntimeError, ValueError) as exc:
                    if backend == "vali":
                        raise VideoDecodeError(f"VALI cannot decode {self.file}: {exc}") from exc
                    log.warning(
                        "VALI cannot decode %s (codec %s): %s; falling back to PyAV",
                        self.file,
                        self.metadata.codec_name,
                        exc,
                    )
                else:
                    self.width = self._source.width
                    self.height = self._source.height
                    log.info("Using VALI NVDEC decoder for %s", self.file)
                    return self
            else:
                raise VideoDecodeError("The VALI decode backend requires an NVIDIA device")
        self._source = _PyAvFrameSource(
            self.file,
            self.batch_size,
            self.device,
            self.metadata,
            self.frame_stride,
            self.vendor,
            path == "pyav-sw",
            self.field_order,
        )
        self.width = self._source.width
        self.height = self._source.height
        return self

    @property
    def start_pts(self) -> int:
        """In the units of the pts ``frames()`` yields, which count fields with ``field_rate``."""
        return self._source.start_pts * (2 if self.metadata.field_rate else 1)

    def __exit__(self, exc_type, exc_value, traceback):
        if isinstance(self._source, _PyAvFrameSource):
            self._close_prefetcher()
            self._source.close(error_in_flight=exc_type is not None)
        else:
            self._source.close()

    def _close_prefetcher(self) -> None:
        if self._prefetcher is not None:
            prefetcher, self._prefetcher = self._prefetcher, None
            prefetcher.close()

    def frames(
        self,
        seek_ts: float | None = None,
    ) -> Iterator[tuple[torch.Tensor, list[int]]]:
        # With seek_ts, strided selection re-anchors at the first decoded frame
        # after the seek instead of the start of the file: sample phase is only
        # stable relative to the seek target.
        if self.vendor is not AcceleratorVendor.AMD:
            yield from self._source.frames(seek_ts)
            return
        # AMD decodes on the CPU (AMF downloads every surface), so decode on a
        # thread of its own instead of between the consumer's batches.
        self._close_prefetcher()
        prefetcher = BatchPrefetcher(self._source.frames(seek_ts), self.device)
        self._prefetcher = prefetcher
        try:
            yield from prefetcher
        finally:
            prefetcher.close()
