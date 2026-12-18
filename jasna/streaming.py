# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import atexit
import ipaddress
import json
import logging
import math
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.parse import parse_qs, urlparse

from jasna.media.probe import VideoMetadata

log = logging.getLogger(__name__)

_FORWARD_SEEK_THRESHOLD = 5
MAX_SEGMENTS_AHEAD = 3
"""Segments the encoder may run ahead of the player."""
SEGMENT_WAIT_SECONDS = 30.0

_PAGE_HTML = """\
<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Jasna Stream</title>
<script src="https://cdn.jsdelivr.net/npm/hls.js@latest"></script>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:system-ui,-apple-system,sans-serif;background:#0a0a0a;color:#e0e0e0;height:100vh;display:flex;flex-direction:column}
  #picker{display:flex;flex-direction:column;align-items:center;justify-content:center;flex:1;gap:20px}
  #picker h1{font-size:28px;font-weight:300;letter-spacing:2px;color:#fff}
  .irow{display:flex;gap:8px;width:min(600px,90vw)}
  .irow input{flex:1;padding:10px 14px;border-radius:8px;border:1px solid #333;background:#181818;color:#e0e0e0;font-size:14px;outline:none}
  .irow input:focus{border-color:#4a8eff}
  .btn{padding:10px 20px;border-radius:8px;border:none;cursor:pointer;font-size:14px;font-weight:500;transition:opacity .15s}
  .btn:hover{opacity:.85}.btn:disabled{opacity:.4;cursor:default}
  .ba{background:#2563eb;color:#fff}.bd{background:#2a2a2a;color:#ccc}
  #status{font-size:13px;color:#888;min-height:20px}
  #player{display:none;flex-direction:column;flex:1;overflow:hidden}
  #player video{flex:1;width:100%;background:#000;min-height:0;object-fit:contain}
  .tb{display:flex;align-items:center;gap:12px;padding:10px 16px;background:#141414;border-bottom:1px solid #222}
  .tb .name{flex:1;font-size:13px;color:#999;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
</style></head><body>
<div id="picker">
  <h1>JASNA</h1>
  <div class="irow">
    <input id="pi" type="text" placeholder="Video file path..." autocomplete="off"/>
    <button class="btn ba" onclick="browse()">Browse</button>
  </div>
  <div id="status"></div>
</div>
<div id="player">
  <div class="tb">
    <span class="name" id="fname"></span>
    <button class="btn bd" onclick="changeVideo()">Change Video</button>
  </div>
  <video id="v" controls autoplay></video>
</div>
<script>
var hls=null,loaded=false,pi=document.getElementById('pi');
pi.addEventListener('keydown',function(e){if(e.key==='Enter'&&pi.value.trim())loadVideo(pi.value.trim())});
async function browse(){
  try{var r=await fetch('/api/browse',{method:'POST',headers:{'Content-Type':'application/json'}});var d=await r.json();
  if(d.path){pi.value=d.path;loadVideo(d.path)}}
  catch(e){document.getElementById('status').textContent='Browse failed: '+e.message}}
async function loadVideo(p){
  if(!p)return;
  document.getElementById('status').textContent='Preparing stream...';
  try{var r=await fetch('/open',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:p})});
  var d=await r.json();
  if(d.error){document.getElementById('status').textContent=d.error;return}
  document.getElementById('fname').textContent=p.split(/[\\/]/).pop();
  showPlayer()}
  catch(e){document.getElementById('status').textContent='Error: '+e.message}}
function showPlayer(){
  loaded=true;
  document.getElementById('picker').style.display='none';
  document.getElementById('player').style.display='flex';
  document.getElementById('status').textContent='';
  startHls()}
function startHls(){
  var v=document.getElementById('v');
  if(hls){hls.destroy();hls=null}
  if(Hls.isSupported()){hls=new Hls({maxBufferLength:10,maxMaxBufferLength:30,fragLoadPolicy:{default:{maxTimeToFirstByteMs:__FIRST_BYTE_MS__,maxLoadTimeMs:120000,timeoutRetry:{maxNumRetry:4,retryDelayMs:0,maxRetryDelayMs:0},errorRetry:{maxNumRetry:6,retryDelayMs:1000,maxRetryDelayMs:8000}}}});hls.loadSource('/stream.m3u8');hls.attachMedia(v)}
  else if(v.canPlayType('application/vnd.apple.mpegurl')){v.src='/stream.m3u8'}}
async function changeVideo(){
  await fetch('/open',{method:'DELETE'});
  if(hls){hls.destroy();hls=null}
  document.getElementById('v').removeAttribute('src');
  document.getElementById('player').style.display='none';
  document.getElementById('picker').style.display='flex';
  loaded=false}
</script></body></html>
""".replace("__FIRST_BYTE_MS__", str(int((SEGMENT_WAIT_SECONDS + 5) * 1000)))


def reachable_from_other_devices(host: str) -> bool:
    return not ipaddress.ip_address(host).is_loopback


def names_this_server(host_header: str | None, server_names: frozenset[str]) -> bool:
    """Whether a request's ``Host`` names this server: one of ``server_names``, or an IP address
    (LAN players). A web page that points its own domain at this PC (DNS rebinding) sends that
    domain, so it cannot use the player's commands. Clients without a ``Host`` are let in."""
    if host_header is None:
        return True
    name = urlparse(f"//{host_header}").hostname
    if name is None:
        return False
    if name in server_names:
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class SegmentTimeline:
    """Segments as the encoder cuts them: one GOP of whole frames each, so at 29.97 fps a 4 s
    segment lasts 4.004 s. The playlist, seeks and the encoder all place segments with it."""

    fps: Fraction
    frames_per_segment: int
    frame_count: int

    @classmethod
    def for_video(cls, metadata: VideoMetadata, segment_duration: float) -> SegmentTimeline:
        fps = metadata.video_fps_exact
        # A GOP never shorter than -hls_time makes the muxer cut every segment at exactly one GOP.
        frames_per_segment = math.ceil(fps * Fraction(str(segment_duration)))
        # nb_frames also counts the hidden lead-in of an MP4 cut mid-GOP, which the decoder drops.
        shown_frames = min(metadata.num_frames, round(Fraction(str(metadata.duration)) * fps))
        return cls(fps, frames_per_segment, max(1, shown_frames))

    @property
    def segment_count(self) -> int:
        return max(1, math.ceil(self.frame_count / self.frames_per_segment))

    def start_time(self, segment: int) -> float:
        return float(segment * self.frames_per_segment / self.fps)

    def duration(self, segment: int) -> float:
        frames = min(self.frames_per_segment, self.frame_count - segment * self.frames_per_segment)
        return float(frames / self.fps)

    def segment_at(self, seconds: float) -> int:
        return math.floor(Fraction(str(seconds)) * self.fps / self.frames_per_segment)


def clear_segments(directory: Path) -> None:
    """Delete the HLS segments and playlists in ``directory``."""
    for pattern in ("*.ts", "*.m3u8"):
        for path in directory.glob(pattern):
            path.unlink(missing_ok=True)


def _generate_vod_playlist(timeline: SegmentTimeline, start_segment: int = 0) -> tuple[str, int]:
    segment_count = timeline.segment_count
    first = max(0, min(start_segment, segment_count - 1))
    # HLS checks each EXTINF rounded to the nearest second against the target, so 4.004 s keeps 4.
    target_duration = math.floor(timeline.frames_per_segment / timeline.fps + Fraction(1, 2))
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:3",
        f"#EXT-X-TARGETDURATION:{target_duration}",
        "#EXT-X-PLAYLIST-TYPE:VOD",
        f"#EXT-X-MEDIA-SEQUENCE:{first}",
    ]
    for i in range(first, segment_count):
        lines.append(f"#EXTINF:{timeline.duration(i):.3f},")
        lines.append(f"seg_{i:05d}.ts")
    lines.append("#EXT-X-ENDLIST")
    lines.append("")
    return "\n".join(lines), segment_count


class _StreamRequestHandler(SimpleHTTPRequestHandler):

    def __init__(self, *args, server_state: HlsStreamingServer, **kwargs):
        self._state = server_state
        super().__init__(*args, **kwargs)

    def _refuse_foreign_host(self) -> bool:
        if names_this_server(self.headers.get("Host"), self._state.server_names):
            return False
        self.send_error(403)
        return True

    def do_GET(self):
        if self._refuse_foreign_host():
            return
        try:
            self._handle_get()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    def do_POST(self):
        if self._refuse_foreign_host():
            return
        try:
            self._handle_post()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass

    def do_DELETE(self):
        if self._refuse_foreign_host():
            return
        if self.path.split("?")[0] != "/open":
            self.send_error(404)
            return
        self._state.stop_current()
        self._send_json({"status": "stopped"})

    def _handle_get(self):
        path = self.path.split("?")[0]

        if path == "/":
            data = _PAGE_HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/status":
            streaming = self._state.is_loaded
            resp: dict = {"streaming": streaming}
            if streaming and self._state.current_video_path is not None:
                resp["path"] = str(self._state.current_video_path)
            self._send_json(resp)
            return

        if path == "/stream.m3u8":
            if not self._state.is_loaded:
                self.send_error(404)
                return
            start_seconds = self._parse_query_float("start")
            if start_seconds > 0:
                start_seg = self._state.timeline.segment_at(start_seconds)
                playlist = self._state.playlist_text_from(start_seg)
            else:
                playlist = self._state.playlist_text
            data = playlist.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.apple.mpegurl")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)
            return

        if path.startswith("/seg_") and path.endswith(".ts"):
            if not self._state.is_loaded:
                self.send_error(404)
                return
            epoch = parse_qs(urlparse(self.path).query).get("epoch", [None])[0]
            if epoch is not None and epoch != str(self._state.playback_epoch):
                self.send_error(404)
                return
            seg_name = path.lstrip("/")
            seg_path = self._state.segments_dir / seg_name
            seg_num = self._parse_segment_number(seg_name)
            if self._state.segment_is_ready(seg_path):
                self._state.notify_segment_requested(seg_num)
                self._serve_file(seg_path)
                return

            if seg_num is None or seg_num >= self._state.segment_count:
                self.send_error(404)
                return

            generation = self._state.pass_generation
            seeking = self._state.needs_seek(seg_num)
            if seeking and (epoch is None or not self._state.request_seek(seg_num, expected_epoch=int(epoch))):
                self.send_error(404)
                return
            self._state.notify_segment_requested(seg_num)

            deadline = time.monotonic() + SEGMENT_WAIT_SECONDS
            while time.monotonic() < deadline:
                if not self._state.is_loaded:
                    self.send_error(404)
                    return
                # Read before the readiness check: a pass lists its last segment before it finishes,
                # so a pass that ends in between still gets its segment served.
                may_wait = self._state.can_wait_for_segment(seg_num, generation, seeking)
                if self._state.segment_is_ready(seg_path):
                    sz = seg_path.stat().st_size
                    log.debug("[stream-server] serving %s (%d bytes, waited %.1fs)",
                              seg_name, sz, SEGMENT_WAIT_SECONDS - (deadline - time.monotonic()))
                    self._serve_file(seg_path)
                    return
                if not may_wait:
                    self.send_error(404)
                    return
                time.sleep(0.2)

            log.warning("[stream-server] timeout waiting for %s (exists=%s)",
                        seg_name, seg_path.exists())
            self.send_error(404)
            return

        self.send_error(404)

    def _handle_post(self):
        path = self.path.split("?")[0]

        # Other websites in the browser can only send a JSON request after a CORS check this server never passes.
        if path in ("/api/browse", "/open") and self.headers.get_content_type() != "application/json":
            self._send_json({"error": "Content-Type must be application/json"}, status=415)
            return

        if path == "/api/browse":
            selected = self._open_file_dialog()
            self._send_json({"path": selected})
            return

        if path == "/open":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length > 0 else {}
            video_path = str(body.get("path", "")).strip()
            if not video_path or not Path(video_path).is_file():
                self._send_json({"error": "File not found"}, status=400)
                return
            try:
                start = float(body.get("start", 0))
            except (TypeError, ValueError):
                self._send_json({"error": "Invalid start time"}, status=400)
                return
            if not math.isfinite(start):
                self._send_json({"error": "Invalid start time"}, status=400)
                return
            same_video = (
                self._state.is_loaded
                and self._state.current_video_path == Path(video_path)
            )
            if same_video:
                if start > 0:
                    target_seg = self._state.timeline.segment_at(start)
                    self._state.request_seek(target_seg, new_playback=True)
                self._send_json({"status": "ready"})
            else:
                self._state.select_video(Path(video_path), start)
                if self._state.wait_until_first_segment(timeout=30.0):
                    self._send_json({"status": "ready"})
                else:
                    self._send_json({"error": "Timed out waiting for stream to be ready"}, status=500)
            return

        self.send_error(404)

    def _send_json(self, obj: dict, status: int = 200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def _open_file_dialog() -> str | None:
        try:
            import tkinter as tk

            from jasna.gui.file_dialogs import ask_open_file

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = ask_open_file(
                parent=root,
                title="Select Video",
                filetypes=[
                    ("Video files", "*.mp4 *.mkv *.avi *.mov *.wmv *.webm *.flv *.ts"),
                    ("All files", "*.*"),
                ],
            )
            root.destroy()
            return path if path else None
        except Exception:
            log.warning("File open dialog failed", exc_info=True)
            return None

    def _serve_file(self, path: Path):
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "video/mp2t")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _parse_query_float(self, key: str) -> float:
        qs = parse_qs(urlparse(self.path).query)
        try:
            return float(qs[key][0])
        except (KeyError, IndexError, ValueError):
            return 0.0

    @staticmethod
    def _parse_segment_number(name: str) -> int | None:
        try:
            return int(name.replace("seg_", "").replace(".ts", ""))
        except ValueError:
            return None

    def log_message(self, format, *args):
        pass


class HlsStreamingServer:
    def __init__(
        self,
        host: str,
        segment_duration: float = 4.0,
        port: int = 8765,
    ):
        self.segment_duration = float(segment_duration)
        self.host = host
        self.port = int(port)
        self.server_names = frozenset({"localhost", host.lower()})

        self.metadata: VideoMetadata | None = None
        self.segments_dir: Path | None = None
        self.segment_count: int = 0
        self.timeline: SegmentTimeline | None = None
        self._vod_playlist: str = ""
        self._finished = False

        self._pending_video: Path | None = None
        self._initial_start_seconds = 0.0
        self.initial_start_segment = 0
        self.playback_epoch = 0
        self.current_video_path: Path | None = None
        self._video_selected = threading.Event()
        self.video_change = threading.Event()
        self._first_segment_ready = threading.Event()

        self._seek_lock = threading.Lock()
        self.seek_requested = threading.Event()
        self.seek_target_segment: int = -1

        self._max_segments_kept: int = 2 * MAX_SEGMENTS_AHEAD

        self._demand_lock = threading.Condition()
        self._highest_requested_segment: int = -1
        self._current_pass_start: int = 0
        self._produced_segment: int = -1
        self._evicted_through: int = -1
        self._pass_generation = 0

        self._httpd: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def is_loaded(self) -> bool:
        return self.metadata is not None

    def stop_current(self) -> None:
        self.metadata = None
        self._vod_playlist = ""
        self.video_change.set()

    def select_video(self, path: Path, start: float) -> None:
        self._pending_video = path
        self._initial_start_seconds = max(0.0, start)
        with self._seek_lock:
            self.playback_epoch += 1
        self.current_video_path = path
        with self._demand_lock:
            if self.metadata is not None:
                self.stop_current()
            self._first_segment_ready.clear()
        self._video_selected.set()

    def wait_for_video(self) -> Path:
        while not self._video_selected.wait(timeout=0.5):
            pass
        self._video_selected.clear()
        return self._pending_video

    def load_video(self, metadata: VideoMetadata) -> None:
        self.timeline = SegmentTimeline.for_video(metadata, self.segment_duration)
        self.metadata = metadata
        if self.segments_dir is None:
            self.segments_dir = Path(tempfile.mkdtemp(prefix="jasna_hls_"))
            atexit.register(shutil.rmtree, str(self.segments_dir), True)
        self._vod_playlist, self.segment_count = _generate_vod_playlist(self.timeline)
        self.initial_start_segment = min(
            self.timeline.segment_at(self._initial_start_seconds), self.segment_count - 1
        )
        self._finished = False
        self.video_change.clear()
        self.seek_requested.clear()
        self.seek_target_segment = -1
        with self._demand_lock:
            self._highest_requested_segment = -1
            self._current_pass_start = 0
            self._produced_segment = -1
            self._evicted_through = -1
            self._pass_generation += 1

    def unload_video(self) -> None:
        self.metadata = None
        self._vod_playlist = ""
        self.segment_count = 0
        self._finished = False
        self.video_change.clear()
        if self.segments_dir:
            clear_segments(self.segments_dir)

    @property
    def playlist_text(self) -> str:
        return self._vod_playlist.replace(".ts\n", f".ts?epoch={self.playback_epoch}\n")

    def playlist_text_from(self, start_segment: int) -> str:
        if start_segment <= 0 or self.metadata is None:
            return self.playlist_text
        text, _ = _generate_vod_playlist(self.timeline, start_segment)
        return text.replace(".ts\n", f".ts?epoch={self.playback_epoch}\n")

    def mark_finished(self) -> None:
        self._finished = True

    def segment_is_ready(self, segment_path: Path) -> bool:
        if not segment_path.is_file():
            return False
        try:
            playlist = (self.segments_dir / "_hls_internal.m3u8").read_text()
        except (FileNotFoundError, PermissionError):
            # Windows refuses the open while ffmpeg renames the next playlist over it.
            return False
        return segment_path.name in playlist.splitlines()

    @property
    def pass_generation(self) -> int:
        with self._demand_lock:
            return self._pass_generation

    def can_wait_for_segment(self, segment: int, generation: int, seeking: bool) -> bool:
        with self._seek_lock:
            pending_target = self.seek_target_segment if self.seek_requested.is_set() else None
            latest_target = self.seek_target_segment
        with self._demand_lock:
            if self._pass_generation != generation:
                return (
                    self._pass_generation == generation + 1
                    and self._current_pass_start == segment
                    and pending_target in (None, segment)
                    and latest_target == segment
                )
            if pending_target is not None and pending_target != segment:
                return False
            if (
                segment < self._current_pass_start
                or segment <= self._evicted_through
                or self._finished
            ):
                return seeking and latest_target == segment
            return True

    def wait_until_first_segment(self, timeout: float = 30.0) -> bool:
        return self._first_segment_ready.wait(timeout=timeout)

    @property
    def page_url(self) -> str:
        # localhost reaches a server bound to every address or to 127.0.0.1; any other one answers only on itself.
        browser_host = "localhost" if self.host in ("0.0.0.0", "127.0.0.1") else self.host
        return f"http://{browser_host}:{self.port}/"

    @property
    def url(self) -> str:
        return f"{self.page_url}stream.m3u8"

    def segment_start_time(self, segment_index: int) -> float:
        return self.timeline.start_time(segment_index)

    def request_seek(
        self,
        segment_index: int,
        *,
        new_playback: bool = False,
        expected_epoch: int | None = None,
    ) -> bool:
        with self._seek_lock:
            if expected_epoch is not None and expected_epoch != self.playback_epoch:
                return False
            if new_playback:
                self.playback_epoch += 1
            self.seek_target_segment = segment_index
            self.seek_requested.set()
            return True

    def consume_seek(self) -> int | None:
        with self._seek_lock:
            if not self.seek_requested.is_set():
                return None
            target = self.seek_target_segment
            self.seek_requested.clear()
            return target

    def consume_seek_for_pass(self, start_segment: int) -> int | None:
        target = self.consume_seek()
        with self._demand_lock:
            evicted = target is not None and target <= self._evicted_through
        if target == start_segment and not evicted:
            log.debug(
                "[stream-server] ignoring seek to active segment %d",
                start_segment,
            )
            return None
        return target

    def notify_segment_requested(self, segment_index: int) -> None:
        with self._demand_lock:
            if segment_index > self._highest_requested_segment:
                self._highest_requested_segment = segment_index
                log.debug("[stream-server] player requested segment %d", segment_index)
            self._demand_lock.notify_all()
        self._evict_old_segments(segment_index)

    def _evict_old_segments(self, player_segment: int) -> None:
        if self.segments_dir is None:
            return
        min_keep = player_segment - self._max_segments_kept
        if min_keep <= 0:
            return
        for f in self.segments_dir.glob("seg_*.ts"):
            try:
                num = int(f.stem.split("_", 1)[1])
            except (ValueError, IndexError):
                continue
            if num < min_keep:
                f.unlink(missing_ok=True)
                with self._demand_lock:
                    self._evicted_through = max(self._evicted_through, num)

    def wait_for_demand(
        self,
        current_segment: int,
        max_ahead: int,
        cancel_event: threading.Event,
    ) -> None:
        with self._demand_lock:
            if self._writer_is_ahead_of_player(current_segment, max_ahead):
                log.debug(
                    "[stream-server] pausing pipeline at segment %d (player at %d, max_ahead=%d)",
                    current_segment, self._highest_requested_segment, max_ahead,
                )
            while (
                self._writer_is_ahead_of_player(current_segment, max_ahead)
                and not cancel_event.is_set()
            ):
                self._demand_lock.wait(timeout=0.5)

    def _writer_is_ahead_of_player(self, current_segment: int, max_ahead: int) -> bool:
        # current_segment counts frames handed to ffmpeg; the muxer lists a segment only after
        # the next keyframe clears NVENC, so pausing before the requested one is listed deadlocks.
        requested = self._highest_requested_segment
        return (
            requested >= 0
            and current_segment > requested + max_ahead
            and self.segment_is_ready(self.segments_dir / f"seg_{requested:05d}.ts")
        )

    def update_production(self, segment: int) -> None:
        with self._demand_lock:
            if segment > self._produced_segment:
                self._produced_segment = segment
            if self.is_loaded:
                self._first_segment_ready.set()

    def needs_seek(self, segment: int) -> bool:
        with self._demand_lock:
            if segment < self._current_pass_start or segment <= self._evicted_through or self._finished:
                return True
            if segment > self._produced_segment + _FORWARD_SEEK_THRESHOLD:
                return True
            return False


    def reset_demand(self, start_segment: int = 0) -> None:
        with self._demand_lock:
            self._highest_requested_segment = start_segment - 1
            self._current_pass_start = start_segment
            self._produced_segment = start_segment - 1
            self._evicted_through = -1
            self._pass_generation += 1
            self._finished = False
            self._demand_lock.notify_all()

    def start(self) -> str:
        class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
            daemon_threads = True

        handler = partial(_StreamRequestHandler, server_state=self)
        self._httpd = _ThreadingHTTPServer((self.host, self.port), handler)
        self.host, self.port = self._httpd.server_address[:2]
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="HlsHttpServer",
            daemon=True,
        )
        self._thread.start()
        log.info("HLS streaming at %s", self.url)
        log.info("Open in browser: %s", self.page_url)
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._cleanup_segments()

    def _cleanup_segments(self) -> None:
        if self.segments_dir and self.segments_dir.exists():
            shutil.rmtree(
                self.segments_dir,
                onexc=lambda _function, path, error: log.warning("Could not remove %s: %s", path, error),
            )
