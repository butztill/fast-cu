"""Persistent PipeWire ScreenCast RAM frame cache for KDE Plasma Wayland.

Design goals:
- Zero desktop changes (keeps all KDE animations, scaling, and focus intact).
- Zero LLM tokens while idle: frames live purely in local RAM.
- Uses xdg-desktop-portal ScreenCast v6 with persist_mode=2 and a stored
  restore_token so consent is requested at most once.
- Serves the latest frame in milliseconds via GStreamer appsink.
"""

from __future__ import annotations

import atexit
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .portal import CURSOR_IN_PICTURE, MONITOR_AND_WINDOW, UNTIL_REVOKED, Portal, PortalError
from .quiet import quietly
from .vision import roi_edges

CACHE_DIR = Path.home() / ".cache" / "fast-cu"
TOKEN_FILE = CACHE_DIR / "screencast_restore_token"
_STOPPED = "stopped"  # by stop(), which is no error


def _raw_to_rgb(raw: np.ndarray, fmt: str) -> np.ndarray:
    """Convert a native PipeWire raw frame (BGRx/BGRA/RGBx/RGBA/RGB) to contiguous HxWx3 RGB."""
    f = (fmt or "RGB").upper()
    if f in ("BGRX", "BGRA"):
        return np.ascontiguousarray(cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB))
    if f in ("RGBX", "RGBA"):
        return np.ascontiguousarray(cv2.cvtColor(raw, cv2.COLOR_RGBA2RGB))
    if f == "BGR":
        return np.ascontiguousarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
    return np.ascontiguousarray(raw[:, :, :3])


@dataclass
class CachedFrame:
    """A single frame stored in RAM with lazy RGB conversion from native PipeWire format."""

    width: int
    height: int
    timestamp: float
    seq: int
    _image: np.ndarray | None = None  # HxWx3 uint8 RGB (materialized lazily if raw)
    _raw: np.ndarray | None = None  # native HxWxC buffer (e.g. BGRx from PipeWire)
    raw_format: str = "RGB"

    def pixel_rgb(self, x: int, y: int) -> list[int]:
        """Read a single RGB pixel without converting the entire raw frame."""
        ix = max(0, min(self.width - 1, int(x)))
        iy = max(0, min(self.height - 1, int(y)))
        img = self._image
        if img is not None:
            return [int(c) for c in img[iy, ix, :3]]
        raw = self._raw
        if raw is None:
            img = self._image
            if img is not None:
                return [int(c) for c in img[iy, ix, :3]]
            raise ValueError("CachedFrame has neither image nor raw buffer")
        px = raw[iy, ix]
        fmt = (self.raw_format or "RGB").upper()
        if fmt in ("BGRX", "BGRA", "BGR"):
            return [int(px[2]), int(px[1]), int(px[0])]
        return [int(px[0]), int(px[1]), int(px[2])]

    def crop_rgb(self, roi: list[int] | tuple[int, int, int, int]) -> np.ndarray:
        """Convert only the requested [x, y, w, h] ROI to contiguous RGB (skips full-frame BGRx->RGB)."""
        x0, y0, x1, y1 = roi_edges(self.width, self.height, roi)
        img = self._image
        if img is not None:
            return np.ascontiguousarray(img[y0:y1, x0:x1, :3])
        raw = self._raw
        if raw is None:
            img = self._image
            if img is not None:
                return np.ascontiguousarray(img[y0:y1, x0:x1, :3])
            raise ValueError("CachedFrame has neither image nor raw buffer")
        return _raw_to_rgb(np.ascontiguousarray(raw[y0:y1, x0:x1]), self.raw_format)

    def native_crop(self, roi: list[int] | None = None) -> np.ndarray:
        """View of the [x, y, w, h] ROI in whatever format the frame is stored: only good for comparing with its like."""
        raw = self._raw
        src = raw if raw is not None else self.image
        if not roi or len(roi) != 4:
            return src
        x0, y0, x1, y1 = roi_edges(src.shape[1], src.shape[0], roi)
        return src[y0:y1, x0:x1]

    def proxy_gray(self, roi: list[int] | tuple[int, int, int, int] | None = None, stride: int = 4) -> np.ndarray:
        """Fast strided grayscale proxy without full-frame BGRx->RGB conversion (for 144 Hz servo/flow)."""
        s = max(1, int(stride))
        if roi is not None and len(roi) == 4:
            x0, y0, x1, y1 = roi_edges(self.width, self.height, roi)
        else:
            x0, y0, x1, y1 = 0, 0, self.width, self.height
        img = self._image
        raw = self._raw
        if img is not None:
            src, fmt = img, "RGB"
        elif raw is not None:
            src, fmt = raw, self.raw_format.upper()
        else:
            img = self._image
            if img is not None:
                src, fmt = img, "RGB"
            else:
                raise ValueError("CachedFrame has neither image nor raw buffer")
        view = src[y0:y1:s, x0:x1:s]
        if view.ndim == 2:
            return np.ascontiguousarray(view, dtype=np.uint8)
        # Strided luma approximation avoids cv2.cvtColor full-frame allocation
        if fmt.startswith("BGR"):
            gray = (
                view[:, :, 2].astype(np.uint16) * 77 + view[:, :, 1].astype(np.uint16) * 150 + view[:, :, 0].astype(np.uint16) * 29
            ) >> 8
        else:
            gray = (
                view[:, :, 0].astype(np.uint16) * 77 + view[:, :, 1].astype(np.uint16) * 150 + view[:, :, 2].astype(np.uint16) * 29
            ) >> 8
        return np.ascontiguousarray(gray, dtype=np.uint8)

    @property
    def image(self) -> np.ndarray:
        img = self._image
        if img is not None:
            return img
        raw = self._raw
        if raw is None:
            img = self._image
            if img is not None:
                return img
            raise ValueError("CachedFrame has neither image nor raw buffer")
        img = _raw_to_rgb(raw, self.raw_format)
        self._image = img
        self._raw = None
        return img

    @image.setter
    def image(self, value: np.ndarray) -> None:
        self._image = np.ascontiguousarray(value, dtype=np.uint8)
        self._raw = None
        self.raw_format = "RGB"

    def __init__(
        self,
        image: np.ndarray | None = None,
        width: int = 0,
        height: int = 0,
        timestamp: float = 0.0,
        seq: int = 0,
        raw: np.ndarray | None = None,
        raw_format: str = "RGB",
    ) -> None:
        self._image = np.ascontiguousarray(image, dtype=np.uint8) if image is not None else None
        self._raw = raw
        self.raw_format = raw_format
        if width <= 0 or height <= 0:
            src = self._image if self._image is not None else self._raw
            if src is not None:
                height, width = int(src.shape[0]), int(src.shape[1])
        self.width = int(width)
        self.height = int(height)
        self.timestamp = float(timestamp)
        self.seq = int(seq)


class PipeWireFrameCache:
    """Maintains a live PipeWire ScreenCast stream in a background thread."""

    def __init__(self, target_fps: int = 60, ring_size: int | None = None) -> None:
        if ring_size is None:
            try:
                ring_size = int(os.environ.get("FAST_CU_RING_SIZE", "4"))
            except ValueError:
                ring_size = 4
        self._target_fps = max(1, min(240, int(target_fps)))
        self._lock = threading.Lock()
        self._latest: CachedFrame | None = None
        self._ring: deque[CachedFrame] = deque(maxlen=max(2, int(ring_size)))
        self._seq = 0
        self._running = False
        self._starting = False
        self._error: str | None = None
        self._pipeline: Any = None
        self._portal: Portal | None = None
        self._thread: threading.Thread | None = None
        self._node_id: int | None = None
        self.stream_position: tuple[int, int] | None = None  # logical top left of the captured screen, if the portal says
        self._frame_cond = threading.Condition(self._lock)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def last_error(self) -> str | None:
        return self._error

    def status(self) -> dict:
        with self._lock:
            frame = self._latest
            ring_len = len(self._ring)
        age_ms = round((time.monotonic() - frame.timestamp) * 1000, 1) if frame else None
        return {
            "running": self._running,
            "target_fps": self._target_fps,
            "has_frame": frame is not None,
            "ring_buffered": ring_len,
            "node_id": self._node_id,
            "width": frame.width if frame else None,
            "height": frame.height if frame else None,
            "seq": frame.seq if frame else 0,
            "frame_format": frame.raw_format if frame else None,
            "frame_age_ms": age_ms,
            "error": self._error,
            "has_restore_token": TOKEN_FILE.exists(),
        }

    def get_latest(self) -> CachedFrame | None:
        with self._lock:
            return self._latest

    def get_recent_frames(self, since_seq: int = 0) -> list[CachedFrame]:
        """Return buffered frames newer than since_seq (for transient toast/event capture)."""
        with self._lock:
            return [f for f in self._ring if f.seq > since_seq]

    def wait_for_next(self, after_seq: int, timeout_s: float = 0.5) -> CachedFrame | None:
        deadline = time.monotonic() + max(0.01, timeout_s)
        with self._frame_cond:
            while self._latest is None or self._latest.seq <= after_seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return self._latest
                self._frame_cond.wait(timeout=min(remaining, 0.05))
            return self._latest

    def inject_raw_frame(self, raw: np.ndarray, fmt: str = "BGRx") -> CachedFrame:
        """Store a native PipeWire raw frame (BGRx/BGRA/RGBx/RGBA/BGR/RGB) with lazy RGB conversion."""
        if raw.ndim != 3 or raw.shape[2] not in (3, 4):
            raise ValueError("Expected HxWx3 or HxWx4 raw numpy array")
        h, w, _ = raw.shape
        with self._lock:
            self._seq += 1
            frame = CachedFrame(
                image=None,
                width=w,
                height=h,
                timestamp=time.monotonic(),
                seq=self._seq,
                raw=np.ascontiguousarray(raw, dtype=np.uint8),
                raw_format=str(fmt),
            )
            self._latest = frame
            self._ring.append(frame)
            self._frame_cond.notify_all()
        return frame

    def inject_frame(self, image: np.ndarray) -> CachedFrame:
        """Store an externally captured RGB image (useful for tests/fallbacks)."""
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected HxWx3 RGB numpy array")
        h, w, _ = image.shape
        with self._lock:
            self._seq += 1
            frame = CachedFrame(
                image=np.ascontiguousarray(image, dtype=np.uint8),
                width=w,
                height=h,
                timestamp=time.monotonic(),
                seq=self._seq,
            )
            self._latest = frame
            self._ring.append(frame)
            self._frame_cond.notify_all()
        return frame

    def start(self, timeout_s: float = 20.0) -> bool:
        """Start the portal ScreenCast session + GStreamer appsink pipeline."""
        with self._lock:
            if self._running or self._starting:
                return self._running
            self._starting = True
        if self._pipeline is not None:
            self.stop()  # leftovers of a stream that ended by itself
        self._error = None
        ready = threading.Event()  # it runs, or it has failed
        try:
            # An appsink callback still running during interpreter shutdown segfaults.
            atexit.register(self.stop)
            self._thread = threading.Thread(target=self._stream, args=(ready,), name="fast-cu-pipewire", daemon=True)
            self._thread.start()
            ready.wait(timeout=timeout_s)
            if not self._running and not self._error:
                self._error = f"Timed out waiting for ScreenCast portal ({timeout_s}s)"
                self.stop()
            return self._running
        finally:
            with self._lock:
                self._starting = False

    def _stream(self, ready: threading.Event) -> None:
        """The thread of the stream: ask for it, then deliver its pictures until it ends."""
        try:
            with Portal("ScreenCast") as portal:
                self._portal = portal
                try:
                    self._play(portal, self._ask_for_stream(portal))
                    ready.set()
                    if (reason := portal.run()) != _STOPPED:
                        self._error = f"screen stream ended: {reason}"
                        self._silence()  # it may still deliver frames after an error
                finally:
                    portal.close_session()
        except Exception as exc:
            if str(exc) != _STOPPED:
                self._error = str(exc)
        finally:
            with self._lock:
                self._running = False
                self._starting = False
                # Without a stream the last picture only gets older: callers must see "no frame", not a stale one.
                self._latest = None
                self._ring.clear()
            ready.set()

    def _ask_for_stream(self, portal: Portal) -> int:
        """The PipeWire node of the screen that the user has chosen, now or before."""
        portal.open_session("fast_cu")
        portal.ask(
            "SelectSources",
            TOKEN_FILE,
            types=("u", MONITOR_AND_WINDOW),
            multiple=("b", False),
            cursor_mode=("u", CURSOR_IN_PICTURE),
            persist_mode=("u", UNTIL_REVOKED),
        )
        streams = portal.start(TOKEN_FILE).get("streams") or []
        if not streams:
            raise PortalError("ScreenCast returned no streams")
        node_id, details = streams[0]
        position = details.get("position")
        self.stream_position = (int(position[0]), int(position[1])) if position else None
        return int(node_id)

    def _play(self, portal: Portal, node_id: int) -> None:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        # Accept native PipeWire pixel formats directly to skip GStreamer videoconvert CPU overhead.
        pipeline = Gst.parse_launch(
            f"pipewiresrc path={node_id} do-timestamp=true ! "
            f"videorate drop-only=true ! "
            f"video/x-raw,max-framerate={self._target_fps}/1,format={{BGRx,BGRA,RGBx,RGBA,RGB}} ! "
            f"appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false"
        )
        pipeline.get_by_name("sink").connect("new-sample", self._on_sample, Gst, _video_library())
        # This runs in the thread of the portal, so the callbacks do too.
        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message::error", lambda _b, message: portal.end(message.parse_error()[0].message))
        bus.connect("message::eos", lambda _b, _message: portal.end("end of stream"))
        portal.on_session_closed(lambda: portal.end("closed by the desktop"))
        self._node_id = node_id
        self._pipeline = pipeline
        pipeline.set_state(Gst.State.PLAYING)
        self._running = True

    def _on_sample(self, sink: Any, gst: Any, video: Any) -> Any:
        """Copy a picture out of GStreamer's memory. Called in one of its threads."""
        sample = sink.emit("pull-sample")
        if sample is None:
            return gst.FlowReturn.OK
        buffer, caps = sample.get_buffer(), sample.get_caps().get_structure(0)
        width, height = caps.get_int("width").value, caps.get_int("height").value
        fmt = str(caps.get_string("format") or "BGRx")
        ok, mapped = buffer.map(gst.MapFlags.READ)
        if not ok:
            return gst.FlowReturn.OK
        try:
            channels = 3 if fmt.upper() in ("RGB", "BGR") else 4
            data = np.frombuffer(mapped.data, dtype=np.uint8)
            picture = _packed(data, width, height, channels, _row_bytes(video, buffer))
            if picture is not None and fmt.upper() == "RGB":
                self.inject_frame(picture)
            elif picture is not None:
                self.inject_raw_frame(picture, fmt=fmt)
        finally:
            buffer.unmap(mapped)
        return gst.FlowReturn.OK

    def _silence(self) -> None:
        if self._pipeline is not None:
            with quietly("stop the pipeline"):
                from gi.repository import Gst

                self._pipeline.set_state(Gst.State.NULL)

    def stop(self) -> None:
        atexit.unregister(self.stop)
        self._silence()
        self._pipeline = None
        if self._portal is not None:
            self._portal.end(_STOPPED)
            self._portal = None
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.5)
        self._thread = None
        self._running = False


def _video_library() -> Any | None:
    """GstVideo tells how many bytes a row of the picture takes. Without it, rows are taken to follow each other."""
    with quietly("load GstVideo"):
        import gi

        gi.require_version("GstVideo", "1.0")
        from gi.repository import GstVideo

        return GstVideo
    return None


def _row_bytes(video: Any | None, buffer: Any) -> int:
    """0 if the buffer does not tell."""
    if video is not None:
        with quietly("read the layout of a picture"):
            layout = video.buffer_get_video_meta(buffer)
            return int(layout.stride[0]) if layout is not None and layout.n_planes > 0 else 0
    return 0


def _packed(data: np.ndarray, width: int, height: int, channels: int, row_bytes: int) -> np.ndarray | None:
    """A copy without the padding at the end of the rows. None if there is less data than the size says."""
    wanted = width * channels
    if min(width, height) <= 0 or data.size < wanted * height:
        return None
    if row_bytes > wanted and data.size >= row_bytes * height:
        return data[: row_bytes * height].reshape((height, row_bytes))[:, :wanted].reshape((height, width, channels)).copy()
    return data[: wanted * height].reshape((height, width, channels)).copy()
