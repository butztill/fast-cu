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

import cv2
import numpy as np

from .vision import roi_edges

CACHE_DIR = Path.home() / ".cache" / "fast-cu"
TOKEN_FILE = CACHE_DIR / "screencast_restore_token"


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
        self._pipeline = None
        self._loop = None
        self._thread: threading.Thread | None = None
        self._session_handle: str | None = None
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
        ready = threading.Event()

        def _worker() -> None:
            ctx = None
            pushed = False
            try:
                import gi

                gi.require_version("GLib", "2.0")
                gi.require_version("Gio", "2.0")
                gi.require_version("Gst", "1.0")
                from gi.repository import Gio, GLib, Gst

                try:
                    gi.require_version("GstVideo", "1.0")
                    from gi.repository import GstVideo as _GstVideo
                except Exception:
                    _GstVideo = None

                ctx = GLib.MainContext.new()
                ctx.push_thread_default()
                pushed = True
                Gst.init(None)
                bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
                sender = bus.get_unique_name().lstrip(":").replace(".", "_")

                def _req_path(token: str) -> str:
                    return f"/org/freedesktop/portal/desktop/request/{sender}/{token}"

                loop = GLib.MainLoop(ctx)
                self._loop = loop
                state: dict = {"session": None, "node_id": None, "error": None}

                def _call_portal(method: str, params, token: str, on_response) -> None:
                    req_path = _req_path(token)
                    sub_id = [0]

                    def _handler(_conn, _sender, _path, _iface, _signal, parameters):
                        code, results = parameters.unpack()
                        if sub_id[0]:
                            bus.signal_unsubscribe(sub_id[0])
                        on_response(code, results)

                    sub_id[0] = bus.signal_subscribe(
                        "org.freedesktop.portal.Desktop",
                        "org.freedesktop.portal.Request",
                        "Response",
                        req_path,
                        None,
                        Gio.DBusSignalFlags.NONE,
                        _handler,
                    )
                    try:
                        bus.call_sync(
                            "org.freedesktop.portal.Desktop",
                            "/org/freedesktop/portal/desktop",
                            "org.freedesktop.portal.ScreenCast",
                            method,
                            params,
                            None,
                            Gio.DBusCallFlags.NONE,
                            -1,
                            None,
                        )
                    except Exception as exc:
                        if sub_id[0]:
                            bus.signal_unsubscribe(sub_id[0])
                        state["error"] = f"Portal {method} failed: {exc}"
                        ready.set()
                        loop.quit()

                def _on_start(code: int, results: dict) -> None:
                    if code != 0:
                        state["error"] = f"ScreenCast Start rejected (code={code})"
                        ready.set()
                        loop.quit()
                        return
                    restore_token = results.get("restore_token")
                    if restore_token:
                        CACHE_DIR.mkdir(parents=True, exist_ok=True)
                        try:
                            os.chmod(CACHE_DIR, 0o700)
                        except OSError:
                            pass
                        tmp = TOKEN_FILE.with_name(f"{TOKEN_FILE.name}.{os.getpid()}.tmp")
                        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                        with os.fdopen(fd, "w", encoding="utf-8") as f:
                            f.write(str(restore_token))
                        os.replace(tmp, TOKEN_FILE)
                    streams = results.get("streams") or []
                    if not streams:
                        state["error"] = "ScreenCast returned no streams"
                        ready.set()
                        loop.quit()
                        return
                    node_id = int(streams[0][0])
                    position = streams[0][1].get("position")
                    self.stream_position = (int(position[0]), int(position[1])) if position else None
                    state["node_id"] = node_id
                    self._node_id = node_id
                    self._session_handle = state["session"]

                    # Accept native PipeWire pixel formats directly to skip GStreamer videoconvert CPU overhead.
                    pipe_str = (
                        f"pipewiresrc path={node_id} do-timestamp=true ! "
                        f"videorate drop-only=true ! "
                        f"video/x-raw,max-framerate={self._target_fps}/1,format={{BGRx,BGRA,RGBx,RGBA,RGB}} ! "
                        f"appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false"
                    )
                    pipeline = Gst.parse_launch(pipe_str)
                    appsink = pipeline.get_by_name("sink")

                    def _on_new_sample(sink):
                        sample = sink.emit("pull-sample")
                        if sample is None:
                            return Gst.FlowReturn.OK
                        buf = sample.get_buffer()
                        caps = sample.get_caps()
                        struct = caps.get_structure(0)
                        w = struct.get_int("width").value
                        h = struct.get_int("height").value
                        fmt = struct.get_string("format") or "BGRx"
                        bpp = 3 if fmt.upper() in ("RGB", "BGR") else 4
                        ok, map_info = buf.map(Gst.MapFlags.READ)
                        if not ok:
                            return Gst.FlowReturn.OK
                        try:
                            arr = np.frombuffer(map_info.data, dtype=np.uint8)
                            expected = w * h * bpp
                            if arr.size >= expected and h > 0 and w > 0:
                                row_bytes = w * bpp
                                if _GstVideo is not None:
                                    try:
                                        vmeta = _GstVideo.buffer_get_video_meta(buf)
                                        if vmeta is not None and vmeta.n_planes > 0 and int(vmeta.stride[0]) >= w * bpp:
                                            row_bytes = int(vmeta.stride[0])
                                    except Exception:
                                        pass
                                if row_bytes != w * bpp and arr.size >= row_bytes * h:
                                    rows = arr[: row_bytes * h].reshape((h, row_bytes))
                                    packed = np.ascontiguousarray(rows[:, : w * bpp]).reshape((h, w, bpp))
                                else:
                                    packed = arr[:expected].reshape((h, w, bpp)).copy()
                                if bpp == 3 and fmt.upper() == "RGB":
                                    self.inject_frame(packed)
                                else:
                                    self.inject_raw_frame(packed, fmt=fmt)
                        finally:
                            buf.unmap(map_info)
                        return Gst.FlowReturn.OK

                    appsink.connect("new-sample", _on_new_sample)

                    def _ended(reason: str) -> None:
                        state["error"] = f"screen stream ended: {reason}"
                        loop.quit()

                    # This runs on the loop's own context, so both callbacks do too.
                    gst_bus = pipeline.get_bus()
                    gst_bus.add_signal_watch()
                    gst_bus.connect("message::error", lambda _b, m: _ended(m.parse_error()[0].message))
                    gst_bus.connect("message::eos", lambda _b, _m: _ended("end of stream"))
                    bus.signal_subscribe(
                        "org.freedesktop.portal.Desktop",
                        "org.freedesktop.portal.Session",
                        "Closed",
                        state["session"],
                        None,
                        Gio.DBusSignalFlags.NONE,
                        lambda *_a: _ended("closed by the desktop"),
                    )
                    pipeline.set_state(Gst.State.PLAYING)
                    self._pipeline = pipeline
                    self._running = True
                    ready.set()

                run_tok = f"{os.getpid()}_{time.time_ns()}"

                def _on_select(code: int, _results: dict) -> None:
                    if code != 0:
                        state["error"] = f"ScreenCast SelectSources rejected (code={code})"
                        ready.set()
                        loop.quit()
                        return
                    start_tok = f"fast_cu_start_{run_tok}"
                    opts = {"handle_token": GLib.Variant("s", start_tok)}
                    _call_portal(
                        "Start",
                        GLib.Variant("(osa{sv})", (state["session"], "", opts)),
                        start_tok,
                        _on_start,
                    )

                def _on_create(code: int, results: dict) -> None:
                    if code != 0:
                        state["error"] = f"ScreenCast CreateSession rejected (code={code})"
                        ready.set()
                        loop.quit()
                        return
                    session = results.get("session_handle")
                    state["session"] = session
                    select_tok = f"fast_cu_select_{run_tok}"
                    opts = {
                        "handle_token": GLib.Variant("s", select_tok),
                        "types": GLib.Variant("u", 1 | 2),  # MONITOR | WINDOW
                        "multiple": GLib.Variant("b", False),
                        "cursor_mode": GLib.Variant("u", 2),  # EMBEDDED
                        "persist_mode": GLib.Variant("u", 2),  # Persist until revoked
                    }
                    if TOKEN_FILE.exists():
                        saved = TOKEN_FILE.read_text(encoding="utf-8").strip()
                        if saved:
                            opts["restore_token"] = GLib.Variant("s", saved)
                    _call_portal(
                        "SelectSources",
                        GLib.Variant("(oa{sv})", (session, opts)),
                        select_tok,
                        _on_select,
                    )

                create_tok = f"fast_cu_create_{run_tok}"
                create_opts = {
                    "handle_token": GLib.Variant("s", create_tok),
                    "session_handle_token": GLib.Variant("s", f"fast_cu_{run_tok}"),
                }
                _call_portal(
                    "CreateSession",
                    GLib.Variant("(a{sv})", (create_opts,)),
                    create_tok,
                    _on_create,
                )
                loop.run()
                if state["error"]:
                    self._error = state["error"]
                    if self._pipeline is not None:
                        self._pipeline.set_state(Gst.State.NULL)  # it may still deliver frames after an error
                if state["session"]:  # otherwise the stream, or a question nobody answered, stays open behind a restart
                    try:
                        bus.call_sync(
                            "org.freedesktop.portal.Desktop",
                            state["session"],
                            "org.freedesktop.portal.Session",
                            "Close",
                            None,
                            None,
                            Gio.DBusCallFlags.NONE,
                            1000,
                            None,
                        )
                    except Exception:
                        pass  # already closed by the desktop
            except Exception as exc:
                self._error = str(exc)
                ready.set()
            finally:
                if pushed and ctx is not None:
                    try:
                        ctx.pop_thread_default()
                    except Exception:
                        pass
                with self._lock:
                    self._running = False
                    self._starting = False
                    # Without a stream the last picture only gets older: callers must see "no frame", not a stale one.
                    self._latest = None
                    self._ring.clear()

        try:
            # An appsink callback still running during interpreter shutdown segfaults.
            atexit.register(self.stop)
            self._thread = threading.Thread(target=_worker, name="fast-cu-pipewire", daemon=True)
            self._thread.start()
            ready.wait(timeout=timeout_s)
            if not self._running and not self._error:
                self._error = f"Timed out waiting for ScreenCast portal ({timeout_s}s)"
                self.stop()
            return self._running
        finally:
            with self._lock:
                self._starting = False

    def stop(self) -> None:
        atexit.unregister(self.stop)
        if self._pipeline is not None:
            try:
                import gi

                gi.require_version("Gst", "1.0")
                from gi.repository import Gst

                self._pipeline.set_state(Gst.State.NULL)
            except Exception:
                pass
            self._pipeline = None
        if self._loop is not None:
            try:
                self._loop.quit()
            except Exception:
                pass
            self._loop = None
        if self._thread is not None and self._thread.is_alive() and self._thread is not threading.current_thread():
            try:
                self._thread.join(timeout=1.5)
            except Exception:
                pass
        self._thread = None
        self._running = False
