"""Optional Wayland EIS (libei-1.0) absolute pointer backend for fast-cu.

Eliminates the 45-75 ms closed-loop EV_REL warping on KDE Plasma 6 Wayland by
sending single-frame `ei_device_pointer_motion_absolute` events (<0.1 ms).

Enable with `FAST_CU_INPUT=eis`. Requires one-time KDE RemoteDesktop consent,
which is persisted via `restore_token` in `~/.cache/fast-cu/eis_restore_token`.
Falls back transparently to /dev/uinput whenever unavailable or not ready.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import threading
import time
from pathlib import Path
from typing import Any

_BTN_CODES = {
    "left": 0x110,  # BTN_LEFT
    "right": 0x111,  # BTN_RIGHT
    "middle": 0x112,  # BTN_MIDDLE
}

_TOKEN_DIR = Path.home() / ".cache" / "fast-cu"
_EIS_TOKEN_FILE = _TOKEN_DIR / "eis_restore_token"
_SHIM_PATH = Path(__file__).with_name("libfast_cu_eis.so")


def _load_shim() -> ctypes.CDLL | None:
    if not _SHIM_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(_SHIM_PATH))
        lib.fc_eis_open_fd.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.fc_eis_open_fd.restype = ctypes.c_void_p
        lib.fc_eis_ready.argtypes = [ctypes.c_void_p]
        lib.fc_eis_ready.restype = ctypes.c_int
        lib.fc_eis_kbd_ready.argtypes = [ctypes.c_void_p]
        lib.fc_eis_kbd_ready.restype = ctypes.c_int
        lib.fc_eis_type_utf32.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
        lib.fc_eis_type_utf32.restype = ctypes.c_int
        lib.fc_eis_move_abs.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        lib.fc_eis_move_abs.restype = ctypes.c_int
        lib.fc_eis_button.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
        lib.fc_eis_button.restype = ctypes.c_int
        lib.fc_eis_key.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
        lib.fc_eis_key.restype = ctypes.c_int
        lib.fc_eis_move_and_click.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.fc_eis_move_and_click.restype = ctypes.c_int
        lib.fc_eis_scroll_discrete.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
        lib.fc_eis_scroll_discrete.restype = ctypes.c_int
        lib.fc_eis_close.argtypes = [ctypes.c_void_p]
        lib.fc_eis_close.restype = None
        return lib
    except Exception:
        return None


def _save_token(token: str) -> None:
    try:
        _TOKEN_DIR.mkdir(parents=True, exist_ok=True)
        os.chmod(_TOKEN_DIR, 0o700)
        tmp = _EIS_TOKEN_FILE.with_name(f"{_EIS_TOKEN_FILE.name}.{os.getpid()}.tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(token.strip())
        os.replace(tmp, _EIS_TOKEN_FILE)
    except Exception:
        pass


class EisPointer:
    """Thread-safe wrapper around libfast_cu_eis.so + XDG RemoteDesktop portal."""

    def __init__(self) -> None:
        self._lib = _load_shim()
        self._handle: int | None = None
        self._lock = threading.Lock()
        self._error: str | None = None
        self._session_handle: str | None = None
        self._starting = False
        atexit.register(self.stop)

    @property
    def available(self) -> bool:
        return self._lib is not None

    def ready(self) -> bool:
        with self._lock:
            if self._lib is None or not self._handle:
                return False
            return bool(self._lib.fc_eis_ready(self._handle))

    def kbd_ready(self) -> bool:
        with self._lock:
            if self._lib is None or not self._handle:
                return False
            return bool(self._lib.fc_eis_kbd_ready(self._handle))

    def type_text(self, text: str) -> bool:
        """Type Unicode text via the EIS server's active XKB keymap (<0.5 ms). Returns False on fallback."""
        if not text:
            return False
        cps = [ord(ch) for ch in text]
        arr = (ctypes.c_uint32 * len(cps))(*cps)
        with self._lock:
            if self._lib is None or not self._handle:
                return False
            return self._lib.fc_eis_type_utf32(self._handle, arr, len(cps)) == 0

    def status(self) -> dict:
        return {
            "available": self.available,
            "ready": self.ready(),
            "kbd_ready": self.kbd_ready(),
            "has_restore_token": _EIS_TOKEN_FILE.exists(),
            "error": self._error,
        }

    def start(self, timeout_s: float = 15.0) -> bool:
        if self._lib is None:
            self._error = "libfast_cu_eis.so not built"
            return False
        if self.ready():
            return True
        if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
            self._error = "DBUS_SESSION_BUS_ADDRESS not set"
            return False
        with self._lock:
            if self._starting:
                return False
            self._starting = True
        self._error = None
        done = threading.Event()
        abandoned = threading.Event()
        fd_lock = threading.Lock()
        result: dict[str, str | int | None] = {"fd": None, "error": None, "session": None}

        def _worker() -> None:
            ctx = None
            pushed = False
            try:
                import gi

                gi.require_version("Gio", "2.0")
                from gi.repository import Gio, GLib

                ctx = GLib.MainContext.new()
                ctx.push_thread_default()
                pushed = True
                bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
                sender = bus.get_unique_name().lstrip(":").replace(".", "_")
                loop = GLib.MainLoop(ctx)
                run_tok = f"{os.getpid()}_{time.time_ns()}"

                def _call_portal(method: str, params: GLib.Variant, token: str, on_resp) -> None:
                    req_path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
                    sub_id = [0]

                    def _cb(_conn, _snd, _path, _iface, _sig, p, _ud):
                        code, res = p.unpack()
                        if sub_id[0]:
                            bus.signal_unsubscribe(sub_id[0])
                            sub_id[0] = 0
                        on_resp(int(code), res)

                    sub_id[0] = bus.signal_subscribe(
                        "org.freedesktop.portal.Desktop",
                        "org.freedesktop.portal.Request",
                        "Response",
                        req_path,
                        None,
                        Gio.DBusSignalFlags.NONE,
                        _cb,
                        None,
                    )
                    try:
                        bus.call_sync(
                            "org.freedesktop.portal.Desktop",
                            "/org/freedesktop/portal/desktop",
                            "org.freedesktop.portal.RemoteDesktop",
                            method,
                            params,
                            None,
                            Gio.DBusCallFlags.NONE,
                            -1,
                            None,
                        )
                    except Exception:
                        if sub_id[0]:
                            bus.signal_unsubscribe(sub_id[0])
                            sub_id[0] = 0
                        raise

                def _on_start(code: int, res: dict) -> None:
                    if code != 0:
                        result["error"] = f"RemoteDesktop Start rejected (code={code})"
                        done.set()
                        loop.quit()
                        return
                    rtok = res.get("restore_token")
                    if isinstance(rtok, str) and rtok.strip():
                        _save_token(rtok)
                    try:
                        reply, fd_list = bus.call_with_unix_fd_list_sync(
                            "org.freedesktop.portal.Desktop",
                            "/org/freedesktop/portal/desktop",
                            "org.freedesktop.portal.RemoteDesktop",
                            "ConnectToEIS",
                            GLib.Variant("(oa{sv})", (result["session"], {})),
                            None,
                            Gio.DBusCallFlags.NONE,
                            -1,
                            None,
                            None,
                        )
                        fd_idx = reply.unpack()[0]
                        got_fd = int(fd_list.get(fd_idx))
                        close_now = False
                        with fd_lock:
                            if abandoned.is_set():
                                close_now = True
                            else:
                                result["fd"] = got_fd
                        if close_now:
                            try:
                                os.close(got_fd)
                            except OSError:
                                pass
                    except Exception as exc:
                        result["error"] = f"ConnectToEIS failed: {exc}"
                    done.set()
                    loop.quit()

                def _on_select(code: int, _res: dict) -> None:
                    if code != 0:
                        result["error"] = f"RemoteDesktop SelectDevices rejected (code={code})"
                        done.set()
                        loop.quit()
                        return
                    tok = f"fc_eis_start_{run_tok}"
                    _call_portal(
                        "Start",
                        GLib.Variant("(osa{sv})", (result["session"], "", {"handle_token": GLib.Variant("s", tok)})),
                        tok,
                        _on_start,
                    )

                def _on_create(code: int, res: dict) -> None:
                    if code != 0:
                        result["error"] = f"RemoteDesktop CreateSession rejected (code={code})"
                        done.set()
                        loop.quit()
                        return
                    result["session"] = res.get("session_handle")
                    tok = f"fc_eis_sel_{run_tok}"
                    opts = {
                        "handle_token": GLib.Variant("s", tok),
                        "types": GLib.Variant("u", 1 | 2),  # KEYBOARD | POINTER
                        "persist_mode": GLib.Variant("u", 2),
                    }
                    if _EIS_TOKEN_FILE.exists():
                        saved = _EIS_TOKEN_FILE.read_text(encoding="utf-8").strip()
                        if saved:
                            opts["restore_token"] = GLib.Variant("s", saved)
                    _call_portal(
                        "SelectDevices",
                        GLib.Variant("(oa{sv})", (result["session"], opts)),
                        tok,
                        _on_select,
                    )

                ctok = f"fc_eis_cr_{run_tok}"
                _call_portal(
                    "CreateSession",
                    GLib.Variant(
                        "(a{sv})",
                        (
                            {
                                "handle_token": GLib.Variant("s", ctok),
                                "session_handle_token": GLib.Variant("s", f"fc_eis_{run_tok}"),
                            },
                        ),
                    ),
                    ctok,
                    _on_create,
                )
                timeout_src = GLib.timeout_source_new(int(max(1.0, timeout_s) * 1000))

                def _give_up(*_args: Any) -> bool:
                    done.set()
                    loop.quit()
                    return False  # once

                timeout_src.set_callback(_give_up)
                timeout_src.attach(ctx)
                loop.run()
            except Exception as exc:
                result["error"] = str(exc)
                done.set()
            finally:
                if pushed and ctx is not None:
                    try:
                        ctx.pop_thread_default()
                    except Exception:
                        pass

        t = threading.Thread(target=_worker, name="fast-cu-eis-portal", daemon=True)
        eis_fd: int | None = None
        try:
            t.start()
            if not done.wait(timeout=timeout_s + 1.0):
                with fd_lock:
                    abandoned.set()
                    late_fd = result.get("fd")
                    result["fd"] = None
                if isinstance(late_fd, int) and late_fd >= 0:
                    try:
                        os.close(late_fd)
                    except OSError:
                        pass
            if result["error"]:
                self._error = str(result["error"])
                with fd_lock:
                    raw_fd = result.get("fd")
                    result["fd"] = None
                if isinstance(raw_fd, int) and raw_fd >= 0:
                    try:
                        os.close(raw_fd)
                    except OSError:
                        pass
                return False
            with fd_lock:
                raw_fd = result.get("fd")
                result["fd"] = None
            if not isinstance(raw_fd, int) or raw_fd < 0:
                self._error = "Timed out waiting for RemoteDesktop EIS fd"
                return False
            eis_fd = raw_fd
            with self._lock:
                if self._handle:
                    self._lib.fc_eis_close(self._handle)
                self._handle = self._lib.fc_eis_open_fd(eis_fd, 2500)
                eis_fd = None  # ownership transferred to fc_eis_open_fd (which closes on error)
                self._session_handle = str(result["session"]) if result["session"] else None
            if not self.ready():
                with self._lock:
                    if self._handle:
                        try:
                            self._lib.fc_eis_close(self._handle)
                        except Exception:
                            pass
                        self._handle = None
                self._error = "EIS connected but absolute pointer device not resumed"
                return False
            self._error = None
            return True
        finally:
            if isinstance(eis_fd, int) and eis_fd >= 0:
                try:
                    os.close(eis_fd)
                except OSError:
                    pass
            with self._lock:
                self._starting = False

    def move_abs(self, x: float, y: float) -> bool:
        with self._lock:
            if self._lib is None or not self._handle:
                return False
            return self._lib.fc_eis_move_abs(self._handle, float(x), float(y)) == 0

    def button(self, button: str, down: bool) -> bool:
        code = _BTN_CODES.get(button.lower(), 0x110)
        with self._lock:
            if self._lib is None or not self._handle:
                return False
            return self._lib.fc_eis_button(self._handle, code, 1 if down else 0) == 0

    def key(self, evdev_code: int, down: bool) -> bool:
        with self._lock:
            if self._lib is None or not self._handle:
                return False
            return self._lib.fc_eis_key(self._handle, int(evdev_code), 1 if down else 0) == 0

    def move_and_click(
        self,
        x: float,
        y: float,
        button: str = "left",
        count: int = 1,
        hold_ms: int = 2,
        gap_ms: int = 4,
    ) -> bool:
        code = _BTN_CODES.get(button.lower(), 0x110)
        with self._lock:
            if self._lib is None or not self._handle:
                return False
            return (
                self._lib.fc_eis_move_and_click(
                    self._handle,
                    float(x),
                    float(y),
                    code,
                    int(count),
                    int(hold_ms),
                    int(gap_ms),
                )
                == 0
            )

    def scroll(self, dx: int = 0, dy: int = 0) -> bool:
        with self._lock:
            if self._lib is None or not self._handle:
                return False
            return self._lib.fc_eis_scroll_discrete(self._handle, int(dx), int(dy)) == 0

    def stop(self) -> None:
        with self._lock:
            if self._lib is not None and self._handle:
                try:
                    self._lib.fc_eis_close(self._handle)
                except Exception:
                    pass
            self._handle = None
