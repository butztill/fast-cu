"""Optional Wayland EIS (libei-1.0) absolute pointer backend for fast-cu.

Eliminates the 45-75 ms closed-loop EV_REL warping on KDE Plasma 6 Wayland by
sending single-frame `ei_device_pointer_motion_absolute` events (<0.1 ms).

Enable with `FAST_CU_INPUT=eis`. Requires one-time KDE RemoteDesktop consent,
which is persisted via `restore_token` in `~/.cache/fast-cu/eis_restore_token`.
Falls back transparently to /dev/uinput whenever unavailable or not ready.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import os
import queue
import threading
from pathlib import Path

from .portal import KEYBOARD_AND_POINTER, UNTIL_REVOKED, Portal, PortalError
from .quiet import ignored, quietly

_BTN_CODES = {
    "left": 0x110,  # BTN_LEFT
    "right": 0x111,  # BTN_RIGHT
    "middle": 0x112,  # BTN_MIDDLE
}

_EIS_TOKEN_FILE = Path.home() / ".cache" / "fast-cu" / "eis_restore_token"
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
        ignored("load the input library")
        return None


def _ask_for_socket(timeout_s: float) -> int:
    """Ask the portal for a connection that takes input.

    A thread of its own does it, because a call that the portal does not even take cannot be ended from outside."""
    answers: queue.SimpleQueue[int | Exception] = queue.SimpleQueue()
    given_up = threading.Event()

    def _ask() -> None:
        try:
            with Portal("RemoteDesktop", timeout_s) as portal:
                try:
                    portal.open_session("fc_eis")
                    portal.ask("SelectDevices", _EIS_TOKEN_FILE, types=("u", KEYBOARD_AND_POINTER), persist_mode=("u", UNTIL_REVOKED))
                    portal.start(_EIS_TOKEN_FILE)
                    answers.put(portal.eis_socket())
                except Exception:
                    portal.close_session()  # with the question that nobody answered; otherwise it stays open for the socket
                    raise
        except Exception as exc:
            answers.put(exc)
        if given_up.is_set():
            _close_late_answer()

    def _close_late_answer() -> None:
        with contextlib.suppress(queue.Empty):
            if isinstance(late := answers.get_nowait(), int):
                os.close(late)

    threading.Thread(target=_ask, name="fast-cu-eis-portal", daemon=True).start()
    try:
        answer = answers.get(timeout=timeout_s + 1.0)
    except queue.Empty:
        given_up.set()
        _close_late_answer()
        raise PortalError("Timed out waiting for RemoteDesktop EIS fd") from None
    if isinstance(answer, Exception):
        raise answer
    return answer


class EisPointer:
    """Thread-safe wrapper around libfast_cu_eis.so + XDG RemoteDesktop portal."""

    def __init__(self) -> None:
        self._lib = _load_shim()
        self._handle: int | None = None
        self._lock = threading.Lock()
        self._error: str | None = None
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
        try:
            fd = _ask_for_socket(timeout_s)
            with self._lock:
                if self._handle:
                    self._lib.fc_eis_close(self._handle)
                self._handle = self._lib.fc_eis_open_fd(fd, 2500)  # the socket is now its own; it closes it on an error too
            if not self.ready():
                self._close_handle()
                raise PortalError("EIS connected but absolute pointer device not resumed")
            self._error = None
            return True
        except Exception as exc:
            self._error = str(exc)
            return False
        finally:
            with self._lock:
                self._starting = False

    def _close_handle(self) -> None:
        with self._lock:
            handle, self._handle = self._handle, None
            if self._lib is not None and handle:
                with quietly("close the EIS connection"):
                    self._lib.fc_eis_close(handle)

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
        self._close_handle()
