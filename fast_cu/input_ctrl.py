"""Persistent /dev/uinput absolute pointer & keyboard controller (sub-ms kernel events)."""

from __future__ import annotations

import functools
import inspect
import json
import math
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

from . import keymap
from .quiet import ignored, quietly
from .timing import PROFILES, Timing

UINPUT_MAX = 65535
_LAYOUT_RETRY_S = 5.0  # a captured window matches no monitor; do not ask kscreen-doctor before every action

BUTTON_MAP = {
    "left": "BTN_LEFT",
    "right": "BTN_RIGHT",
    "middle": "BTN_MIDDLE",
}

KEY_ALIASES = {
    "ctrl": "KEY_LEFTCTRL",
    "control": "KEY_LEFTCTRL",
    "alt": "KEY_LEFTALT",
    "shift": "KEY_LEFTSHIFT",
    "super": "KEY_LEFTMETA",
    "meta": "KEY_LEFTMETA",
    "win": "KEY_LEFTMETA",
    "enter": "KEY_ENTER",
    "return": "KEY_ENTER",
    "esc": "KEY_ESC",
    "escape": "KEY_ESC",
    "tab": "KEY_TAB",
    "space": "KEY_SPACE",
    "backspace": "KEY_BACKSPACE",
    "delete": "KEY_DELETE",
    "up": "KEY_UP",
    "down": "KEY_DOWN",
    "left": "KEY_LEFT",
    "right": "KEY_RIGHT",
    "home": "KEY_HOME",
    "end": "KEY_END",
    "pageup": "KEY_PAGEUP",
    "pagedown": "KEY_PAGEDOWN",
    "kpdot": "KEY_KPDOT",
    "kpminus": "KEY_KPMINUS",
    "kpplus": "KEY_KPPLUS",
    "kpenter": "KEY_KPENTER",
    "kpslash": "KEY_KPSLASH",
    "kpasterisk": "KEY_KPASTERISK",
    "kp0": "KEY_KP0",
    "kp1": "KEY_KP1",
    "kp2": "KEY_KP2",
    "kp3": "KEY_KP3",
    "kp4": "KEY_KP4",
    "kp5": "KEY_KP5",
    "kp6": "KEY_KP6",
    "kp7": "KEY_KP7",
    "kp8": "KEY_KP8",
    "kp9": "KEY_KP9",
}

CHAR_NAMES = {
    "plus": "+",
    "minus": "-",
    "dot": ".",
    "period": ".",
    "comma": ",",
    "slash": "/",
    "backslash": "\\",
    "equal": "=",
    "semicolon": ";",
    "apostrophe": "'",
    "grave": "`",
}

# For a layout that cannot be read. The keypad signs are the same on every layout, the rest are the US positions.
_CHAR_FALLBACK = {
    "+": "KEY_KPPLUS",
    "-": "KEY_KPMINUS",
    "*": "KEY_KPASTERISK",
    "/": "KEY_KPSLASH",
    ".": "KEY_DOT",
    ",": "KEY_COMMA",
    "\\": "KEY_BACKSLASH",
    "=": "KEY_EQUAL",
    ";": "KEY_SEMICOLON",
    "'": "KEY_APOSTROPHE",
    "`": "KEY_GRAVE",
    "[": "KEY_LEFTBRACE",
    "]": "KEY_RIGHTBRACE",
}

NUMPAD_CHAR_MAP = {
    "0": "KEY_0",
    "1": "KEY_1",
    "2": "KEY_2",
    "3": "KEY_3",
    "4": "KEY_4",
    "5": "KEY_5",
    "6": "KEY_6",
    "7": "KEY_7",
    "8": "KEY_8",
    "9": "KEY_9",
    ".": "KEY_DOT",
    "-": "KEY_KPMINUS",
    "+": "KEY_KPPLUS",
    "/": "KEY_KPSLASH",
    "*": "KEY_KPASTERISK",
}


def split_combo(combo: str) -> list[str]:
    """The keys of a chord in lower case. A "+" with nothing before it is the plus key: "ctrl++", "+"."""
    parts = [p.strip().lower() for p in combo.split("+")]
    if len(parts) > 1 and not parts[-1] and not parts[-2]:
        parts[-1] = "+"
    return [p for p in parts if p]


def _interpolate_polyline(
    points: list[tuple[int, int]],
    interpolate_px: float = 0.0,
) -> list[tuple[int, int, bool]]:
    """Expand a polyline into (x, y, is_corner) samples, subdividing segments longer than interpolate_px."""
    if not points:
        return []
    step = max(0.0, float(interpolate_px))
    out: list[tuple[int, int, bool]] = [(int(points[0][0]), int(points[0][1]), True)]
    for i in range(1, len(points)):
        x0, y0 = out[-1][0], out[-1][1]
        x1, y1 = int(points[i][0]), int(points[i][1])
        if step > 0.0:
            dx = x1 - x0
            dy = y1 - y0
            dist = (dx * dx + dy * dy) ** 0.5
            n = int(dist // step)
            for k in range(1, n):
                t = k / float(n)
                out.append((int(round(x0 + dx * t)), int(round(y0 + dy * t)), False))
        out.append((x1, y1, True))
    return out


def _locked(fn):
    """Serialize device opening: the server warms devices in a thread while a first batch may open them too."""

    def wrapper(self, *a, **k):
        with self._open_lock:
            return fn(self, *a, **k)

    return wrapper


def _mouse_units(px: float, gain: float) -> int:
    """What to send so that a cursor that moves `gain` pixels per unit goes `px`. At least 1 if there is a pixel to go."""
    return int(round(px / gain)) or (int(math.copysign(1, px)) if abs(px) > 1.0 else 0)


class _EisKbd:
    """Thin evdev-like adapter over an active EIS keyboard device."""

    __slots__ = ("_eis",)

    def __init__(self, eis) -> None:
        self._eis = eis

    def write(self, _ev_type: int, code: int, value: int) -> None:
        self._eis.key(code, value != 0)

    def syn(self) -> None:
        pass


def _gated(kind: str):
    """Ask UInputController.gate (set by the server) before producing input; it raises to refuse.

    x/y is where a pointer action starts (None: at the pointer), dx/dy how far it drags, all in capture pixels.
    An input made of others asks again for each (`nested`), because windows can move before the button goes down.
    """

    def deco(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(self, *a, **k):
            if self.gate is None:
                return fn(self, *a, **k)
            args = sig.bind(self, *a, **k)
            args.apply_defaults()
            v = args.arguments
            x, y, dx, dy = v.get("x", v.get("start_x")), v.get("y", v.get("start_y")), 0, 0
            if kind == "drag":
                dx, dy = v.get("dx", 0), v.get("dy", 0)
                if points := v.get("points"):
                    x, y = points[0]
                    dx, dy = points[-1][0] - x, points[-1][1] - y
            outer, me = self._gated_in, threading.get_ident()
            self.gate(
                kind, x=x, y=y, dx=dx, dy=dy, combo=str(v.get("combo", "")), button=str(v.get("button", "left")).lower(), nested=outer == me
            )
            self._gated_in = me
            try:
                return fn(self, *a, **k)
            finally:
                self._gated_in = outer

        return wrapper

    return deco


class UInputController:
    """Keeps a single virtual absolute pointer + keyboard open for zero-overhead input."""

    gate: Callable[..., None] | None = None  # asked before every input, see _gated

    def __init__(self, screen_width: int = 1920, screen_height: int = 1080) -> None:
        self._open_lock = threading.RLock()
        self._screen_w = max(1, screen_width)
        self._screen_h = max(1, screen_height)
        self._offset_x = 0
        self._offset_y = 0
        self._logical_w = self._screen_w
        self._logical_h = self._screen_h
        self._capture_w = self._screen_w
        self._capture_h = self._screen_h
        self._layout_detected = False
        self.layout_ambiguous = False
        self._layout_miss: tuple[int, int, float] | None = None  # capture size no monitor matched, and when
        self._ui: Any = None
        self._rel_ui: Any = None
        self._pen_ui: Any = None
        self._ecodes: Any = None
        self._error: str | None = None
        self._held_ui_keys: set[int] = set()
        self._held_rel_btns: set[int] = set()
        self.last_click_ts: float = 0.0  # monotonic time of last mouse-button release
        self.timing: Timing = PROFILES["balanced"]  # set per batch from the profile; see timing.py
        self._get_cursor_pos = None
        self._wait_cursor_pos = None
        self._get_cursor_seq: Callable[[], int] | None = None
        self._eis: Any = None
        self._gated_in: int | None = None  # thread inside a gated method
        self._last_move: tuple[int, int, float] | None = None  # logical target and time of the last pointer move

    def set_cursor_provider(self, get_fn, wait_fn=None) -> None:
        """Register a live desktop cursorPos reader so dual-monitor moves use closed-loop EV_REL."""
        self._get_cursor_pos = get_fn
        self._wait_cursor_pos = wait_fn

    def set_screen_size(self, width: int, height: int) -> None:
        if width > 0 and height > 0 and not self._layout_detected:
            self._screen_w = width
            self._screen_h = height
            self._logical_w = width
            self._logical_h = height
            self._capture_w = width
            self._capture_h = height

    def set_monitor_mapping(
        self,
        desktop_w: int,
        desktop_h: int,
        offset_x: int = 0,
        offset_y: int = 0,
        logical_w: int | None = None,
        logical_h: int | None = None,
        capture_w: int | None = None,
        capture_h: int | None = None,
    ) -> None:
        """Map captured monitor pixels into the combined multi-monitor desktop space."""
        self._screen_w = max(1, int(desktop_w))
        self._screen_h = max(1, int(desktop_h))
        self._offset_x = int(offset_x)
        self._offset_y = int(offset_y)
        self._logical_w = max(1, int(logical_w if logical_w is not None else desktop_w))
        self._logical_h = max(1, int(logical_h if logical_h is not None else desktop_h))
        self._capture_w = max(1, int(capture_w if capture_w is not None else self._logical_w))
        self._capture_h = max(1, int(capture_h if capture_h is not None else self._logical_h))
        self._layout_detected = True

    def detect_kde_layout(self, capture_w: int, capture_h: int, position: tuple[int, int] | None = None) -> bool:
        """Detect total virtual desktop bounds and matching output offset via kscreen-doctor.

        `position` is the logical top left of the captured screen; it tells monitors of the same size apart."""
        bin_path = shutil.which("kscreen-doctor")
        if not bin_path or capture_w <= 0 or capture_h <= 0:
            return False
        miss = self._layout_miss
        if miss and miss[:2] == (capture_w, capture_h) and time.monotonic() - miss[2] < _LAYOUT_RETRY_S:
            return False
        try:
            proc = subprocess.run([bin_path, "-j"], capture_output=True, text=True, timeout=2.0, check=False)
            if proc.returncode != 0 or not proc.stdout.strip():
                return False
            data = json.loads(proc.stdout)
        except Exception:
            ignored("read the screen layout with kscreen-doctor")
            return False

        outputs = [o for o in data.get("outputs", []) if o.get("connected") and o.get("enabled")]
        if not outputs:
            return False

        max_x = 0
        max_y = 0
        matches = []
        for o in outputs:
            pos = o.get("pos") or {}
            ox = int(pos.get("x", 0))
            oy = int(pos.get("y", 0))
            scale = float(o.get("scale", 1.0) or 1.0)
            size = o.get("size") or {}
            cur_mode_id = o.get("currentModeId")
            phys_w = int(size.get("width", 0))
            phys_h = int(size.get("height", 0))
            for m in o.get("modes", []):
                if m.get("id") == cur_mode_id and m.get("size"):
                    phys_w = int(m["size"].get("width", phys_w))
                    phys_h = int(m["size"].get("height", phys_h))
                    break
            lw = max(1, int(round(phys_w / scale))) if phys_w else int(size.get("width", 0))
            lh = max(1, int(round(phys_h / scale))) if phys_h else int(size.get("height", 0))
            max_x = max(max_x, ox + lw)
            max_y = max(max_y, oy + lh)
            if (capture_w, capture_h) in ((phys_w, phys_h), (lw, lh)):
                matches.append((ox, oy, lw, lh, capture_w, capture_h))
        matched = next((m for m in matches if m[:2] == position), matches[0] if matches else None)
        self.layout_ambiguous = matched is not None and len(matches) > 1 and matched[:2] != position

        if (
            matched is None
            and len(outputs) > 1
            and max_x > 0
            and max_y > 0
            and (
                abs(capture_w - max_x) <= 2
                and abs(capture_h - max_y) <= 2
                or capture_h > 0
                and max_y > 0
                and abs((capture_w / capture_h) - (max_x / max_y)) <= 0.02
            )
        ):
            matched = (0, 0, max_x, max_y, capture_w, capture_h)

        if matched is None or max_x <= 0 or max_y <= 0:
            self._layout_miss = (capture_w, capture_h, time.monotonic())
            return False
        ox, oy, lw, lh, cw, ch = matched
        self.set_monitor_mapping(
            desktop_w=max_x,
            desktop_h=max_y,
            offset_x=ox,
            offset_y=oy,
            logical_w=lw,
            logical_h=lh,
            capture_w=cw,
            capture_h=ch,
        )
        return True

    @property
    def available(self) -> bool:
        return os.access("/dev/uinput", os.W_OK)

    def status(self) -> dict:
        return {
            "uinput_writable": self.available,
            **(
                {
                    "warning": "several monitors have this size and the desktop does not say which one is captured: clicks may land on the other one"
                }
                if self.layout_ambiguous
                else {}
            ),
            "open": self._ui is not None,
            "relmouse_open": self._rel_ui is not None,
            "pen_open": self._pen_ui is not None,
            "screen_width": self._screen_w,
            "screen_height": self._screen_h,
            "layout_detected": self._layout_detected,
            "output_offset": [self._offset_x, self._offset_y],
            "output_logical_size": [self._logical_w, self._logical_h],
            "capture_size": [self._capture_w, self._capture_h],
            "error": self._error,
        }

    @_locked
    def _ensure_open(self) -> bool:
        if self._ui is not None:
            return True
        if not self.available:
            self._error = "/dev/uinput is not writable"
            return False
        try:
            from evdev import AbsInfo, UInput, ecodes

            keys = [ecodes.BTN_LEFT, ecodes.BTN_RIGHT, ecodes.BTN_MIDDLE]
            for name in dir(ecodes):
                if name.startswith("KEY_"):
                    val = getattr(ecodes, name)
                    if isinstance(val, int) and val < 256:
                        keys.append(val)
            caps = {
                ecodes.EV_KEY: sorted(set(keys)),
                ecodes.EV_ABS: [
                    (ecodes.ABS_X, AbsInfo(0, 0, UINPUT_MAX, 0, 0, 0)),
                    (ecodes.ABS_Y, AbsInfo(0, 0, UINPUT_MAX, 0, 0, 0)),
                ],
                ecodes.EV_REL: [ecodes.REL_WHEEL, ecodes.REL_HWHEEL],
            }
            self._ui = UInput(caps, name="fast-cu-virtual-input")
            self._ecodes = ecodes
            self._error = None
            time.sleep(0.05)  # brief settle for compositor registration
            self._ensure_rel_open()  # best-effort: route keys through the click device
            return True
        except Exception as exc:
            self._error = str(exc)
            return False

    def _kbd(self):
        """Keyboard sink: prefer the active EIS keyboard (same FIFO as eis_xkb/clicks), else relmouse/abs uinput."""
        if self._eis is not None and self._eis.kbd_ready():
            return _EisKbd(self._eis)
        return self._rel_ui if self._rel_ui is not None else self._ui

    @_locked
    def _ensure_rel_open(self) -> bool:
        """Open a dedicated relative mouse device so Wayland/KWin honours pointer locks & scrubbing."""
        if self._rel_ui is not None:
            return True
        if not self.available:
            self._error = "/dev/uinput is not writable"
            return False
        try:
            from evdev import UInput, ecodes

            # Keyboard keys live on the SAME device as the relative mouse so click -> type is a
            # single in-kernel FIFO (no cross-device ordering race in libinput/KWin).
            keys = [ecodes.BTN_LEFT, ecodes.BTN_RIGHT, ecodes.BTN_MIDDLE]
            for name in dir(ecodes):
                if name.startswith("KEY_"):
                    val = getattr(ecodes, name)
                    if isinstance(val, int) and val < 256:
                        keys.append(val)
            caps = {
                ecodes.EV_KEY: sorted(set(keys)),
                ecodes.EV_REL: [ecodes.REL_X, ecodes.REL_Y, ecodes.REL_WHEEL, ecodes.REL_HWHEEL],
            }
            self._rel_ui = UInput(caps, name="fast-cu-virtual-relmouse")
            self._ecodes = ecodes
            self._error = None
            time.sleep(0.05)
            return True
        except Exception as exc:
            self._error = str(exc)
            return False

    @_locked
    def _ensure_pen_open(self) -> bool:
        """Open a dedicated virtual tablet pen device (leaves user's mouse cursor in place on KDE Wayland)."""
        if self._pen_ui is not None:
            return True
        if not self.available:
            self._error = "/dev/uinput is not writable"
            return False
        try:
            from evdev import AbsInfo, UInput, ecodes

            caps = {
                ecodes.EV_KEY: [ecodes.BTN_TOOL_PEN, ecodes.BTN_TOUCH, ecodes.BTN_STYLUS, ecodes.BTN_STYLUS2],
                ecodes.EV_ABS: [
                    (ecodes.ABS_X, AbsInfo(0, 0, UINPUT_MAX, 0, 0, 0)),
                    (ecodes.ABS_Y, AbsInfo(0, 0, UINPUT_MAX, 0, 0, 0)),
                    (ecodes.ABS_PRESSURE, AbsInfo(0, 0, 1024, 0, 0, 0)),
                ],
            }
            self._pen_ui = UInput(
                caps,
                name="fast-cu-virtual-pen",
                input_props=[ecodes.INPUT_PROP_DIRECT],
            )
            self._ecodes = ecodes
            self._error = None
            time.sleep(0.05)
            return True
        except Exception as exc:
            self._error = str(exc)
            return False

    @_gated("click")
    def pen_tap(self, x: int, y: int, count: int = 1) -> dict:
        """Tap via virtual stylus without moving the user's mouse pointer (KDE Wayland)."""
        if not self._ensure_pen_open():
            return {"ok": False, "error": self._error}
        e = self._ecodes
        ax, ay = self._to_abs(x, y)
        self._pen_ui.write(e.EV_KEY, e.BTN_TOOL_PEN, 1)
        self._pen_ui.write(e.EV_ABS, e.ABS_X, ax)
        self._pen_ui.write(e.EV_ABS, e.ABS_Y, ay)
        self._pen_ui.write(e.EV_ABS, e.ABS_PRESSURE, 0)
        self._pen_ui.syn()
        try:
            time.sleep(0.01)
            for _ in range(max(1, min(10, int(count)))):
                self._pen_ui.write(e.EV_ABS, e.ABS_PRESSURE, 512)
                self._pen_ui.write(e.EV_KEY, e.BTN_TOUCH, 1)
                self._pen_ui.syn()
                time.sleep(0.015)
                self._pen_ui.write(e.EV_ABS, e.ABS_PRESSURE, 0)
                self._pen_ui.write(e.EV_KEY, e.BTN_TOUCH, 0)
                self._pen_ui.syn()
                time.sleep(0.01)
        finally:
            self._pen_ui.write(e.EV_KEY, e.BTN_TOOL_PEN, 0)
            self._pen_ui.write(e.EV_KEY, e.BTN_TOUCH, 0)
            self._pen_ui.write(e.EV_ABS, e.ABS_PRESSURE, 0)
            self._pen_ui.syn()
        self.last_click_ts = time.monotonic()
        return {"ok": True, "x": x, "y": y, "count": count, "method": "uinput_pen"}

    @_gated("drag")
    def pen_stroke(
        self,
        points: list[tuple[int, int]],
        step_delay_ms: float = 2.0,
        interpolate_px: float = 0.0,
        corner_dwell_ms: float = 0.0,
        end_dwell_ms: float = 15.0,
        post_release_ms: float = 40.0,
        cancel_check: object | None = None,
    ) -> dict:
        """Draw a smooth stroke via virtual stylus without moving the user's mouse pointer."""
        if not points or len(points) < 2:
            return {"ok": False, "error": "need at least 2 points"}
        if not self._ensure_pen_open():
            return {"ok": False, "error": self._error}
        e = self._ecodes
        delay_s = max(0.0, float(step_delay_ms) / 1000.0)
        corner_s = max(0.0, float(corner_dwell_ms) / 1000.0)
        end_s = max(0.0, float(end_dwell_ms) / 1000.0)
        post_s = max(0.0, float(post_release_ms) / 1000.0)
        samples = _interpolate_polyline(points, interpolate_px)
        x0, y0, _ = samples[0]
        ax, ay = self._to_abs(x0, y0)
        cancelled = False
        try:
            self._pen_ui.write(e.EV_KEY, e.BTN_TOOL_PEN, 1)
            self._pen_ui.write(e.EV_ABS, e.ABS_X, ax)
            self._pen_ui.write(e.EV_ABS, e.ABS_Y, ay)
            self._pen_ui.write(e.EV_ABS, e.ABS_PRESSURE, 0)
            self._pen_ui.syn()
            time.sleep(0.01)
            self._pen_ui.write(e.EV_ABS, e.ABS_PRESSURE, 640)
            self._pen_ui.write(e.EV_KEY, e.BTN_TOUCH, 1)
            self._pen_ui.syn()
            if corner_s > 0:
                time.sleep(corner_s)
            for px, py, is_corner in samples[1:]:
                if callable(cancel_check) and cancel_check():
                    cancelled = True
                    break
                ax, ay = self._to_abs(px, py)
                self._pen_ui.write(e.EV_ABS, e.ABS_X, ax)
                self._pen_ui.write(e.EV_ABS, e.ABS_Y, ay)
                self._pen_ui.syn()
                if is_corner and corner_s > 0:
                    time.sleep(corner_s)
                elif delay_s > 0:
                    time.sleep(delay_s)
            if not cancelled and end_s > 0:
                time.sleep(end_s)
        finally:
            try:
                self._pen_ui.write(e.EV_ABS, e.ABS_PRESSURE, 0)
                self._pen_ui.write(e.EV_KEY, e.BTN_TOUCH, 0)
                self._pen_ui.write(e.EV_KEY, e.BTN_TOOL_PEN, 0)
                self._pen_ui.syn()
            except Exception:
                ignored("lift the pen")
        self.last_click_ts = time.monotonic()
        if post_s > 0 and not cancelled:
            time.sleep(post_s)
        if cancelled:
            return {"ok": False, "paused": True, "cancelled": True, "method": "uinput_pen"}
        return {"ok": True, "points": len(samples), "method": "uinput_pen"}

    def _to_abs(self, x: int, y: int) -> tuple[int, int]:
        lx = self._offset_x + (x / max(1, self._capture_w)) * self._logical_w
        ly = self._offset_y + (y / max(1, self._capture_h)) * self._logical_h
        ax = int(round(max(0.0, min(float(self._screen_w - 1), lx)) / max(1, self._screen_w - 1) * UINPUT_MAX))
        ay = int(round(max(0.0, min(float(self._screen_h - 1), ly)) / max(1, self._screen_h - 1) * UINPUT_MAX))
        return ax, ay

    def _to_logical(self, x: int, y: int) -> tuple[int, int]:
        lx = self._offset_x + (x / max(1, self._capture_w)) * self._logical_w
        ly = self._offset_y + (y / max(1, self._capture_h)) * self._logical_h
        return (
            int(round(max(0.0, min(float(self._screen_w - 1), lx)))),
            int(round(max(0.0, min(float(self._screen_h - 1), ly)))),
        )

    def to_capture(self, lx: float, ly: float) -> tuple[int, int]:
        """Logical desktop position as a pixel of the captured picture (may lie outside it, on another monitor)."""
        return (
            int(round((lx - self._offset_x) * self._capture_w / max(1, self._logical_w))),
            int(round((ly - self._offset_y) * self._capture_h / max(1, self._logical_h))),
        )

    def cursor(self) -> tuple[int, int] | None:
        """Logical pointer position. KWin reports a move a few ms late, so right after one wait for the report."""
        pos = self._get_cursor_pos() if callable(self._get_cursor_pos) else None
        if pos is not None and self._last_move is not None:
            tx, ty, at = self._last_move
            while time.monotonic() - at < 0.05 and max(abs(pos[0] - tx), abs(pos[1] - ty)) > 2:
                time.sleep(0.002)
                pos = self._get_cursor_pos() or pos
        return pos

    def _move_via_rel_closed_loop(self, tx: int, ty: int, tol: int = 2, max_iters: int = 18) -> bool:
        """Move pointer to exact logical desktop (tx, ty) via EV_REL + KWin cursorPos feedback."""
        if not callable(self._get_cursor_pos) or not self._ensure_rel_open():
            return False
        cur = self._get_cursor_pos()
        if cur is None:
            return False
        e = self._ecodes
        for _ in range(max_iters):
            cx, cy = cur
            err_x = tx - cx
            err_y = ty - cy
            if abs(err_x) <= tol and abs(err_y) <= tol:
                return True
            # Adaptive step gain: cover long distances in 1-3 iterations while keeping final approach gentle
            dist = max(abs(err_x), abs(err_y))
            if dist > 80:
                gain = 0.85
                cap = 600.0
            else:
                gain = 0.65
                cap = 140.0
            step_x = int(round(max(-cap, min(cap, err_x * gain))))
            step_y = int(round(max(-cap, min(cap, err_y * gain))))
            if step_x == 0 and err_x != 0:
                step_x = 1 if err_x > 0 else -1
            if step_y == 0 and err_y != 0:
                step_y = 1 if err_y > 0 else -1
            cseq = self._get_cursor_seq() if callable(self._get_cursor_seq) else None
            self._rel_ui.write(e.EV_REL, e.REL_X, step_x)
            self._rel_ui.write(e.EV_REL, e.REL_Y, step_y)
            self._rel_ui.syn()
            if callable(self._wait_cursor_pos):
                nxt = self._wait_cursor_pos(0.012, cseq) if cseq is not None else self._wait_cursor_pos(0.012)
            else:
                time.sleep(0.004)
                nxt = self._get_cursor_pos()
            if nxt is None:
                return False
            cur = nxt
        # Final capped +/-1 micro-steps for sub-2px precision without oscillation
        for _ in range(6):
            err_x = tx - cur[0]
            err_y = ty - cur[1]
            if abs(err_x) <= tol and abs(err_y) <= tol:
                return True
            sx = (1 if err_x > 0 else -1) if abs(err_x) > tol else 0
            sy = (1 if err_y > 0 else -1) if abs(err_y) > tol else 0
            if sx == 0 and sy == 0:
                return True
            cseq = self._get_cursor_seq() if callable(self._get_cursor_seq) else None
            self._rel_ui.write(e.EV_REL, e.REL_X, sx)
            self._rel_ui.write(e.EV_REL, e.REL_Y, sy)
            self._rel_ui.syn()
            if callable(self._wait_cursor_pos):
                nxt = self._wait_cursor_pos(0.015, cseq) if cseq is not None else self._wait_cursor_pos(0.015)
            else:
                time.sleep(0.005)
                nxt = self._get_cursor_pos()
            if nxt is None:
                return False
            cur = nxt
        return abs(tx - cur[0]) <= tol and abs(ty - cur[1]) <= tol

    def set_eis_backend(self, eis_backend) -> None:
        self._eis = eis_backend

    @_gated("move")
    def move_to(self, x: int, y: int) -> dict:
        """Move pointer without clicking (prefers Wayland EIS <0.1ms when active, else EV_REL/EV_ABS)."""
        if self._eis is not None and self._eis.ready():
            tx, ty = self._to_logical(x, y) if self._layout_detected else (int(x), int(y))
            if self._eis.move_abs(tx, ty):
                self._last_move = (tx, ty, time.monotonic())
                return {"ok": True, "x": x, "y": y, "logical": [tx, ty], "method": "eis_abs"}
        if self._layout_detected and callable(self._get_cursor_pos):
            tx, ty = self._to_logical(x, y)
            if self._move_via_rel_closed_loop(tx, ty):
                return {"ok": True, "x": x, "y": y, "logical": [tx, ty], "method": "uinput_rel_closed_loop"}
        if not self._ensure_open():
            return {"ok": False, "error": self._error}
        e = self._ecodes
        ax, ay = self._to_abs(x, y)
        self._ui.write(e.EV_ABS, e.ABS_X, ax)
        self._ui.write(e.EV_ABS, e.ABS_Y, ay)
        self._ui.syn()
        self._last_move = (*self._to_logical(x, y), time.monotonic())
        return {"ok": True, "x": x, "y": y, "method": "uinput_move"}

    @_gated("scroll")
    def scroll(self, dy: int = 0, dx: int = 0, x: int | None = None, y: int | None = None) -> dict:
        """Send wheel scroll events (prefers Wayland EIS when active, else dedicated relmouse uinput)."""
        if x is not None and y is not None:
            self.move_to(x, y)
        if self._eis is not None and self._eis.ready() and self._eis.scroll(dx=int(dx), dy=int(dy)):
            return {"ok": True, "dx": int(dx), "dy": int(dy), "method": "eis_scroll"}
        if not self._ensure_rel_open():
            return {"ok": False, "error": self._error}
        e = self._ecodes
        if dy:
            self._rel_ui.write(e.EV_REL, e.REL_WHEEL, int(dy))
        if dx:
            self._rel_ui.write(e.EV_REL, e.REL_HWHEEL, int(dx))
        self._rel_ui.syn()
        return {"ok": True, "dx": int(dx), "dy": int(dy), "method": "uinput_relscroll"}

    def _emit_rel_deltas(
        self,
        dx: int,
        dy: int,
        steps: int = 12,
        step_delay_ms: float = 4.0,
        cancel_check: object | None = None,
    ) -> tuple[int, int, bool]:
        """Emit smooth cumulative-rounded REL_X/REL_Y deltas on _rel_ui."""
        e = self._ecodes
        n = max(1, int(steps))
        delay_s = max(0.0, float(step_delay_ms) / 1000.0)
        sent_x = 0
        sent_y = 0
        cancelled = False
        for i in range(1, n + 1):
            if callable(cancel_check) and cancel_check():
                cancelled = True
                break
            tx = int(round(dx * i / n))
            ty = int(round(dy * i / n))
            rx = tx - sent_x
            ry = ty - sent_y
            sent_x = tx
            sent_y = ty
            if rx:
                self._rel_ui.write(e.EV_REL, e.REL_X, rx)
            if ry:
                self._rel_ui.write(e.EV_REL, e.REL_Y, ry)
            self._rel_ui.syn()
            if delay_s > 0:
                time.sleep(delay_s)
        return sent_x, sent_y, cancelled

    @_gated("move")
    def move_relative(
        self,
        dx: int,
        dy: int,
        steps: int = 12,
        step_delay_ms: float = 4.0,
        cancel_check: object | None = None,
    ) -> dict:
        """Emit bare REL_X/REL_Y deltas on _rel_ui (3D camera look, pointer-locked games)."""
        if not self._ensure_rel_open():
            return {"ok": False, "error": self._error}
        sent_x, sent_y, cancelled = self._emit_rel_deltas(
            int(dx), int(dy), steps=steps, step_delay_ms=step_delay_ms, cancel_check=cancel_check
        )
        if cancelled:
            return {"ok": False, "paused": True, "cancelled": True, "dx": sent_x, "dy": sent_y, "method": "uinput_relmouse"}
        return {"ok": True, "dx": sent_x, "dy": sent_y, "steps": max(1, int(steps)), "method": "uinput_relmouse"}

    @_gated("click")
    def rel_button(
        self,
        button: str = "right",
        count: int = 1,
        hold_ms: int = 0,
        cancel_check: object | None = None,
    ) -> dict:
        """Click or hold a mouse button directly on _rel_ui with zero EV_ABS warping."""
        if not self._ensure_rel_open():
            return {"ok": False, "error": self._error}
        e = self._ecodes
        btn_code = getattr(e, BUTTON_MAP.get(button.lower(), "BTN_RIGHT"))
        n = max(1, min(20, int(count)))
        hold_s = max(0.0, min(10000.0, float(hold_ms)) / 1000.0)
        cancelled = False
        try:
            for idx in range(n):
                if callable(cancel_check) and cancel_check():
                    cancelled = True
                    break
                self._rel_ui.write(e.EV_KEY, btn_code, 1)
                self._rel_ui.syn()
                self._held_rel_btns.add(btn_code)
                if hold_s > 0:
                    deadline = time.monotonic() + hold_s
                    while True:
                        if callable(cancel_check) and cancel_check():
                            cancelled = True
                            break
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            break
                        time.sleep(min(0.025, rem))
                self._rel_ui.write(e.EV_KEY, btn_code, 0)
                self._rel_ui.syn()
                self._held_rel_btns.discard(btn_code)
                if cancelled:
                    break
                if idx + 1 < n:
                    gap_s = max(0.004, min(0.02, self.timing.key_dwell * 2.5))
                    time.sleep(gap_s)
        finally:
            if btn_code in self._held_rel_btns:
                try:
                    self._rel_ui.write(e.EV_KEY, btn_code, 0)
                    self._rel_ui.syn()
                except Exception:
                    ignored("release the mouse button")
                self._held_rel_btns.discard(btn_code)
        self.last_click_ts = time.monotonic()
        if cancelled:
            return {"ok": False, "paused": True, "cancelled": True, "button": button, "method": "uinput_relmouse"}
        return {"ok": True, "button": button, "count": n, "hold_ms": int(hold_ms), "method": "uinput_relmouse"}

    @_gated("drag")
    def drag_relative(
        self,
        dx: int,
        dy: int,
        button: str = "left",
        steps: int = 12,
        start_x: int | None = None,
        start_y: int | None = None,
        step_delay_ms: float = 4.0,
        cancel_check: object | None = None,
    ) -> dict:
        """Press button and drag by (dx, dy) capture pixels with relative motion (works with Wayland pointer locks)."""
        if start_x is not None and start_y is not None:
            mv = self.move_to(start_x, start_y)
            if not mv.get("ok"):
                return mv
            time.sleep(0.015)
            if self._layout_detected and callable(self._get_cursor_pos):
                want, deadline = self._to_logical(start_x, start_y), time.monotonic() + 0.1
                while (
                    (pos := self._get_cursor_pos())
                    and max(abs(pos[0] - want[0]), abs(pos[1] - want[1])) > 3
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.005)  # the drag is measured from here, so the reported position must have caught up
        if not self._ensure_rel_open():
            return {"ok": False, "error": self._error}
        e = self._ecodes
        btn_code = getattr(e, BUTTON_MAP.get(button.lower(), "BTN_LEFT"))
        n = max(1, int(steps))

        self._rel_ui.write(e.EV_KEY, btn_code, 1)
        self._rel_ui.syn()
        self._held_rel_btns.add(btn_code)
        time.sleep(0.015)

        try:
            out = self._drag_following_cursor(int(dx), int(dy), n, step_delay_ms, cancel_check)
        finally:
            try:
                self._rel_ui.write(e.EV_KEY, btn_code, 0)
                self._rel_ui.syn()
            except Exception:
                ignored("release the mouse button")
            self._held_rel_btns.discard(btn_code)

        if out.get("cancelled"):
            return {"ok": False, "paused": True, **out, "method": "uinput_relmouse"}
        return {"ok": True, **out, "steps": n, "button": button, "method": "uinput_relmouse"}

    def _logical_per_capture_px(self) -> tuple[float, float]:
        if not self._layout_detected:
            return 1.0, 1.0
        return self._logical_w / max(1, self._capture_w), self._logical_h / max(1, self._capture_h)

    def _write_rel(self, dx: int, dy: int, delay_ms: float, wait: Callable[..., tuple[int, int] | None]) -> tuple[int, int] | None:
        """Returns where the cursor is then, or None if it did not move."""
        seq = self._get_cursor_seq() if callable(self._get_cursor_seq) else None
        e = self._ecodes
        self._rel_ui.write(e.EV_REL, e.REL_X, dx)
        self._rel_ui.write(e.EV_REL, e.REL_Y, dy)
        self._rel_ui.syn()
        time.sleep(max(0.0, delay_ms) / 1000.0)
        return wait(0.03, seq)

    def _drag_following_cursor(self, dx: int, dy: int, n: int, step_delay_ms: float, cancel_check: object | None) -> dict:
        """Move the held pointer by (dx, dy) and correct against the real cursor.

        The desktop applies pointer acceleration to relative motion, so raw deltas can land far off (200 px became 369).
        If the cursor does not follow (an app locked the pointer, or no feedback), the raw deltas are what the app wants.
        """

        def raw(rest_x: int, rest_y: int, steps: int) -> dict:
            sx, sy, cancelled = self._emit_rel_deltas(rest_x, rest_y, steps=steps, step_delay_ms=step_delay_ms, cancel_check=cancel_check)
            out = {"dx": dx - rest_x + sx, "dy": dy - rest_y + sy}
            return {**out, "cancelled": True} if cancelled else out

        wait = self._wait_cursor_pos
        cur = self._get_cursor_pos() if callable(self._get_cursor_pos) and callable(wait) else None
        if cur is None or wait is None:
            return raw(dx, dy, n)
        kx, ky = self._logical_per_capture_px()  # cursor positions are logical desktop pixels, dx/dy are capture pixels
        start, gain, sent, still = cur, 1.0, [0, 0], 0
        followed = cancelled = False

        def travelled() -> list[int]:
            return [int(round((cur[0] - start[0]) / kx)), int(round((cur[1] - start[1]) / ky))]

        for i in range(1, n + 13):  # n steps along the way, then up to 12 corrections at the end
            if callable(cancel_check) and cancel_check():
                cancelled = True
                break
            part = min(1.0, i / n)
            if followed:
                err = (start[0] + dx * kx * part - cur[0], start[1] + dy * ky * part - cur[1])
                if max(abs(err[0]), abs(err[1])) <= 1.0:
                    if i >= n:
                        break
                    time.sleep(max(0.0, step_delay_ms) / 1000.0)
                    continue
                step = [_mouse_units(v, gain) for v in err]
            else:
                step = [int(round(dx * part)) - sent[0], int(round(dy * part)) - sent[1]]
            pos = self._write_rel(*step, step_delay_ms, wait) or cur
            sent = [sent[0] + step[0], sent[1] + step[1]]
            moved = math.hypot(pos[0] - cur[0], pos[1] - cur[1])
            cur = pos
            if moved > 0:
                followed, still = True, 0
                gain = min(4.0, max(0.25, 0.5 * gain + 0.5 * moved / max(1.0, math.hypot(*step))))
                continue
            still += 1
            if not followed and (i >= n or (still >= 3 and math.hypot(*sent) >= 8)):  # a few slow pixels may not show yet
                return raw(dx - sent[0], dy - sent[1], max(1, n - i))
            if followed:
                gain = max(0.25, gain * 0.5)  # slow motion can be scaled below one pixel: push harder
                if still >= 4:
                    if i < n:  # locked in the middle of the drag, as Blender does once a drag has begun
                        rest = raw(int(round(dx * (1 - part))), int(round(dy * (1 - part))), n - i)
                        return {
                            **rest,
                            "moved": travelled(),
                            "warning": "the cursor stopped partway (screen edge, or the app locked the pointer); check the result",
                        }
                    break
        out = {"dx": dx, "dy": dy, "moved": travelled()}
        return {**out, "cancelled": True} if cancelled else self._warn_if_off(out)

    @staticmethod
    def _warn_if_off(moved: dict) -> dict:
        x, y = moved["moved"]
        if max(abs(x - moved["dx"]), abs(y - moved["dy"])) > 3:
            return {**moved, "warning": "the cursor did not end where the drag should; check the result"}
        return moved

    @_gated("input")
    def type_numpad(
        self,
        text: str,
        submit: bool = False,
        key_dwell_ms: float | None = None,
        inter_key_ms: float | None = None,
        pre_submit_ms: float | None = None,
        post_submit_ms: float | None = None,
    ) -> dict:
        """Type numeric expressions via NumLock-independent scancodes (DE & US identical)."""
        if not self._ensure_open():
            return {"ok": False, "error": self._error}
        e = self._ecodes
        codes: list[int] = []
        for ch in text:
            key_name = NUMPAD_CHAR_MAP.get(ch)
            if key_name is None:
                return {"ok": False, "error": f"character '{ch}' not supported by numpad mode"}
            codes.append(getattr(e, key_name))
        t = self.timing
        key_dwell_ms = t.key_dwell * 1000.0 if key_dwell_ms is None else key_dwell_ms
        inter_key_ms = t.inter_key * 1000.0 if inter_key_ms is None else inter_key_ms
        pre_submit_ms = t.pre_submit * 1000.0 if pre_submit_ms is None else pre_submit_ms
        post_submit_ms = t.post_submit * 1000.0 if post_submit_ms is None else post_submit_ms
        dwell_s = max(0.0, float(key_dwell_ms)) / 1000.0
        gap_s = max(0.0, float(inter_key_ms)) / 1000.0
        enter_dwell_s = max(0.012 * min(1.0, t.key_dwell / 0.008), dwell_s)
        pre_submit_s = max(0.0, float(pre_submit_ms)) / 1000.0
        post_submit_s = max(0.0, float(post_submit_ms)) / 1000.0

        def _tap(code: int, key_dwell: float) -> None:
            kbd = self._kbd()
            kbd.write(e.EV_KEY, code, 1)
            self._held_ui_keys.add(code)
            kbd.syn()
            try:
                if key_dwell > 0:
                    time.sleep(key_dwell)
            finally:
                try:
                    kbd.write(e.EV_KEY, code, 0)
                    kbd.syn()
                finally:
                    self._held_ui_keys.discard(code)

        for idx, c in enumerate(codes):
            _tap(c, dwell_s)
            if gap_s > 0 and idx + 1 < len(codes):
                time.sleep(gap_s)
        if submit:
            if pre_submit_s > 0:
                time.sleep(pre_submit_s)
            _tap(e.KEY_ENTER, enter_dwell_s)
            if post_submit_s > 0:
                time.sleep(post_submit_s)
        method = "eis" if isinstance(self._kbd(), _EisKbd) else "uinput_numpad"
        return {"ok": True, "text": text, "submit": submit, "method": method}

    @_gated("click")
    def move_and_click(
        self,
        x: int,
        y: int,
        button: str = "left",
        count: int = 1,
        hover_settle_ms: float | None = None,
    ) -> dict:
        if hover_settle_ms is None:
            hover_settle_ms = self.timing.hover_settle * 1000.0
        if self._eis is not None and self._eis.ready():
            tx, ty = self._to_logical(x, y) if self._layout_detected else (int(x), int(y))
            btn_hold_ms = max(2, int(round(self.timing.key_dwell * 1000.0)))
            gap_ms = max(4, min(20, int(round(self.timing.key_dwell * 2500.0))))
            if self._eis.move_and_click(tx, ty, button=button, count=count, hold_ms=btn_hold_ms, gap_ms=gap_ms):
                self.last_click_ts = time.monotonic()
                return {"ok": True, "x": x, "y": y, "logical": [tx, ty], "button": button, "count": count, "method": "eis_abs"}
        if self._layout_detected and callable(self._get_cursor_pos):
            tx, ty = self._to_logical(x, y)
            if self._move_via_rel_closed_loop(tx, ty):
                if hover_settle_ms > 0:
                    time.sleep(min(200.0, float(hover_settle_ms)) / 1000.0)
                btn_hold_ms = max(2, int(round(self.timing.key_dwell * 1000.0)))
                btn_res = self.rel_button(button=button, count=count, hold_ms=btn_hold_ms)
                if btn_res.get("ok"):
                    return {
                        "ok": True,
                        "x": x,
                        "y": y,
                        "logical": [tx, ty],
                        "button": button,
                        "count": count,
                        "method": "uinput_rel_closed_loop",
                    }
                return btn_res
        if not self._ensure_open():
            return {"ok": False, "error": self._error}
        e = self._ecodes
        btn_name = BUTTON_MAP.get(button.lower(), "BTN_LEFT")
        btn_code = getattr(e, btn_name)
        ax, ay = self._to_abs(x, y)
        self._ui.write(e.EV_ABS, e.ABS_X, ax)
        self._ui.write(e.EV_ABS, e.ABS_Y, ay)
        self._ui.syn()
        settle_s = max(0.0, min(0.2, float(hover_settle_ms) / 1000.0))
        if settle_s > 0:
            time.sleep(settle_s)  # hover settle for Wayland/toolkit hit-testing
        for _ in range(max(1, min(10, int(count)))):
            self._ui.write(e.EV_KEY, btn_code, 1)
            self._ui.syn()
            time.sleep(0.010)
            self._ui.write(e.EV_KEY, btn_code, 0)
            self._ui.syn()
        self.last_click_ts = time.monotonic()
        return {"ok": True, "x": x, "y": y, "button": button, "count": count, "method": "uinput"}

    @_gated("drag")
    def stroke(
        self,
        points: list[tuple[int, int]],
        button: str = "left",
        step_delay_ms: float = 2.0,
        interpolate_px: float = 0.0,
        corner_dwell_ms: float = 0.0,
        end_dwell_ms: float = 15.0,
        post_release_ms: float = 40.0,
        cancel_check: object | None = None,
    ) -> dict:
        """Draw a smooth continuous polyline stroke via persistent /dev/uinput."""
        if not points or len(points) < 2:
            return {"ok": False, "error": "need at least 2 points"}
        if not self._ensure_open():
            return {"ok": False, "error": self._error}
        e = self._ecodes
        btn_name = BUTTON_MAP.get(button.lower(), "BTN_LEFT")
        btn_code = getattr(e, btn_name)
        delay_s = max(0.0, float(step_delay_ms) / 1000.0)
        corner_s = max(0.0, float(corner_dwell_ms) / 1000.0)
        end_s = max(0.0, float(end_dwell_ms) / 1000.0)
        post_s = max(0.0, float(post_release_ms) / 1000.0)
        samples = _interpolate_polyline(points, interpolate_px)

        x0, y0, _ = samples[0]
        ax, ay = self._to_abs(x0, y0)
        cancelled = False
        try:
            self._ui.write(e.EV_ABS, e.ABS_X, ax)
            self._ui.write(e.EV_ABS, e.ABS_Y, ay)
            self._ui.syn()
            time.sleep(0.01)
            self._ui.write(e.EV_KEY, btn_code, 1)
            self._ui.syn()
            time.sleep(0.01 + corner_s)

            for px, py, is_corner in samples[1:]:
                if callable(cancel_check) and cancel_check():
                    cancelled = True
                    break
                ax, ay = self._to_abs(px, py)
                self._ui.write(e.EV_ABS, e.ABS_X, ax)
                self._ui.write(e.EV_ABS, e.ABS_Y, ay)
                self._ui.syn()
                if is_corner and corner_s > 0:
                    time.sleep(corner_s)
                elif delay_s > 0:
                    time.sleep(delay_s)

            if not cancelled and end_s > 0:
                time.sleep(end_s)
        finally:
            try:
                self._ui.write(e.EV_KEY, btn_code, 0)
                self._ui.syn()
            except Exception:
                ignored("release the mouse button")
        self.last_click_ts = time.monotonic()
        if post_s > 0 and not cancelled:
            time.sleep(post_s)
        if cancelled:
            return {"ok": False, "paused": True, "cancelled": True, "button": button, "method": "uinput"}
        return {"ok": True, "points": len(samples), "button": button, "method": "uinput"}

    def _resolve_combo_codes(self, combo: str) -> tuple[list[int] | None, str | None]:
        e = self._ecodes
        parts = split_combo(combo)
        if not parts:
            return None, "empty key combo"
        codes: list[int] = []
        for p in parts:
            char = CHAR_NAMES.get(p, p)
            key = keymap.find(char) if len(char) == 1 else None
            if key and char.isalnum() and (key.shift or key.altgr):
                key = None  # French digits: programs expect the bare key, as on other layouts
            if key:
                codes += [e.KEY_LEFTSHIFT] * key.shift + [e.KEY_RIGHTALT] * key.altgr + [key.code]
                continue
            key_name = KEY_ALIASES.get(p) or _CHAR_FALLBACK.get(char) or f"KEY_{p.upper()}"
            code = getattr(e, key_name, None)
            if code is None:
                return None, f"unknown key: {p} ({key_name})"
            codes.append(code)
        return list(dict.fromkeys(codes)), None

    @_gated("key")
    def key_down(self, combo: str) -> dict:
        """Hold a key chord down (for cu_batch simultaneous actions; always released via release_all)."""
        kbd = self._kbd()
        is_eis = isinstance(kbd, _EisKbd)
        if not is_eis:
            if not self._ensure_open():
                return {"ok": False, "error": self._error}
            kbd = self._kbd()
        if self._ecodes is None:
            from evdev import ecodes

            self._ecodes = ecodes
        e = self._ecodes
        codes, err = self._resolve_combo_codes(combo)
        if err or not codes:
            return {"ok": False, "error": err or "empty key combo"}
        for c in codes:
            kbd.write(e.EV_KEY, c, 1)
            self._held_ui_keys.add(c)
        kbd.syn()
        return {"ok": True, "combo": combo, "state": "down", "method": "eis" if is_eis else "uinput"}

    def key_up(self, combo: str) -> dict:
        """Release a previously held key chord."""
        kbd = self._kbd()
        is_eis = isinstance(kbd, _EisKbd)
        if not is_eis:
            if not self._ensure_open():
                return {"ok": False, "error": self._error}
            kbd = self._kbd()
        if self._ecodes is None:
            from evdev import ecodes

            self._ecodes = ecodes
        e = self._ecodes
        codes, err = self._resolve_combo_codes(combo)
        if err or not codes:
            return {"ok": False, "error": err or "empty key combo"}
        for c in reversed(codes):
            kbd.write(e.EV_KEY, c, 0)
            self._held_ui_keys.discard(c)
        kbd.syn()
        return {"ok": True, "combo": combo, "state": "up", "method": "eis" if is_eis else "uinput"}

    @_gated("key")
    def hold_keys(self, combo: str, duration_ms: int = 0, cancel_check: object | None = None) -> dict:
        """Press a key chord, optionally holding for duration_ms (slice-polled for safety cancel)."""
        kbd = self._kbd()
        is_eis = isinstance(kbd, _EisKbd)
        if not is_eis:
            if not self._ensure_open():
                return {"ok": False, "error": self._error}
            kbd = self._kbd()
        if self._ecodes is None:
            from evdev import ecodes

            self._ecodes = ecodes
        codes, err = self._resolve_combo_codes(combo)
        if err or not codes:
            return {"ok": False, "error": err or "empty key combo"}
        hold_s = max(0.0, min(10000.0, float(duration_ms)) / 1000.0)
        try:
            self._press_chord(kbd, codes)
            if hold_s > 0:
                finished = self._sleep_unless(cancel_check, hold_s)
            else:
                finished = True
                time.sleep(self.timing.chord_hold if len(codes) > 1 else self.timing.key_hold)
        finally:
            self._release_chord(kbd, codes)
        out = {"ok": True, "combo": combo, "method": "eis" if is_eis else "uinput"}
        if not finished:
            return {**out, "ok": False, "paused": True, "cancelled": True}
        if duration_ms:
            out["hold_ms"] = int(duration_ms)
        return out

    def _press_chord(self, kbd: Any, codes: list[int]) -> None:
        """The modifiers first, and the last key after a moment, so that the app sees them together."""
        *modifiers, last = codes
        if modifiers:
            for code in modifiers:
                kbd.write(self._ecodes.EV_KEY, code, 1)
                self._held_ui_keys.add(code)
            kbd.syn()
            time.sleep(self.timing.chord_gap)
        kbd.write(self._ecodes.EV_KEY, last, 1)
        self._held_ui_keys.add(last)
        kbd.syn()

    def _release_chord(self, kbd: Any, codes: list[int]) -> None:
        """The other way round. Goes on after an error, so that no key stays down."""
        *modifiers, last = codes
        self._release_keys(kbd, [last])
        if modifiers:
            time.sleep(self.timing.chord_release_gap)
            self._release_keys(kbd, modifiers[::-1])
            time.sleep(self.timing.chord_post)

    def _release_keys(self, kbd: Any, codes: list[int]) -> None:
        for code in codes:
            with quietly("release a key"):
                kbd.write(self._ecodes.EV_KEY, code, 0)
            self._held_ui_keys.discard(code)
        with quietly("send the release of the keys"):
            kbd.syn()

    @staticmethod
    def _sleep_unless(cancel_check: object | None, seconds: float) -> bool:
        """False if it was cancelled."""
        deadline = time.monotonic() + seconds
        while not (callable(cancel_check) and cancel_check()):
            left = deadline - time.monotonic()
            if left <= 0:
                return True
            time.sleep(min(0.025, left))
        return False

    def press_combo(self, combo: str) -> dict:
        """Press a key chord such as 'ctrl+alt+i' or 'alt+space'."""
        return self.hold_keys(combo, duration_ms=0)

    def release_all(self) -> None:
        """Safety release for every currently held key (EIS + uinput) and button on _rel_ui."""
        held = list(self._held_ui_keys)
        if held and self._eis is not None and self._eis.kbd_ready():
            for c in held:
                try:
                    self._eis.key(c, False)
                except Exception:
                    ignored("release a key over EIS")
        e = self._ecodes
        if e is None:
            self._held_ui_keys.clear()
            self._held_rel_btns.clear()
            return
        if held:
            for dev in {id(d): d for d in (self._ui, self._rel_ui) if d is not None}.values():
                try:
                    for c in held:
                        dev.write(e.EV_KEY, c, 0)
                    dev.syn()
                except Exception:
                    ignored("release the keys")
            self._held_ui_keys.clear()
        if self._rel_ui is not None and self._held_rel_btns:
            try:
                for b in list(self._held_rel_btns):
                    self._rel_ui.write(e.EV_KEY, b, 0)
                self._rel_ui.syn()
            except Exception:
                ignored("release the mouse buttons")
            self._held_rel_btns.clear()

    def close(self) -> None:
        self.release_all()
        if self._ui is not None:
            try:
                self._ui.close()
            except Exception:
                ignored("close the virtual keyboard")
            self._ui = None
        if self._rel_ui is not None:
            try:
                self._rel_ui.close()
            except Exception:
                ignored("close the virtual mouse")
            self._rel_ui = None
        if self._pen_ui is not None:
            try:
                self._pen_ui.close()
            except Exception:
                ignored("close the virtual pen")
            self._pen_ui = None
