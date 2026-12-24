"""Shared by several test modules."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from fast_cu.runtime import FastCuRuntime


class KWinFreeTestCase(unittest.TestCase):
    """No window list from KWin: the window guard falls back to the active window, which tests patch."""

    def setUp(self):
        p = patch("fast_cu.deps.list_windows_kwin", return_value=[])
        p.start()
        self.addCleanup(p.stop)

    def _rt_with_fake_input(self):
        rt = FastCuRuntime()
        calls = []
        rt.uinput.press_combo = lambda c, *a, **k: calls.append(("key", c)) or {"ok": True}
        rt.uinput.type_numpad = lambda t, submit=False: calls.append(("num", t)) or {"ok": True}
        rt.uinput.last_click_ts = 0.0
        rt.safety.check = lambda: None
        return rt, calls


def watching_runtime(text: str = "Fehler") -> FastCuRuntime:
    """A runtime on a black screen that shows `text` and notes the keys it presses."""
    rt = FastCuRuntime()
    rt.safety.check = lambda: None
    rt.safety.is_paused = lambda: False
    rt.safety.write_status = lambda *a, **k: None
    rt._maybe_autostart_stream = lambda: None
    rt._active_matches = lambda w, refocus=True: (True, {"app_id": "blender"})
    rt.capture.inject_frame(np.zeros((100, 100, 3), dtype=np.uint8))
    rt.shown = text
    rt._expect_met = lambda cond, before, frame: (cond.get("text") == rt.shown, "")
    rt.pressed = []
    rt.uinput.hold_keys = lambda combo, **k: rt.pressed.append(combo) or {"ok": True}
    rt.uinput.press_combo = rt.uinput.hold_keys
    return rt
