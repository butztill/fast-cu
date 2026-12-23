"""Where the pointer acts and which part of the screen is read: other windows, held clicks, regions, stubborn windows."""

from __future__ import annotations

import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from fast_cu import kwin_bridge
from fast_cu.capture import PipeWireFrameCache
from fast_cu.kwin_bridge import focus_window_kwin  # by name: test_core replaces it in its module
from fast_cu.policy import Denied
from fast_cu.rpc import serve
from fast_cu.runtime import FastCuRuntime
from fast_cu.vision import roi_edges


def _win(app: str, x: int, y: int, w: int, h: int, stack: int, **more) -> dict:
    return {"app_id": app, "caption": app, "desktop": app, "parents": [], "pid": 0, "x": x, "y": y, "w": w, "h": h,
            "stack": stack, "shown": True, "target": True, "active": False, **more}


KATE = _win("org.kde.kate", 0, 0, 800, 900, 1, active=True)
FIREFOX = _win("firefox", 800, 0, 800, 900, 2)


class _PointerTest(unittest.TestCase):
    windows = [KATE, FIREFOX]

    def setUp(self):
        self.rt = FastCuRuntime()
        self.rt.policy.confirm = False
        self.rt.capture.inject_frame(np.zeros((900, 1600, 3), np.uint8))
        self.rt._sync_screen_size = lambda: None
        ui = self.rt.uinput
        ui._capture_w, ui._capture_h, ui._logical_w, ui._logical_h, ui._screen_w, ui._screen_h = 1600, 900, 1600, 900, 1600, 900
        for name, value in {
            "active_window_kwin": KATE,
            "list_windows_kwin": self.windows,
            "window_table_kwin": (self.windows, 0.0),
            "confirm_pending_elsewhere": False,
        }.items():
            p = patch(f"fast_cu.deps.{name}", return_value=value)
            p.start()
            self.addCleanup(p.stop)


class TestRequiredWindow(_PointerTest):
    def refused(self, x: int, want: str = "kate") -> bool:
        self.rt._call_require_window = want
        try:
            self.rt._gate("click", x=x, y=100)
        except Denied as exc:
            self.assertIn("lies at that position", str(exc))
            return True
        return False

    def test_click_into_another_visible_window_is_refused(self):
        self.assertFalse(self.refused(100))
        self.assertTrue(self.refused(1000))
        self.assertFalse(self.refused(1000, "firefox"))
        self.assertFalse(self.refused(1000, ""))  # require_window: false

    def test_menus_panels_and_dialogs_of_the_window_stay_open(self):
        for win in (
            _win("org.kde.kate", 800, 0, 800, 900, 3, target=False),
            _win("plasmashell", 800, 0, 800, 900, 3, target=False),
            _win("xdg-desktop-portal-kde", 800, 0, 800, 900, 3, parents=[{"app_id": "org.kde.kate", "desktop": ""}]),
        ):
            with patch("fast_cu.deps.window_table_kwin", return_value=([KATE, win], 0.0)):
                self.assertFalse(self.refused(1000), win["app_id"])

    def test_cancel_during_a_call_keeps_the_guard(self):
        self.rt._call_require_window = "kate"
        self.rt.handle_tool("cu_cancel", {})
        self.assertEqual(self.rt._call_require_window, "kate")


class TestScrolledArea(_PointerTest):
    def test_only_the_window_under_the_pointer_is_read(self):
        seen = []

        def servo(_capture, _ui, roi=None, **_kw):
            seen.append(roi)
            return {"ok": True}

        with patch("fast_cu.runtime_click.servo_scroll_to", servo):
            for x in (100, 1000):
                self.rt.uinput.cursor = lambda x=x: (x, 100)
                self.rt.servo_scroll_to(text="Row")
            self.rt.servo_scroll_to(text="Row", roi=[1, 2, 3, 4])
            with patch("fast_cu.deps.window_table_kwin", return_value=([], 0.0)):
                self.rt.servo_scroll_to(text="Row")
        self.assertEqual(seen, [[0, 0, 800, 900], [800, 0, 800, 900], [1, 2, 3, 4], None])


class TestHeldClick(_PointerTest):
    def test_hold_ms_works_with_a_position(self):
        calls = []
        self.rt.uinput.move_to = lambda x, y: calls.append(("move", x, y)) or {"ok": True}
        self.rt.uinput.rel_button = lambda **kw: calls.append(("hold", kw["hold_ms"])) or {"ok": True}
        res, _ = self.rt.click({"x": 100, "y": 50, "hold_ms": 300})
        self.assertTrue(res["ok"])
        self.assertEqual(calls, [("move", 100, 50), ("hold", 300)])
        self.assertFalse(self.rt.click({"text": "Save", "hold_ms": 300})[0]["ok"])


class TestRegions(unittest.TestCase):
    def test_region_beyond_the_edge_is_cut_not_moved(self):
        self.assertEqual(roi_edges(100, 80, [-30, 10, 50, 20]), (0, 10, 20, 30))
        self.assertEqual(roi_edges(100, 80, [90, 70, 50, 50]), (90, 70, 100, 80))
        self.assertEqual(roi_edges(100, 80, [500, 500, 5, 5]), (99, 79, 100, 80))
        frame = PipeWireFrameCache().inject_frame(np.zeros((80, 100, 3), np.uint8))
        for crop in (frame.crop_rgb([-30, 10, 50, 20]), frame.native_crop([-30, 10, 50, 20])):
            self.assertEqual(crop.shape[:2], (20, 20))


class TestFocus(unittest.TestCase):
    def test_a_window_that_stays_in_the_back_is_not_reported_as_focused(self):
        with patch.object(kwin_bridge, "_ensure_focus_watcher", return_value=False), \
             patch.object(kwin_bridge, "_run_kwin_js", return_value="1"), \
             patch.object(kwin_bridge, "list_windows_kwin", return_value=[KATE, FIREFOX]):
            res = focus_window_kwin("firefox")
            self.assertFalse(res["ok"])
            self.assertIn("stays active", res["error"])
            self.assertTrue(focus_window_kwin("kate")["ok"])
            self.assertIn("no window", focus_window_kwin("gimp")["error"])


class TestServe(unittest.TestCase):
    def test_malformed_params_do_not_end_the_server(self):
        requests = [{"id": 1, "method": "ping", "params": [1]}, {"id": 2, "method": "ping"}]
        out = io.StringIO()
        serve(FastCuRuntime(), [json.dumps({"jsonrpc": "2.0", **r}) for r in requests], out)
        first, second = (json.loads(line) for line in out.getvalue().splitlines())
        self.assertEqual((first["id"], first["error"]["code"]), (1, -32602))
        self.assertEqual((second["id"], second["result"]), (2, {}))


if __name__ == "__main__":
    unittest.main()
