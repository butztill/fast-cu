"""Keys, text and pointer events."""

from __future__ import annotations

import json
import tempfile
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from evdev import ecodes
from helpers import KWinFreeTestCase

from fast_cu import eis_input, schema, server
from fast_cu.grounding import _INCR_STATE, _OCR_CACHE, _run_tesseract_cached
from fast_cu.input_ctrl import NUMPAD_CHAR_MAP, UINPUT_MAX, UInputController, _interpolate_polyline
from fast_cu.kwin_bridge import window_rect_in_capture
from fast_cu.safety import SafetyGuard
from fast_cu.server import FastCuRuntime


class TestTyping(KWinFreeTestCase):
    def test_numpad_numlock_independent_dwell_and_clipboard_submit(self):
        for d in "0123456789":
            self.assertEqual(NUMPAD_CHAR_MAP[d], f"KEY_{d}")
        self.assertEqual(NUMPAD_CHAR_MAP["."], "KEY_DOT")
        self.assertEqual(NUMPAD_CHAR_MAP["-"], "KEY_KPMINUS")
        self.assertEqual(NUMPAD_CHAR_MAP["+"], "KEY_KPPLUS")
        self.assertEqual(NUMPAD_CHAR_MAP["/"], "KEY_KPSLASH")
        self.assertEqual(NUMPAD_CHAR_MAP["*"], "KEY_KPASTERISK")

        events = []

        class FakeUI:
            def __init__(self, fail_on=None):
                self.fail_on = fail_on

            def write(self, ev_type, code, value):
                events.append(("key", code, value))
                if self.fail_on is not None and len(events) >= self.fail_on:
                    raise RuntimeError("boom")

            def syn(self):
                events.append(("syn",))

            def close(self):
                pass

        ecodes = types.SimpleNamespace(
            EV_KEY=1,
            KEY_0=11,
            KEY_5=6,
            KEY_DOT=52,
            KEY_KPMINUS=74,
            KEY_KPPLUS=78,
            KEY_KPSLASH=98,
            KEY_KPASTERISK=55,
            KEY_ENTER=28,
            KEY_LEFTCTRL=29,
            KEY_V=47,
        )

        ctrl = UInputController()
        ctrl._ui = FakeUI()
        ctrl._ecodes = ecodes
        ctrl._ensure_open = lambda: True

        def record_sleep(s):
            events.append(("sleep", s))

        with patch("fast_cu.input_ctrl.time.sleep", side_effect=record_sleep):
            res = ctrl.type_numpad("-0.55", submit=True)
        self.assertTrue(res["ok"])
        self.assertEqual(ctrl._held_ui_keys, set())

        down_codes = [ev[1] for ev in events if ev[0] == "key" and ev[2] == 1]
        self.assertEqual(
            down_codes,
            [ecodes.KEY_KPMINUS, ecodes.KEY_0, ecodes.KEY_DOT, ecodes.KEY_5, ecodes.KEY_5, ecodes.KEY_ENTER],
        )
        # Verify non-zero dwell between down and up for every pressed key
        for i, ev in enumerate(events):
            if ev[0] == "key" and ev[2] == 1:
                window = events[i + 1 : i + 4]
                sleeps = [w[1] for w in window if w[0] == "sleep"]
                min_expected = 0.012 if ev[1] == ecodes.KEY_ENTER else 0.008
                self.assertTrue(sleeps and sleeps[0] >= min_expected, f"missing dwell after {ev}: {window}")
        # Verify post-submit sleep
        self.assertEqual(events[-1][0], "sleep")
        self.assertGreaterEqual(events[-1][1], 0.045)

        # Verify hold_keys single-key dwell & modifier-release settle
        events.clear()
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=record_sleep):
            ctrl.press_combo("enter")
        enter_sleeps = [ev[1] for ev in events if ev[0] == "sleep"]
        self.assertTrue(enter_sleeps and enter_sleeps[0] >= 0.012)

        events.clear()
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=record_sleep):
            ctrl.press_combo("ctrl+v")
        self.assertEqual(events[-1][0], "sleep")
        self.assertGreaterEqual(events[-1][1], 0.005)

        # Verify _held_ui_keys stays empty on exception mid-tap
        events.clear()
        ctrl._ui = FakeUI(fail_on=2)
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=record_sleep), self.assertRaises(RuntimeError):
            ctrl.type_numpad("5")
        self.assertEqual(ctrl._held_ui_keys, set())

        # Verify FastCuRuntime.type_text routing & clipboard submit sleeps
        rt = FastCuRuntime()
        rt.uinput = ctrl
        ctrl._ui = FakeUI()
        server_sleeps = []
        with (
            patch("fast_cu.deps.clipboard_set", return_value={"ok": True}) as mock_clip_set,
            patch("fast_cu.deps.clipboard_save", return_value="old"),
            patch("fast_cu.deps.clipboard_restore"),
            patch("time.sleep", side_effect=server_sleeps.append),
        ):
            auto_res = rt.type_text({"text": "-0.55", "method": "auto", "submit": True})
            self.assertTrue(auto_res["ok"])
            self.assertEqual(auto_res["method"], "uinput_numpad")
            mock_clip_set.assert_not_called()

            server_sleeps.clear()
            clip_res = rt.type_text({"text": "0.62", "method": "clipboard", "submit": True})
            self.assertTrue(clip_res["ok"])
            self.assertEqual(clip_res["method"], "clipboard_paste")
            self.assertIn(0.12, server_sleeps)
            self.assertIn(0.075, server_sleeps)

    def test_adaptive_click_to_type_settle(self):
        rt = server.FastCuRuntime()
        rt.uinput.type_numpad = lambda text, submit=False: {"ok": True, "method": "uinput_numpad"}
        sleeps = []
        with patch("time.sleep", side_effect=sleeps.append):
            rt.uinput.last_click_ts = time.monotonic()  # click just happened -> must wait ~120 ms
            rt.type_text({"text": "0.32", "method": "numpad"})
            self.assertTrue(sleeps and sleeps[0] >= 0.09, sleeps)
            sleeps.clear()
            rt.uinput.last_click_ts = time.monotonic() - 5.0  # Tab chain / old click -> no wait
            rt.type_text({"text": "0.32", "method": "numpad"})
            self.assertEqual(sleeps, [])

    def test_type_splits_tab_and_newline(self):
        rt, calls = self._rt_with_fake_input()
        res = rt.type_text({"text": "0.4\t0.8\n"})
        self.assertTrue(res["ok"])
        self.assertEqual(calls, [("num", "0.4"), ("key", "tab"), ("num", "0.8"), ("key", "enter")])
        # Explicit method="clipboard" must preserve literal \t/\n instead of splitting
        calls.clear()
        with (
            patch("fast_cu.deps.clipboard_save", return_value=None),
            patch("fast_cu.deps.clipboard_set", return_value={"ok": True}) as mock_set,
            patch("time.sleep"),
        ):
            res_clip = rt.type_text({"text": "a\tb\n", "method": "clipboard"})
        self.assertTrue(res_clip["ok"])
        mock_set.assert_called_once_with("a\tb\n")
        self.assertEqual(calls, [("key", "ctrl+v")])

    def test_fast_profile_halves_key_pauses_and_resets(self):
        class Dev:
            def write(self, *a):
                pass

            def syn(self):
                pass

        def total(fast):
            uc = UInputController()
            uc._ui, uc._rel_ui, uc._ecodes = Dev(), Dev(), ecodes
            uc.timing = __import__("fast_cu.timing", fromlist=["x"]).PROFILES["fast" if fast else "balanced"]
            slept = []
            with patch("fast_cu.input_ctrl.time.sleep", side_effect=slept.append):
                uc.press_combo("ctrl+a")
                uc.type_numpad("0.35")
            return sum(slept)

        self.assertLess(total(True), total(False) / 3)

    def test_eis_shim_loads(self):
        if not eis_input._SHIM_PATH.exists():
            self.skipTest("optional libfast_cu_eis.so not built")
        self.assertTrue(eis_input.EisPointer().available)

    def test_release_all_releases_eis_keys(self):
        released = []

        class _FakeEis:
            def kbd_ready(self):
                return True

            def key(self, code, down):
                if not down:
                    released.append(code)
                return True

        ctrl = UInputController()
        ctrl._ensure_open()
        ctrl.set_eis_backend(_FakeEis())
        ctrl.key_down("shift+w")
        self.assertEqual(len(ctrl._held_ui_keys), 2)
        ctrl.release_all()
        self.assertEqual(len(ctrl._held_ui_keys), 0)
        self.assertEqual(len(released), 2)

    def test_type_text_split_respects_pause_and_submit(self):
        rt = FastCuRuntime()
        calls = []

        combo = patch.object(rt.uinput, "press_combo", side_effect=lambda c: calls.append(("combo", c)) or {"ok": True})
        with combo, patch.object(rt.safety, "check", return_value=None):
            res = rt.type_text({"text": "1\t2\r\n3", "submit": True, "clear": True})
        self.assertTrue(res["ok"])
        self.assertEqual(calls[-1], ("combo", "enter"))

        with patch.object(rt.safety, "check", return_value={"ok": False, "paused": True}):
            res_p = rt.type_text({"text": "1\t2"})
        self.assertFalse(res_p["ok"])
        self.assertTrue(res_p.get("paused"))


class TestPointer(KWinFreeTestCase):
    def test_multimonitor_mapping(self):
        ui = UInputController()
        ui.set_monitor_mapping(
            desktop_w=3968,
            desktop_h=1152,
            offset_x=1920,
            offset_y=0,
            logical_w=2048,
            logical_h=1152,
            capture_w=2560,
            capture_h=1440,
        )
        ax, ay = ui._to_abs(0, 0)
        self.assertAlmostEqual(ax, round(1920 / 3967 * UINPUT_MAX), delta=2)
        self.assertEqual(ay, 0)
        ax2, ay2 = ui._to_abs(2560, 1440)
        self.assertEqual(ax2, UINPUT_MAX)
        self.assertEqual(ay2, UINPUT_MAX)

    def test_window_rect_mapping_and_incremental_ocr(self):
        win = {"x": 2440, "y": 49, "w": 1006, "h": 1010}
        roi = window_rect_in_capture(win, 2560, 1440, output_offset=(1920, 0), output_logical_size=(2048, 1152))
        self.assertEqual(roi, [650, 61, 1258, 1263])

        # Verify incremental OCR state populates and handles small patch without crashing
        _INCR_STATE.clear()
        _OCR_CACHE.clear()
        img = np.full((120, 220, 3), 50, dtype=np.uint8)
        _run_tesseract_cached(img, lang="deu", min_conf=55.0)
        self.assertTrue(_INCR_STATE)
        img2 = img.copy()
        img2[20:40, 20:60] = 200
        res2 = _run_tesseract_cached(img2, lang="deu", min_conf=55.0)
        self.assertIsInstance(res2, list)

    def test_virtual_pen_status_and_schema(self):
        rt = FastCuRuntime()
        self.assertIn("pen_open", rt.status()["uinput"])
        tools = {t["name"]: t for t in schema.TOOLS}
        self.assertIn("delivery", tools["cu_click"]["inputSchema"]["properties"])
        self.assertIn("delivery", tools["cu_stroke"]["inputSchema"]["properties"])

    def test_gameplay_rel_look_holds_and_safety(self):
        class FakeUI:
            def __init__(self):
                self.events = []

            def write(self, ev_type, code, value):
                self.events.append((ev_type, code, value))

            def syn(self):
                pass

            def close(self):
                pass

        ecodes = types.SimpleNamespace(
            EV_KEY=1,
            EV_REL=2,
            EV_ABS=3,
            REL_X=0,
            REL_Y=1,
            BTN_LEFT=272,
            BTN_RIGHT=273,
            BTN_MIDDLE=274,
            KEY_W=17,
            KEY_LEFTSHIFT=42,
            KEY_SPACE=57,
        )
        ctrl = UInputController()
        ctrl._ui = FakeUI()
        ctrl._rel_ui = FakeUI()
        ctrl._ecodes = ecodes
        ctrl._ensure_open = lambda: True
        ctrl._ensure_rel_open = lambda: True

        # 1. Bare move_relative emits REL_X/REL_Y with zero EV_KEY
        r_mv = ctrl.move_relative(120, -40, steps=6, step_delay_ms=0.0)
        self.assertTrue(r_mv["ok"])
        self.assertEqual(r_mv["dx"], 120)
        self.assertEqual(r_mv["dy"], -40)
        self.assertTrue(all(ev[0] == ecodes.EV_REL for ev in ctrl._rel_ui.events))
        self.assertEqual(sum(ev[2] for ev in ctrl._rel_ui.events if ev[1] == ecodes.REL_X), 120)
        self.assertEqual(sum(ev[2] for ev in ctrl._rel_ui.events if ev[1] == ecodes.REL_Y), -40)

        # 2. rel_button emits BTN_RIGHT on _rel_ui with zero EV_ABS
        ctrl._rel_ui.events.clear()
        r_btn = ctrl.rel_button("right", count=1, hold_ms=10)
        self.assertTrue(r_btn["ok"])
        self.assertEqual(ctrl._rel_ui.events, [(1, 273, 1), (1, 273, 0)])
        self.assertFalse(ctrl._held_rel_btns)

        # 3. Cancel during hold_keys aborts and releases key cleanly
        ctrl._ui.events.clear()
        ctrl._rel_ui.events.clear()
        calls = {"n": 0}

        def cancel_soon():
            calls["n"] += 1
            return calls["n"] >= 2

        r_cancel = ctrl.hold_keys("w", duration_ms=500, cancel_check=cancel_soon)
        self.assertFalse(r_cancel["ok"])
        self.assertTrue(r_cancel.get("cancelled"))
        # Keys share the click device (single FIFO: click -> type cannot reorder across devices)
        self.assertEqual(ctrl._rel_ui.events[-1], (ecodes.EV_KEY, ecodes.KEY_W, 0))
        self.assertEqual(ctrl._ui.events, [])
        self.assertFalse(ctrl._held_ui_keys)

        # 4. key_down + release_all zeroes held keys
        ctrl._ui.events.clear()
        ctrl._rel_ui.events.clear()
        self.assertTrue(ctrl.key_down("shift")["ok"])
        self.assertIn(ecodes.KEY_LEFTSHIFT, ctrl._held_ui_keys)
        ctrl.release_all()
        self.assertFalse(ctrl._held_ui_keys)
        self.assertEqual(ctrl._rel_ui.events[-1], (ecodes.EV_KEY, ecodes.KEY_LEFTSHIFT, 0))

        # 5. Schema, safety pause blocking cu_move_rel, and cu_batch wait_settled=False
        tools = {t["name"]: t for t in schema.TOOLS}
        self.assertIn("cu_move_rel", tools)
        self.assertIn("hold_ms", tools["cu_key"]["inputSchema"]["properties"])
        self.assertIn("hold_ms", tools["cu_click"]["inputSchema"]["properties"])
        self.assertIn("wait_settled", tools["cu_batch"]["inputSchema"]["properties"])

        with tempfile.TemporaryDirectory() as td:
            rt = FastCuRuntime()
            rt.uinput = ctrl
            rt.safety = SafetyGuard(Path(td) / "PAUSE", Path(td) / "STATUS.json")
            rt.capture.inject_frame(np.full((120, 160, 3), 25, dtype=np.uint8))

            rt.safety.pause("user takeover")
            blocked, _ = rt.handle_tool("cu_move_rel", {"dx": 50, "dy": 0, "require_window": False, "unguarded_reason": "unit test"})
            self.assertFalse(blocked["ok"])
            self.assertTrue(blocked.get("paused"))
            rt.safety.resume()

            res, img = rt.handle_tool(
                "cu_batch",
                {
                    "steps": [{"op": "key_down", "combo": "w"}, {"op": "move_rel", "dx": 10, "dy": 0, "steps": 1, "step_delay_ms": 0}],
                    "observe_end": "full",
                    "tree_end": "none",
                    "wait_settled": False,
                    "require_window": False,
                    "unguarded_reason": "unit test",
                },
            )
            self.assertTrue(res["ok"])
            self.assertIsNotNone(img)
            self.assertFalse(ctrl._held_ui_keys)

    def test_closed_loop_rel_move_converges_dual_monitor(self):
        pos = [740, 973]  # simulated cursor stuck on Monitor 1

        class FakeRelUI:
            def write(self, ev_type, code, value):
                if ev_type == 2:
                    if code == 0:
                        pos[0] += value
                    elif code == 1:
                        pos[1] += value

            def syn(self):
                pass

            def close(self):
                pass

        ctrl = UInputController()
        ctrl.set_monitor_mapping(3968, 1152, offset_x=1920, offset_y=0, logical_w=2048, logical_h=1152, capture_w=2560, capture_h=1440)
        # Ensure set_screen_size does not clobber detected multi-monitor desktop
        ctrl.set_screen_size(2560, 1440)
        self.assertEqual((ctrl._screen_w, ctrl._screen_h), (3968, 1152))

        ctrl._rel_ui = FakeRelUI()
        ctrl._ecodes = types.SimpleNamespace(EV_KEY=1, EV_REL=2, REL_X=0, REL_Y=1, BTN_LEFT=272, BTN_RIGHT=273, BTN_MIDDLE=274)
        ctrl._ensure_rel_open = lambda: True
        ctrl.set_cursor_provider(lambda: (pos[0], pos[1]), lambda _t: (pos[0], pos[1]))

        res = ctrl.move_to(1000, 600)
        self.assertTrue(res["ok"])
        self.assertEqual(res["method"], "uinput_rel_closed_loop")
        self.assertLessEqual(abs(pos[0] - 2720), 2)
        self.assertLessEqual(abs(pos[1] - 480), 2)

    def test_detect_kde_layout_combined_desktop(self):
        fake_kscreen = {
            "outputs": [
                {
                    "connected": True,
                    "enabled": True,
                    "pos": {"x": 0, "y": 0},
                    "scale": 1.0,
                    "size": {"width": 1920, "height": 1080},
                    "currentModeId": "1",
                    "modes": [{"id": "1", "size": {"width": 1920, "height": 1080}}],
                },
                {
                    "connected": True,
                    "enabled": True,
                    "pos": {"x": 1920, "y": 0},
                    "scale": 1.25,
                    "size": {"width": 2560, "height": 1440},
                    "currentModeId": "2",
                    "modes": [{"id": "2", "size": {"width": 2560, "height": 1440}}],
                },
            ]
        }
        ctrl = UInputController()
        fake_proc = types.SimpleNamespace(returncode=0, stdout=json.dumps(fake_kscreen))
        with (
            patch("fast_cu.input_ctrl.shutil.which", return_value="/usr/bin/kscreen-doctor"),
            patch("fast_cu.input_ctrl.subprocess.run", return_value=fake_proc),
        ):
            ok = ctrl.detect_kde_layout(3968, 1152)
        self.assertTrue(ok)
        self.assertEqual((ctrl._offset_x, ctrl._offset_y), (0, 0))
        self.assertEqual((ctrl._logical_w, ctrl._logical_h), (3968, 1152))
        self.assertEqual((ctrl._capture_w, ctrl._capture_h), (3968, 1152))

    def test_stroke_interpolation_cooldown_and_cancel(self):
        pts = _interpolate_polyline([(0, 0), (100, 0)], interpolate_px=25)
        self.assertEqual(pts[0], (0, 0, True))
        self.assertEqual(pts[-1], (100, 0, True))
        self.assertGreaterEqual(len(pts), 4)

        events = []

        class FakeUI:
            def write(self, t, c, v):
                events.append((t, c, v))

            def syn(self):
                pass

        ecodes = types.SimpleNamespace(EV_ABS=3, EV_KEY=1, ABS_X=0, ABS_Y=1, BTN_LEFT=272, BTN_RIGHT=273, BTN_MIDDLE=274)
        ctrl = UInputController()
        ctrl._ui = FakeUI()
        ctrl._ecodes = ecodes
        ctrl._ensure_open = lambda: True

        sleeps = []
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=sleeps.append):
            res = ctrl.stroke(
                [(0, 0), (100, 0)],
                interpolate_px=25,
                corner_dwell_ms=5,
                end_dwell_ms=15,
                post_release_ms=90,
            )
        self.assertTrue(res["ok"])
        self.assertEqual(res["points"], len(pts))
        self.assertEqual(events[-1], (ecodes.EV_KEY, ecodes.BTN_LEFT, 0))
        self.assertEqual(sleeps[-1], 0.09)
        self.assertGreater(ctrl.last_click_ts, 0.0)

        # Cancel mid-stroke still releases button cleanly
        events.clear()
        calls = {"n": 0}

        def cancel_second():
            calls["n"] += 1
            return calls["n"] >= 2

        with patch("fast_cu.input_ctrl.time.sleep"):
            r_cancel = ctrl.stroke([(0, 0), (100, 0)], interpolate_px=25, cancel_check=cancel_second)
        self.assertFalse(r_cancel["ok"])
        self.assertTrue(r_cancel.get("cancelled"))
        self.assertEqual(events[-1], (ecodes.EV_KEY, ecodes.BTN_LEFT, 0))

    def test_scroll_direction_aliases_and_hover_settle(self):
        rt, _ = self._rt_with_fake_input()
        seen = []
        rt.uinput.scroll = lambda dy=0, dx=0, x=None, y=None: (seen.append((dy, dx, x, y)), {"ok": True})[1]

        self.assertTrue(rt.execute_step({"op": "scroll", "button": "up", "count": 5, "x": 100, "y": 200})["ok"])
        self.assertTrue(rt.execute_step({"op": "scroll", "direction": "left", "count": 3})["ok"])
        self.assertEqual(seen, [(5, 0, 100, 200), (0, -3, None, None)])

        # Closed-loop click applies hover_settle_ms before clicking
        ctrl = UInputController()
        ctrl._layout_detected = True
        ctrl._get_cursor_pos = lambda: (0, 0)
        ctrl._move_via_rel_closed_loop = lambda _tx, _ty: True
        ctrl.rel_button = lambda button="left", count=1, hold_ms=10: {"ok": True}
        slept = []
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=lambda s: slept.append(s)):
            res = ctrl.move_and_click(100, 200, hover_settle_ms=22.0)
        self.assertTrue(res["ok"])
        self.assertEqual(slept, [0.022])


class TestAcceleration(unittest.TestCase):
    def test_drag_lands_where_asked_despite_pointer_acceleration(self):
        def drag(accel, dx, dy, lock_after=None, edge=None):
            """A desktop that scales relative motion; an app may lock the pointer after some reports."""
            desk = SimpleNamespace(pos=[500.0, 500.0], raw=[0, 0], pending=[0, 0], reports=0, seq=0)
            ec = SimpleNamespace(EV_REL=2, EV_KEY=1, REL_X=0, REL_Y=1, BTN_LEFT=272)

            class Dev:
                def write(self, typ, code, val):
                    if typ == ec.EV_REL:
                        desk.pending[code] += val

                def syn(self):
                    (px, py), desk.pending = desk.pending, [0, 0]
                    if not (px or py):
                        return
                    desk.reports += 1
                    desk.raw = [desk.raw[0] + px, desk.raw[1] + py]
                    if lock_after is not None and desk.reports > lock_after:
                        return
                    f = accel(np.hypot(px, py))
                    desk.pos = [desk.pos[0] + px * f, desk.pos[1] + py * f]
                    if edge:
                        desk.pos[0] = min(edge, desk.pos[0])
                    desk.seq += 1

            ctrl = UInputController()
            ctrl._rel_ui, ctrl._ecodes = Dev(), ec
            ctrl._ensure_rel_open = lambda: True

            def where(*_args):
                return int(desk.pos[0]), int(desk.pos[1])

            ctrl.set_cursor_provider(where, where)
            res = ctrl.drag_relative(dx, dy, step_delay_ms=0)
            return res, [desk.pos[0] - 500, desk.pos[1] - 500], desk.raw

        for name, accel in (
            ("fast", lambda v: 1.85),
            ("slow", lambda v: 0.4),
            ("adaptive", lambda v: 0.4 if v < 5 else 1.0 + min(1.0, v / 20)),
            ("flat", lambda v: 1.0),
        ):
            for dx, dy in ((200, 100), (-300, 40), (8, 0), (0, -900)):
                res, moved, _ = drag(accel, dx, dy)
                self.assertTrue(res["ok"], res)
                self.assertNotIn("warning", res, (name, dx, dy, moved))
                self.assertLess(max(abs(moved[0] - dx), abs(moved[1] - dy)), 4, (name, dx, dy, moved))
        res, _, raw = drag(lambda v: 1.85, 200, 100, lock_after=0)  # locked pointer: exact raw deltas, as before
        self.assertEqual((res["ok"], raw), (True, [200, 100]))
        res, _, raw = drag(lambda v: 1.0, 240, 0, lock_after=3)  # locked once the drag has begun
        self.assertGreater(raw[0], 200)
        self.assertIn("warning", drag(lambda v: 1.0, 200, 0, edge=550.0)[0])
