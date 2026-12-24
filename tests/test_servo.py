"""Closed-loop dragging, scrolling and holding."""

from __future__ import annotations

import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

from fast_cu.capture import CachedFrame
from fast_cu.local_vlm import _extract_p_yes
from fast_cu.server import FastCuRuntime
from fast_cu.servo import CausalCorrelator, estimate_flow_vector, servo_drag, servo_hold_until, servo_scroll_to


class _Mouse:
    """Takes all input and does nothing."""

    def __init__(self, scroll_result=None):
        self._ecodes = types.SimpleNamespace(EV_KEY=1, EV_REL=2, REL_X=0, REL_Y=1, BTN_LEFT=272, BTN_RIGHT=273, BTN_MIDDLE=274)
        self._rel_ui = self
        self._held_rel_btns = set()
        self._error = None
        self.last_click_ts = 0.0
        self._scroll_result = scroll_result or {"ok": True}

    def _ensure_rel_open(self):
        return True

    def write(self, *_a):
        pass

    def syn(self):
        pass

    def scroll(self, dy=0, dx=0):
        return self._scroll_result


class _Screen:
    """Shows one picture of a single gray after the other, then stays at the last."""

    def __init__(self, *grays):
        self._frames = [CachedFrame(seq=i, image=np.full((60, 80, 3), gray, np.uint8)) for i, gray in enumerate(grays, 1)]

    def get_latest(self):
        return self._frames.pop(0) if len(self._frames) > 1 else self._frames[0]


class TestServoDragAndScroll(unittest.TestCase):
    def test_drag_needs_a_direction(self):
        self.assertFalse(servo_drag(_Screen(0), _Mouse(), dx=0, dy=0)["ok"])

    def test_drag_waits_for_the_app_to_react(self):
        flows = iter([(0.0, 0.0, 0.0), (10.0, 0.0, 10.0)])  # the first picture is from before the reaction
        delays = CausalCorrelator(default_ms=80.0)
        with patch("fast_cu.servo.estimate_flow_gray", side_effect=lambda *_a, **_k: next(flows, (0.0, 0.0, 0.0))):
            res = servo_drag(
                _Screen(10, 10, 20),
                _Mouse(),
                dx=40,
                dy=0,
                target_flow_x=8.0,
                steps=3,
                settle_ms=60.0,
                correlator=delays,
                app_id="testapp",
            )
        self.assertEqual((res["ok"], res["stuck"], res["steps"], res["flow_px"]), (True, False, 1, [10.0, 0.0]))
        self.assertGreater(delays.snapshot()["testapp"]["samples"], 0)

    def test_scroll_to_stops_when_scrolling_fails(self):
        mouse = _Mouse(scroll_result={"ok": False, "error": "scroll boom"})
        res = servo_scroll_to(_Screen(0), mouse, find_text_fn=lambda *_a, **_k: [], text="Missing", max_scrolls=2)
        self.assertFalse(res["ok"])
        self.assertIn("scroll boom", res["error"])

    def test_scroll_to_gives_the_place_on_the_screen(self):
        hit = types.SimpleNamespace(text="Target", score=0.95, center=(12, 20))
        res = servo_scroll_to(_Screen(0), _Mouse(), find_text_fn=lambda *_a, **_k: [hit], text="Target", roi=[100, 200, 80, 60])
        self.assertTrue(res["ok"])
        self.assertEqual((res["match"]["cx"], res["match"]["cy"]), (112, 220))


class TestServo(unittest.TestCase):
    def test_causal_correlator_and_logprobs(self):
        cc = CausalCorrelator(default_ms=40.0, alpha=0.5)
        self.assertEqual(cc.estimate_ms("blender"), 40.0)
        cc.record("Blender", 20.0)
        cc.record("blender", 60.0)
        self.assertEqual(cc.estimate_ms("blender"), 40.0)
        self.assertEqual(cc.snapshot()["blender"]["samples"], 2)

        choice = {
            "logprobs": {
                "content": [
                    {
                        "top_logprobs": [
                            {"token": "Yes", "logprob": -0.1},
                            {"token": "No", "logprob": -2.5},
                        ]
                    }
                ]
            }
        }
        p_yes = _extract_p_yes(choice)
        self.assertIsNotNone(p_yes)
        assert p_yes is not None
        self.assertGreater(p_yes, 0.85)
        self.assertLessEqual(p_yes, 1.0)

    def test_optical_flow_detects_shift(self):
        rng = np.random.default_rng(7)
        base = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
        shifted = np.roll(base, shift=6, axis=1)
        dx, _dy, mag = estimate_flow_vector(base, shifted)
        self.assertGreater(dx, 2.0)
        self.assertGreater(mag, 2.0)

    def test_servo_hold_until_triggers_on_diff(self):
        rt = FastCuRuntime()
        img0 = np.zeros((60, 60, 3), dtype=np.uint8)
        img1 = np.full((60, 60, 3), 255, dtype=np.uint8)
        rt.capture.inject_frame(img0)
        cc = CausalCorrelator()

        def _flip():

            time.sleep(0.025)
            rt.capture.inject_frame(img1)

        t = threading.Thread(target=_flip, daemon=True)
        t.start()
        res = servo_hold_until(rt.capture, rt.uinput, combo="w", max_ms=300, min_diff_ratio=0.1, poll_ms=5, correlator=cc, app_id="test")
        t.join(timeout=1.0)
        self.assertTrue(res["ok"])
        self.assertTrue(res["triggered"])
        self.assertEqual(res["mode"], "diff")
        self.assertLess(res["elapsed_ms"], 200.0)

        # Flow mode triggers on genuine scene translation
        rng = np.random.default_rng(11)
        f0 = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
        f1 = np.roll(f0, shift=8, axis=1)
        rt.capture.inject_frame(f0)

        def _shift():

            time.sleep(0.025)
            rt.capture.inject_frame(f1)

        t2 = threading.Thread(target=_shift, daemon=True)
        t2.start()
        res_f = servo_hold_until(rt.capture, rt.uinput, combo="d", mode="flow", min_flow_px=2.0, mask_hud=True, max_ms=300, poll_ms=5)
        t2.join(timeout=1.0)
        self.assertTrue(res_f["ok"])
        self.assertTrue(res_f["triggered"])
        self.assertEqual(res_f["mode"], "flow")
        self.assertGreater(abs(res_f["flow_px"][0]), 2.0)

    def test_proxy_gray(self):
        raw = np.zeros((100, 120, 4), dtype=np.uint8)
        raw[:, :, 2] = 200  # BGRx red channel
        fr = CachedFrame(raw=raw, raw_format="BGRx")
        pg = fr.proxy_gray(roi=[0, 0, 120, 100], stride=4)
        self.assertEqual(pg.shape, (25, 30))
        self.assertEqual(pg.dtype, np.uint8)
        self.assertGreater(int(pg[0, 0]), 40)
        # Ensure lazy full-frame conversion was NOT triggered
        self.assertIsNone(fr._image)
