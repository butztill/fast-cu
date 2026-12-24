"""Closed-loop dragging, scrolling and holding."""

from __future__ import annotations

import threading
import time
import unittest

import numpy as np

from fast_cu import safety_watchdog
from fast_cu.capture import CachedFrame
from fast_cu.local_vlm import _extract_p_yes
from fast_cu.server import FastCuRuntime
from fast_cu.servo import CausalCorrelator, estimate_flow_vector, servo_hold_until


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

    def test_proxy_gray_and_watchdog_import(self):
        raw = np.zeros((100, 120, 4), dtype=np.uint8)
        raw[:, :, 2] = 200  # BGRx red channel
        fr = CachedFrame(raw=raw, raw_format="BGRx")
        pg = fr.proxy_gray(roi=[0, 0, 120, 100], stride=4)
        self.assertEqual(pg.shape, (25, 30))
        self.assertEqual(pg.dtype, np.uint8)
        self.assertGreater(int(pg[0, 0]), 40)
        self.assertTrue(callable(safety_watchdog.run_watchdog))
        # Ensure lazy full-frame conversion was NOT triggered
        self.assertIsNone(fr._image)
