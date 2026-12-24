"""Questions to the local model."""

from __future__ import annotations

import base64
import types
from unittest.mock import patch

import numpy as np
from helpers import KWinFreeTestCase

from fast_cu import deps, local_vlm, server, vision


class TestLocalVlm(KWinFreeTestCase):
    def test_locate_any_forwards_roi_and_auto_window_roi(self):
        rt, _ = self._rt_with_fake_input()
        img = np.zeros((1152, 3968, 3), dtype=np.uint8)
        rt.capture.get_latest = lambda: types.SimpleNamespace(image=img, seq=1, width=3968, height=1152)
        rt.uinput.set_monitor_mapping(3968, 1152, 0, 0, 3968, 1152, 3968, 1152)

        seen_roi = {}

        def fake_ground(_img, _q, roi=None, **_kw):
            seen_roi["roi"] = roi
            return {"ok": True, "cx": 2000, "cy": 500, "raw": "80,500", "method": "local_vlm"}

        with (
            patch("fast_cu.deps.find_text_in_image", return_value=[]),
            patch("fast_cu.deps.ground_with_local_vlm", side_effect=fake_ground),
            patch(
                "fast_cu.deps.active_window_kwin",
                return_value={"app_id": "krita", "caption": "Krita", "x": 1920, "y": 0, "w": 2048, "h": 1108},
            ),
        ):
            res = rt.execute_step({"op": "locate_any", "text": "brush icon"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["source"], "local_vlm")
        self.assertEqual(seen_roi["roi"], [1920, 0, 2048, 1108])

    def test_click_color_fast_profile_and_vlm_max_side(self):
        rt, _ = self._rt_with_fake_input()

        # (a) click_color locates largest connected blob (ignores smaller duplicate swatch)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[5:10, 5:10] = (0, 255, 255)  # tiny 5x5 decoy
        img[20:40, 60:80] = (0, 255, 255)  # largest 20x20 cyan swatch center (70, 30)
        rt.capture.inject_frame(img)
        clicked = []
        rt.uinput.move_and_click = lambda x, y, button="left", count=1: (clicked.append((x, y, button, count)), {"ok": True})[1]
        res = rt.execute_step({"op": "click_color", "hex": "#00ffff", "roi": [0, 0, 100, 100]})
        self.assertTrue(res["ok"])
        self.assertEqual(clicked, [(70, 30, "left", 1)])

        # (b) profile='fast' cuts stroke dwell timings while staying >= 1 60Hz frame
        seen_kw = []
        rt.uinput.stroke = lambda pts, button="left", **kw: (seen_kw.append(kw), {"ok": True})[1]
        rt._batch_profile = "fast"
        rt.execute_step({"op": "stroke", "points": [[0, 0], [10, 10]]})
        self.assertEqual(seen_kw[0]["step_delay_ms"], 0.8)
        self.assertEqual(seen_kw[0]["end_dwell_ms"], 16.0)
        self.assertEqual(seen_kw[0]["post_release_ms"], 18.0)
        rt._batch_profile = "balanced"

        # (c) check_with_local_vlm defaults to 672px on full frames, 392px on ROIs
        local_vlm._ENC_CACHE.clear()
        seen_max = []

        def _fake_enc(work, roi, max_side=504, align=28, quality=75):
            seen_max.append(max_side)
            return {"data_base64": "AAAA", "width": 392, "height": 224}

        with (
            patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11434/v1"}),
            patch("fast_cu.local_vlm._encode_aligned_cached", side_effect=_fake_enc),
            patch("fast_cu.local_vlm._post_chat", return_value=({"choices": [{"message": {"content": "YES"}}]}, 50.0)),
        ):
            vr_full = local_vlm.check_with_local_vlm(np.zeros((720, 1280, 3), dtype=np.uint8), "visible?")
            vr_roi = local_vlm.check_with_local_vlm(np.zeros((720, 1280, 3), dtype=np.uint8), "visible?", roi=[10, 10, 300, 200])
        self.assertTrue(vr_full["ok"] and vr_roi["ok"])
        self.assertEqual(seen_max, [672, 392])

    def test_image_first_kv_prefix_aligned_cache_and_cv2_jpeg(self):
        # (a) image_url precedes text in payload for KV-cache prefix reuse
        p = local_vlm._make_payload("qwen2.5vl:3b", "is red?", "AAAA", max_tokens=4)
        content = p["messages"][0]["content"]
        self.assertEqual([c["type"] for c in content], ["image_url", "text"])

        # (b) 28-px alignment and dirty-gate JPEG cache reuse
        local_vlm._ENC_CACHE.clear()
        img = np.zeros((160, 320, 3), dtype=np.uint8)
        e1 = local_vlm._encode_aligned_cached(img, [10, 20, 320, 160], max_side=504, align=28)
        self.assertEqual(e1["width"] % 28, 0)
        self.assertEqual(e1["height"] % 28, 0)
        self.assertEqual(e1["coord_width"], 320)
        self.assertEqual(e1["coord_height"], 160)

        # Tiny 1-pixel change (diff << 0.002) reuses exact same cached dict/base64
        img_tiny = img.copy()
        img_tiny[0, 0] = [255, 255, 255]
        e2 = local_vlm._encode_aligned_cached(img_tiny, [10, 20, 320, 160], max_side=504, align=28)
        self.assertIs(e2, e1)

        # Large change invalidates cache and produces fresh JPEG bytes
        img_big = np.full((160, 320, 3), 200, dtype=np.uint8)
        e3 = local_vlm._encode_aligned_cached(img_big, [10, 20, 320, 160], max_side=504, align=28)
        self.assertIsNot(e3, e1)
        self.assertNotEqual(e3["data_base64"], e1["data_base64"])

        # (c) cv2.imencode produces valid JPEG magic bytes (0xFF 0xD8 ... 0xFF 0xD9)
        enc = vision.encode_jpeg_base64(img_big, quality=75, max_width=200, max_height=200)
        raw = base64.b64decode(enc["data_base64"])
        self.assertEqual(raw[:2], b"\xff\xd8")
        self.assertEqual(raw[-2:], b"\xff\xd9")

    def test_detect_dialog_flat_dict_and_compare_resize_safety(self):
        rt, _ = self._rt_with_fake_input()
        rt._active_window = lambda: {"app_id": "app.main"}  # the gate must not consume the window sequence below
        # (a) detect_dialog works with flat active_window_kwin() dict
        seq = iter(
            [
                {"app_id": "app.main", "caption": "Main"},
                {"app_id": "app.main", "caption": "Save Dialog"},
            ]
        )
        with patch.object(deps, "active_window_kwin", side_effect=lambda: next(seq)):
            res, _ = rt.click({"x": 100, "y": 100, "detect_dialog": True})
        self.assertTrue(res["ok"])
        self.assertEqual(res["window_changed"]["to"], "Save Dialog")

        # (b) detect_dialog does not crash if active_window_kwin() returns None
        seq_none = iter([{"app_id": "app.main", "caption": "Main"}, None])
        with patch.object(deps, "active_window_kwin", side_effect=lambda: next(seq_none)):
            res2, _ = rt.click({"x": 100, "y": 100, "detect_dialog": True})
        self.assertTrue(res2["ok"])
        self.assertNotIn("window_changed", res2)

        # (c) compare_with_local_vlm handles mismatched frame shapes safely
        a = np.zeros((100, 120, 3), dtype=np.uint8)
        b = np.full((140, 160, 3), 255, dtype=np.uint8)
        with (
            patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11434/v1"}),
            patch.object(local_vlm, "_post_chat", return_value=({"choices": [{"message": {"content": "YES"}}]}, 10.0)),
        ):
            cmp_res = local_vlm.compare_with_local_vlm(a, b, "changed?")
        self.assertTrue(cmp_res["ok"])
        self.assertEqual(cmp_res["diff_ratio"], 1.0)

    def test_expect_vlm(self):
        rt = server.FastCuRuntime()
        rt.capture.inject_frame(np.zeros((60, 80, 3), dtype=np.uint8))
        rt._execute_step_core = lambda st: {"ok": True}
        with patch("fast_cu.deps.check_with_local_vlm", return_value={"ok": True, "passed": True, "raw": "Yes"}) as vlm:
            r = rt.execute_step({"op": "x", "expect": {"vlm": "Is there a hat?", "within_ms": 300}})
        self.assertTrue(r["ok"], r)
        self.assertEqual(vlm.call_args.args[1], "Is there a hat?")
        with patch("fast_cu.deps.check_with_local_vlm", return_value={"ok": True, "passed": False, "raw": "NO"}):
            r = rt.execute_step({"op": "x", "expect": {"vlm": "Is there a hat?", "within_ms": 200}})
        self.assertFalse(r["ok"])
        self.assertIn("vlm 'Is there a hat?' -> NO", r["expect_failed"])
