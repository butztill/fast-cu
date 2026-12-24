"""Icons, remembered places and `smart_click`."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import KWinFreeTestCase

from fast_cu import __version__, deps, server
from fast_cu.icons import IconStore
from fast_cu.ui_map import UiMapStore


class TestFindTargets(KWinFreeTestCase):
    def test_icon_color_match_and_click_dialog_guard(self):
        with tempfile.TemporaryDirectory() as td:
            store = IconStore(Path(td))
            frame = np.zeros((100, 160, 3), dtype=np.uint8)
            # Identical luminance squares, different hues: red vs green
            frame[20:52, 20:52] = [200, 50, 50]
            frame[20:52, 100:132] = [50, 200, 50]
            frame[26:46, 26:46] = [240, 80, 80]
            frame[26:46, 106:126] = [80, 240, 80]
            store.save_patch(frame, 116, 36, "krita", "green_btn", size=32)
            m = store.match(frame, "krita", "green_btn", scales=(1.0,), use_color=True, min_score=0.9)
            self.assertTrue(m["ok"], m)
            self.assertTrue(m["color_match"])
            self.assertAlmostEqual(m["cx"], 116, delta=2)

        rt = server.FastCuRuntime()
        rt.uinput.move_and_click = lambda x, y, button="left", count=1: {"ok": True, "x": x, "y": y}
        win_seq = iter(
            [
                {"ok": True, "window": {"app_id": "krita", "caption": "Canvas – Krita"}},
                {"ok": True, "window": {"app_id": "krita", "caption": "Erweiterter Farbwähler – Krita"}},
            ]
        )
        with patch("fast_cu.deps.active_window_kwin", side_effect=lambda: next(win_seq)):
            res, _ = rt.click({"x": 10, "y": 10, "detect_dialog": True})
        self.assertTrue(res["ok"])
        self.assertIn("window_changed", res)
        self.assertIn("Erweiterter Farbwähler", res["window_changed"]["to"])

    def test_ui_map_relative_cache_and_click_ui_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            store = UiMapStore(path=Path(td) / "ui_map.json")
            img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
            img[200:220, 500:520] = (255, 128, 0)

            # (a) First sighting is provisional; second consistent sighting promotes to stable
            win1 = {"x": 0, "y": 0, "w": 1000, "h": 500}
            r_first = store.remember("blender", "new_mat", 510, 210, win_rect=win1, image=img)
            self.assertEqual(r_first["status"], "provisional")
            self.assertIsNone(store.lookup("blender", "new_mat", win_rect=win1))
            r_second = store.remember("blender", "new_mat", 512, 211, win_rect=win1, image=img)
            self.assertEqual(r_second["status"], "stable")

            win2 = {"x": 1920, "y": 100, "w": 1000, "h": 500}
            hit = store.lookup("blender", "new_mat", win_rect=win2)
            self.assertIsNotNone(hit)
            self.assertEqual((hit["cx"], hit["cy"]), (2432, 311))
            self.assertEqual(hit["coord_mode"], "window_rel")

            # (b) Moving elements reset to provisional automatically (no hardcoded app blocklist!)
            r_moved = store.remember("firefox", "reload_btn", 100, 100, win_rect=win1)
            self.assertEqual(r_moved["status"], "provisional")
            r_stable_ff = store.remember("firefox", "reload_btn", 102, 100, win_rect=win1)
            self.assertEqual(r_stable_ff["status"], "stable")
            r_drifted = store.remember("firefox", "buy_btn", 100, 100, win_rect=win1)
            r_drifted2 = store.remember("firefox", "buy_btn", 300, 400, win_rect=win1)
            self.assertEqual(r_drifted["status"], "provisional")
            self.assertEqual(r_drifted2["status"], "provisional")
            self.assertIsNone(store.lookup("firefox", "buy_btn", win_rect=win1))

            # >20% window resize is rejected safely
            big_win = {"x": 0, "y": 0, "w": 1500, "h": 900}
            self.assertIsNone(store.lookup("blender", "new_mat", win_rect=big_win))

            # Thin dark cursor resting over the center does not break median RGB signature
            with_cursor = img.copy()
            with_cursor[208:213, 509:513] = (0, 0, 0)
            self.assertIsNotNone(store.lookup("blender", "new_mat", win_rect=win1, image=with_cursor, max_rgb_diff=20))
            # 2 consecutive RGB verification misses auto-prune the entry
            blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
            self.assertIsNotNone(store.lookup("blender", "new_mat", win_rect=win1, image=img, max_rgb_diff=20))
            self.assertIsNone(store.lookup("blender", "new_mat", win_rect=win1, image=blank, max_rgb_diff=20))
            self.assertIsNone(store.lookup("blender", "new_mat", win_rect=win1, image=blank, max_rgb_diff=20))
            self.assertNotIn("new_mat", store.list_app("blender"))

            # (c) click_ui learns on 2 consistent hits, then serves directly from ui_map
            rt, _ = self._rt_with_fake_input()
            rt.ui_map = store
            rt.capture.inject_frame(img)
            clicked = []
            rt.uinput.move_and_click = lambda x, y, button="left", count=1: (clicked.append((x, y)), {"ok": True})[1]
            with patch.object(rt, "_active_app_and_rect", return_value=("kolourpaint", win1)):
                r1 = rt.execute_step({"op": "click_ui", "key": "orange_swatch", "hex": "#ff8000", "roi": [480, 180, 60, 60]})
                r2 = rt.execute_step({"op": "click_ui", "key": "orange_swatch", "hex": "#ff8000", "roi": [480, 180, 60, 60]})
                r3 = rt.execute_step({"op": "click_ui", "key": "orange_swatch"})
            self.assertEqual(r1["source"], "fallback_provisional")
            self.assertEqual(r2["source"], "fallback_stable")
            self.assertEqual(r3["source"], "ui_map")
            self.assertEqual(len(clicked), 3)

    def test_ui_map_template_and_context(self):
        self.assertEqual(__version__, "1.10.2")
        with tempfile.TemporaryDirectory() as td:
            store = UiMapStore(Path(td) / "ui_map.json")
            # Textured icon patch (checkerboard) -> stores tpl & verifies NCC
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            for y in range(40, 60):
                for x in range(40, 60):
                    img[y, x] = [240, 240, 240] if ((x // 3 + y // 3) % 2 == 0) else [20, 20, 20]
            wrect = {"x": 0, "y": 0, "w": 100, "h": 100}
            store.remember("org.test.app", "checker", 50, 50, win_rect=wrect, image=img, context="Edit Mode")
            store.remember("org.test.app", "checker", 50, 50, win_rect=wrect, image=img, context="Edit Mode")

            hit = store.lookup("org.test.app", "checker", win_rect=wrect, image=img, min_template_score=0.8, context="edit mode")
            self.assertIsNotNone(hit)
            self.assertTrue(hit["context_match"])
            self.assertGreaterEqual(hit["template_score"], 0.99)

            # Context mismatch rejected when require_context=True
            miss_ctx = store.lookup("org.test.app", "checker", win_rect=wrect, image=img, context="Object Mode", require_context=True)
            self.assertIsNone(miss_ctx)

            # Different texture fails template verification (first miss)
            other = np.zeros((100, 100, 3), dtype=np.uint8)
            other[40:60, 40:60] = [200, 40, 40]
            # Add vertical stripes so std is high but uncorrelated
            for x in range(40, 60, 2):
                other[40:60, x] = [10, 10, 10]
            miss_tpl = store.lookup("org.test.app", "checker", win_rect=wrect, image=other, min_template_score=0.8)
            self.assertIsNone(miss_tpl)

            # Flat solid swatch skips template NCC cleanly
            flat = np.full((100, 100, 3), [30, 120, 220], dtype=np.uint8)
            saved = store.remember("org.test.app", "swatch", 50, 50, win_rect=wrect, image=flat)
            self.assertNotIn("tpl", saved)

    def test_smart_click_cascade_and_batch_timing(self):
        rt, fake_in = self._rt_with_fake_input()
        with tempfile.TemporaryDirectory() as td:
            rt.ui_map = UiMapStore(Path(td) / "ui_map.json")
            img = np.zeros((120, 200, 3), dtype=np.uint8)
            img[40:70, 80:110] = [0, 200, 255]  # bright cyan blob centered ~ (95, 55)

            class _Frame:
                def __init__(self, arr):
                    self.image = arr
                    self.width = arr.shape[1]
                    self.height = arr.shape[0]
                    self.seq = 1

            rt.capture.get_latest = lambda: _Frame(img)
            with (
                patch.object(deps, "active_window_kwin", return_value={"app_id": "test.paint", "x": 0, "y": 0, "w": 200, "h": 120}),
                patch.object(deps, "window_rect_in_capture", return_value=(0, 0, 200, 120)),
            ):
                # Pass 1: color blob fallback -> learns provisional
                r1 = rt.execute_step({"op": "smart_click", "key": "cyan_btn", "hex": "#00c8ff", "allow_vlm": False})
                self.assertTrue(r1["ok"])
                self.assertEqual(r1["source"], "color_blob")
                self.assertEqual(r1["ui_map_status"], "provisional")

                # Pass 2: still provisional -> color blob again -> promoted to stable
                r2 = rt.execute_step({"op": "smart_click", "key": "cyan_btn", "hex": "#00c8ff", "allow_vlm": False})
                self.assertTrue(r2["ok"])
                self.assertEqual(r2["source"], "color_blob")
                self.assertEqual(r2["ui_map_status"], "stable")

                # Pass 3: no hex fallback needed -> served directly from ui_map
                r3 = rt.execute_step({"op": "smart_click", "key": "cyan_btn", "allow_vlm": False})
                self.assertTrue(r3["ok"])
                self.assertEqual(r3["source"], "ui_map")
                self.assertEqual(r3["coord_mode"], "window_rel")

            # Batch timing telemetry
            out, _ = rt.handle_tool(
                "cu_batch",
                {
                    "steps": [{"op": "key", "combo": "a"}, {"op": "sleep_ms", "ms": 2}],
                    "timing": True,
                    "verbose": True,
                    "require_window": False,
                    "unguarded_reason": "unit test",
                },
            )
            self.assertIn("total_ms", out)
            self.assertIn("slowest", out)
            self.assertEqual(len(out["slowest"]), 2)
            self.assertIn("ms", out["steps"][0])
