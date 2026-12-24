"""Comparing, cropping and marking pictures."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from helpers import KWinFreeTestCase

from fast_cu import server
from fast_cu.capture import PipeWireFrameCache
from fast_cu.icons import IconStore
from fast_cu.server import FastCuRuntime
from fast_cu.vision import (
    Mark,
    compute_dirty_rect,
    compute_frame_diff_ratio,
    crop_rect,
    encode_jpeg_base64,
    render_som_overlay,
    wait_until_settled,
)


class TestVision(unittest.TestCase):
    def test_dirty_rect_none_when_identical(self):
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        self.assertIsNone(compute_dirty_rect(img, img.copy()))
        self.assertEqual(compute_frame_diff_ratio(img, img.copy()), 0.0)

    def test_dirty_rect_detects_changed_box(self):
        a = np.zeros((200, 300, 3), dtype=np.uint8)
        b = a.copy()
        b[50:90, 100:160] = 255
        rect = compute_dirty_rect(a, b, pad=10)
        self.assertIsNotNone(rect)
        assert rect is not None
        self.assertLessEqual(rect.x, 100)
        self.assertLessEqual(rect.y, 50)
        self.assertGreaterEqual(rect.x + rect.w, 160)
        self.assertGreaterEqual(rect.y + rect.h, 90)
        cropped = crop_rect(b, rect)
        self.assertEqual(cropped.shape[:2], (rect.h, rect.w))

    def test_wait_until_settled_detects_animation_end(self):
        frames = [
            np.full((60, 60, 3), 0, dtype=np.uint8),
            np.full((60, 60, 3), 80, dtype=np.uint8),
            np.full((60, 60, 3), 160, dtype=np.uint8),
            np.full((60, 60, 3), 220, dtype=np.uint8),
            np.full((60, 60, 3), 220, dtype=np.uint8),
            np.full((60, 60, 3), 220, dtype=np.uint8),
        ]
        idx = [0]

        def _get():
            f = frames[min(idx[0], len(frames) - 1)]
            idx[0] += 1
            return f

        res = wait_until_settled(_get, baseline=frames[0], stable_ms=30, timeout_ms=500, poll_ms=15)
        self.assertTrue(res["settled"])
        self.assertTrue(res["changed"])

    def test_som_overlay_and_jpeg_encode(self):
        img = np.full((300, 400, 3), 30, dtype=np.uint8)
        marks = [Mark(id=1, x=20, y=40, w=80, h=30, label="Save", role="push button")]
        overlaid, meta = render_som_overlay(img, marks)
        self.assertEqual(len(meta), 1)
        self.assertEqual(meta[0]["cx"], 60)
        self.assertEqual(meta[0]["cy"], 55)
        self.assertGreater(compute_frame_diff_ratio(img, overlaid), 0.0)
        enc = encode_jpeg_base64(overlaid, quality=70, max_width=200)
        self.assertEqual(enc["mime_type"], "image/jpeg")
        self.assertEqual(enc["width"], 200)
        self.assertGreater(enc["bytes"], 100)


class TestObserve(KWinFreeTestCase):
    def test_observe_dirty_skips_unchanged_frame(self):
        rt = FastCuRuntime()
        frame = np.full((120, 160, 3), 50, dtype=np.uint8)
        rt.capture.inject_frame(frame)
        first, img1 = rt.observe({"mode": "dirty", "tree": "none", "wait_settled": False})
        self.assertTrue(first["ok"])
        self.assertIsNotNone(img1)

        second, img2 = rt.observe({"mode": "dirty", "tree": "none", "wait_settled": False})
        self.assertTrue(second["ok"])
        self.assertIsNone(img2)
        self.assertIn("0 image tokens", second["frame_note"])

    def test_icons_ring_buffer_and_closed_loop(self):
        with tempfile.TemporaryDirectory() as td:
            rt = FastCuRuntime()
            rt.icons = IconStore(Path(td))

            # Build frame with a distinctive icon patch at (150, 120)
            frame = np.full((300, 400, 3), 40, dtype=np.uint8)
            frame[110:130, 140:160] = (255, 140, 30)
            frame[116:124, 146:154] = (20, 20, 20)
            rt.capture.inject_frame(frame)
            rt.capture.inject_frame(frame.copy())
            self.assertEqual(len(rt.capture.get_recent_frames(0)), 2)
            self.assertEqual(len(rt.capture.get_recent_frames(1)), 1)

            saved = rt.execute_step({"op": "save_icon", "x": 150, "y": 120, "app": "blender", "name": "orange_btn", "size": 32})
            self.assertTrue(saved["ok"])

            found = rt.execute_step({"op": "locate_icon", "app": "blender", "name": "orange_btn", "anchor": "btn"})
            self.assertTrue(found["ok"])
            self.assertLessEqual(abs(found["cx"] - 150), 2)
            self.assertLessEqual(abs(found["cy"] - 120), 2)
            self.assertIn("btn", rt._anchors)

            any_hit = rt.execute_step({"op": "locate_any", "app": "blender", "icon": "orange_btn", "anchor": "any_btn"})
            self.assertTrue(any_hit["ok"])
            self.assertEqual(any_hit["source"], "icon")
            self.assertIn("any_btn", rt._anchors)
            self.assertIn("local_vlm", rt.status())

    def test_observe_full_roi_and_window_mode(self):
        rt = server.FastCuRuntime()
        rt.capture.inject_frame(np.zeros((200, 400, 3), dtype=np.uint8))

        # mode="full" now honors roi
        out_roi, img_roi = rt.observe({"mode": "full", "roi": [100, 20, 150, 80], "tree": "none", "wait_settled": False})
        self.assertIsNotNone(img_roi)
        self.assertEqual(out_roi["image_meta"]["offset"], [100, 20])
        self.assertEqual(out_roi["image_meta"]["coord_width"], 150)
        self.assertEqual(out_roi["image_meta"]["coord_height"], 80)
        self.assertEqual(out_roi["roi"], {"x": 100, "y": 20, "w": 150, "h": 80})

        # mode="window" crops to active window rect
        with patch.object(rt, "_active_app_and_rect", return_value=("blender", {"x": 200, "y": 10, "w": 180, "h": 120})):
            out_win, img_win = rt.observe({"mode": "window", "tree": "none", "wait_settled": False})
        self.assertIsNotNone(img_win)
        self.assertEqual(out_win["image_meta"]["offset"], [200, 10])
        self.assertEqual(out_win["image_meta"]["coord_width"], 180)
        self.assertEqual(out_win["image_meta"]["coord_height"], 120)

        # mode="full" with grid=True succeeds without error
        out_grid, _ = rt.observe({"mode": "full", "grid": True, "tree": "none", "wait_settled": False})
        self.assertTrue(out_grid["ok"])

        # compact cu_batch output must keep set_fields warnings (no_visible_change)
        rt._execute_step_core = lambda st: (
            {"ok": True, "fields": 3, "no_visible_change": True} if st.get("op") == "set_fields" else {"ok": True}
        )
        with (
            patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender"}),
            patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "blender", "active": True}]),
        ):
            bout, _ = rt.handle_tool(
                "cu_batch",
                {
                    "require_window": "blender",
                    "steps": [{"op": "key", "combo": "a"}, {"op": "set_fields", "values": [1, 2, 3], "x": 10, "y": 10}],
                },
            )
        self.assertEqual([s["op"] for s in bout["steps"]], ["set_fields"])
        self.assertTrue(bout["steps"][0]["result"]["no_visible_change"])

        # set_fields ignores tiny 1px speck / hover noise in the field band and flags no_visible_change
        rt2 = server.FastCuRuntime()
        base = np.zeros((200, 400, 3), dtype=np.uint8)
        noisy = base.copy()
        noisy[50, 200] = [255, 255, 255]  # single changed pixel (caret/outline speck)
        rt2.capture.inject_frame(base)
        rt2._execute_step_core = lambda st: {"ok": True, "x": 200, "y": 50}

        def _fake_type(*a, **k):
            rt2.capture.inject_frame(noisy)
            return {"ok": True}

        with patch.object(rt2.uinput, "press_combo", return_value={"ok": True}), patch.object(rt2, "type_text", side_effect=_fake_type):
            sf_res = rt2.set_fields({"x": 200, "y": 50, "values": [1.0, 2.0, 3.0]})
        self.assertTrue(sf_res.get("no_visible_change"), sf_res)
        self.assertIn("hint", sf_res)

        # set_fields check_change=False skips the no_visible_change poll entirely
        with patch.object(rt2.uinput, "press_combo", return_value={"ok": True}), patch.object(rt2, "type_text", side_effect=_fake_type):
            sf_fast = rt2.set_fields({"x": 200, "y": 50, "values": [1.0, 2.0, 3.0], "check_change": False})
        self.assertNotIn("no_visible_change", sf_fast)

        # FAST_CU_FPS clamps up to 240 and reports target_fps in status()

        self.assertEqual(PipeWireFrameCache(target_fps=180).status()["target_fps"], 180)
        self.assertEqual(PipeWireFrameCache(target_fps=999).status()["target_fps"], 240)

        # set_fields fail_on_no_change=True turns no_visible_change into a fail-fast error
        with patch.object(rt2.uinput, "press_combo", return_value={"ok": True}), patch.object(rt2, "type_text", side_effect=_fake_type):
            sf_fail = rt2.set_fields({"x": 200, "y": 50, "values": [1.0, 2.0, 3.0], "fail_on_no_change": True})
        self.assertFalse(sf_fail["ok"])
        self.assertTrue(sf_fail.get("no_visible_change"))
        self.assertIn("error", sf_fail)

        # click_text supports below anchor and occurrence disambiguation

        def _mk_match(text, cx, cy, score=0.95):
            return SimpleNamespace(text=text, center=(cx, cy), score=score, to_dict=lambda: {"text": text, "center": [cx, cy]})

        m_color = _mk_match("Color", 100, 120)
        m_obj1 = _mk_match("Object", 100, 80)  # above Color (e.g. Wireframe -> Object)
        m_obj2 = _mk_match("Object", 100, 160)  # below Color

        def _fake_find(_img, q, **_kw):
            if q == "Color":
                return ([m_color], False)
            if q == "Object":
                return ([m_obj1, m_obj2], False)
            return ([], False)

        with (
            patch.object(rt2, "_find_text_with_roi_fallback", side_effect=_fake_find),
            patch.object(rt2.uinput, "move_and_click", return_value={"ok": True}) as mock_mc,
        ):
            res_b = rt2.click_text({"text": "Object", "below": "Color", "roi": [0, 0, 300, 300]})
            self.assertTrue(res_b["ok"])
            self.assertEqual(mock_mc.call_args.args[:2], (100, 160))
            res_occ = rt2.click_text({"text": "Object", "occurrence": 1, "roi": [0, 0, 300, 300]})
            self.assertTrue(res_occ["ok"])
            self.assertEqual(mock_mc.call_args.args[:2], (100, 160))
            res_oob = rt2.click_text({"text": "Object", "occurrence": 5, "roi": [0, 0, 300, 300]})
            self.assertFalse(res_oob["ok"])

        # cu_batch auto-settles before observe_end on mutating batches even when wait_settled=False
        with (
            patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender"}),
            patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "blender", "active": True}]),
            patch("fast_cu.deps.wait_until_settled", return_value={"ok": True, "elapsed_ms": 80}) as mock_settle,
            patch.object(rt2, "observe", return_value=({"ok": True}, None)),
        ):
            rt2._execute_step_core = lambda st: {"ok": True}
            rt2.handle_tool(
                "cu_batch",
                {"require_window": "blender", "wait_settled": False, "observe_end": "window", "steps": [{"op": "key", "combo": "a"}]},
            )
            self.assertTrue(mock_settle.called)

        # Coordinate-free click/hold refuses to click when cursor is outside require_window (e.g. taskbar / other monitor)
        mc_win = {"app_id": "com.mojang.minecraft", "x": 1920, "y": 0, "w": 2048, "h": 1108}
        with (
            patch("fast_cu.deps.active_window_kwin", return_value=mc_win),
            patch("fast_cu.deps.cursor_pos_kwin", return_value=(400, 1090)),
            patch("fast_cu.deps.wait_cursor_pos_update", return_value=None),
            patch.object(rt2.uinput, "rel_button", return_value={"ok": True}) as mock_rb,
        ):
            out_out, _ = rt2.click({"button": "right", "require_window": "minecraft"})
            self.assertFalse(out_out["ok"])
            self.assertTrue(out_out.get("cursor_outside_window"))
            self.assertFalse(mock_rb.called)
        with (
            patch("fast_cu.deps.active_window_kwin", return_value=mc_win),
            patch("fast_cu.deps.cursor_pos_kwin", return_value=(2944, 554)),
            patch.object(rt2.uinput, "rel_button", return_value={"ok": True}) as mock_rb,
        ):
            out_in, _ = rt2.click({"button": "right", "require_window": "minecraft"})
            self.assertTrue(out_in["ok"])
            self.assertTrue(mock_rb.called)
