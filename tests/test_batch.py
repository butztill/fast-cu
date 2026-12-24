"""Batches, waiting steps and expectations."""

from __future__ import annotations

import os
import shutil
import signal
import tempfile
import threading
import time
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from helpers import KWinFreeTestCase

from fast_cu import deps, grounding, local_vlm, safety_watchdog, server, ui_map, vision
from fast_cu.agent_plan import parse_plan_steps
from fast_cu.batch_helpers import compare_read_values, expand_repeat, is_step_read_only
from fast_cu.capture import CachedFrame, PipeWireFrameCache
from fast_cu.goal_commands import parse_agent_action
from fast_cu.safety import SafetyGuard
from fast_cu.schema import _READ_ONLY_OPS
from fast_cu.server import FastCuRuntime, handle_jsonrpc
from fast_cu.servo import CausalCorrelator, servo_drag, servo_scroll_to
from fast_cu.vision import (
    Mark,
)


class TestBatch(KWinFreeTestCase):
    def test_readonly_batch_allowed_when_paused(self):
        with tempfile.TemporaryDirectory() as td:
            rt = FastCuRuntime()
            rt.safety = SafetyGuard(Path(td) / "PAUSE", Path(td) / "STATUS.json")
            rt.safety.pause("user took over")
            # Pure read-only batch still succeeds while paused
            ok_ro, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}]})
            self.assertTrue(ok_ro["ok"])
            # Mutating step inside batch is still blocked immediately
            blocked, _ = rt.handle_tool(
                "cu_batch", {"steps": [{"op": "key", "combo": "a"}], "require_window": False, "unguarded_reason": "unit test"}
            )
            self.assertFalse(blocked["ok"])
            self.assertTrue(blocked["steps"][0]["result"].get("paused"))

    def test_set_fields_and_key_aliases(self):
        rt, calls = self._rt_with_fake_input()
        rt.click = lambda s: (calls.append(("click", s["x"], s["y"], s["count"])) or {"ok": True}, None)
        sleeps = []
        with patch("time.sleep", side_effect=sleeps.append):
            rt.uinput.last_click_ts = time.monotonic()
            res = rt.execute_step({"op": "set_fields", "x": 10, "y": 20, "values": [1, 2]})
        self.assertTrue(res["ok"], res)
        self.assertTrue(any(s >= 0.09 for s in sleeps), sleeps)
        self.assertEqual(sleeps[-1], 0.12)
        self.assertEqual(
            calls,
            [("click", 10, 20, 2), ("key", "ctrl+a"), ("num", "1"), ("key", "tab"), ("key", "ctrl+a"), ("num", "2"), ("key", "enter")],
        )
        self.assertFalse(rt.execute_step({"op": "set_fields", "x": 1, "y": 1})["ok"])
        self.assertEqual(rt._combo_of({"keys": "ctrl+a"}), "ctrl+a")

        # Label-anchored set_fields (zero hardcoded coordinates)
        calls.clear()
        seen_click_text = {}

        def fake_click_text(a):
            seen_click_text.update(a)
            calls.append(("click_text", a["text"], a["dx"], a["count"]))
            return {"ok": True, "x": 2392, "y": 484, "grounding": "local_ocr"}

        rt.click_text = fake_click_text
        with patch("time.sleep"):
            res_lbl = rt.execute_step(
                {"op": "set_fields", "label": "Location X", "values": [-0.5, 0], "count": 1, "roi": [2100, 350, 300, 450]}
            )
        self.assertTrue(res_lbl["ok"], res_lbl)
        self.assertEqual(res_lbl["anchor"], [2392, 484])
        self.assertEqual(seen_click_text["dx"], 130)
        self.assertEqual(seen_click_text["min_score"], 0.85)
        self.assertEqual(seen_click_text["roi"], [2100, 350, 300, 450])
        self.assertEqual(calls[0], ("click_text", "Location X", 130, 1))

    def test_multi_label_set_fields_and_pixel_ops(self):
        rt, calls = self._rt_with_fake_input()
        seen = []

        def fake_click_text(a):
            seen.append(a["text"])
            return {"ok": True, "x": 200, "y": 100 if a["text"] == "Breite" else 140, "grounding": "local_ocr"}

        rt.click_text = fake_click_text
        img = np.zeros((100, 120, 3), dtype=np.uint8)
        img[20:30, 40:55] = [255, 128, 0]  # #ff8000 patch
        rt.capture.get_latest = lambda: CachedFrame(width=120, height=100, timestamp=0.0, seq=1, image=img)

        with patch("time.sleep"), patch("fast_cu.grounding.ocr_read_text", return_value={"ok": True, "text": "1600"}):
            res = rt.execute_step(
                {
                    "op": "set_fields",
                    "fields": [{"label": "Breite", "value": 1600}, {"label": "Höhe", "value": 900}],
                    "verify": True,
                }
            )
        self.assertTrue(res["ok"], res)
        self.assertEqual(seen, ["Breite", "Höhe"])
        self.assertEqual(res["fields"], 2)
        self.assertEqual(res["details"][0]["read_back"], "1600")

        px = rt.execute_step({"op": "sample_pixel", "x": 45, "y": 25})
        self.assertTrue(px["ok"])
        self.assertEqual(px["hex"], "#ff8000")
        self.assertEqual(px["rgb"], [255, 128, 0])

        fc = rt.execute_step({"op": "find_color", "hex": "#ff8000", "tol": 4})
        self.assertTrue(fc["ok"])
        self.assertEqual(fc["count"], 10 * 15)
        self.assertEqual(fc["box"], [40, 20, 15, 10])

    def test_local_vlm_check_and_repeat_until(self):
        img = np.zeros((100, 120, 3), dtype=np.uint8)
        with patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11434/v1", "FAST_CU_VLM_MODEL": "qwen2.5vl:3b"}):
            with patch("fast_cu.local_vlm._post_chat", return_value=({"choices": [{"message": {"content": "YES"}}]}, 42.0)):
                r_yes = local_vlm.check_with_local_vlm(img, "Is dialog open?")
            self.assertTrue(r_yes["ok"] and r_yes["passed"])
            with patch("fast_cu.local_vlm._post_chat", return_value=({"choices": [{"message": {"content": "NO."}}]}, 39.0)):
                r_no = local_vlm.check_with_local_vlm(img, "Is dialog open?")
            self.assertTrue(r_no["ok"] and not r_no["passed"])
            with patch("fast_cu.local_vlm._post_chat", return_value=({"choices": [{"message": {"content": "maybe"}}]}, 40.0)):
                r_bad = local_vlm.check_with_local_vlm(img, "Is dialog open?")
            self.assertFalse(r_bad["ok"])

        rt, calls = self._rt_with_fake_input()
        # Simulate color appearing on iteration 3
        state = {"n": 0}

        def fake_latest():
            frame = np.zeros((60, 80, 3), dtype=np.uint8)
            if state["n"] >= 3:
                frame[10:20, 10:20] = [0, 255, 0]
            return types.SimpleNamespace(image=frame, seq=state["n"])

        rt.capture.get_latest = fake_latest
        orig_press = rt.uinput.press_combo

        def count_press(c, *a, **k):
            state["n"] += 1
            return orig_press(c, *a, **k)

        rt.uinput.press_combo = count_press
        rt.uinput.hold_keys = lambda c, duration_ms=0, cancel_check=None: count_press(c)

        res = rt.execute_step(
            {
                "op": "repeat_until",
                "until": {"type": "color", "hex": "#00ff00", "tol": 4},
                "do": [{"op": "key", "combo": "down"}],
                "max_steps": 6,
                "interval_ms": 0,
                "check_first": True,
            }
        )
        self.assertTrue(res["ok"] and res["matched"])
        self.assertEqual(res["iterations"], 3)

        # Nested repeat_until rejected cleanly
        rt._in_repeat_until = True
        r_nest = rt.execute_step({"op": "repeat_until", "until": {"type": "text", "text": "x"}, "do": []})
        rt._in_repeat_until = False
        self.assertFalse(r_nest["ok"])

        # Mid-loop require_window abort
        rt._batch_require_window = "krita"
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "firefox", "caption": "Firefox"}):
            r_win = rt.execute_step(
                {
                    "op": "repeat_until",
                    "until": {"type": "color", "hex": "#ff0000", "tol": 4},
                    "do": [{"op": "key", "combo": "down"}],
                    "max_steps": 3,
                    "interval_ms": 0,
                }
            )
        rt._batch_require_window = ""
        self.assertFalse(r_win["ok"])
        self.assertTrue(r_win.get("window_mismatch"))

    def test_autostart_roi_fallback_and_adaptive_sleep(self):
        rt, _ = self._rt_with_fake_input()

        # (a) _maybe_autostart_stream triggers once when restore_token exists
        started = []
        rt.capture.status = lambda: {"has_restore_token": True}
        rt.capture.start = lambda timeout_s=8.0: (started.append(timeout_s), True)[1]
        self.assertTrue(rt._maybe_autostart_stream())
        self.assertEqual(len(started), 1)
        # Cooldown prevents rapid retry
        self.assertFalse(rt._maybe_autostart_stream())
        self.assertEqual(len(started), 1)

        # (b) locate_text / click_text falls back from narrow ROI to active_window
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        rt.capture.inject_frame(img)
        seen_rois = []

        def _fake_find(_img, _q, lang="eng+deu", min_score=0.65, roi=None, **_kw):
            seen_rois.append(roi)
            if roi == [10, 10, 180, 80]:
                return [Mark(id=1, x=40, y=30, w=20, h=10, label="New")]
            return []

        with (
            patch("fast_cu.deps.find_text_in_image", side_effect=_fake_find),
            patch.object(rt, "_resolve_vlm_roi", return_value=[10, 10, 180, 80]),
        ):
            res = rt.execute_step({"op": "locate_text", "text": "New", "roi": [0, 0, 20, 20]})
        self.assertTrue(res["ok"])
        self.assertEqual(res.get("roi_fallback"), "active_window")
        self.assertEqual(seen_rois, [[0, 0, 20, 20], [10, 10, 180, 80]])

        # (c) sleep_ms with until_dirty=True wakes early on frame change
        rt.capture.inject_frame(img)

        def _push():
            time.sleep(0.1)  # the step must have taken its baseline by then
            c = img.copy()
            c[20:60, 20:100] = 255
            rt.capture.inject_frame(c)

        t = threading.Thread(target=_push)
        t.start()
        sr = rt.execute_step({"op": "sleep_ms", "ms": 400, "until_dirty": True})
        t.join()
        self.assertTrue(sr["ok"])
        self.assertTrue(sr.get("woke_dirty"))
        self.assertLess(sr["slept_ms"], 250)

    def test_lazy_bgrx_capture_and_filmstrip_and_event_ops(self):
        # (a) Default ring_size=4 (low RAM) and lazy BGRx -> RGB conversion
        cache = PipeWireFrameCache()
        self.assertEqual(cache._ring.maxlen, 4)
        bgrx = np.zeros((20, 30, 4), dtype=np.uint8)
        bgrx[:, :, 0] = 10  # B
        bgrx[:, :, 1] = 20  # G
        bgrx[:, :, 2] = 200  # R
        bgrx[:, :, 3] = 255  # x
        frame = cache.inject_raw_frame(bgrx, fmt="BGRx")
        self.assertIsNone(frame._image)  # not converted eagerly
        rgb = frame.image
        self.assertEqual(rgb.shape, (20, 30, 3))
        self.assertEqual(tuple(int(v) for v in rgb[0, 0]), (200, 20, 10))
        self.assertIsNotNone(frame._image)  # cached after first access

        # (b) build_filmstrip 1x2 and 2x2 stitching
        a = np.zeros((40, 60, 3), dtype=np.uint8)
        b = np.full((40, 60, 3), 255, dtype=np.uint8)
        strip2 = local_vlm.build_filmstrip([a, b], max_side=1008, gap=6)
        self.assertEqual(strip2.shape, (40, 126, 3))
        strip3 = local_vlm.build_filmstrip([a, b, a], max_side=1008, gap=6)
        self.assertEqual(strip3.shape, (86, 126, 3))

        # (c) compare_with_local_vlm + server vlm_compare op
        rt, _ = self._rt_with_fake_input()
        rt.capture.inject_frame(a)
        rt._prev_action_frame = rt.capture.get_latest()
        rt.capture.inject_frame(b)
        fake_reply = ({"choices": [{"message": {"content": "YES"}}]}, 42.5)
        with (
            patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11434/v1"}),
            patch("fast_cu.local_vlm._post_chat", return_value=fake_reply),
        ):
            res = rt.execute_step({"op": "vlm_compare", "question": "did it turn white?", "roi": [0, 0, 60, 40]})
        self.assertTrue(res["ok"])
        self.assertTrue(res["passed"])
        self.assertEqual(res["method"], "local_vlm_compare")
        self.assertGreater(res["diff_ratio"], 0.9)

        # (d) Event-driven wait_for_dirty returns dirty_rect quickly when next frame arrives
        rt.capture.inject_frame(a)

        def _push_change():

            time.sleep(0.02)
            c = a.copy()
            c[10:30, 20:50] = 255
            rt.capture.inject_frame(c)

        t = threading.Thread(target=_push_change)
        t.start()
        wd = rt.execute_step({"op": "wait_for_dirty", "timeout_ms": 500, "threshold": 0.01})
        t.join()
        self.assertTrue(wd["ok"])
        self.assertIsNotNone(wd["dirty_rect"])

        # (e) read_text dirty_only=True skips unchanged frame
        rt._prev_action_frame = rt.capture.get_latest()
        rt_skip = rt.execute_step({"op": "read_text", "dirty_only": True})
        self.assertTrue(rt_skip["ok"])
        self.assertTrue(rt_skip.get("skipped_unchanged"))

    def test_batch_output_is_compact_by_default(self):
        rt, _ = self._rt_with_fake_input()
        steps = [{"op": "key", "combo": "a"}, {"op": "sleep_ms", "ms": 1}]
        out, _ = rt.handle_tool("cu_batch", {"steps": steps, "require_window": False, "unguarded_reason": "unit test"})
        self.assertEqual(out["ran"], 2)
        self.assertEqual([r["op"] for r in out["steps"]], [])  # key and sleep succeed silently
        full, _ = rt.handle_tool("cu_batch", {"steps": steps, "verbose": True, "require_window": False, "unguarded_reason": "unit test"})
        self.assertEqual(len(full["steps"]), 2)

    def test_repeat_until_vlm_forwards_max_side(self):
        rt, _ = self._rt_with_fake_input()
        img = np.zeros((100, 100, 3), dtype=np.uint8)

        class _Frame:
            def __init__(self, arr):
                self.image = arr
                self.width = arr.shape[1]
                self.height = arr.shape[0]
                self.seq = 1

        rt.capture.get_latest = lambda: _Frame(img)
        seen = {}

        def _fake_check(image, question, roi=None, max_side=None, timeout_s=4.0):
            seen["max_side"] = max_side
            return {"ok": True, "passed": True}

        with patch.object(deps, "check_with_local_vlm", side_effect=_fake_check):
            res = rt._eval_predicate({"type": "vlm", "question": "done?", "max_side": 392})
        self.assertTrue(res["matched"])
        self.assertEqual(seen.get("max_side"), 392)

    def test_batch_profile_sets_and_resets_uinput_fast(self):
        rt = server.FastCuRuntime()
        seen = []
        rt.execute_step = lambda s: seen.append(rt.uinput.timing.chord_gap) or {"ok": True}
        rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 0}], "profile": "fast"})
        rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 0}], "profile": "balanced"})
        rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 0}]})  # no profile: fast is the default
        self.assertEqual(seen, [0.001, 0.008, 0.001])
        self.assertEqual(rt.uinput.timing.chord_gap, 0.008)

    def test_expect_and_effect(self):
        rt = server.FastCuRuntime()
        base = np.zeros((60, 80, 3), dtype=np.uint8)
        rt.capture.inject_frame(base)
        core_calls = []

        def core(step):
            core_calls.append(step)
            if step.get("paint"):
                img = base.copy()
                img[10:20, 10:20] = (255, 128, 0)
                rt.capture.inject_frame(img)
            return {"ok": True}

        rt._execute_step_core = core
        # changed + color: pass
        r = rt.execute_step(
            {"op": "x", "paint": True, "expect": {"changed": True, "color": {"x": 15, "y": 15, "hex": "#ff8000"}, "within_ms": 600}}
        )
        self.assertTrue(r["ok"], r)
        self.assertTrue(r["expect"]["ok"])
        self.assertNotIn("expect", core_calls[-1])
        # wrong color: fail with reason, step stops the batch (ok False)
        r = rt.execute_step({"op": "x", "paint": True, "expect": {"color": {"x": 15, "y": 15, "hex": "#0000ff"}, "within_ms": 150}})
        self.assertFalse(r["ok"])
        self.assertIn("color at 15,15", r["expect_failed"])
        # nothing changes -> "no visible change"
        r = rt.execute_step({"op": "x", "expect": {"changed": True, "within_ms": 150}})
        self.assertEqual(r["expect_failed"], "no visible change")
        # text present / gone via the OCR helper
        with patch("fast_cu.deps.find_text_in_image", return_value=[object()]):
            self.assertTrue(rt.execute_step({"op": "x", "expect": {"text": "Mesh", "within_ms": 150}})["ok"])
            self.assertFalse(rt.execute_step({"op": "x", "expect": {"gone": "Mesh", "within_ms": 100}})["ok"])
        with patch("fast_cu.deps.find_text_in_image", return_value=[]):
            self.assertTrue(rt.execute_step({"op": "x", "expect": {"gone": "Mesh", "within_ms": 150}})["ok"])
        # effect report
        rt.capture.inject_frame(base)
        r = rt.execute_step({"op": "x", "paint": True, "effect": True})
        self.assertTrue(r["effect"]["changed"])
        bx, by, bw, bh = r["effect"]["bbox"]
        self.assertTrue(bx <= 10 and by <= 10 and bx + bw >= 20 and by + bh >= 20)
        # a failing step is returned untouched
        rt._execute_step_core = lambda st: {"ok": False, "error": "boom"}
        self.assertEqual(rt.execute_step({"op": "x", "expect": {"changed": True}})["error"], "boom")

    def test_expect_text_skips_ocr_on_unchanged_roi(self):
        rt = server.FastCuRuntime()
        rt.capture.inject_frame(np.zeros((60, 80, 3), dtype=np.uint8))
        rt._execute_step_core = lambda st: {"ok": True}
        with patch("fast_cu.deps.find_text_in_image", return_value=[]) as ocr:
            r = rt.execute_step({"op": "x", "expect": {"text": "Mesh", "roi": [0, 0, 40, 30], "within_ms": 400}})
        self.assertFalse(r["ok"])
        self.assertLessEqual(ocr.call_count, 2)  # first read only; pixels never changed, so no re-OCR

    def test_repeat_expands_template(self):
        out = expand_repeat(
            [
                {"op": "key", "combo": "a"},
                {
                    "op": "repeat",
                    "steps": [{"op": "click", "x": "$x", "expect": {"text": "$t"}}, {"op": "set_fields", "values": "$v"}],
                    "each": [{"x": 1, "t": "A", "v": [0, 1]}, {"x": 2, "t": "B", "v": [2]}],
                },
            ]
        )
        self.assertEqual([s["op"] for s in out], ["key", "click", "set_fields", "click", "set_fields"])
        self.assertEqual(out[1]["x"], 1)
        self.assertEqual(out[3]["expect"]["text"], "B")
        self.assertEqual(out[4]["values"], [2])

    def test_focus_returns_to_previous_window_after_batch(self):
        rt = server.FastCuRuntime()
        chat, blender = {"app_id": "com.anthropic.Claude"}, {"app_id": "blender"}
        with patch("fast_cu.deps.active_window_kwin", side_effect=[chat, blender]), patch("fast_cu.deps.focus_window_kwin") as fw:
            rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "require_window": "blender"})
        fw.assert_not_called()  # off by default
        with (
            patch.dict("os.environ", {"FAST_CU_RESTORE_FOCUS": "1"}),
            patch("fast_cu.deps.active_window_kwin", side_effect=[chat, blender]),
            patch("fast_cu.deps.focus_window_kwin") as fw,
        ):
            rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "require_window": "blender"})
        fw.assert_called_once_with("com.anthropic.Claude", class_only=True)
        # somebody else took focus meanwhile (the user): leave it alone
        with (
            patch.dict("os.environ", {"FAST_CU_RESTORE_FOCUS": "1"}),
            patch("fast_cu.deps.active_window_kwin", side_effect=[chat, {"app_id": "firefox"}]),
            patch("fast_cu.deps.focus_window_kwin") as fw,
        ):
            rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "require_window": "blender"})
        fw.assert_not_called()

    def test_vlm_end_returns_text_not_image(self):
        rt = server.FastCuRuntime()
        rt.capture.inject_frame(np.zeros((60, 80, 3), dtype=np.uint8))
        with patch("fast_cu.deps.query_local_vlm", return_value={"ok": True, "text": "a grey screen", "latency_ms": 12.0}):
            out, img = rt.handle_tool(
                "cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "vlm_end": "What is shown?", "wait_settled": False}
            )
        self.assertIsNone(img)
        self.assertEqual(out["vlm"]["text"], "a grey screen")
        with patch("fast_cu.deps.query_local_vlm", return_value={"ok": False, "error": "FAST_CU_VLM_URL is not set"}):
            out, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "vlm_end": "x", "wait_settled": False})
        self.assertIn("observe_end", out["vlm"]["hint"])

    def test_vlm_end_wait_guard_ttl_and_expect_color_bounds(self):
        rt = server.FastCuRuntime()
        img = np.zeros((40, 60, 3), dtype=np.uint8)
        img[10, 20] = [255, 0, 0]
        fr = CachedFrame(image=img, width=60, height=40, timestamp=0.0, seq=1)

        # expect.color bounds, missing coords, invalid hex, shorthand hex
        self.assertTrue(rt._expect_met({"color": {"x": 20, "y": 10, "hex": "#f00"}}, None, fr)[0])
        ok, why = rt._expect_met({"color": {"x": 999, "y": 10, "hex": "#f00"}}, None, fr)
        self.assertFalse(ok)
        self.assertIn("outside frame", why)
        ok, why = rt._expect_met({"color": {"hex": "#f00"}}, None, fr)
        self.assertFalse(ok)
        self.assertIn("needs x,y", why)
        ok, why = rt._expect_met({"color": {"x": 20, "y": 10, "hex": "nothex"}}, None, fr)
        self.assertFalse(ok)
        self.assertIn("invalid hex", why)
        ok, why = rt._expect_met({"color": {"wx": 10, "hex": "#f00"}}, None, fr)
        self.assertFalse(ok)
        self.assertIn("together", why)

        # vlm_end waits for settle on mutating batch without observe_end (exercise real wait_until_settled!)
        rt.capture.inject_frame(img)
        rt._execute_step_core = lambda st: {"ok": True}
        with (
            patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender"}),
            patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "blender", "active": True}]) as lw,
            patch("fast_cu.deps.query_local_vlm", return_value={"ok": True, "text": "ok", "latency_ms": 5.0}),
        ):
            out, _ = rt.handle_tool(
                "cu_batch",
                {
                    "require_window": "blender",
                    "steps": [{"op": "key", "combo": "a"}, {"op": "key", "combo": "b"}, {"op": "key", "combo": "c"}],
                    "vlm_end": "Ready?",
                    "wait_settled": True,
                },
            )
        self.assertTrue(out["ok"])
        self.assertEqual(out["vlm"]["text"], "ok")
        # TTL skips redundant list_windows_kwin calls within 250ms while watcher agrees
        self.assertEqual(lw.call_count, 1)

        # cu_skill_run resets _batch_guard_checked in finally
        rt._batch_guard_checked = True
        with patch.object(rt.skills, "run", side_effect=RuntimeError("boom")), self.assertRaises(RuntimeError):
            rt.handle_tool("cu_skill_run", {"name": "x", "require_window": "blender"})
        self.assertFalse(rt._batch_guard_checked)
        self.assertEqual(rt._batch_require_window, "")

    def test_neon_review_fixes(self):
        # 1) Recursive read-only classification blocks nested mutations without require_window
        self.assertFalse(is_step_read_only({"op": "if_text", "text": "x", "then": [{"op": "click", "x": 1, "y": 1}]}, _READ_ONLY_OPS))
        self.assertFalse(
            is_step_read_only({"op": "repeat_until", "until": {"type": "text"}, "do": [{"op": "key", "combo": "a"}]}, _READ_ONLY_OPS)
        )
        self.assertFalse(is_step_read_only({"op": "vlm_check", "question": "q", "else": [{"op": "type", "text": "hi"}]}, _READ_ONLY_OPS))
        self.assertFalse(is_step_read_only({"op": "dbus", "action": "clipboard_set", "value": "x"}, _READ_ONLY_OPS))
        self.assertTrue(is_step_read_only({"op": "focus_window", "window": "b"}, _READ_ONLY_OPS, for_pause=False))
        self.assertFalse(is_step_read_only({"op": "focus_window", "window": "b"}, _READ_ONLY_OPS, for_pause=True))

        rt = server.FastCuRuntime()
        res, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "if_text", "text": "ok", "then": [{"op": "click", "x": 1, "y": 1}]}]})
        self.assertFalse(res["ok"])
        self.assertIn("require_window", res["error"])

        # 2) cu_skill_run calls release_all on failure
        with (
            patch.object(rt.skills, "run", side_effect=RuntimeError("boom")),
            patch.object(rt.uinput, "release_all") as rel,
            self.assertRaises(RuntimeError),
        ):
            rt.handle_tool("cu_skill_run", {"name": "s", "require_window": "blender"})
        rel.assert_called_once()

        # 3) clamp_roi and expect.changed with out-of-bounds ROI (no ZeroDivisionError)
        self.assertIsNone(vision.clamp_roi((100, 100, 3), [500, 500, 10, 10]))
        self.assertEqual(vision.clamp_roi((100, 100, 3), [-5, -5, 20, 20]).to_dict(), {"x": 0, "y": 0, "w": 15, "h": 15})
        img = np.zeros((40, 60, 3), dtype=np.uint8)
        fr = CachedFrame(image=img, width=60, height=40, timestamp=0.0, seq=1)
        ok, why = rt._expect_met({"changed": True, "roi": [999, 999, 20, 20]}, fr, fr)
        self.assertFalse(ok)
        self.assertIn("outside frame", why)

        # 4) compare_read_values skips non-numeric entries instead of raising ValueError
        self.assertEqual(compare_read_values(["abc", 2.5, 0], ["2.5"]), [])

        # 5) ui_map require_context rejects entry without context when caller supplies one
        with tempfile.TemporaryDirectory() as td:
            um = ui_map.UiMapStore(Path(td) / "ui_map.json")
            um.remember("app", "btn", 10, 20, win_rect={"x": 0, "y": 0, "w": 100, "h": 100})
            self.assertIsNone(um.lookup("app", "btn", win_rect={"x": 0, "y": 0, "w": 100, "h": 100}, context="modal", require_context=True))

        # 6) CachedFrame frees _raw after lazy conversion to RGB
        raw = np.zeros((10, 10, 4), dtype=np.uint8)
        cfr = CachedFrame(image=None, width=10, height=10, timestamp=0.0, seq=2, raw=raw, raw_format="BGRx")
        _ = cfr.image
        self.assertIsNone(cfr._raw)

        # 7) cu_observe mode=full/window calls _sync_screen_size
        rt.capture.inject_frame(img)
        with patch.object(rt, "_sync_screen_size") as sync_sz:
            rt.observe({"mode": "full", "tree": "none", "wait_settled": False})
        sync_sz.assert_called_once()

        # 8) CachedFrame pixel_rgb / crop_rgb read raw BGRx without full-frame RGB conversion
        raw_bgrx = np.zeros((20, 30, 4), dtype=np.uint8)
        raw_bgrx[5, 7] = [10, 20, 200, 255]  # BGRx -> RGB [200, 20, 10]
        rfr = CachedFrame(image=None, width=30, height=20, timestamp=0.0, seq=3, raw=raw_bgrx, raw_format="BGRx")
        self.assertEqual(rfr.pixel_rgb(7, 5), [200, 20, 10])
        self.assertIsNone(rfr._image)
        crop = rfr.crop_rgb([5, 3, 6, 5])
        self.assertEqual(list(crop[2, 2]), [200, 20, 10])
        self.assertIsNone(rfr._image)

        # 9) EIS backend shim loads and move_to/move_and_click dispatch to eis_abs when ready
        calls = []

        class _FakeEis:
            def ready(self):
                return True

            def move_abs(self, x, y):
                calls.append(("move", x, y))
                return True

            def move_and_click(self, x, y, button="left", count=1, hold_ms=2, gap_ms=4):
                calls.append(("click", x, y, button, count))
                return True

            def scroll(self, dx=0, dy=0):
                calls.append(("scroll", dx, dy))
                return True

        rt.uinput.set_eis_backend(_FakeEis())
        self.assertEqual(rt.uinput.move_to(300, 200)["method"], "eis_abs")
        self.assertEqual(rt.uinput.move_and_click(300, 200, button="left", count=2)["method"], "eis_abs")
        self.assertEqual(rt.uinput.scroll(dy=3, dx=-1)["method"], "eis_scroll")
        self.assertEqual(calls, [("move", 300, 200), ("click", 300, 200, "left", 2), ("scroll", -1, 3)])

        # 10) vlm_end yes/no question routes to check_with_local_vlm fast-path
        with patch(
            "fast_cu.deps.check_with_local_vlm", return_value={"ok": True, "passed": True, "raw": "Yes", "latency_ms": 11.0}
        ) as cvlm:
            out_yn, _ = rt.handle_tool(
                "cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "vlm_end": "Is it orange?", "wait_settled": False}
            )
        self.assertTrue(out_yn["vlm"]["fast"])
        self.assertTrue(out_yn["vlm"]["passed"])
        self.assertEqual(cvlm.call_args.kwargs["max_side"], 392)

        # 11) EIS XKB keyboard typing fast-path & llama-server/ollama payload options

        typed = []

        class _FakeEisKbd:
            def kbd_ready(self):
                return True

            def type_text(self, t):
                typed.append(t)
                return True

        rt.eis = _FakeEisKbd()
        tres = rt.type_text({"text": "Add Cube"})
        self.assertEqual(tres["method"], "eis_xkb")
        self.assertEqual(typed, ["Add Cube"])
        with patch.dict("os.environ", {"FAST_CU_VLM_BACKEND": "llama"}):
            p_llama = local_vlm._make_payload("m", "q", "b64", 1)
        self.assertTrue(p_llama["cache_prompt"])
        self.assertEqual(p_llama["n_predict"], 1)
        with patch.dict("os.environ", {"FAST_CU_VLM_BACKEND": "ollama"}):
            p_oll = local_vlm._make_payload("m", "q", "b64", 1)
        self.assertEqual(p_oll["keep_alive"], -1)

    def test_nested_steps_recheck_window_guard(self):
        rt = server.FastCuRuntime()
        rt.safety.check = lambda: None
        rt.capture.get_latest = lambda: None
        rt.uinput.press_combo = lambda *a, **k: {"ok": True}
        rt.uinput.hold_keys = lambda *a, **k: {"ok": True}
        checks = []
        rt._active_matches = lambda w, refocus=True: (checks.append(w) or True, {})
        rt._batch_require_window = "blender"
        rt._batch_guard_checked = True  # the batch loop checked the outer step
        rt.execute_step({"op": "key", "combo": "tab"})
        rt.execute_step({"op": "key", "combo": "tab"})
        self.assertEqual(checks, ["blender"])

    def test_audit_regression_fixes(self):
        # Recursive repeat allowlist bypass blocked
        self.assertIsNone(parse_plan_steps('[{"op":"repeat","each":[{}],"steps":[{"op":"shell_exec"}]}]'))
        self.assertIsNotNone(parse_plan_steps('[{"op":"repeat","each":[{}],"steps":[{"op":"key","combo":"f3"}]}]'))

        # expand_repeat caps depth and length
        with self.assertRaises(ValueError):
            expand_repeat(
                [
                    {
                        "op": "repeat",
                        "each": [{}],
                        "steps": [
                            {
                                "op": "repeat",
                                "each": [{}],
                                "steps": [{"op": "repeat", "each": [{}], "steps": [{"op": "key", "combo": "a"}]}],
                            }
                        ],
                    }
                ]
            )
        with self.assertRaises(ValueError):
            expand_repeat([{"op": "repeat", "each": [{} for _ in range(250)], "steps": [{"op": "key", "combo": "a"}]}])

        # Thinking tags stripped and last JSON object wins
        act = parse_agent_action('<think>{"op":"stuck","reason":"old"}</think>{"op":"done","reason":"ok"}')
        self.assertEqual(act, {"op": "done", "reason": "ok"})

        # local_vlm safely handles content=null
        with patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11435/v1"}):
            with patch(
                "fast_cu.local_vlm._post_chat",
                return_value=({"choices": [{"message": {"content": None, "reasoning_content": "YES"}}]}, 5.0),
            ):
                res = local_vlm.check_with_local_vlm(np.zeros((40, 40, 3), dtype=np.uint8), "Dark?")
                self.assertTrue(res["ok"])
                self.assertTrue(res["passed"])
                qres = local_vlm.query_local_vlm(np.zeros((40, 40, 3), dtype=np.uint8), "What?")
                self.assertTrue(qres["ok"])
                self.assertEqual(qres["text"], "YES")
            # SentencePiece leading underscore stripped in logprobs
            lp_choice = {
                "logprobs": {
                    "content": [{"top_logprobs": [{"token": "\u2581Yes", "logprob": -0.05}, {"token": "\u2581No", "logprob": -3.0}]}]
                }
            }
            p_yes = local_vlm._extract_p_yes(lp_choice)
            self.assertIsNotNone(p_yes)
            self.assertGreater(p_yes, 0.9)

        # cursor guard passes after_seq kwarg
        rt = FastCuRuntime()
        with (
            patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender", "x": 100, "y": 100, "w": 500, "h": 500}),
            patch("fast_cu.deps.cursor_pos_kwin", return_value=(10, 10)),
            patch("fast_cu.kwin_bridge.cursor_seq", return_value=7),
            patch("fast_cu.deps.wait_cursor_pos_update", return_value=(200, 200)) as mock_wait,
        ):
            err = rt._check_cursor_in_window("blender")
        self.assertIsNone(err)
        mock_wait.assert_called_once_with(timeout_s=0.025, after_seq=7)

        # expand_repeat limit in handle_jsonrpc returns JSON-RPC error instead of crashing
        resp = handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "cu_batch",
                    "arguments": {"steps": [{"op": "repeat", "each": [{} for _ in range(250)], "steps": [{"op": "key", "combo": "a"}]}]},
                },
            },
            rt,
        )
        self.assertTrue(resp["result"]["isError"])
        self.assertIn("exceeds max", resp["result"]["content"][0]["text"])

        # parse_plan_steps rejects non-list each
        self.assertIsNone(parse_plan_steps('[{"op":"repeat","each":5,"steps":[{"op":"key","combo":"a"}]}]'))

        # MCP cu_goal honors FAST_CU_GOAL_THINKING=1 when thinking arg is omitted
        with (
            patch.dict("os.environ", {"FAST_CU_GOAL_THINKING": "1", "FAST_CU_VLM_URL": "http://127.0.0.1:11435/v1"}),
            patch.object(rt.safety, "check", return_value=None),
            patch.object(rt, "_maybe_autostart_stream", return_value=False),
            patch("fast_cu.deps.run_local_goal", return_value={"ok": True}) as mock_goal,
        ):
            resp2 = handle_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": 100,
                    "method": "tools/call",
                    "params": {
                        "name": "cu_goal",
                        "arguments": {"goal": "test", "require_window": False, "unguarded_reason": "unit test"},
                    },
                },
                rt,
            )
            self.assertTrue(mock_goal.called, msg=resp2)
            self.assertIsNone(mock_goal.call_args.kwargs["thinking"])

    def test_behavior_tests_for_9_of_10(self):
        # 1. servo_drag: rejects dx=0,dy=0; ignores pre-reaction frame (mag=0) within wait_s; respects target sign
        class _FakeUI:
            def __init__(self):
                self._ecodes = types.SimpleNamespace(EV_KEY=1, EV_REL=2, REL_X=0, REL_Y=1, BTN_LEFT=272, BTN_RIGHT=273, BTN_MIDDLE=274)
                self._rel_ui = self
                self._held_rel_btns = set()
                self._error = None
                self.last_click_ts = 0.0

            def _ensure_rel_open(self):
                return True

            def write(self, *_a):
                pass

            def syn(self):
                pass

            def scroll(self, dy=0, dx=0):
                return {"ok": True}

        class _SeqCap:
            def __init__(self, frames):
                self._frames = frames
                self._idx = 0

            def get_latest(self):
                i = min(self._idx, len(self._frames) - 1)
                self._idx += 1
                return self._frames[i]

        def _mk_fr(val, seq):
            arr = np.full((60, 80), val, dtype=np.uint8)
            return types.SimpleNamespace(
                width=80, height=60, seq=seq, image=np.repeat(arr[:, :, None], 3, axis=2), proxy_gray=lambda roi=None, stride=1: arr
            )

        ui = _FakeUI()
        self.assertFalse(servo_drag(_SeqCap([_mk_fr(0, 1)]), ui, dx=0, dy=0)["ok"])
        # Frame 1: initial, Frame 2: pre-reaction (mag=0), Frame 3: real motion (mag=10 in +x)
        flow_seq = iter([(0.0, 0.0, 0.0), (10.0, 0.0, 10.0)])
        corr = CausalCorrelator(default_ms=80.0)
        with patch("fast_cu.servo.estimate_flow_gray", side_effect=lambda *_a, **_k: next(flow_seq, (0.0, 0.0, 0.0))):
            dr = servo_drag(
                _SeqCap([_mk_fr(10, 1), _mk_fr(10, 2), _mk_fr(20, 3)]),
                ui,
                dx=40,
                dy=0,
                target_flow_x=8.0,
                steps=3,
                settle_ms=60.0,
                correlator=corr,
                app_id="testapp",
            )
        self.assertTrue(dr["ok"])
        self.assertFalse(dr["stuck"])
        self.assertEqual(dr["steps"], 1)
        self.assertEqual(dr["flow_px"], [10.0, 0.0])
        self.assertGreater(corr.snapshot()["testapp"]["samples"], 0)

        # 2. servo_scroll_to: aborts on scroll error; applies ROI offset on hit
        class _ErrUI(_FakeUI):
            def scroll(self, dy=0, dx=0):
                return {"ok": False, "error": "scroll boom"}

        sr_err = servo_scroll_to(_SeqCap([_mk_fr(0, 1)]), _ErrUI(), find_text_fn=lambda *_a, **_k: [], text="Missing", max_scrolls=2)
        self.assertFalse(sr_err["ok"])
        self.assertIn("scroll boom", sr_err["error"])

        hit_obj = types.SimpleNamespace(text="Target", score=0.95, center=(12, 20))
        sr_ok = servo_scroll_to(
            _SeqCap([_mk_fr(0, 1)]), ui, find_text_fn=lambda *_a, **_k: [hit_obj], text="Target", roi=[100, 200, 80, 60]
        )
        self.assertTrue(sr_ok["ok"])
        self.assertEqual((sr_ok["match"]["cx"], sr_ok["match"]["cy"]), (112, 220))

        # 3. grounding: detect_default_lang respects FAST_CU_OCR_LANG and find_text_in_image uses lang="auto"
        orig_def, orig_fb = grounding._DEFAULT_LANG, grounding._FALLBACK_LANG
        try:
            grounding._DEFAULT_LANG = None
            grounding._FALLBACK_LANG = None
            with patch.dict(os.environ, {"FAST_CU_OCR_LANG": "deu"}):
                self.assertEqual(grounding.detect_default_lang(), "deu")
        finally:
            grounding._DEFAULT_LANG, grounding._FALLBACK_LANG = orig_def, orig_fb

        with patch("fast_cu.grounding._run_tesseract_cached", return_value=[("Einstellungen", 10, 10, 50, 12, 90.0)]) as mock_ocr:
            hits = grounding.find_text_in_image(np.zeros((40, 80, 3), dtype=np.uint8), "Einstellungen")
        self.assertEqual(len(hits), 1)
        self.assertEqual(mock_ocr.call_args.kwargs["lang"], "auto")

        # 4. safety_watchdog: nothing when busy=False; SIGUSR1 and "user active", but no PAUSE, when busy=True and motion >= threshold
        tmp_dir = Path(tempfile.mkdtemp(prefix="fast_cu_wd_"))
        try:
            pf, sf = tmp_dir / "PAUSE", tmp_dir / "STATUS"
            g = SafetyGuard(pause_file=pf, status_file=sf)
            g.agent_pid = 12345
            g.write_status("cu_batch", busy=False)

            ev_list = [types.SimpleNamespace(type=2, code=0, value=500)]
            fake_dev = MagicMock()
            fake_dev.name = "USB Mouse"
            fake_dev.phys = "usb-0000"
            fake_dev.capabilities.return_value = {2: [0, 1]}
            fake_dev.read.return_value = ev_list

            fake_ecodes = types.SimpleNamespace(EV_REL=2, REL_X=0, REL_Y=1, EV_KEY=1, KEY_A=30, BTN_LEFT=272, BTN_TOUCH=330)
            fake_evdev = types.SimpleNamespace(
                ecodes=fake_ecodes, list_devices=lambda: ["/dev/input/eventX"], InputDevice=lambda _p: fake_dev
            )

            class _FakeSel:
                def __init__(self):
                    self.m = {}

                def register(self, d, _ev, data=None):
                    self.m[d] = types.SimpleNamespace(data=data)

                def unregister(self, d):
                    self.m.pop(d, None)

                def get_map(self):
                    return self.m

                def select(self, timeout=0.25):
                    return [(next(iter(self.m.values())), 1)] if self.m else []

                def close(self):
                    pass

            alive_seq = iter([True, False])
            with (
                patch.dict("sys.modules", {"evdev": fake_evdev}),
                patch.object(safety_watchdog.selectors, "DefaultSelector", _FakeSel),
                patch.object(safety_watchdog, "_pid_alive", side_effect=lambda _p: next(alive_seq, False)),
                patch("os.kill") as mock_kill,
            ):
                safety_watchdog.run_watchdog(12345, threshold_px=100, pause_file=pf, status_file=sf)
                self.assertFalse(g.user_active())
                mock_kill.assert_not_called()

            g.write_status("cu_batch", busy=True)
            alive_seq = iter([True, False])
            with (
                patch.dict("sys.modules", {"evdev": fake_evdev}),
                patch.object(safety_watchdog.selectors, "DefaultSelector", _FakeSel),
                patch.object(safety_watchdog, "_pid_alive", side_effect=lambda _p: next(alive_seq, False)),
                patch("os.kill") as mock_kill,
            ):
                safety_watchdog.run_watchdog(12345, threshold_px=100, pause_file=pf, status_file=sf)
                self.assertTrue(g.user_active())
                self.assertFalse(pf.exists())
                mock_kill.assert_called_once_with(12345, signal.SIGUSR1)

            # a key press counts too, but not while another server is the one acting
            fake_dev.capabilities.return_value = {1: [30]}
            fake_dev.read.return_value = [types.SimpleNamespace(type=1, code=30, value=1)]
            other = SafetyGuard(pause_file=pf, status_file=sf)
            other.agent_pid = 999
            for mine, others, signals in ((False, True, 0), (True, False, 1), (True, True, 1)):
                g._side_file("user-active").unlink(missing_ok=True)
                g.write_status("cu_batch", busy=mine)
                other.write_status("cu_observe", busy=others)  # overwrites the shared status
                alive_seq = iter([True, False])
                with (
                    patch.dict("sys.modules", {"evdev": fake_evdev}),
                    patch.object(safety_watchdog.selectors, "DefaultSelector", _FakeSel),
                    patch.object(safety_watchdog, "_pid_alive", side_effect=lambda _p: next(alive_seq, False)),
                    patch("os.kill") as mock_kill,
                ):
                    safety_watchdog.run_watchdog(12345, threshold_px=100, pause_file=pf, status_file=sf)
                    self.assertEqual((mock_kill.call_count, g.user_active()), (signals, bool(signals)))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
