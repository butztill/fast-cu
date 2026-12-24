"""Batches, waiting steps and expectations."""

from __future__ import annotations

import tempfile
import threading
import time
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import KWinFreeTestCase

from fast_cu import deps, local_vlm, server, ui_map, vision
from fast_cu.agent_plan import parse_plan_steps
from fast_cu.batch_helpers import compare_read_values, expand_repeat, is_step_read_only
from fast_cu.capture import CachedFrame, PipeWireFrameCache
from fast_cu.goal_commands import parse_agent_action
from fast_cu.safety import SafetyGuard
from fast_cu.schema import _READ_ONLY_OPS
from fast_cu.server import FastCuRuntime, handle_jsonrpc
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

    def test_steps_inside_other_steps_count_as_input(self):
        self.assertFalse(is_step_read_only({"op": "if_text", "text": "x", "then": [{"op": "click", "x": 1, "y": 1}]}, _READ_ONLY_OPS))
        self.assertFalse(
            is_step_read_only({"op": "repeat_until", "until": {"type": "text"}, "do": [{"op": "key", "combo": "a"}]}, _READ_ONLY_OPS)
        )
        self.assertFalse(is_step_read_only({"op": "vlm_check", "question": "q", "else": [{"op": "type", "text": "hi"}]}, _READ_ONLY_OPS))
        self.assertFalse(is_step_read_only({"op": "dbus", "action": "clipboard_set", "value": "x"}, _READ_ONLY_OPS))
        self.assertTrue(is_step_read_only({"op": "focus_window", "window": "b"}, _READ_ONLY_OPS, for_pause=False))
        self.assertFalse(is_step_read_only({"op": "focus_window", "window": "b"}, _READ_ONLY_OPS, for_pause=True))

    def test_nested_click_needs_require_window(self):
        rt = server.FastCuRuntime()
        res, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "if_text", "text": "ok", "then": [{"op": "click", "x": 1, "y": 1}]}]})
        self.assertFalse(res["ok"])
        self.assertIn("require_window", res["error"])

    def test_failed_skill_releases_all_keys(self):
        rt = FastCuRuntime()
        with (
            patch.object(rt.skills, "run", side_effect=RuntimeError("boom")),
            patch.object(rt.uinput, "release_all") as rel,
            self.assertRaises(RuntimeError),
        ):
            rt.handle_tool("cu_skill_run", {"name": "s", "require_window": "blender"})
        rel.assert_called_once()

    def test_roi_outside_the_picture(self):
        rt = FastCuRuntime()
        self.assertIsNone(vision.clamp_roi((100, 100, 3), [500, 500, 10, 10]))
        self.assertEqual(vision.clamp_roi((100, 100, 3), [-5, -5, 20, 20]).to_dict(), {"x": 0, "y": 0, "w": 15, "h": 15})
        img = np.zeros((40, 60, 3), dtype=np.uint8)
        fr = CachedFrame(image=img, width=60, height=40, timestamp=0.0, seq=1)
        ok, why = rt._expect_met({"changed": True, "roi": [999, 999, 20, 20]}, fr, fr)
        self.assertFalse(ok)
        self.assertIn("outside frame", why)

    def test_compare_read_values_skips_text(self):
        self.assertEqual(compare_read_values(["abc", 2.5, 0], ["2.5"]), [])

    def test_ui_map_wants_the_context_if_asked(self):
        with tempfile.TemporaryDirectory() as td:
            um = ui_map.UiMapStore(Path(td) / "ui_map.json")
            um.remember("app", "btn", 10, 20, win_rect={"x": 0, "y": 0, "w": 100, "h": 100})
            self.assertIsNone(um.lookup("app", "btn", win_rect={"x": 0, "y": 0, "w": 100, "h": 100}, context="modal", require_context=True))

    def test_frame_drops_the_raw_picture_once_converted(self):
        raw = np.zeros((10, 10, 4), dtype=np.uint8)
        cfr = CachedFrame(image=None, width=10, height=10, timestamp=0.0, seq=2, raw=raw, raw_format="BGRx")
        _ = cfr.image
        self.assertIsNone(cfr._raw)

    def test_full_observe_syncs_the_screen_size(self):
        rt = FastCuRuntime()
        rt.capture.inject_frame(np.zeros((40, 60, 3), dtype=np.uint8))
        with patch.object(rt, "_sync_screen_size") as sync_sz:
            rt.observe({"mode": "full", "tree": "none", "wait_settled": False})
        sync_sz.assert_called_once()

    def test_single_pixels_and_crops_do_not_convert_the_frame(self):
        raw_bgrx = np.zeros((20, 30, 4), dtype=np.uint8)
        raw_bgrx[5, 7] = [10, 20, 200, 255]  # BGRx -> RGB [200, 20, 10]
        rfr = CachedFrame(image=None, width=30, height=20, timestamp=0.0, seq=3, raw=raw_bgrx, raw_format="BGRx")
        self.assertEqual(rfr.pixel_rgb(7, 5), [200, 20, 10])
        self.assertIsNone(rfr._image)
        crop = rfr.crop_rgb([5, 3, 6, 5])
        self.assertEqual(list(crop[2, 2]), [200, 20, 10])
        self.assertIsNone(rfr._image)

    def test_pointer_uses_eis_once_it_is_ready(self):
        rt = FastCuRuntime()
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

    def test_vlm_end_asks_yes_no_questions_the_fast_way(self):
        rt = FastCuRuntime()
        rt.capture.inject_frame(np.zeros((40, 60, 3), dtype=np.uint8))
        with patch(
            "fast_cu.deps.check_with_local_vlm", return_value={"ok": True, "passed": True, "raw": "Yes", "latency_ms": 11.0}
        ) as cvlm:
            out_yn, _ = rt.handle_tool(
                "cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "vlm_end": "Is it orange?", "wait_settled": False}
            )
        self.assertTrue(out_yn["vlm"]["fast"])
        self.assertTrue(out_yn["vlm"]["passed"])
        self.assertEqual(cvlm.call_args.kwargs["max_side"], 392)

    def test_typing_uses_the_eis_keyboard(self):
        rt = FastCuRuntime()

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

    def test_payload_keeps_the_model_warm(self):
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

    def test_plan_checks_repeated_steps(self):
        self.assertIsNone(parse_plan_steps('[{"op":"repeat","each":[{}],"steps":[{"op":"shell_exec"}]}]'))
        self.assertIsNotNone(parse_plan_steps('[{"op":"repeat","each":[{}],"steps":[{"op":"key","combo":"f3"}]}]'))

    def test_repeat_has_limits(self):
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

    def test_last_action_after_thinking_wins(self):
        act = parse_agent_action('<think>{"op":"stuck","reason":"old"}</think>{"op":"done","reason":"ok"}')
        self.assertEqual(act, {"op": "done", "reason": "ok"})

    def test_vlm_answer_without_content(self):
        with (
            patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11435/v1"}),
            patch(
                "fast_cu.local_vlm._post_chat",
                return_value=({"choices": [{"message": {"content": None, "reasoning_content": "YES"}}]}, 5.0),
            ),
        ):
            res = local_vlm.check_with_local_vlm(np.zeros((40, 40, 3), dtype=np.uint8), "Dark?")
            self.assertTrue(res["ok"])
            self.assertTrue(res["passed"])
            qres = local_vlm.query_local_vlm(np.zeros((40, 40, 3), dtype=np.uint8), "What?")
            self.assertTrue(qres["ok"])
            self.assertEqual(qres["text"], "YES")

    def test_logprobs_of_marked_tokens(self):
        lp_choice = {
            "logprobs": {"content": [{"top_logprobs": [{"token": "\u2581Yes", "logprob": -0.05}, {"token": "\u2581No", "logprob": -3.0}]}]}
        }
        p_yes = local_vlm._extract_p_yes(lp_choice)
        self.assertIsNotNone(p_yes)
        self.assertGreater(p_yes, 0.9)

    def test_cursor_check_waits_for_a_newer_position(self):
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

    def test_too_long_repeat_is_an_error_result(self):
        rt = FastCuRuntime()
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

    def test_plan_rejects_a_repeat_without_a_list(self):
        self.assertIsNone(parse_plan_steps('[{"op":"repeat","each":5,"steps":[{"op":"key","combo":"a"}]}]'))

    def test_goal_leaves_thinking_to_the_environment(self):
        rt = FastCuRuntime()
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
