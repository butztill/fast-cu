"""Which window may get input."""

from __future__ import annotations

import os
import time
from unittest.mock import patch

import numpy as np
from helpers import KWinFreeTestCase

from fast_cu import batch_helpers, deps, kwin_bridge, schema, server
from fast_cu import kwin_bridge as kb
from fast_cu.server import FastCuRuntime
from fast_cu.timing import PROFILES, timing_for


class TestWindowGuard(KWinFreeTestCase):
    def test_window_guard_blocks_wrong_app_and_focus_aliases(self):
        rt = FastCuRuntime()
        called_focus = []

        def fake_focus(target, class_only=False, force=False):
            called_focus.append(target)
            return {"ok": True, "window": {"app_id": target}}

        wrong_win = {"app_id": "equibop", "caption": "Discord"}
        right_win = {"app_id": "blender", "caption": "(Unsaved) — Blender 5.3.1"}

        with (
            patch.object(deps, "active_window_kwin", return_value=wrong_win),
            patch.object(deps, "focus_window_kwin", side_effect=fake_focus),
        ):
            res, _ = rt.handle_tool(
                "cu_batch",
                {
                    "require_window": "blender",
                    "steps": [
                        {"op": "key", "combo": "a"},
                        {"op": "type", "text": "1.23"},
                    ],
                },
            )
            self.assertFalse(res["ok"])
            self.assertTrue(res["steps"][0]["result"].get("window_mismatch"))
            self.assertEqual(len(res["steps"]), 1)
            self.assertEqual(called_focus, ["blender"] * 3)  # guard raised 3x, still wrong -> blocked
            called_focus.clear()

            # focus_window accepts app_id, query, window, title, caption aliases
            rf = rt.execute_step({"op": "focus_window", "app_id": "blender"})
            self.assertTrue(rf["ok"])
            self.assertEqual(called_focus, ["blender"])

            # assert_window fails cleanly on wrong active window
            aw_fail = rt.execute_step({"op": "assert_window", "app_id": "blender"})
            self.assertFalse(aw_fail["ok"])
            self.assertTrue(aw_fail.get("window_mismatch"))

        with patch.object(deps, "active_window_kwin", return_value=right_win):
            aw_ok = rt.execute_step({"op": "assert_window", "app_id": "blender"})
            self.assertTrue(aw_ok["ok"])
            ok_batch, _ = rt.handle_tool(
                "cu_batch",
                {
                    "require_window": "blender",
                    "steps": [{"op": "sleep_ms", "ms": 1}],
                },
            )
            self.assertTrue(ok_batch["ok"])

    def test_focus_window_under_require_window_and_vlm_batch_frame_reuse(self):
        rt, _ = self._rt_with_fake_input()
        rt._batch_require_window = "blender"

        # (a) focus_window matching require_window is allowed even when another window is active
        with (
            patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "antigravity", "caption": "IDE"}),
            patch("fast_cu.deps.focus_window_kwin", return_value={"ok": True}),
        ):
            self.assertTrue(rt.execute_step({"op": "focus_window", "app_id": "blender"})["ok"])
            blocked = rt.execute_step({"op": "focus_window", "app_id": "discord"})
        self.assertFalse(blocked["ok"])
        self.assertTrue(blocked.get("window_mismatch"))
        rt._batch_require_window = ""

        # (b) Consecutive vlm_check steps reuse _vlm_batch_frame until a mutating/wait step runs
        f1 = np.zeros((40, 60, 3), dtype=np.uint8)
        f2 = np.full((40, 60, 3), 255, dtype=np.uint8)
        seen_means = []

        def _fake_check(img, _q, roi=None, max_side=392, timeout_s=4.0):
            seen_means.append(float(img.mean()))
            return {"ok": True, "passed": True, "raw": "Yes", "latency_ms": 40.0, "method": "local_vlm"}

        rt.capture.inject_frame(f1)
        with patch("fast_cu.deps.check_with_local_vlm", side_effect=_fake_check):
            rt.execute_step({"op": "vlm_check", "question": "q1"})
            rt.capture.inject_frame(f2)  # simulating trailing animation frame
            rt.execute_step({"op": "vlm_check", "question": "q2"})
            rt.execute_step({"op": "sleep_ms", "ms": 1})  # clears snapshot cache
            rt.execute_step({"op": "vlm_check", "question": "q3"})
        self.assertEqual(seen_means, [0.0, 0.0, 255.0])

    def test_list_windows_not_stuck_on_timeout_with_watcher(self):
        kb.active_window_kwin()  # start the persistent watcher thread like the server does
        if not kb._WATCH_READY:
            self.skipTest("no KWin session bus")
        kb.list_windows_kwin()  # warm-up
        t0 = time.perf_counter()
        wins = kb.list_windows_kwin(timeout_s=1.5)
        if not wins:
            self.skipTest("KWin returned no windows")
        self.assertLess(time.perf_counter() - t0, 0.5)  # was exactly 1.5 s (full timeout) before the fix

    def test_list_windows_hides_minimized_and_truncates(self):
        rt = server.FastCuRuntime()
        wins = [
            {"caption": "x" * 200, "minimized": False},
            {"caption": "gone", "minimized": True},
            {"caption": "", "app_id": "python3.14", "minimized": False},
        ]
        with patch("fast_cu.deps.list_windows_kwin", return_value=wins):
            r = rt.execute_step({"op": "list_windows"})
            self.assertEqual([len(w["caption"]) for w in r["windows"]], [60])
            self.assertEqual(r["minimized"], ["gone"], "a window left out has to be named, or it looks closed")
            self.assertEqual(len(rt.execute_step({"op": "list_windows", "all": True, "max_title": 5})["windows"]), 3)

    def test_input_tools_require_window_or_reasoned_opt_out(self):
        rt = server.FastCuRuntime()
        sent = []
        rt.execute_step = lambda s: sent.append(s) or {"ok": True}
        key = {"steps": [{"op": "key", "combo": "a"}]}
        # 1. missing -> refused, names the fix
        r, _ = rt.handle_tool("cu_batch", dict(key))
        self.assertFalse(r["ok"])
        self.assertIn("require_window", r["error"])
        # 2. false without reason -> refused; with reason -> allowed
        self.assertFalse(rt.handle_tool("cu_batch", {**key, "require_window": False})[0]["ok"])
        self.assertTrue(rt.handle_tool("cu_batch", {**key, "require_window": False, "unguarded_reason": "x"})[0]["ok"])
        # 3. read-only batches need no guard
        self.assertTrue(rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 0}]})[0]["ok"])
        # 4. one-shot tools check the active window themselves
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "org.kde.dolphin", "caption": "Home"}):
            r, _ = rt.handle_tool("cu_key", {"combo": "a", "require_window": "blender"})
            self.assertTrue(r.get("window_mismatch"))
        # 5. every guarded tool advertises the parameter
        tools = {t["name"]: t for t in schema.TOOLS}
        for n in schema._GUARDED_TOOLS:
            self.assertIn("require_window", tools[n]["inputSchema"]["properties"], n)
            self.assertIn("unguarded_reason", tools[n]["inputSchema"]["properties"], n)

    def test_window_relative_coordinates(self):
        rt = server.FastCuRuntime()
        win = {"app_id": "blender", "caption": "x", "x": 100, "y": 50, "w": 800, "h": 600}
        with patch("fast_cu.deps.active_window_kwin", return_value=win):
            out, err = rt._apply_window_relative({"op": "click", "wx": 10, "wy": 20, "wroi": [5, -100, 40, 30], "count": 2})
            self.assertIsNone(err)
            self.assertEqual((out["x"], out["y"], out["roi"], out["count"]), (110, 70, [105, 550, 40, 30], 2))
            self.assertNotIn("wx", out)
            out, _ = rt._apply_window_relative({"op": "click", "wx": -124, "wy": -1})  # anchored to right/bottom edge
            self.assertEqual((out["x"], out["y"]), (776, 649))
            self.assertIsNotNone(rt._apply_window_relative({"op": "click", "wx": 1})[1])
            same = {"op": "click", "x": 1, "y": 2}
            self.assertIs(rt._apply_window_relative(same)[0], same)
        with patch("fast_cu.deps.active_window_kwin", return_value=None):
            self.assertFalse(rt.execute_step({"op": "move", "wx": 1, "wy": 1})["ok"])
        stale = {"app_id": "blender", "caption": "x", "x": 2944, "y": 576, "w": 2056, "h": 1186}
        rt.capture.inject_frame(np.zeros((1152, 3968, 3), dtype=np.uint8))
        with patch("fast_cu.deps.active_window_kwin", return_value=stale):
            self.assertIn("outside the capture", rt._apply_window_relative({"op": "click", "wx": 1, "wy": 1})[1]["error"])
        inside = {"app_id": "blender", "caption": "x", "x": 503, "y": 81, "w": 913, "h": 1018}
        with patch("fast_cu.deps.active_window_kwin", return_value=inside):
            out, err = rt._apply_window_relative({"op": "click", "wx": 10, "wy": 10})
        self.assertIsNone(err)
        self.assertEqual((out["x"], out["y"]), (513, 91))

    def test_focus_window_allowed_first_in_guarded_batch(self):
        rt = server.FastCuRuntime()
        calls = []
        with (
            patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "com.anthropic.Claude", "caption": "c"}),
            patch(
                "fast_cu.deps.focus_window_kwin",
                side_effect=lambda q, class_only=False, force=False: calls.append(q) or {"ok": True, "window": {}},
            ),
        ):
            r, _ = rt.handle_tool(
                "cu_batch", {"steps": [{"op": "focus_window", "window": "blender"}], "require_window": "blender", "wait_settled": False}
            )
            self.assertTrue(r["ok"], r)
            self.assertEqual(calls, ["blender"])
            # other target is still blocked, and so is any input while Claude is active
            r, _ = rt.handle_tool(
                "cu_batch", {"steps": [{"op": "focus_window", "window": "firefox"}], "require_window": "blender", "wait_settled": False}
            )
            self.assertFalse(r["ok"])
            r, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "key", "combo": "a"}], "require_window": "blender", "wait_settled": False})
            self.assertFalse(r["ok"])

    def test_window_hit_timing_table_and_restart_hint(self):
        ff = {"app_id": "firefox", "caption": "Blender tutorial - Mozilla Firefox"}
        bl = {"app_id": "blender", "caption": "(Unsaved) - Blender 5.3.1"}
        self.assertFalse(batch_helpers.window_hit("blender", ff))  # caption alone must not match
        self.assertTrue(batch_helpers.window_hit("blender", bl))
        self.assertTrue(batch_helpers.window_hit("title:tutorial", ff))
        self.assertFalse(batch_helpers.window_hit("blender", None))
        self.assertEqual(timing_for("fast", 0.5).click_wait, PROFILES["fast"].click_wait / 2)
        self.assertEqual(timing_for("nope").chord_gap, PROFILES["balanced"].chord_gap)
        self.assertGreater(PROFILES["safe"].click_wait, PROFILES["balanced"].click_wait)
        self.assertEqual(deps._stale_core_files(), [])

    def test_guard_refocus_uses_class_only_and_rejects_true(self):
        rt = server.FastCuRuntime()
        seen = []
        with (
            patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "firefox", "caption": "Blender tutorial"}),
            patch(
                "fast_cu.deps.focus_window_kwin", side_effect=lambda q, class_only=False, force=False: seen.append((q, class_only)) or {}
            ),
        ):
            ok, _ = rt._active_matches("blender")
            self.assertFalse(ok)
            rt._active_matches("title:zzz")
        self.assertEqual(seen, [("blender", True)] * 3 + [("zzz", False)] * 3)
        r, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "key", "combo": "a"}], "require_window": True})
        self.assertFalse(r["ok"])
        self.assertIn("not true", r["error"])

    def test_guard_trusts_live_query_over_stale_watcher(self):
        rt = server.FastCuRuntime()
        stale, live = {"app_id": "com.anthropic.Claude"}, [{"app_id": "blender", "active": True}, {"app_id": "x", "active": False}]
        with (
            patch("fast_cu.deps.active_window_kwin", return_value=stale),
            patch("fast_cu.deps.list_windows_kwin", return_value=live),
            patch("fast_cu.deps.focus_window_kwin") as fw,
        ):
            ok, aw = rt._active_matches("blender")
        self.assertTrue(ok)
        fw.assert_not_called()  # no raise needed: it already had focus
        with (
            patch("fast_cu.deps.active_window_kwin", return_value=stale),
            patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "firefox", "active": True}]),
            patch("fast_cu.deps.focus_window_kwin"),
        ):
            self.assertFalse(rt._active_matches("blender")[0])  # live says firefox: still blocked

    def test_stale_watcher_saying_target_does_not_pass_guard(self):
        rt = server.FastCuRuntime()
        with (
            patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender"}),
            patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "firefox", "active": True}]),
            patch("fast_cu.deps.focus_window_kwin"),
        ):
            self.assertFalse(rt._active_matches("blender")[0])

    def test_watcher_script_name_is_per_process(self):
        self.assertIn(str(os.getpid()), kwin_bridge._WATCH_SCRIPT_NAME)
