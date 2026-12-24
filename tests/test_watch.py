"""Rules that watch the screen."""

from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from helpers import watching_runtime

from fast_cu import deps
from fast_cu.fast_start import is_optimistic_safe


class TestWaitAndWatch(unittest.TestCase):
    def test_wait_any_runs_the_first_matching_case(self):
        rt = watching_runtime()
        step = {
            "op": "wait_any",
            "cases": [
                {"name": "done", "text": "Fertig", "then": [{"op": "key", "combo": "a"}]},
                {"name": "failed", "text": "Fehler", "then": [{"op": "key", "combo": "esc"}]},
            ],
        }
        res, _ = rt.handle_tool("cu_batch", {"require_window": "blender", "steps": [step], "verbose": True})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["steps"][0]["result"]["matched"], "failed")
        self.assertEqual(rt.pressed, ["esc"])
        rt.shown = ""
        res = rt.execute_step({**step, "timeout_ms": 100})
        self.assertFalse(res["ok"])
        self.assertFalse(rt.execute_step({"op": "wait_any", "cases": [{"name": "no condition"}]})["ok"])

    def test_wait_any_is_judged_by_its_then_steps(self):
        step = {"op": "wait_any", "cases": [{"text": "x", "then": [{"op": "click", "x": 1, "y": 1}]}]}
        self.assertFalse(is_optimistic_safe(step)[0])
        self.assertTrue(is_optimistic_safe({"op": "wait_any", "cases": [{"text": "x"}]})[0])

    def test_watcher_fires_once_per_occurrence_and_only_in_its_window(self):
        rt = watching_runtime()
        win = {"app_id": "firefox"}
        rt.watchers._active_window = lambda: win
        rt.watchers._loop = lambda: None  # ticked by hand
        args = {
            "name": "err",
            "require_window": "blender",
            "when": {"text": "Fehler"},
            "max_fires": 2,
            "then": [{"op": "key", "combo": "esc"}],
        }
        self.assertTrue(rt.handle_tool("cu_watch", args)[0]["ok"])
        with (
            patch("fast_cu.watch.same_pixels", return_value=False),
            patch("fast_cu.watch._STILL_MAX_S", 0.0),
            patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender"}),
        ):
            rt.watchers.tick()
            self.assertEqual(rt.pressed, [])  # other window in front
            win = {"app_id": "blender"}
            rt.watchers.tick()
            rt.watchers.tick()
            self.assertEqual(rt.pressed, ["esc"])  # still the same message
            for rt.shown in ("", "Fehler"):
                rt.capture.inject_frame(np.zeros((100, 100, 3), dtype=np.uint8))
                rt.watchers.tick()
        self.assertEqual(rt.pressed, ["esc", "esc"])
        self.assertEqual(rt.watchers.list(), [])
        self.assertEqual([e["ok"] for e in rt.watchers.pop_events()], [True, True])

    def test_conditions_default_to_the_active_window(self):
        rt = watching_runtime()
        rt._sync_screen_size = lambda: None
        rt._active_app_and_rect = lambda step: ("blender", {"x": 1, "y": 2, "w": 30, "h": 40})
        self.assertEqual(rt._in_window({"text": "x"})["roi"], [1, 2, 30, 40])
        self.assertEqual(rt._in_window({"text": "x", "roi": [0, 0, 5, 5]})["roi"], [0, 0, 5, 5])

    def test_wait_returns_the_event_of_a_watcher(self):
        rt = watching_runtime(text="")
        rt.watchers._active_window = lambda: {"app_id": "blender"}
        rt.watchers._loop = lambda: None  # only the waiting call checks
        self.assertFalse(rt.handle_tool("cu_watch", {"action": "wait"})[0]["ok"])  # nothing to wait for
        rt.handle_tool("cu_watch", {"name": "err", "require_window": "blender", "when": {"text": "Fehler"}})
        res, _ = rt.handle_tool("cu_watch", {"action": "wait", "timeout_s": 0.1})
        self.assertTrue(res["ok"] and res["timed_out"], res)
        self.assertEqual([w["name"] for w in res["watchers"]], ["err"])

        def show():
            rt.shown = "Fehler"
            rt.capture.inject_frame(np.full((100, 100, 3), 9, dtype=np.uint8))

        threading.Timer(0.2, show).start()
        t0 = time.monotonic()
        res, _ = rt.handle_tool("cu_watch", {"action": "wait", "timeout_s": 10})
        self.assertLess(time.monotonic() - t0, 5.0)
        self.assertEqual([(e["watcher"], e["fired"]) for e in res["events"]], [("err", True)])
        self.assertNotIn("at", res["events"][0])

    def test_wait_stops_on_cancel_and_reports_a_dead_stream(self):
        rt = watching_runtime(text="")
        rt.watchers._active_window = lambda: {"app_id": "blender"}
        rt.watchers._loop = lambda: None
        watch = {"name": "w", "require_window": "blender", "when": {"text": "x"}}
        rt.handle_tool("cu_watch", watch)
        threading.Timer(0.1, lambda: rt.handle_tool("cu_cancel", {})).start()
        t0 = time.monotonic()
        res, _ = rt.handle_tool("cu_watch", {"action": "wait", "timeout_s": 10})
        self.assertTrue(res.get("cancelled"), res)
        self.assertLess(time.monotonic() - t0, 5.0)
        rt.handle_tool("cu_watch", watch)
        rt.capture._latest = None
        rt.capture._error = "gone"
        res, _ = rt.handle_tool("cu_watch", {"action": "wait", "timeout_s": 0.1})
        self.assertIn("gone", res["warning"])

    def _desktop(self, rt, *windows):
        """A 100x100 desktop as KWin would report it; returns the mutable window list."""

        rt._sync_screen_size = lambda: None
        ui = rt.uinput
        ui._offset_x, ui._offset_y, ui._logical_w, ui._logical_h = 0, 0, 100, 100
        rt.watchers._loop = lambda: None
        base = {"caption": "", "active": False, "shown": True, "target": True, "x": 0, "y": 0, "w": 50, "h": 100}
        table = [{**base, "id": str(i), "stack": i, **w} for i, w in enumerate(windows)]
        rt.layout_at = 0.0
        p = patch("fast_cu.deps.window_table_kwin", side_effect=lambda: ([dict(w) for w in table], rt.layout_at))
        p.start()
        self.addCleanup(p.stop)
        return table

    def _look(self, rt, shade):
        rt.capture.inject_frame(np.full((100, 100, 3), shade, dtype=np.uint8))
        for w in rt.watchers._items.values():
            w.next = 0.0  # no waiting between checks in tests
        rt.watchers.tick()

    def test_reporting_rule_watches_in_the_background(self):
        rt = watching_runtime(text="")
        term, front = self._desktop(rt, {"app_id": "konsole"}, {"app_id": "firefox", "active": True, "x": 50})
        seen = []
        rt._expect_met = lambda cond, before, frame: (seen.append(cond) or cond.get("text") == rt.shown, "")
        watch = {"name": "w", "require_window": "konsole", "when": {"text": "done", "wroi": [-10, 5, 10, 20]}, "ttl_s": 0, "max_fires": 0}
        res, _ = rt.handle_tool("cu_watch", watch)
        self.assertEqual((res["background"], res["ttl_s"], res["max_fires"]), (True, None, None))
        self._look(rt, 1)
        self.assertEqual(seen[-1]["roi"], [40, 5, 10, 20])  # relative to the watched window, not the active one

        def state():
            return rt.watchers.list()[0]["state"]

        self.assertEqual(state(), "watching in the background")
        rt.shown, checks = "done", len(seen)
        front["x"] = 45
        self._look(rt, 2)
        self.assertEqual(state(), "covered by firefox")
        front["x"] = 50
        term["shown"] = False
        self._look(rt, 4)
        self.assertIn("minimized", state())
        self.assertEqual((len(seen), rt.watchers.events), (checks, []))
        term["shown"], rt.layout_at = True, time.monotonic()
        self._look(rt, 5)  # the layout has just changed: the picture may not match it yet
        self.assertEqual(rt.watchers.events, [])
        rt.layout_at = 0.0
        self._look(rt, 6)
        time.sleep(0.25)  # just back in view: the picture has to stand still first
        self.assertEqual(rt.watchers.events, [])
        self._look(rt, 6)
        self.assertTrue(rt.watchers.events[0]["fired"])
        self.assertEqual(rt.watchers.list()[0]["fires_left"], None)

    def test_background_match_is_dropped_when_the_layout_moves_meanwhile(self):
        rt = watching_runtime()
        self._desktop(rt, {"app_id": "konsole"}, {"app_id": "firefox", "active": True, "x": 50})

        def met(cond, before, frame):
            rt.layout_at += 0.001  # a window moves while the text is read
            return True, ""

        rt._expect_met = met
        rt.handle_tool("cu_watch", {"name": "w", "require_window": "konsole", "when": {"text": "x"}})
        self._look(rt, 1)
        self.assertEqual(rt.watchers.events, [])
        self.assertEqual(len(rt.watchers.list()), 1)

    def test_background_match_is_dropped_when_kwin_stops_answering(self):
        rt = watching_runtime()
        self._desktop(rt, {"app_id": "konsole"}, {"app_id": "firefox", "active": True, "x": 50})
        rt.handle_tool("cu_watch", {"name": "w", "require_window": "konsole", "when": {"text": "Fehler"}})
        windows = deps.window_table_kwin()
        with patch("fast_cu.deps.window_table_kwin", side_effect=[windows, None, None, None]):
            self._look(rt, 1)
        self.assertEqual(rt.watchers.events, [])
        self.assertEqual(len(rt.watchers.list()), 1)  # it goes on when KWin is back

    def test_rule_with_steps_never_acts_in_the_background(self):
        rt = watching_runtime()
        self._desktop(rt, {"app_id": "blender"}, {"app_id": "firefox", "active": True, "x": 50})
        rt.watchers._active_window = lambda: {"app_id": "firefox"}
        res, _ = rt.handle_tool(
            "cu_watch",
            {
                "name": "w",
                "require_window": "blender",
                "when": {"text": "Fehler"},
                "then": [{"op": "key", "combo": "esc"}],
                "ttl_s": 0,
                "max_fires": 0,
            },
        )
        self.assertEqual((res["background"], res["max_fires"]), (False, 1))
        self._look(rt, 1)
        self.assertEqual((rt.pressed, rt.watchers.events), ([], []))

    def test_changed_rule_fires_again_and_ignores_window_moves(self):
        from fast_cu.runtime import FastCuRuntime

        rt = watching_runtime()
        rt._expect_met = lambda *a: FastCuRuntime._expect_met(rt, *a)
        win = self._desktop(rt, {"app_id": "konsole"})[0]
        rt.handle_tool("cu_watch", {"name": "w", "require_window": "konsole", "when": {"changed": True}, "max_fires": 0})

        def look(shade):
            self._look(rt, shade)
            return len(rt.watchers.events)

        self.assertEqual([look(s) for s in (10, 90, 90, 180)], [0, 1, 1, 2])
        win["x"] = 20
        self.assertEqual([look(s) for s in (30, 30, 120)], [2, 2, 3])
        for i in range(25):
            look(200 if i % 2 else 10)
        events = rt.watchers.pop_events()
        self.assertGreater(events[0]["dropped_older_events"], 0)
        self.assertEqual(len(events), 21)

    def test_changed_rule_ignores_the_desktop_switch_animation(self):
        from fast_cu.runtime import FastCuRuntime

        for then, away in (([], "desktop"), ([{"op": "key", "combo": "esc"}], "inactive")):
            rt = watching_runtime()
            rt._expect_met = lambda *a: FastCuRuntime._expect_met(rt, *a)
            win = self._desktop(rt, {"app_id": "blender", "active": True})[0]
            active = {"app_id": "blender"}
            rt.watchers._active_window = lambda: active
            rt.handle_tool("cu_watch", {"name": "w", "require_window": "blender", "when": {"changed": True}, "then": then, "max_fires": 5})
            for back_to, reports in ((10, 0), (90, 1)):  # unchanged, then really changed while away
                self._look(rt, 10)
                win["shown"], active["app_id"], rt.layout_at = False, "firefox", time.monotonic() - 1.0
                self._look(rt, 200)
                win["shown"], active["app_id"], rt.layout_at = True, "blender", time.monotonic() - 0.5
                for shade in (150, 100, 60, 30):  # still sliding in
                    self._look(rt, shade)
                    time.sleep(0.03)
                self._look(rt, back_to)
                time.sleep(0.25)
                self.assertEqual(rt.watchers.events, [], away)
                self._look(rt, back_to)
                self.assertEqual(len(rt.watchers.events), reports, away)
            win["shown"] = False
            self._look(rt, 1)
            win["shown"], rt.layout_at = True, time.monotonic() - 3.5  # a window that never stands still is not held back for ever
            if not then:
                rt.watchers._items["w"].disturbed = 0.0
                self._look(rt, 220)
                self.assertEqual(len(rt.watchers.events), 2)

    def test_unchanged_screen_costs_no_work(self):
        rt = watching_runtime(text="")
        self._desktop(rt, {"app_id": "konsole"})
        rt.handle_tool("cu_watch", {"name": "w", "require_window": "konsole", "when": {"text": "x"}, "ttl_s": 0})
        rt.capture.inject_raw_frame(np.zeros((100, 100, 4), dtype=np.uint8))
        rt.watchers._items["w"].base = None
        rt.watchers.tick()
        rt.watchers._items["w"].next = 0.0
        with patch("fast_cu.watch.same_pixels", side_effect=AssertionError("compared again")):
            rt.watchers.tick()
        rt.capture.inject_raw_frame(np.zeros((100, 100, 4), dtype=np.uint8))  # something redrew, same picture here
        rt.watchers._items["w"].next = 0.0
        rt.watchers.tick()
        self.assertIsNone(rt.capture.get_latest()._image)  # the whole desktop was not converted

    def test_stopping_rules(self):
        rt = watching_runtime(text="")
        self._desktop(rt, {"app_id": "blender", "active": True})
        report = {"name": "report", "require_window": "blender", "when": {"text": "x"}, "ttl_s": 0}
        rt.handle_tool("cu_watch", report)
        rt.handle_tool("cu_watch", {**report, "name": "act", "then": [{"op": "key", "combo": "esc"}]})
        self.assertEqual(rt.safety.running_rules(), ["report", "act"])
        rt.handle_tool("cu_cancel", {"keep_reporting": True})  # the client gave up on one call
        self.assertEqual(rt.safety.running_rules(), ["report"])
        time.sleep(0.02)
        rt.safety.stop_rules()  # overlay button or `fast-cu-toggle stop-rules`
        self.addCleanup(rt.safety._side_file("rules-stop").unlink, missing_ok=True)
        rt.watchers.tick()
        self.assertEqual((rt.watchers.list(), rt.safety.running_rules()), ([], []))
        self.assertTrue(rt.watchers.pop_events()[0]["stopped_by_user"])
        time.sleep(0.02)
        rt.handle_tool("cu_watch", report)
        rt.watchers.tick()
        self.assertEqual(len(rt.watchers.list()), 1)  # an old stop does not hit new rules
        rt.handle_tool("cu_cancel", {})
        self.assertEqual(rt.safety.running_rules(), [])

    def test_watcher_needs_window_and_dies_on_cancel(self):
        rt = watching_runtime()
        rt.watchers._loop = lambda: None
        base = {"name": "w", "when": {"text": "x"}}
        for bad in (base, {**base, "require_window": False}, {**base, "require_window": "a", "when": {}}):
            self.assertFalse(rt.handle_tool("cu_watch", bad)[0]["ok"], bad)
        self.assertTrue(rt.handle_tool("cu_watch", {**base, "require_window": "blender"})[0]["ok"])
        rt.handle_tool("cu_cancel", {})
        self.assertEqual(rt.watchers.list(), [])
