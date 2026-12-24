"""Notes from the user while the agent works."""

from __future__ import annotations

import json
import queue
import shutil
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import fast_cu.rpc as rpc
import fast_cu.runtime as runtime_mod
from fast_cu.rpc import serve
from fast_cu.safety import SafetyGuard
from fast_cu.server import FastCuRuntime
from fast_cu.settings import Settings


class TestUserSteersWhileWorking(unittest.TestCase):
    """Notes from the overlay, and waiting while the user is active."""

    def setUp(self):

        tmp = Path(tempfile.mkdtemp(prefix="fast_cu_steer_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        for p in (patch("fast_cu.settings.load", return_value=Settings(quiet_s=0.4)), patch.object(runtime_mod, "_USER_WAIT_S", 1.5)):
            p.start()
            self.addCleanup(p.stop)
        self.rt = rt = FastCuRuntime()
        rt.safety = SafetyGuard(pause_file=tmp / "PAUSE", status_file=tmp / "STATUS.json")
        rt.safety.agent_pid = __import__("os").getpid()
        rt.epoch._safety_paused_fn = rt.safety.is_paused
        rt.capture.inject_frame(np.zeros((100, 100, 3), dtype=np.uint8))
        self.overlay = SafetyGuard(pause_file=tmp / "PAUSE", status_file=tmp / "STATUS.json")
        self.inbox, self.out = queue.Queue(), queue.Queue()
        sink = types.SimpleNamespace(write=lambda s: self.out.put(json.loads(s)), flush=lambda: None)
        threading.Thread(target=serve, args=(rt, iter(self.inbox.get, None), sink), daemon=True).start()
        self.addCleanup(self.inbox.put, None)
        done = threading.Event()
        self.addCleanup(done.set)

        def release_worker():  # as in server.main
            while not done.wait(0.02):
                if rt.user_wants_stop():
                    rt.stop_for_user("the user has a note for you")

        threading.Thread(target=release_worker, daemon=True).start()

    def _send(self, name, req_id=1, **args):
        self.inbox.put(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": name, "arguments": args}}))

    def _result(self):
        return json.loads(self.out.get(timeout=5)["result"]["content"][0]["text"])

    def _batch(self, *steps, req_id=1):
        self._send("cu_batch", req_id, steps=list(steps), require_window=False, unguarded_reason="t", wait_settled=False)

    def _running(self):

        end = time.monotonic() + 3
        while not self.rt._call_running and time.monotonic() < end:
            time.sleep(0.01)
        time.sleep(0.1)

    def test_a_note_ends_the_running_action(self):
        move = {"op": "move", "x": 5, "y": 5}
        with patch.object(type(self.rt), "_expect_met", return_value=(False, "missing")):
            for steps in ([{"op": "sleep_ms", "ms": 4000}, move], [{**move, "expect": {"text": "x", "within_ms": 4000}}, move]):
                self.rt.note_read_after = 0.0
                self._batch(*steps)
                self._running()
                t0 = time.monotonic()
                self.assertIsNotNone(self.overlay.send_note("no, the other button"))
                res = self._result()
                self.assertLess(time.monotonic() - t0, 1.5)
                self.assertEqual([m["text"] for m in res["user_note"]["messages"]], ["no, the other button"])
                self.assertEqual(next(iter(res)), "user_note")
                self.assertFalse(res["ok"])
                self.assertEqual(res["ran"], 1)
        self._send("cu_status")
        self.assertNotIn("user_note", self._result())  # delivered once

    def test_a_note_ends_a_wait_and_keeps_the_rule(self):
        self.rt.watchers._loop = lambda: None
        self.rt.watchers._active_window = lambda: {"app_id": "other"}
        self.rt.handle_tool("cu_watch", {"name": "r", "require_window": "blender", "when": {"text": "x"}})
        self._send("cu_watch", action="wait", timeout_s=10)
        __import__("time").sleep(0.2)
        self.overlay.send_note("stop watching")
        res = self._result()
        self.assertTrue(res["ok"])
        self.assertIn("user_note", res)
        self.assertEqual([w["name"] for w in res["watchers"]], ["r"])

    def test_a_note_comes_with_a_failed_call_too(self):
        self._send("cu_status")
        self._result()
        self.rt.safety.write_status("cu_status")
        self.overlay.send_note("hello")
        self._batch(*[{"op": "sleep_ms", "ms": 1}] * 301)  # more steps than allowed
        res = self._result()
        self.assertFalse(res["ok"])
        self.assertEqual(res["user_note"]["messages"][0]["text"], "hello")

    def test_an_unread_note_goes_out_before_any_new_input(self):
        self._send("cu_status")
        self._result()
        self.rt.safety.write_status("cu_status")
        self.overlay.send_note("use the blue one")
        with patch.object(self.rt, "handle_tool") as run:
            self._batch({"op": "move", "x": 5, "y": 5})
            res = self._result()
            run.assert_not_called()
        self.assertTrue(res["not_run"])
        self.assertIn("user_note", res)

    def test_a_note_survives_an_answer_nobody_reads(self):
        self._batch({"op": "sleep_ms", "ms": 3000}, {"op": "move", "x": 5, "y": 5}, req_id=7)
        self._running()
        with patch.object(self.rt.safety, "take_notes", side_effect=lambda: [{"text": "hello", "ago_s": 0}]):
            self.inbox.put(json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 7}}))
            __import__("time").sleep(0.5)
        self._send("cu_status", 8)
        self.assertEqual(self._result()["user_note"]["messages"][0]["text"], "hello")

    def test_a_script_of_calls_stops_after_a_note(self):
        self._send("cu_status")
        self._result()
        self.rt.safety.write_status("cu_status")
        self.overlay.send_note("capitals")
        with patch.object(rpc, "_NOTE_READ_S", 0.4), patch.object(self.rt, "handle_tool", return_value=({"ok": True}, None)) as run:
            for _ in range(4):  # sent back to back, as a script does
                self._batch({"op": "move", "x": 5, "y": 5})
                res = self._result()
                self.assertTrue(res["not_run"])
                self.assertEqual(res["user_note"]["messages"][0]["text"], "capitals")
            run.assert_not_called()
            time.sleep(0.5)  # the model thinks
            self._batch({"op": "move", "x": 5, "y": 5})
            self.assertTrue(self._result()["ok"])

    def test_the_guard_does_not_take_the_keyboard_from_the_note_field(self):
        self.rt._busy = True
        with (
            patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "fast-cu", "active": True}]),
            patch("fast_cu.deps.focus_window_kwin") as focus,
        ):
            self.overlay.hold()
            self.assertFalse(self.rt._active_matches("kwrite")[0])
            self.assertIn("writing", self.rt._execute_step_core({"op": "focus_window", "query": "kwrite"})["error"])
            focus.assert_not_called()
            self.overlay.hold(False)
            self.rt._active_matches("kwrite")
            focus.assert_called()

    def test_waits_for_the_user_and_then_reports_the_interruption(self):
        self._batch({"op": "sleep_ms", "ms": 4000}, {"op": "move", "x": 5, "y": 5})
        self._running()
        self.rt.safety.mark_user_active()  # what the watchdog does before its signal
        self.rt.stop_for_user("the user took over")
        t0 = time.monotonic()
        res = self._result()
        self.assertGreater(time.monotonic() - t0, 0.2)
        self.assertIn("look at the screen again", res["interrupted_by_user"])
        self.assertFalse(self.rt.safety.is_paused())

    def test_nothing_is_sent_while_a_note_is_being_written(self):
        done = threading.Event()

        def typing():
            while not done.wait(0.05):
                self.overlay.hold()
            self.overlay.hold(False)

        self.overlay.hold()
        threading.Thread(target=typing, daemon=True).start()
        self.addCleanup(done.set)
        with patch.object(self.rt, "handle_tool", return_value=({"ok": True}, None)) as run:
            self._batch({"op": "move", "x": 5, "y": 5})
            self.assertTrue(self._result()["user_active"])  # gave up after _USER_WAIT_S
            run.assert_not_called()
            self._batch({"op": "move", "x": 5, "y": 5})
            time.sleep(0.2)
            done.set()
            self.assertTrue(self._result()["ok"])
            run.assert_called_once()

    def test_pause_still_wins(self):
        self.rt.safety.pause("by user")
        self.rt.safety.mark_user_active()
        self._batch({"op": "move", "x": 5, "y": 5})
        self.assertTrue(self._result()["paused"])

    def test_a_spoken_note_says_so(self):
        self._send("cu_status")
        self._result()
        self.rt.safety.write_status("cu_status")
        self.overlay.send_note("typed")
        self.overlay.send_note("said", spoken=True)
        self._send("cu_status", 2)
        typed, said = self._result()["user_note"]["messages"]
        self.assertNotIn("spoken", typed)
        self.assertIn("misheard", said["spoken"])

    def test_the_agent_cannot_press_the_voice_shortcut(self):
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "kwrite"}):
            self.rt._gate("click", x=5, y=5, label="ok")
            self.assertFalse(self.overlay.maybe_agent(time.time()))  # clicks press no shortcut
            self.rt._gate("key", combo="ctrl+alt+v")
        self.assertTrue(self.overlay.maybe_agent(time.time()))
        self.assertFalse(self.overlay.maybe_agent(time.time() + 1.5))
        self.overlay.mark_user_active()  # the agent stands still, so this is the user
        self.assertFalse(self.overlay.maybe_agent(time.time()))

    def test_note_needs_a_running_agent(self):
        self.assertIsNone(self.overlay.send_note("  "))
        self.overlay._status_file.write_text('{"pid": 999999999}')
        self.assertIsNone(self.overlay.send_note("hi"))
