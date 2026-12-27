"""The user points at something and asks about it."""

from __future__ import annotations

import base64
import shutil
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from fast_cu.controls import Control
from fast_cu.rpc import handle_jsonrpc
from fast_cu.runtime import FastCuRuntime
from fast_cu.safety import SafetyGuard

_WINDOW = {"app_id": "org.kde.kate", "caption": "notes.txt", "pid": 7, "x": 0, "y": 0, "w": 800, "h": 600}


class TestPointing(unittest.TestCase):
    def setUp(self):
        tmp = Path(tempfile.mkdtemp(prefix="fast_cu_point_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.rt = rt = FastCuRuntime()
        rt.safety = SafetyGuard(pause_file=tmp / "PAUSE", status_file=tmp / "STATUS.json")
        rt.safety.agent_pid = __import__("os").getpid()
        self.bar = SafetyGuard(pause_file=tmp / "PAUSE", status_file=tmp / "STATUS.json")
        picture = np.full((600, 800, 3), 240, np.uint8)
        cv2.putText(picture, "Export", (270, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        rt.capture.inject_frame(picture)
        rt.uinput.set_screen_size(800, 600)
        rt._sync_screen_size = lambda: None
        self.spot = (300, 200)
        rt.uinput.cursor = lambda: self.spot
        rt._windows_at = lambda spot: [_WINDOW]
        self.controls = []
        rt.visible_controls = lambda win=None: self.controls
        rt.pointing.notice()  # as the server does all the time
        self._call()

    def _call(self, name="cu_status", **args):
        req = {"id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}
        with self.rt.call_lock:
            content = handle_jsonrpc(req, self.rt)["result"]["content"]
        return __import__("json").loads(content[0]["text"]), content[1:]

    def _point(self) -> float:
        time.sleep(0.02)
        self.bar.request_point()
        self.rt.pointing.notice()
        return self.bar.point_requested_at()

    def _told(self, asked):
        end = time.monotonic() + 5
        while (name := self.bar.pointed(asked)) is None and time.monotonic() < end:
            time.sleep(0.01)
        return name

    def test_the_note_comes_with_what_lies_under_the_pointer(self):
        self.controls = [Control("check box", "Export", (260, 180, 90, 40), on=True)]
        asked = self._point()
        self.spot = (700, 500)  # the user moves on while writing
        self.assertEqual(self._told(asked), "Export")
        self.bar.send_note("what does this do?", point=asked)
        res, pictures = self._call()
        self.assertEqual(list(res)[:2], ["user_note", "pointed_at"])
        message = res["user_note"]["messages"][0]
        self.assertEqual((message["text"], message["pointed_at"]), ("what does this do?", 0))
        self.assertNotIn("point", message)
        place = res["pointed_at"]["places"][0]
        self.assertEqual((place["x"], place["y"]), (300, 200))
        self.assertEqual(place["window"], {"app_id": "org.kde.kate", "title": "notes.txt"})
        self.assertEqual(place["control"], {"role": "check box", "name": "Export", "on": True})
        self.assertEqual(len(pictures), 1)
        shown = cv2.imdecode(np.frombuffer(base64.b64decode(pictures[0]["data"]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(shown.shape, (400, 620, 3))  # the screen ends 300 pixels left of the place
        self.assertGreater(int(shown[200, 336, 2]) - int(shown[200, 336, 1]), 100)  # the ring
        self.assertNotIn("pointed_at", self._call()[0])  # delivered once

    @unittest.skipUnless(shutil.which("tesseract"), "needs tesseract")
    def test_without_controls_the_text_there_is_read(self):
        asked = self._point()
        self.assertEqual(self._told(asked), "Export")

    def test_two_places_before_the_agent_looks(self):
        for x, text in ((100, "make this red"), (500, "and this blue")):
            self.spot = (x, 300)
            self.bar.send_note(text, point=self._point())
        res, pictures = self._call()
        self.assertEqual([m["pointed_at"] for m in res["user_note"]["messages"]], [0, 1])
        self.assertEqual([p["x"] for p in res["pointed_at"]["places"]], [100, 500])
        self.assertEqual(len(pictures), 2)

    def test_says_so_if_the_place_is_unknown(self):
        self.bar.send_note("this?", point=time.time() - 60)
        res, pictures = self._call()
        self.assertIn("ask the user", res["pointed_at"]["places"][0]["error"])
        self.assertEqual(pictures, [])

    def test_the_bar_is_not_a_place_and_other_monitors_have_no_picture(self):
        with patch("fast_cu.deps.is_fast_cu_window", return_value=True):
            asked = self._point()
            self._told(asked)
        self.assertIn("bar", self.rt.pointing.about(asked)[0]["error"])
        self.spot = (5000, 10)
        asked = self._point()
        with self.rt.call_lock:  # as for every call; the early look runs under it too
            about, picture = self.rt.pointing.about(asked)
        self.assertIn("not captured", about["note"])
        self.assertIsNone(picture)

    def test_only_the_agent_that_gets_the_note_looks(self):
        self.bar._status_file.write_text('{"pid": 1}')
        self._point()
        self.assertEqual(self.rt.pointing._places, [])

    def test_a_failure_does_not_lose_the_note(self):
        def broken(win=None):
            raise RuntimeError("gone")

        self.rt.visible_controls = broken
        asked = self._point()
        self.bar.send_note("this?", point=asked)
        res, pictures = self._call()
        self.assertEqual(res["user_note"]["messages"][0]["text"], "this?")
        self.assertEqual(res["pointed_at"]["places"][0]["x"], 300)
        self.assertEqual(len(pictures), 1)

    def test_a_note_nobody_read_keeps_its_place(self):
        from fast_cu.rpc import _Connection

        out = types.SimpleNamespace(write=lambda s: None, flush=lambda: None)
        connection = _Connection(self.rt, [], out)
        self.bar.send_note("this?", spoken=True, point=self._point())
        connection._dropped.add(9)
        connection._answer({"id": 9, "method": "tools/call", "params": {"name": "cu_status", "arguments": {}}})
        res, _ = self._call()
        self.assertEqual(res["pointed_at"]["places"][0]["x"], 300)
        self.assertIn("spoken", res["user_note"]["messages"][0])
