"""Rules from the user: what is refused and what is asked."""

from __future__ import annotations

import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from fast_cu import server
from fast_cu.grounding import read_phrases
from fast_cu.policy import Denied, Policy
from fast_cu.server import FastCuRuntime


class TestPlaceOutsideTheScreen(unittest.TestCase):
    """Nothing can be read there, but the check before an action has to survive it."""

    def test_nothing_is_read_or_remembered(self):
        rt = FastCuRuntime()
        rt.capture.inject_frame(np.zeros((100, 200, 3), np.uint8))
        rt.uinput.move_to = lambda *_a, **_k: {"ok": True}
        rt.pointer_at = lambda: (190, 5)
        rt.pointer_near = lambda _x, _y: (0, 0)
        self.assertEqual(rt._read_at(500, 500).strip(), "")
        self.assertEqual(rt._read_uncovered(500, 500).strip(), "")
        self.assertEqual(rt._read_under_pointer(500, 500).strip(), "")
        rt.pointer_near = lambda _x, _y: None
        rt._remember_place("click", 500, 500, 0, 0)
        self.assertIsNone(rt._under_pointer)


class TestPolicy(unittest.TestCase):
    def _rt(self, app="konsole", **policy):

        rt = server.FastCuRuntime()
        rt.policy = Policy(**policy)
        rt.safety.check = lambda: None
        rt._active_window = lambda: {"app_id": app}
        rt._active_matches = lambda w, refocus=True: (True, {"app_id": app})
        return rt

    def test_policy_file_is_strict(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "policy.toml"
            for bad in ("confrim = false", 'confirm = "no"', 'block_apps = [""]', "not toml ["):
                p.write_text(bad)
                self.assertTrue(Policy.load(p).blocked("blender"), bad)
            p.write_text('allow_apps = ["blender"]')
            pol = Policy.load(p)
            self.assertIsNone(pol.blocked("org.blender.Blender"))
            self.assertTrue(pol.blocked("firefox"))
            self.assertTrue(pol.blocked(""))

    def test_risk_rules(self):
        pol = Policy()
        self.assertTrue(pol.blocked("org.keepassxc.KeePassXC"))
        self.assertTrue(pol.key_risk("enter", "org.kde.konsole"))
        self.assertIsNone(pol.key_risk("enter", "blender"))
        self.assertTrue(pol.key_risk("ctrl+return", "firefox"))
        self.assertTrue(pol.key_risk("shift+delete", "dolphin"))
        for label in ("Konto Löschung", "Send", "Jetzt bezahlen"):
            self.assertTrue(pol.text_risk(label), label)
        for label in ("Properties", "Zahlenformat", "Posteingang"):
            self.assertIsNone(pol.text_risk(label), label)

    def test_modifier_spelling_and_held_keys_do_not_bypass_confirmation(self):
        pol = Policy()
        for combo in ("ctrl+enter", "control+enter", "leftctrl+enter", "RightCtrl+Return", "ctrl+kpenter", "leftshift+delete"):
            self.assertTrue(pol.key_risk(combo, "blender"), combo)
        self.assertTrue(pol.key_risk("enter", "blender", {"KEY_LEFTCTRL"}))
        self.assertTrue(pol.key_risk("delete", "blender", {"KEY_RIGHTSHIFT"}))
        self.assertIsNone(pol.key_risk("delete", "blender"))

        class Dev:
            write = syn = lambda *a: None

        rt = self._rt(app="blender")
        rt.uinput._kbd = lambda: Dev()
        with patch.object(rt.uinput, "_ensure_open", return_value=True), patch("fast_cu.deps.ask_user", return_value=False) as ask:
            rt.uinput.key_down("ctrl")
            with self.assertRaises(Denied):
                rt.uinput.press_combo("enter")
        ask.assert_called_once()

    def _enter_asks(self, phrases, *before, caption="Page - Mozilla Firefox"):
        """Does Enter in Firefox open the dialog, after the given earlier inputs?"""
        rt = self._rt(app="firefox")
        rt.capture.get_latest = lambda: types.SimpleNamespace(image=np.zeros((200, 300, 3), dtype=np.uint8), width=300, height=200)
        win = {"app_id": "firefox", "caption": caption}
        with (
            patch("fast_cu.deps.ask_user", return_value=False) as ask,
            patch("fast_cu.deps.active_window_kwin", return_value=win),
            patch("fast_cu.deps.list_windows_kwin", return_value=[]),
            patch("fast_cu.grounding.read_phrases", return_value=phrases),
            patch.object(rt.uinput, "_ensure_open", return_value=False),
        ):
            for step in before:
                step(rt)
            try:
                rt.uinput.press_combo("enter")
            except BaseException as exc:
                self.assertEqual(type(exc).__name__, "Denied")
        return ask.called

    def test_enter_in_browser_depends_on_the_page(self):
        for risky in ("Place your order", "Zahlungspflichtig bestellen", "Pay 49.00", "Delete this repository", "Absenden"):
            self.assertTrue(self._enter_asks(["Name", risky]), risky)
        for safe in (["Sign in"], ["Add to cart", "Orders"], ["How to delete a Git branch locally"], ["Purchase order"]):
            self.assertFalse(self._enter_asks(safe), safe)
        self.assertTrue(self._enter_asks([]), "an unreadable page must ask")
        self.assertTrue(self._enter_asks(["Hello"], caption="WhatsApp - Mozilla Firefox"))

    def test_enter_after_focusing_address_bar_or_search_does_not_ask(self):
        page = ["Place your order"]

        def click(label):
            return lambda rt: rt._gate("click", x=5, y=5, label=label)

        def key(combo):
            return lambda rt: rt.uinput.press_combo(combo)

        self.assertFalse(self._enter_asks(page, key("ctrl+l")))
        self.assertFalse(self._enter_asks(page, click("Search products"), key("ctrl+a")))
        self.assertTrue(self._enter_asks(page, click("Coupon code")))
        self.assertTrue(self._enter_asks(page, key("ctrl+l"), click("Coupon code")))
        self.assertTrue(self._enter_asks(page, key("ctrl+l"), key("tab")))
        self.assertTrue(self._enter_asks(page, key("ctrl+l"), key("enter")), "one Enter uses it up")

    def test_first_enter_reads_only_the_browser_window_on_two_monitors(self):
        rt = self._rt(app="firefox")
        frame = np.zeros((1152, 3968, 3), dtype=np.uint8)
        frame[81:1099, 503:1416] = 255  # the browser; everything else belongs to other windows
        rt.capture.inject_frame(frame)
        win = {"app_id": "firefox", "caption": "Page", "x": 503, "y": 81, "w": 913, "h": 1018}

        def detect(w, h, _position=None):
            rt.uinput.set_monitor_mapping(3968, 1152, capture_w=w, capture_h=h)
            return True

        with (
            patch.object(rt.uinput, "detect_kde_layout", side_effect=detect),
            patch("fast_cu.deps.active_window_kwin", return_value=win),
            patch("fast_cu.grounding.read_phrases", return_value=["Sign in"]) as read,
        ):
            self.assertIsNone(rt._enter_risk("firefox"))
            seen = read.call_args.args[0]
            self.assertEqual(seen.shape, (1018, 913, 3))
            self.assertTrue((seen == 255).all())
            rt.uinput._layout_detected = False
            rt.uinput.set_screen_size(1920, 1080)
            self.assertEqual(rt._resolve_vlm_roi({}, frame), [503, 81, 913, 1018])

    @unittest.skipUnless(shutil.which("tesseract"), "needs tesseract")
    def test_read_phrases_sees_coloured_buttons(self):
        for page, button, ink in (((255, 255, 255), (11, 87, 208), (255, 255, 255)), ((22, 24, 29), (255, 216, 20), (20, 20, 20))):
            img = np.full((400, 700, 3), page, dtype=np.uint8)
            text = tuple(255 - c for c in page)
            cv2.putText(img, "Street and house number", (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text, 1, cv2.LINE_AA)
            cv2.rectangle(img, (60, 200), (320, 250), button, -1)
            cv2.putText(img, "Complete order", (90, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 1, cv2.LINE_AA)
            self.assertIn("Complete order", read_phrases(img), page)

    def test_gate_blocks_and_asks(self):
        rt = self._rt(app="keepassxc")
        res, _ = rt.handle_tool("cu_batch", {"require_window": "keepassxc", "steps": [{"op": "key", "combo": "tab"}]})
        self.assertTrue(res["denied"], res)

        rt = self._rt()
        with patch("fast_cu.deps.ask_user", return_value=False) as ask:
            for call in (lambda: rt.uinput.press_combo("enter"), lambda: rt.type_text({"text": "rm -rf x", "submit": True})):
                with self.assertRaises(Denied):
                    call()
            self.assertEqual(ask.call_count, 2)
            res, _ = rt.handle_tool("cu_batch", {"require_window": "konsole", "steps": [{"op": "key", "combo": "enter"}]})
            self.assertTrue(res["denied"], res)
        with patch("fast_cu.deps.ask_user", return_value=True), patch.object(rt.uinput, "_ensure_open", return_value=False):
            rt.uinput.press_combo("enter")  # allowed: reaches the (absent) device instead of raising

    def test_click_is_judged_by_what_is_on_screen(self):
        rt = self._rt(app="firefox")
        rt.capture.get_latest = lambda: types.SimpleNamespace(image=np.zeros((200, 300, 3), dtype=np.uint8))
        with patch("fast_cu.grounding.ocr_read_text", return_value={"text": "Konto löschen"}), self.assertRaises(Denied):
            rt.uinput.move_and_click(100, 100)

    def test_blocked_app_covers_direct_device_paths(self):
        rt = self._rt(app="bitwarden")
        for call in (lambda: rt.type_text({"text": "x"}), lambda: rt.servo_drag(dx=5, dy=0)):
            with self.assertRaises(Denied):
                call()

    def test_confirmed_input_stays_in_the_window_that_was_asked_about(self):
        rt = self._rt()
        first = {"app_id": "konsole", "pid": 1, "caption": "build", "active": True}
        sibling = {**first, "caption": "ssh prod"}
        with (
            patch("fast_cu.deps.ask_user", return_value=True),
            patch("fast_cu.deps.list_windows_kwin", side_effect=[[first], [sibling], [sibling]]),
            patch.object(rt.uinput, "_ensure_open", return_value=False),
            self.assertRaises(Denied),
        ):
            rt.uinput.press_combo("enter")

    def test_same_window_tolerates_scaling_jitter_only(self):
        a = ("konsole", 1, "build", 10, 10, 908, 457)
        self.assertTrue(FastCuRuntime._same_window(a, a[:6] + (458,)))
        self.assertFalse(FastCuRuntime._same_window(a, a[:3] + (500,) + a[4:]))
        self.assertFalse(FastCuRuntime._same_window(a, ("konsole", 1, "ssh prod") + a[3:]))

    def test_unguarded_needs_policy(self):
        args = {"steps": [{"op": "key", "combo": "tab"}], "require_window": False, "unguarded_reason": "x"}
        res, _ = self._rt().handle_tool("cu_batch", args)
        self.assertTrue(res["denied"], res)
