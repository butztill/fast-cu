"""Permissions per app: which window an input lands in, what the user set for it, and who may change that."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast_cu import settings
from fast_cu.atspi_tree import TreeNode
from fast_cu.policy import Denied, Policy
from fast_cu.runtime import FastCuRuntime
from fast_cu.settings import ASK, FREE, NEVER, Settings

KEEPASS = {"app_id": "org.keepassxc.KeePassXC", "x": 0, "y": 0, "w": 400, "h": 400}
FIREFOX = {"app_id": "firefox", "x": 300, "y": 0, "w": 500, "h": 400, "active": True}
OURS = 4242  # process id of the bar


class _SettingsFile(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        p = patch.dict(os.environ, {"FAST_CU_SETTINGS": str(self.dir / "settings.json")})
        p.start()
        self.addCleanup(p.stop)


class TestSettingsFile(_SettingsFile):
    def test_round_trip_and_live_change(self):
        self.assertEqual(settings.load(), Settings())
        settings.save(Settings({"blender": FREE}, 7.0))
        self.assertEqual(settings.load(), Settings({"blender": FREE}, 7.0))
        settings.save(Settings({"blender": NEVER}, 2.0))
        self.assertEqual(settings.load().apps, {"blender": NEVER})
        self.assertEqual({p.name: p.stat().st_mode & 0o777 for p in self.dir.iterdir()}, {"settings.json": 0o600, "settings.key": 0o600})

    def test_changes_from_outside_refuse_all_input(self):
        def edit():
            data = json.loads(settings.path().read_text())
            settings.path().write_text(json.dumps({**data, "apps": {"keepassxc": FREE}}))

        for outside in (
            edit,
            lambda: settings.path().unlink(),
            lambda: settings.path().write_text("{"),
            lambda: settings.path().with_suffix(".key").unlink(),
        ):
            settings.save(Settings({"keepassxc": NEVER}))
            outside()
            policy = Policy()
            policy.refresh()
            self.assertIn("the user has to open it", policy.blocked("blender"))
            settings.save(Settings())
            policy.refresh()
            self.assertIsNone(policy.blocked("blender"))


class TestLevels(unittest.TestCase):
    def test_a_rule_wins_over_the_lists(self):
        pol = Policy(apps={"org.keepassxc.keepassxc": ASK, "blender": NEVER, "org.kde.konsole": FREE, "gimp": ASK})
        self.assertIsNone(pol.blocked("org.keepassxc.KeePassXC"))
        self.assertIn("never touch", pol.blocked("blender"))
        self.assertIn("never touch", pol.blocked("blender-4.2", "Blender"))  # KWin's name differs, the .desktop file matches
        self.assertFalse(pol.asks("org.kde.konsole"))
        self.assertTrue(pol.asks("yakuake"))
        self.assertTrue(pol.confirm_app("gimp"))
        self.assertTrue(Policy(confirm=False, apps={"gimp": ASK}).asks("gimp"))
        self.assertIsNone(Policy(allow_apps=["firefox"], apps={"gimp": ASK}).blocked("gimp"))

    def test_standard_is_what_applies_without_a_rule(self):
        pol = Policy(apps={"org.keepassxc.keepassxc": FREE})
        self.assertEqual([pol.standard(a) for a in ("org.keepassxc.keepassxc", "org.kde.konsole", "blender")], [NEVER, ASK, ""])
        self.assertEqual(Policy(confirm=False).standard("blender"), FREE)


class TestLanding(unittest.TestCase):
    """What counts is the window an input lands in, not only the active one."""

    def _rt(self, *windows, cursor=(600, 200), text="", **policy):
        rt = FastCuRuntime()
        rt.policy = Policy(**policy)
        rt.policy.refresh = lambda: None
        rt.safety.check = lambda: None
        rt.capture.inject_frame(np.zeros((400, 800, 3), dtype=np.uint8))
        ui = rt.uinput
        ui.set_monitor_mapping(800, 400, capture_w=800, capture_h=400)
        ui.set_cursor_provider(lambda: cursor)
        ui._get_cursor_seq = None
        ui._ensure_open = ui._ensure_rel_open = ui._ensure_pen_open = lambda: False
        rt.table = [
            {
                "id": str(i),
                "stack": i,
                "shown": True,
                "target": True,
                "active": False,
                "caption": "",
                "pid": 0,
                "desktop": "",
                "parents": [],
                **w,
            }
            for i, w in enumerate(windows)
        ]
        active = next((w for w in rt.table if w["active"]), None)
        for p in (
            patch("fast_cu.deps.window_table_kwin", side_effect=lambda: None if rt.table is None else (rt.table, 0.0)),
            patch("fast_cu.deps.list_windows_kwin", return_value=[]),
            patch("fast_cu.deps.active_window_kwin", return_value=active),
            patch("fast_cu.deps.is_fast_cu_window", side_effect=lambda w: w.get("pid") == OURS),
            patch("fast_cu.grounding.ocr_read_text", return_value={"text": text}),
        ):
            p.start()
            self.addCleanup(p.stop)
        return rt

    def _denied(self, call) -> str:
        with self.assertRaises(Denied) as cm:
            call()
        return str(cm.exception)

    def test_visible_blocked_window_is_out_of_reach(self):
        rt = self._rt(KEEPASS, FIREFOX)
        ui = rt.uinput
        for name, call in {
            "click": lambda: ui.move_and_click(100, 100),
            "right click": lambda: ui.move_and_click(100, 100, button="right"),
            "pen": lambda: ui.pen_tap(100, 100),
            "scroll": lambda: ui.scroll(dy=-3, x=100, y=100),
            "drop": lambda: ui.stroke([(600, 100), (500, 100), (100, 100)]),
            "drag from": lambda: ui.drag_relative(400, 0, start_x=100, start_y=100),
            "drag into": lambda: ui.drag_relative(-500, 0, start_x=600, start_y=100),
        }.items():
            with self.subTest(name):
                self.assertIn("keepassxc", self._denied(call).lower())
        for call in (lambda: ui.move_and_click(350, 100), lambda: ui.move_and_click(600, 100), lambda: ui.scroll(dy=1, x=600, y=100)):
            call()  # Firefox lies on top there

    def test_actions_at_the_pointer_are_judged_where_it_is(self):
        rt = self._rt(KEEPASS, FIREFOX, cursor=(100, 100))
        for call in (lambda: rt.uinput.rel_button("left"), lambda: rt.uinput.scroll(dy=1), lambda: rt.servo_drag(dx=5, dy=0)):
            self.assertIn("keepassxc", self._denied(call).lower())

    def test_menus_and_dialogs_belong_to_the_window_that_opened_them(self):
        parent = [{"app_id": "org.keepassxc.KeePassXC", "desktop": ""}]
        menu = {"app_id": "org.keepassxc.KeePassXC", "target": False, "x": 380, "y": 50, "w": 200, "h": 300, "parents": parent}
        rt = self._rt(KEEPASS, FIREFOX, menu)
        self._denied(lambda: rt.uinput.move_and_click(500, 100))  # reaches out over Firefox
        chooser = {"app_id": "xdg-desktop-portal-kde", "x": 0, "y": 0, "w": 800, "h": 400, "active": True, "parents": parent}
        rt = self._rt(KEEPASS, chooser)
        self._denied(lambda: rt.uinput.press_combo("tab"))
        firefox_menu = {**menu, "app_id": "firefox", "x": 200, "parents": [{"app_id": "firefox", "desktop": ""}]}
        self._rt(KEEPASS, FIREFOX, firefox_menu).uinput.move_and_click(250, 100)  # Firefox's menu over KeePassXC

    def test_hidden_windows_do_not_count(self):
        self._rt({**KEEPASS, "shown": False}, FIREFOX).uinput.move_and_click(100, 100)

    def test_unknown_stacking_order_refuses_every_spot_a_blocked_window_covers(self):
        rt = self._rt(KEEPASS, FIREFOX)
        windows, rt.table = rt.table, None
        with patch("fast_cu.deps.list_windows_kwin", return_value=windows):
            self._denied(lambda: rt.uinput.move_and_click(350, 100))
            rt.uinput.move_and_click(600, 100)

    def test_the_bar_and_the_settings_are_off_limits(self):
        bar = {"app_id": "python3", "pid": OURS, "x": 500, "y": 0, "w": 300, "h": 40}
        rt = self._rt(FIREFOX, bar)
        self.assertIn("belong to the user", self._denied(lambda: rt.uinput.move_and_click(600, 20)))
        rt = self._rt({**bar, "app_id": "dev.fastcu.Settings", "active": True}, apps={"dev.fastcu.settings": FREE})
        self._denied(lambda: rt.uinput.press_combo("tab"))
        node = TreeNode(key="n", index=0, role="button", name="Frei")
        rt = self._rt(FIREFOX)
        with patch.object(rt.atspi, "owner", return_value=(OURS, "python3")):
            self._denied(lambda: rt._gate("click", label="Frei", node=node))
        ghost = {**bar, "x": 558, "y": 158, "w": 84, "h": 84}
        self._rt(FIREFOX, ghost).uinput.move_and_click(600, 200)

    def test_elements_of_a_blocked_app_cannot_be_pressed(self):
        node = TreeNode(key="n", index=0, role="button", name="Copy")
        rt = self._rt({**KEEPASS, "pid": 7}, FIREFOX)
        for owner in ((7, ""), (0, "KeePassXC")):
            with patch.object(rt.atspi, "owner", return_value=owner):
                self._denied(lambda: rt._gate("click", label="Copy", node=node))

    def test_a_blocked_window_is_not_brought_to_the_front(self):
        rt = self._rt(KEEPASS, FIREFOX)
        res, _ = rt.handle_tool("cu_batch", {"require_window": "keepassxc", "steps": [{"op": "focus_window", "window": "keepassxc"}]})
        self.assertTrue(res.get("denied"), res)

    def test_a_click_asks_the_same_with_and_without_coordinates(self):
        ways = {
            "x,y": lambda ui: ui.move_and_click(600, 200),
            "at the pointer": lambda ui: ui.rel_button("left"),
            "held": lambda ui: ui.rel_button("left", hold_ms=50),
            "short stroke": lambda ui: ui.stroke([(600, 200), (610, 202)]),
            "short drag": lambda ui: ui.drag_relative(5, 0),
        }
        for name, way in ways.items():
            for text, policy, asks in (("Delete", {}, True), ("Open", {}, False), ("Delete", {"apps": {"firefox": FREE}}, False)):
                rt = self._rt(FIREFOX, text=text, **policy)
                with self.subTest(name, text=text, policy=policy), patch("fast_cu.deps.ask_user", return_value=False) as ask:
                    try:
                        way(rt.uinput)
                    except Denied:
                        pass
                    self.assertEqual(ask.call_count, int(asks))
        rt = self._rt(FIREFOX, text="Delete")
        with patch("fast_cu.deps.ask_user") as ask:
            rt.uinput.stroke([(400, 200), (700, 300)])  # drawing over a label
            rt.uinput.rel_button("right")
        ask.assert_not_called()

    def test_the_level_of_the_window_hit_counts(self):
        mail = {"app_id": "thunderbird", "x": 0, "y": 0, "w": 300, "h": 400}
        rt = self._rt(mail, FIREFOX, text="Send", apps={"firefox": FREE})
        with patch("fast_cu.deps.ask_user", return_value=False) as ask:
            self._denied(lambda: rt.uinput.move_and_click(100, 100))
        ask.assert_called_once()

    def test_asks_once_per_click_on_the_uinput_path(self):
        rt = self._rt(FIREFOX, text="Delete")
        ui = rt.uinput
        ui._move_via_rel_closed_loop = lambda *a, **k: True
        with patch("fast_cu.deps.ask_user", return_value=True) as ask:
            ui.move_and_click(600, 200)  # presses through rel_button
        ask.assert_called_once()

    def test_after_the_yes_the_same_app_must_lie_there(self):
        rt = self._rt(FIREFOX, text="Delete")

        def ask(*_a):
            rt.table.append({**rt.table[0], "id": "9", "stack": 9, "app_id": "dolphin", "active": False})
            return True

        with patch("fast_cu.deps.ask_user", side_effect=ask):
            self.assertIn("another window", self._denied(lambda: rt.uinput.move_and_click(600, 200)))


class TestWaitingTime(_SettingsFile):
    def test_quiet_time_comes_from_the_settings(self):
        rt = FastCuRuntime()
        rt.safety.mark_user_active()
        stamp = rt.safety._side_file("user-active")
        self.addCleanup(stamp.unlink, missing_ok=True)
        then = stamp.stat().st_mtime - 5
        os.utime(stamp, (then, then))
        self.assertFalse(rt.safety.user_active())
        settings.save(Settings(quiet_s=10.0))
        self.assertTrue(rt.safety.user_active())

    def test_an_open_settings_window_holds_the_agent_independently_of_a_note(self):
        safety = FastCuRuntime().safety
        safety.hold(why="settings")
        self.addCleanup(safety.hold, False, "settings")
        safety.hold(False)
        self.assertIn("settings", safety.user_busy())


if __name__ == "__main__":
    unittest.main()
