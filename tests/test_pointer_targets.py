"""Where the pointer acts and which part of the screen is read: other windows, held clicks, regions, stubborn windows."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast_cu import kwin_bridge, settings
from fast_cu.atspi_tree import AtSpiCache
from fast_cu.capture import PipeWireFrameCache
from fast_cu.kwin_bridge import focus_window_kwin  # by name: conftest replaces it in its module
from fast_cu.policy import Denied
from fast_cu.rpc import serve
from fast_cu.runtime import FastCuRuntime
from fast_cu.vision import roi_edges

_ensure_atspi = AtSpiCache._ensure_atspi  # conftest replaces it for all tests


def _win(app: str, x: int, y: int, w: int, h: int, stack: int, **more) -> dict:
    return {
        "app_id": app,
        "caption": app,
        "desktop": app,
        "parents": [],
        "pid": 0,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "stack": stack,
        "shown": True,
        "target": True,
        "active": False,
        **more,
    }


KATE = _win("org.kde.kate", 0, 0, 800, 900, 1, active=True)
FIREFOX = _win("firefox", 800, 0, 800, 900, 2)


class _PointerTest(unittest.TestCase):
    windows = [KATE, FIREFOX]

    def setUp(self):
        self.rt = FastCuRuntime()
        self.rt.policy.confirm = False
        self.rt.capture.inject_frame(np.zeros((900, 1600, 3), np.uint8))
        self.rt._sync_screen_size = lambda: None
        ui = self.rt.uinput
        ui._capture_w, ui._capture_h, ui._logical_w, ui._logical_h, ui._screen_w, ui._screen_h = 1600, 900, 1600, 900, 1600, 900
        for name, value in {
            "active_window_kwin": KATE,
            "list_windows_kwin": self.windows,
            "window_table_kwin": (self.windows, 0.0),
            "confirm_pending_elsewhere": False,
        }.items():
            p = patch(f"fast_cu.deps.{name}", return_value=value)
            p.start()
            self.addCleanup(p.stop)


class TestRequiredWindow(_PointerTest):
    def refused(self, x: int, want: str = "kate") -> bool:
        self.rt._call_require_window = want
        try:
            self.rt._gate("click", x=x, y=100)
        except Denied as exc:
            self.assertIn("lies at that position", str(exc))
            return True
        return False

    def test_click_into_another_visible_window_is_refused(self):
        self.assertFalse(self.refused(100))
        self.assertTrue(self.refused(1000))
        self.assertFalse(self.refused(1000, "firefox"))
        self.assertFalse(self.refused(1000, ""))  # require_window: false

    def test_menus_panels_and_dialogs_of_the_window_stay_open(self):
        for win in (
            _win("org.kde.kate", 800, 0, 800, 900, 3, target=False),
            _win("plasmashell", 800, 0, 800, 900, 3, target=False),
            _win("xdg-desktop-portal-kde", 800, 0, 800, 900, 3, parents=[{"app_id": "org.kde.kate", "desktop": ""}]),
        ):
            with patch("fast_cu.deps.window_table_kwin", return_value=([KATE, win], 0.0)):
                self.assertFalse(self.refused(1000), win["app_id"])

    def test_cancel_during_a_call_keeps_the_guard(self):
        self.rt._call_require_window = "kate"
        self.rt.handle_tool("cu_cancel", {})
        self.assertEqual(self.rt._call_require_window, "kate")


class TestScrolledArea(_PointerTest):
    def test_only_the_window_under_the_pointer_is_read(self):
        seen = []

        def servo(_capture, _ui, roi=None, **_kw):
            seen.append(roi)
            return {"ok": True}

        with patch("fast_cu.runtime_click.servo_scroll_to", servo):
            for x in (100, 1000):
                self.rt.uinput.cursor = lambda x=x: (x, 100)
                self.rt.servo_scroll_to(text="Row")
            self.rt.servo_scroll_to(text="Row", roi=[1, 2, 3, 4])
            with patch("fast_cu.deps.window_table_kwin", return_value=([], 0.0)):
                self.rt.servo_scroll_to(text="Row")
        self.assertEqual(seen, [[0, 0, 800, 900], [800, 0, 800, 900], [1, 2, 3, 4], None])


class TestHeldClick(_PointerTest):
    def test_hold_ms_works_with_a_position(self):
        calls = []
        self.rt.uinput.move_to = lambda x, y: calls.append(("move", x, y)) or {"ok": True}
        self.rt.uinput.rel_button = lambda **kw: calls.append(("hold", kw["hold_ms"])) or {"ok": True}
        res, _ = self.rt.click({"x": 100, "y": 50, "hold_ms": 300})
        self.assertTrue(res["ok"])
        self.assertEqual(calls, [("move", 100, 50), ("hold", 300)])
        self.assertFalse(self.rt.click({"text": "Save", "hold_ms": 300})[0]["ok"])


class _States:
    def __getattr__(self, name):
        return name


class _Element:
    """The few AT-SPI calls that snapshot() makes, as an app with one button answers them."""

    def __init__(self, role, name, toolkit=("Qt", "6.8"), box=(72, 32, 100, 30), pid=42, children=(), showing=True, active=False):
        self.role, self.name, self.toolkit, self.box, self.pid, self.children, self.showing, self.active = (
            role,
            name,
            toolkit,
            box,
            pid,
            children,
            showing,
            active,
        )

    def get_role_name(self):
        return self.role

    def get_state_set(self):
        return SimpleNamespace(contains=lambda state: state == "SHOWING" and self.showing or state == "ACTIVE" and self.active)

    def get_name(self):
        return self.name

    def get_toolkit_name(self):
        return self.toolkit[0]

    def get_toolkit_version(self):
        return self.toolkit[1]

    def get_process_id(self):
        return self.pid

    def get_component_iface(self):
        return self

    def get_extents(self, coords):
        return SimpleNamespace(**dict(zip(("x", "y", "width", "height"), self.box if coords == "window" else (0, 0, 9, 9), strict=True)))

    def get_child_count(self):
        return len(self.children)

    def get_child_at_index(self, i):
        return self.children[i]


class TestElementPositions(_PointerTest):
    def bounds(self, toolkit=("Qt", "6.8"), role="button", title="Notes", box=(72, 32, 100, 30), windows=None, showing=True):
        button = _Element(role, "Open", toolkit, box, showing=showing)
        app = _Element("application", "app", toolkit, children=[_Element("frame", title, toolkit, (0, 0, 500, 400), children=[button])])
        coords = SimpleNamespace(
            CoordType=SimpleNamespace(WINDOW="window", SCREEN="screen"),
            StateType=_States(),
            get_desktop=lambda _i: _Element("desktop", "", children=[app]),
        )
        windows = windows or [_win("app", 1417, 91, 500, 400, 1, pid=42, caption="Notes", surface=[1391, 68])]
        with (
            patch.object(self.rt.atspi, "_ensure_atspi", return_value=coords),
            patch("fast_cu.deps.window_table_kwin", return_value=(windows, 0.0)),
        ):
            nodes = self.rt.atspi.snapshot()
        return next(n.bounds for n in nodes if n.name == "Open")

    def test_a_dialog_is_not_left_out_for_the_big_window_behind_it(self):
        rows = [_Element("button", f"Row {i}") for i in range(20)]
        big = _Element("frame", "Library", children=rows)
        dialog = _Element("dialog", "Delete?", children=[_Element("button", "Cancel")], active=True)
        atspi = SimpleNamespace(
            CoordType=SimpleNamespace(WINDOW="window"),
            StateType=_States(),
            get_desktop=lambda _i: _Element("desktop", "", children=[_Element("application", "app", children=[big, dialog])]),
        )
        with patch.object(self.rt.atspi, "_ensure_atspi", return_value=atspi):
            names = [n.name for n in self.rt.atspi.snapshot(max_nodes=10)]
            self.assertEqual(names[:3], ["Delete?", "Cancel", "Library"])
            self.assertEqual([n.name for n in self.rt.atspi.snapshot(visible_only=True)], ["Delete?", "Cancel"])

    def test_position_is_the_window_plus_the_place_in_it(self):
        self.assertEqual(self.bounds(), (1463, 100, 100, 30))
        self.assertEqual(self.bounds(("gtk", "3.24.43")), (1463, 100, 100, 30))
        ui = self.rt.uinput  # the captured monitor starts at 1280 and has 1.5 pixels per logical one
        ui._offset_x, ui._logical_w, ui._logical_h = 1280, 1600 / 1.5, 600
        self.assertEqual(self.bounds(), (274, 150, 150, 45))

    def test_no_position_is_better_than_a_wrong_one(self):
        self.assertIsNone(self.bounds(("GTK", "4.16")))
        self.assertIsNone(self.bounds(("gtk", "3.24.43"), role="menu item"))
        self.assertIsNone(self.bounds(("gtk", "3.24.43"), box=(0, 0, 100, 30)))
        self.assertIsNone(self.bounds(role="menu item", showing=False))  # a closed menu
        two = [_win("app", x, 0, 500, 400, 1, pid=42, caption=c, surface=[x, 0]) for x, c in ((0, "Notes"), (600, "Letters"))]
        self.assertEqual(self.bounds(windows=two, title="Letters"), (672, 32, 100, 30))
        self.assertEqual(self.bounds(windows=two, title="Letters  "), (672, 32, 100, 30))
        self.assertIsNone(self.bounds(windows=two, title="Other"))


class TestVisibleControls(_PointerTest):
    def test_only_what_the_active_window_shows_and_nothing_twice(self):
        def frame(title, *children, **kw):
            return _Element("frame", title, box=(0, 0, 500, 400), children=children, **kw)

        ok = _Element("push button", "OK")
        closed_menu = _Element("menu", "File", showing=False, children=[_Element("push button", "Print")])
        app = _Element(
            "application",
            "Program",
            children=[frame("Notes", _Element("push button", "Send")), frame("Error", ok, ok, closed_menu, active=True)],
        )
        coords = SimpleNamespace(
            CoordType=SimpleNamespace(WINDOW="window", SCREEN="screen"),
            StateType=_States(),
            get_desktop=lambda _i: _Element("desktop", "", children=[app]),
        )
        windows = [_win("org.kde.program", 1417, 91, 500, 400, 1, pid=42, caption="Error", surface=[1391, 68])]
        with (
            patch.object(self.rt.atspi, "_ensure_atspi", return_value=coords),
            patch("fast_cu.deps.window_table_kwin", return_value=(windows, 0.0)),
            patch.object(self.rt, "_active_window", return_value={"app_id": "org.kde.program", "pid": 42}),
        ):
            found = self.rt.visible_controls()
        self.assertEqual([(c.name, c.box) for c in found], [("OK", (1463, 100, 100, 30))])


class TestClickByName(_PointerTest):
    def pressed(self, op: str, text: str, *frames, others=(), app_id="kate") -> list[str]:
        """The elements a click on `text` presses in a program with these windows."""
        app = _Element("application", "Kate", children=frames)
        coords = SimpleNamespace(
            CoordType=SimpleNamespace(WINDOW="window", SCREEN="screen"),
            StateType=_States(),
            get_desktop=lambda _i: _Element("desktop", "", children=[*others, app]),
        )
        window = _win(app_id, 0, 0, 800, 900, 1, pid=42, active=True, surface=[0, 0])
        names: list[str] = []
        with (
            patch.object(self.rt.atspi, "_ensure_atspi", return_value=coords),
            patch.object(self.rt.atspi, "invoke_action", side_effect=lambda node, **_kw: names.append(node.key) or {"ok": True}),
            patch("fast_cu.deps.active_window_kwin", return_value=window),
            patch("fast_cu.deps.window_table_kwin", return_value=([window], 0.0)),
            patch("fast_cu.deps.find_text_in_image", return_value=[]),
        ):
            if op == "click_text":
                self.rt.handle_tool("cu_click_text", {"text": text, "require_window": "kate"})
            else:
                self.rt.handle_tool("cu_batch", {"steps": [{"op": op, "text": text}], "require_window": "kate"})
        return names

    def test_nothing_is_pressed_that_the_user_cannot_see(self):
        def frame(*children, **kw):
            return _Element("frame", "Notes", children=children, **kw)

        closed_menu = _Element("menu", "File", showing=False, children=[_Element("menu item", "Save As...", showing=False)])
        ok = _Element("push button", "OK")
        for op in ("click_text", "smart_click"):
            with self.subTest(op=op):
                self.assertEqual(self.pressed(op, "Save", frame(closed_menu, active=True)), [])
                self.assertEqual(self.pressed(op, "OK", frame(ok), frame(ok, active=True)), ["0.1.0:push button:OK"])
                self.assertEqual(self.pressed(op, "OK", frame(ok), frame(active=True)), [])

    def test_the_program_is_found_by_its_process(self):
        frame = _Element("frame", "Notes", children=[_Element("push button", "OK")], active=True)
        again = _Element("application", "Kate", pid=7, children=[_Element("frame", "Other", children=[_Element("push button", "OK")])])
        for op in ("click_text", "smart_click"):
            with self.subTest(op=op):  # the window says org.kde.kate, accessibility says Kate, and Kate runs twice
                self.assertEqual(self.pressed(op, "OK", frame, others=[again], app_id="org.kde.kate"), ["1.0.0:push button:OK"])

    def test_an_action_that_is_no_click_is_not_taken_for_one(self):
        def node(*names):
            did = []
            actions = SimpleNamespace(
                get_n_actions=lambda: len(names), get_action_name=lambda i: names[i], do_action=lambda i: did.append(names[i]) or True
            )
            return SimpleNamespace(raw_obj=SimpleNamespace(get_action_iface=lambda: actions)), did

        for names, done in ((("SetFocus",), []), (("Increase", "Press"), ["Press"])):
            element, did = node(*names)
            self.assertEqual((self.rt.atspi.invoke_action(element, only_preferred=True)["ok"], did), (bool(done), done))


class TestSharedControlsSetting(_PointerTest):
    def test_programs_are_asked_to_share_only_if_the_user_wants_it(self):
        with (
            patch.object(self.rt, "_active_window", return_value={}),
            patch("fast_cu.runtime_base.share_controls", side_effect=OSError) as share,
        ):
            for wanted, calls in ((False, 0), (True, 1), (True, 1)):
                with patch("fast_cu.runtime_base.settings.load", return_value=settings.Settings(controls=wanted)):
                    self.assertEqual(self.rt.visible_controls(), [])
                self.assertEqual(share.call_count, calls)

    def test_the_choice_is_saved_and_missing_in_old_files(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", FAST_CU_SETTINGS=f"{folder}/settings.json"):
            settings.save(settings.Settings(controls=True))
            self.assertTrue(settings.load().controls)
            old = {"apps": {}, "quiet_s": 3.0}
            key = settings._key_path().read_bytes()
            settings.path().write_text(json.dumps({**old, "signature": settings._sign(old, key)}))
            self.assertEqual((settings.load().controls, settings.load().error), (False, ""))


class TestCopiedImage(_PointerTest):
    def test_typing_by_paste_puts_a_copied_image_back(self):
        clipboard = {"image/png": b"picture"}

        def run(cmd, input=None, **_kw):
            if cmd[0] == "wl-copy":
                clipboard.clear()
                clipboard[cmd[2]] = input
            return SimpleNamespace(stdout="\n".join(clipboard) if "--list-types" in cmd else clipboard.get(cmd[-1]), returncode=0)

        def set_text(text):
            clipboard.clear()
            clipboard["text/plain"] = text
            return {"ok": True}

        self.rt.uinput.press_combo = lambda *_a, **_kw: {"ok": True}
        with (
            patch("fast_cu.hybrid.shutil.which", side_effect=lambda c: f"/usr/bin/{c}"),
            patch("fast_cu.hybrid.subprocess.run", side_effect=run),
            patch("fast_cu.deps.clipboard_set", side_effect=set_text),
        ):
            self.rt.type_text({"text": "hello", "method": "clipboard"})
            self.assertEqual(clipboard, {"image/png": b"picture"})
            steps = [{"op": "type", "text": t, "method": "clipboard"} for t in ("one", "two")]
            with patch("fast_cu.deps.focus_window_kwin", return_value={"ok": True}):
                res, _ = self.rt.handle_tool("cu_batch", {"steps": steps, "require_window": "kate", "wait_settled": False})
            self.assertTrue(res["ok"], res)
            self.assertEqual(clipboard, {"image/png": b"picture"})


class TestSameSizeMonitors(unittest.TestCase):
    def test_the_captured_position_decides(self):
        outputs = [{"connected": True, "enabled": True, "size": {"width": 1280, "height": 800}, "pos": {"x": x, "y": 0}} for x in (1280, 0)]
        answer = SimpleNamespace(returncode=0, stdout=json.dumps({"outputs": outputs}))
        ui = FastCuRuntime().uinput
        with (
            patch("fast_cu.input_ctrl.shutil.which", return_value="/usr/bin/kscreen-doctor"),
            patch("fast_cu.input_ctrl.subprocess.run", return_value=answer),
        ):
            for x in (0, 1280):
                self.assertTrue(ui.detect_kde_layout(1280, 800, (x, 0)))
                self.assertEqual(ui._offset_x, x)
            self.assertNotIn("warning", ui.status())
            ui.detect_kde_layout(1280, 800)
            self.assertIn("warning", ui.status())


class TestRegions(unittest.TestCase):
    def test_region_beyond_the_edge_is_cut_not_moved(self):
        self.assertEqual(roi_edges(100, 80, [-30, 10, 50, 20]), (0, 10, 20, 30))
        self.assertEqual(roi_edges(100, 80, [90, 70, 50, 50]), (90, 70, 100, 80))
        self.assertEqual(roi_edges(100, 80, [500, 500, 5, 5]), (99, 79, 100, 80))
        frame = PipeWireFrameCache().inject_frame(np.zeros((80, 100, 3), np.uint8))
        for crop in (frame.crop_rgb([-30, 10, 50, 20]), frame.native_crop([-30, 10, 50, 20])):
            self.assertEqual(crop.shape[:2], (20, 20))


class TestFocus(unittest.TestCase):
    def test_a_window_that_stays_in_the_back_is_not_reported_as_focused(self):
        with (
            patch.object(kwin_bridge, "_ensure_focus_watcher", return_value=False),
            patch.object(kwin_bridge, "_run_kwin_js", return_value="1"),
            patch.object(kwin_bridge, "list_windows_kwin", return_value=[KATE, FIREFOX]),
        ):
            res = focus_window_kwin("firefox")
            self.assertFalse(res["ok"])
            self.assertIn("stays active", res["error"])
            self.assertTrue(focus_window_kwin("kate")["ok"])
            self.assertIn("no window", focus_window_kwin("gimp")["error"])


class TestAccessibilityBus(unittest.TestCase):
    """libatspi ends the process if its first connection fails, so it must not be called before the bus answered."""

    def setUp(self):
        patcher = patch.object(AtSpiCache, "_ensure_atspi", _ensure_atspi)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _snapshot(self, connect) -> tuple[AtSpiCache, list]:
        inits: list = []
        atspi = SimpleNamespace(init=lambda: inits.append(os.environ["AT_SPI_BUS_ADDRESS"]), get_desktop=lambda _i: None)
        gio = SimpleNamespace(
            BusType=SimpleNamespace(SESSION=2),
            DBusCallFlags=SimpleNamespace(NONE=0),
            DBusConnectionFlags=SimpleNamespace(AUTHENTICATION_CLIENT=1, MESSAGE_BUS_CONNECTION=8),
            DBusConnection=SimpleNamespace(new_for_address_sync=connect),
            bus_get_sync=lambda *_a: SimpleNamespace(call_sync=lambda *_b: SimpleNamespace(unpack=lambda: ("unix:path=/x",))),
        )
        gi = types.ModuleType("gi")
        gi.require_version = lambda *_a: None
        repository = types.ModuleType("gi.repository")
        repository.Atspi, repository.Gio = atspi, gio
        cache = AtSpiCache()
        with patch.dict(sys.modules, {"gi": gi, "gi.repository": repository}), patch.dict(os.environ):
            os.environ.pop("AT_SPI_BUS_ADDRESS", None)
            self.assertEqual(cache.snapshot(), [])
            self.assertNotIn("AT_SPI_BUS_ADDRESS", os.environ)  # programs started later ask for themselves
        return cache, inits

    def test_an_unreachable_bus_is_not_given_to_the_library(self):
        def refuse(*_args):
            raise OSError("Could not connect: Connection refused")

        cache, inits = self._snapshot(refuse)
        self.assertEqual(inits, [])
        self.assertFalse(cache.available)
        self.assertIn("refused", cache.error)

    def test_the_library_gets_the_address_that_answered(self):
        cache, inits = self._snapshot(lambda *_a: SimpleNamespace(close_sync=lambda _c: None))
        self.assertEqual(inits, ["unix:path=/x"])
        self.assertTrue(cache.available)


class TestServe(unittest.TestCase):
    def test_malformed_params_do_not_end_the_server(self):
        requests = [{"id": 1, "method": "ping", "params": [1]}, {"id": 2, "method": "ping"}]
        out = io.StringIO()
        serve(FastCuRuntime(), [json.dumps({"jsonrpc": "2.0", **r}) for r in requests], out)
        first, second = (json.loads(line) for line in out.getvalue().splitlines())
        self.assertEqual((first["id"], first["error"]["code"]), (1, -32602))
        self.assertEqual((second["id"], second["result"]), (2, {}))


class TestModelServer(unittest.TestCase):
    def test_the_last_user_stops_it_and_only_its_own(self):
        from fast_cu import model_server

        with tempfile.TemporaryDirectory() as folder:
            launcher = Path(folder) / "launcher"
            launcher.write_text("#!/bin/sh\nexec sleep 60\n")
            launcher.chmod(0o700)
            env = {
                "XDG_RUNTIME_DIR": folder,
                "FAST_CU_VLM_BACKEND": "llama",
                "FAST_CU_NO_AUTO_LLAMA": "0",
                "FAST_CU_VLM_URL": "http://127.0.0.1:1/v1",
            }
            with patch.dict(os.environ, env), patch.object(model_server, "_LAUNCHER", launcher):
                first, second, third = (model_server.ModelServer() for _ in range(3))
                self.addCleanup(first.stop)
                self.addCleanup(second.stop)
                first.start()
                second.start()
                pid = second._running()
                self.assertEqual((pid, second._child), (first._child.pid, None))
                first.stop()
                self.assertEqual(second._running(), pid)
                second.stop()
                first._child.wait(timeout=5)
                with patch.object(model_server, "_listening", return_value=True):  # somebody else's
                    third.start()
                self.assertIsNone(third._child)
                with patch("os.kill") as kill:
                    third.stop()
                kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
