"""Saving what was just done and replaying it, against a small program that is drawn as a picture and reacts to input."""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from evdev import ecodes
from PIL import Image, ImageDraw, ImageFont

from fast_cu import grounding, look
from fast_cu.recorder import (
    CHANGED,
    Entry,
    _is_shown,
    _portable,
    _short_runs,
    _typed_places,
    _without_secrets,
    changed_pixels,
    pack,
    unpack,
)
from fast_cu.runtime import FastCuRuntime
from fast_cu.settings import NEVER
from fast_cu.skills import SkillStore

_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_W, _H = 1200, 800
_PASSWORD = "Tr0ub4dor&3"


class _Form:
    """A window with a form. It answers after `delay` seconds, like a real program, and takes input the way EisPointer does."""

    def __init__(self, rt: FastCuRuntime, app: str = "kforms") -> None:
        self.rt, self.app, self.x, self.y = rt, app, 200, 100
        self.delay = 0.06
        self.top, self.pitch, self.extra = 80, 90, []  # where the first field is, from row to row, fields added at the top
        self.buttons = ["Save", "Discard"]
        self.log: list[str] = []
        self.active = True
        self.pointer = (20, 20)
        self.reset()

    def reset(self) -> None:
        self.page, self.focus = "form", ""
        self.values = {**dict.fromkeys(self.extra, ""), "Name": "", "Password": "", "City": ""}
        self.draw()

    @property
    def window(self) -> dict:
        return {
            "app_id": self.app if self.active else "chat",
            "caption": "Form",
            "x": self.x,
            "y": self.y,
            "w": 700,
            "h": 500,
            "active": True,
        }

    def _place(self, n: int) -> tuple[int, int]:
        return self.x + 300, self.y + self.top + self.pitch * n

    def _button(self, n: int) -> tuple[int, int]:
        return self.x + 120 + 220 * n, self.y + 430

    def draw(self) -> None:
        picture = Image.new("RGB", (_W, _H), (60, 70, 90))
        d, font = ImageDraw.Draw(picture), ImageFont.truetype(_FONT, 18)
        d.rectangle((self.x, self.y, self.x + 700, self.y + 500), fill=(245, 245, 245))
        if self.page == "form":
            for n, (name, value) in enumerate(self.values.items()):
                x, y = self._place(n)
                d.text((self.x + 60, y - 10), name, fill=(20, 20, 20), font=font)
                d.rectangle(
                    (x - 100, y - 16, x + 300, y + 16),
                    fill=(255, 255, 255),
                    outline=(30, 110, 220) if self.focus == name else (150, 150, 150),
                    width=2,
                )
                shown = "•" * len(value) if name == "Password" else value
                d.text((x - 92, y - 11), shown, fill=(20, 20, 20), font=font)
                if self.focus == name:
                    end = x - 91 + round(d.textlength(shown, font=font))
                    d.line((end, y - 9, end, y + 9), fill=(20, 20, 20))
            for n, name in enumerate(self.buttons):
                x, y = self._button(n)
                d.rectangle((x - 70, y - 18, x + 70, y + 18), fill=(225, 228, 232), outline=(120, 120, 120))
                d.text((x, y), name, fill=(20, 20, 20), font=font, anchor="mm")
        else:
            d.text((self.x + 60, self.y + 60), self.page, fill=(20, 20, 20), font=font)
        px, py = self.pointer
        d.polygon([(px, py), (px, py + 18), (px + 12, py + 12)], fill=(0, 0, 0), outline=(255, 255, 255))
        self.rt.capture.inject_frame(np.asarray(picture).copy())

    def _later(self) -> None:
        threading.Timer(self.delay, self.draw).start()

    # as EisPointer
    def ready(self) -> bool:
        return True

    kbd_ready = ready

    def move_and_click(self, x, y, button="left", count=1, **_kw) -> bool:
        self.pointer = int(x), int(y)
        self.log.append(f"click {int(x) - self.x},{int(y) - self.y}")
        if self.page == "form":
            for n, name in enumerate(self.values):
                px, py = self._place(n)
                if px - 100 <= x <= px + 300 and abs(y - py) <= 16:
                    self.focus = name
            for n, name in enumerate(self.buttons):
                px, py = self._button(n)
                if abs(x - px) <= 70 and abs(y - py) <= 18:
                    self.log.append(name)
                    self.page = f"Stored {self.values['Name']} in {self.values['City']}" if name == "Save" else f"{name} done"
        self._later()
        return True

    def type_text(self, text: str) -> bool:
        if self.focus:
            self.values[self.focus] += text
        self._later()
        return True

    def key(self, code: int, down: bool) -> bool:
        if down and code == ecodes.KEY_TAB:
            names = list(self.values)
            self.focus = names[(names.index(self.focus) + 1) % len(names)] if self.focus else names[0]
        elif down and self.focus and code == ecodes.KEY_BACKSPACE:
            self.values[self.focus] = ""
        self._later()
        return True

    def move_abs(self, x, y) -> bool:
        self.pointer = int(x), int(y)
        self._later()
        return True

    def spot(self, name: str) -> dict:
        x, y = self._place(list(self.values).index(name)) if name in self.values else self._button(self.buttons.index(name))
        return {"x": x, "y": y}


@unittest.skipUnless(grounding.tesseract_available() and Path(_FONT).exists(), "needs tesseract and DejaVu Sans")
class _ReplayTest(unittest.TestCase):
    def setUp(self):
        self.rt = FastCuRuntime()
        self.rt.skills = SkillStore(Path(tempfile.mkdtemp()) / "skills")
        self.rt.policy.confirm = False
        self.app = _Form(self.rt)
        self.rt.uinput.set_monitor_mapping(_W, _H, capture_w=_W, capture_h=_H)
        self.rt._sync_screen_size = lambda: None
        self.rt.uinput._eis = self.rt.eis = self.app
        self.rt.uinput._ensure_open = lambda: False
        for target, new in (
            ("fast_cu.deps.active_window_kwin", lambda *a, **k: self.app.window),
            ("fast_cu.deps.list_windows_kwin", lambda *a, **k: [self.app.window]),
            ("fast_cu.deps.clipboard_save", lambda *a, **k: None),
            ("fast_cu.runtime_replay._REACT_S", 2.0),
            ("fast_cu.runtime_replay._CHECK_S", 1.0),
        ):
            p = patch(target, new)
            p.start()
            self.addCleanup(p.stop)

    def batch(self, *steps, ok=True):
        res, _ = self.rt.handle_tool("cu_batch", {"steps": list(steps), "require_window": "kforms", "wait_settled": False})
        self.assertEqual(res["ok"], ok, res)
        time.sleep(0.1)  # the agent thinks
        return res

    def tool(self, name, ok=True, **args):
        res, _ = self.rt.handle_tool(f"cu_skill_{name}", {"name": "form", **args})
        self.assertEqual(res["ok"], ok, res)
        return res

    def fill_form(self):
        """As an agent that sees pictures would do it: positions, no texts."""
        self.batch({"op": "click", **self.app.spot("Name")})
        self.batch({"op": "type", "text": "Martha Jones"})
        self.batch({"op": "key", "combo": "tab"})
        self.batch({"op": "type", "text": _PASSWORD})
        self.batch({"op": "click", **self.app.spot("City")})
        self.batch({"op": "type", "text": "Berlin"})
        self.batch({"op": "click", **self.app.spot("Save")})
        self.assertEqual(self.app.page, "Stored Martha Jones in Berlin")

    def file(self) -> str:
        return next(self.rt.skills._dir.glob("*.json")).read_text()


class TestSaveAndReplay(_ReplayTest):
    def test_password_is_never_written_and_the_task_repeats_in_a_moved_window(self):
        self.fill_form()
        saved = self.tool("save", params={"city": "Berlin"}, check={"text": "Stored"})
        self.assertEqual(set(saved["params"]), {"city", "text_1"})
        self.assertNotIn(_PASSWORD, self.file() + json.dumps(saved))
        self.assertIn("Martha Jones", self.file())  # it stood on the screen
        self.assertEqual(next(self.rt.skills._dir.glob("*.json")).stat().st_mode & 0o777, 0o600)

        self.app.x, self.app.y = 420, 220
        self.app.reset()
        self.app.log.clear()
        self.assertIn("text_1", self.tool("run", ok=False, params={"city": "Paris"})["params"])
        self.assertEqual(self.app.log, [])
        res = self.tool("run", params={"city": "Paris", "text_1": "{city}"})
        self.assertTrue(res["checked"])
        self.assertEqual(self.app.page, "Stored Martha Jones in Paris")
        self.assertEqual(self.app.values["Password"], "{city}")  # a value is typed as it is

    def test_waits_for_a_slow_program_and_finds_a_button_that_moved(self):
        self.fill_form()
        self.tool("save", params={"pw": _PASSWORD})
        self.app.delay = 0.5
        self.app.buttons = ["Discard", "Save"]
        self.app.reset()
        self.tool("run", params={"pw": "x"})
        self.assertEqual(self.app.log[-1], "Save")

    def test_stops_before_a_button_that_says_something_else_then_continues_and_saves_the_repair(self):
        self.fill_form()
        self.tool("save", params={"pw": _PASSWORD})
        self.app.buttons = ["Send", "Discard"]
        self.app.reset()
        self.app.log.clear()
        res = self.tool("run", ok=False, params={"pw": "x"})
        self.assertEqual((res["failed_step"], res["still_to_do"]), (6, []))
        self.assertIn("nothing was sent for it", res["error"])
        self.assertNotIn("Send", self.app.log)
        self.batch({"op": "click", **self.app.spot("Send")})
        saved = self.tool("save")
        self.assertEqual(len(saved["steps"]), 7)
        self.assertEqual(set(saved["params"]), {"pw"})
        self.app.reset()
        self.tool("run", params={"pw": "x"})
        self.assertEqual(self.app.log[-1], "Send")

    def test_continues_from_a_step(self):
        self.fill_form()
        self.tool("save", params={"pw": _PASSWORD})
        self.app.reset()
        self.app.values.update(Name="Martha Jones", Password="x", City="Rome")
        self.app.draw()
        self.tool("run", from_step=6)
        self.assertEqual(self.app.page, "Stored Martha Jones in Rome")
        self.tool("run", ok=False, from_step=7)

    def test_wrong_check_saves_nothing_and_a_missing_result_is_reported(self):
        self.fill_form()
        self.assertIn("does not hold", self.tool("save", ok=False, check={"text": "Something else"})["error"])
        self.assertEqual(self.rt.skills.list_skills(), [])
        self.tool("save", params={"city": "Berlin", "pw": _PASSWORD}, check={"text": "Jones in Berlin"})
        self.app.reset()
        self.app.reset()
        self.tool("run", params={"city": "Hamburg", "pw": "x"})  # the check asks for the new city
        self.app.reset()
        self.app.buttons = ["Save", "Save"]
        with patch.object(self.app, "move_and_click", return_value=True):
            res = self.tool("run", ok=False, params={"city": "Hamburg", "pw": "x"})
        self.assertIn("nothing changed", res["error"])

    def test_reports_a_missing_result(self):
        self.fill_form()
        self.tool("save", params={"pw": _PASSWORD}, check={"text": "Jones in Berlin"})
        self.app.reset()
        self.app.values["City"] = "Frankfurt and "
        self.app.draw()
        self.assertIn("result is not there", self.tool("run", ok=False, params={"pw": "x"})["error"])

    def test_steps_can_be_left_out_before_and_after_saving(self):
        self.batch({"op": "click", **self.app.spot("City")})
        self.fill_form()
        first = self.tool("save", params={"pw": _PASSWORD})
        self.assertEqual(len(first["steps"]), 8)
        self.assertEqual(len(self.tool("save", drop=[0])["steps"]), 7)
        self.assertEqual(self.tool("save", params={"city": "Berlin"})["params"].keys(), {"pw", "city"})
        self.app.reset()
        self.tool("run", params={"pw": "x", "city": "Oslo"})
        self.assertEqual(self.app.page, "Stored Martha Jones in Oslo")


class TestTheRightField(_ReplayTest):
    """Empty fields look the same; what stands next to them tells which one it is."""

    def record(self) -> None:
        self.app.top, self.app.pitch = 130, 42  # rows as close as in a real form
        self.app.reset()
        self.fill_form()
        self.tool("save", params={"pw": _PASSWORD, "city": "Berlin"})
        self.app.log.clear()

    def test_rows_that_moved_by_exactly_one_or_more(self):
        self.record()
        for top in (130 - 42, 130 + 42, 130 - 84, 130 + 63):
            with self.subTest(top=top):
                self.app.top = top
                self.app.reset()
                self.tool("run", params={"pw": "geheim", "city": "Oslo"})
                self.assertEqual(self.app.values, {"Name": "Martha Jones", "Password": "geheim", "City": "Oslo"})
                self.assertEqual(self.app.page, "Stored Martha Jones in Oslo")

    def test_a_field_that_was_put_in_between_does_not_get_the_password(self):
        self.record()
        self.app.reset()
        self.app.values = {"Name": "", "Birthday": "", "Password": "", "City": ""}
        self.app.draw()
        res = self.tool("run", ok=False, params={"pw": "geheim", "city": "Oslo"})
        self.assertIn("could land in another field", res["error"])
        self.assertNotIn("geheim", self.app.values.values())

    def test_the_pointer_does_not_hide_a_button_one_row_further_down(self):
        self.record()
        draw_button = self.app._button
        self.app._button = lambda n: (draw_button(n)[0], draw_button(n)[1] + 42)
        self.app.reset()
        self.tool("run", params={"pw": "geheim", "city": "Oslo"})
        self.assertEqual(self.app.page, "Stored Martha Jones in Oslo")

    def test_a_scroll_bar_that_fades_out_is_not_where_the_text_went(self):
        before = np.full((400, 600, 3), 245, np.uint8)
        after = before.copy()
        after[100:112, 200:300] = 20
        text = _typed_places(before, after)
        self.assertEqual(len(text), 1)
        after[60:320, 580:597] = 200
        self.assertEqual(_typed_places(before, after), text)
        after[60:320, 300:500] = 200  # something opened
        self.assertEqual(_typed_places(before, after), [])

    def test_the_frame_of_a_selected_field_is_a_reaction_the_pointer_is_not(self):
        rect = {"x": 40, "y": 30, "w": 1500, "h": 1000}
        before = np.full((1100, 1600, 3), 245, np.uint8)
        moved = before.copy()
        moved[300:318, 400:412] = 0
        tips = ((900, 700), (400, 300))
        self.assertLess(changed_pixels(before, moved, rect, tips), CHANGED // 2)
        moved[309:327, 330] = 0  # the text cursor blinks
        self.assertLess(changed_pixels(before, moved, rect, tips), CHANGED // 2)
        moved[200:460, 1510:1527] = 200  # a scroll bar fades in
        self.assertLess(changed_pixels(before, moved, rect, tips), CHANGED // 2)
        moved[301, 321:620] = moved[333, 321:620] = (30, 110, 220)
        self.assertGreater(changed_pixels(before, moved, rect, tips), CHANGED)

    def test_a_short_result_is_enough(self):
        self.app.buttons = ["Save", "Discard"]
        self.batch({"op": "click", **self.app.spot("Save")})  # the whole form goes
        self.tool("save")
        self.app.reset()
        draw = self.app.draw

        def small() -> None:  # this time only a line of text comes
            done, self.app.page = self.app.page, "form"
            draw()
            self.app.page = done
            if done != "form":
                image = Image.fromarray(self.rt.capture.get_latest().image)
                ImageDraw.Draw(image).text(
                    (self.app.x + 350, self.app.y + 460), "Stored: Ulm", fill=(20, 20, 20), font=ImageFont.truetype(_FONT, 18)
                )
                self.rt.capture.inject_frame(np.asarray(image).copy())

        self.app.draw = small
        self.tool("run")

    def test_a_dead_button_that_lights_up_under_the_pointer_is_no_success(self):
        self.record()
        self.app.reset()
        draw = self.app.draw

        def lit() -> None:
            draw()
            (x, y), (px, py) = self.app._button(0), self.app.pointer
            image = self.rt.capture.get_latest().image.copy()
            if abs(px - x) <= 70 and abs(py - y) <= 18:
                image[y - 18 : y + 18, x - 70 : x + 70] = np.clip(image[y - 18 : y + 18, x - 70 : x + 70].astype(int) - 25, 0, 255)
                if self.app.log[-1:] == ["dead"] and time.monotonic() - pressed[-1] < 0.1:
                    image[y - 18 : y + 18, x - 70 : x + 70] //= 2
                    threading.Timer(0.12, lit).start()
            self.rt.capture.inject_frame(image)

        pressed: list[float] = []
        self.app.draw = lit
        real = self.app.move_and_click

        def click(x, y, *a, **kw) -> bool:
            if y > self.app.y + 400:
                self.app.log.append("dead")
                pressed.append(time.monotonic())
                self.app.pointer = int(x), int(y)
                self.app._later()
                return True
            return real(x, y, *a, **kw)

        with patch.object(self.app, "move_and_click", click):
            res = self.tool("run", ok=False, params={"pw": "geheim", "city": "Oslo"})
        self.assertIn("dead", self.app.log)
        self.assertIn("changed on the screen", res["error"])

    def test_a_password_that_went_to_an_unknown_place_is_not_typed(self):
        with patch("fast_cu.recorder._typed_places", return_value=[]):
            self.fill_form()
            saved = self.tool("save", params={"pw": _PASSWORD})
        self.assertEqual([w["step"] for w in saved["warnings"]], [3, 6])
        self.app.reset()
        res = self.tool("run", ok=False, params={"pw": "geheim"})
        self.assertEqual(res["failed_step"], 3)
        self.assertEqual(self.app.values["Password"], "")

    def test_a_missing_label_sends_nothing(self):
        self.record()
        self.app.reset()
        self.app.values = {"Street": "", "Password": "", "City": ""}
        self.app.draw()
        self.app.log.clear()
        res = self.tool("run", ok=False, params={"pw": "geheim", "city": "Oslo"})
        self.assertEqual((res["failed_step"], self.app.log), (0, []))
        self.assertIn("'Name'", res["error"])


class _List(_Form):
    """Rows with a checkbox, a text and the same button in each."""

    rows = ["Invoice 17", "Invoice 18", "Invoice 21"]
    blur = False

    ticked = ""

    def draw(self) -> None:
        picture = Image.new("RGB", (_W, _H), (245, 245, 245))
        d, font = ImageDraw.Draw(picture), ImageFont.truetype(_FONT, 15)
        for n, name in enumerate(self.rows):
            y = self.y + 60 + 40 * n
            d.rectangle((self.x + 40, y - 8, self.x + 56, y + 8), fill=(255, 255, 255), outline=(110, 110, 110))
            if name == self.ticked:
                d.line([(self.x + 43, y), (self.x + 47, y + 5), (self.x + 53, y - 5)], fill=(20, 20, 20), width=2)
            d.text((self.x + 70, y), name, fill=(20, 20, 20), font=font, anchor="lm")
            d.rounded_rectangle((self.x + 400, y - 13, self.x + 480, y + 13), 4, fill=(225, 228, 232), outline=(120, 120, 120))
            d.text((self.x + 440, y), "Edit", fill=(20, 20, 20), font=font, anchor="mm")
        if self.blur:  # as on a monitor with another scaling
            picture = picture.resize((_W * 5 // 4, _H * 5 // 4), Image.BICUBIC).resize((_W, _H), Image.BILINEAR)
        self.rt.capture.inject_frame(np.asarray(picture).copy())

    def move_and_click(self, x, y, button="left", count=1, **_kw) -> bool:
        n = round((y - self.y - 60) / 40)
        self.log.append(f"{'Edit' if x > self.x + 300 else 'box'} {self.rows[n] if 0 <= n < len(self.rows) else None}")
        return True


class TestManyThatLookTheSame(_ReplayTest):
    def setUp(self):
        super().setUp()
        self.app = self.rt.uinput._eis = self.rt.eis = _List(self.rt)

    def test_the_row_of_another_value(self):
        self.click(440, 1, params={"nr": "Invoice 18"})
        self.assertEqual(self.replay(["Invoice 17", "Invoice 18", "Invoice 21"], params={"nr": "Invoice 21"}), ["Edit Invoice 21"])

    def click(self, x: int, row: int, **save) -> None:
        self.batch({"op": "click", "x": self.app.x + x, "y": self.app.y + 60 + 40 * row})
        self.tool("save", **save)
        self.app.log.clear()

    def test_the_button_of_the_same_row(self):
        self.click(440, 1)
        self.assertEqual(self.replay(["Invoice 16", "Invoice 17", "Invoice 18", "Invoice 21"]), ["Edit Invoice 18"])
        self.assertEqual(self.replay(["Invoice 18", "Invoice 21"]), ["Edit Invoice 18"])
        self.assertEqual(self.replay(["Invoice 17", "Invoice 19", "Invoice 21"], ok=False), [])

    def test_the_checkbox_of_the_same_row_also_when_drawn_differently(self):
        self.click(48, 1)
        self.assertEqual(self.replay(["Invoice 17", "Invoice 18", "Invoice 21"]), ["box Invoice 18"])
        self.assertEqual(self.replay(["Invoice 16", "Invoice 17", "Invoice 18"]), ["box Invoice 18"])
        self.app.blur = True
        self.assertEqual(self.replay(["Invoice 17", "Invoice 18", "Invoice 21"]), ["box Invoice 18"])
        self.assertEqual(self.replay(["Invoice 17", "Invoice 19", "Invoice 21"], ok=False), [])
        for self.app.blur in (True, False):  # ticked already: a click would take it away
            self.app.ticked = "Invoice 18"
            self.assertEqual(self.replay(["Invoice 17", "Invoice 18", "Invoice 21"], ok=False), [])

    def replay(self, rows: list[str], ok: bool = True, **run) -> list[str]:
        self.app.rows = rows
        self.app.log.clear()
        self.app.draw()
        self.tool("run", ok=ok, **run)
        return self.app.log


class TestLimitsStillApply(_ReplayTest):
    def test_the_user_is_asked_again_and_no_ends_the_replay(self):
        self.app.buttons = ["Delete", "Discard"]
        self.rt.policy.confirm = True
        asked = []
        with patch("fast_cu.deps.ask_user", side_effect=lambda text, _t: asked.append(text) or True):
            self.batch({"op": "click", **self.app.spot("Name")}, {"op": "type", "text": "Martha Jones"})
            self.batch({"op": "click", **self.app.spot("Delete")})
        self.assertEqual(len(asked), 1)
        self.tool("save")
        self.app.reset()
        self.app.log.clear()
        with patch("fast_cu.deps.ask_user", side_effect=lambda text, _t: bool(asked.append(text))):
            res = self.tool("run", ok=False)
        self.assertEqual(len(asked), 2)
        self.assertTrue(res["denied"])
        self.assertNotIn("Delete", self.app.log)

    def test_the_user_is_asked_also_when_the_pointer_already_covers_the_text(self):
        self.app.buttons = ["Delete", "Discard"]
        self.app.draw()
        self.rt.policy.confirm = True
        asked = []
        with patch("fast_cu.deps.ask_user", side_effect=lambda text, _t: bool(asked.append(text))):
            self.batch({"op": "move", **self.app.spot("Delete")})
            time.sleep(0.2)
            self.batch({"op": "click", **self.app.spot("Delete")}, ok=False)
            self.assertEqual(len(asked), 1)
            self.app.buttons = ["Close", "Discard"]  # what stood there before does not matter any more
            self.app.draw()
            self.batch({"op": "click", **self.app.spot("Close")})
        self.assertEqual(len(asked), 1)

    def test_the_user_is_asked_when_nobody_saw_the_text_without_the_pointer(self):
        self.app.buttons = ["Delete", "Discard"]
        self.rt.policy.confirm = True
        x, y = self.app.spot("Delete").values()
        asked = []
        with (
            patch("fast_cu.deps.ask_user", side_effect=lambda text, _t: bool(asked.append(text))),
            patch.object(self.rt, "pointer_at", lambda: self.app.pointer),
        ):
            for n, dx in enumerate((0, -14, 9), 1):
                self.app.pointer, self.rt._under_pointer = (x + dx, y), None  # as if the user had put it there
                self.app.draw()
                self.batch({"op": "click", "x": x + dx, "y": y}, ok=False)
                self.assertEqual(len(asked), n)
                self.assertEqual(self.app.pointer, (x + dx, y))
        self.assertNotIn("Delete", self.app.log)

    def test_after_a_yes_nothing_is_clicked_if_the_menu_closed(self):
        self.app.buttons = ["Delete", "Discard"]
        self.app.draw()
        self.rt.policy.confirm = True

        def ask(_text, _t) -> bool:
            self.app.buttons = []
            self.app.draw()
            return True

        spot = self.app.spot("Delete")
        with patch("fast_cu.deps.ask_user", side_effect=ask):
            res = self.batch({"op": "click", **spot}, ok=False)
        self.assertIn("looks different now", json.dumps(res))
        self.assertEqual(self.app.log, [])

    def test_an_app_that_was_forbidden_meanwhile_stays_untouched(self):
        self.fill_form()
        self.tool("save", params={"pw": _PASSWORD})
        self.app.reset()
        self.app.log.clear()
        with patch("fast_cu.policy.settings.load", return_value=type("S", (), {"apps": {"kforms": NEVER}, "error": ""})()):
            res = self.tool("run", ok=False, params={"pw": "x"})
        self.assertTrue(res["denied"])
        self.assertEqual(self.app.log, [])

    def test_needs_the_window_it_was_recorded_in(self):
        self.fill_form()
        self.tool("save", params={"pw": _PASSWORD})
        self.assertIn("also uses kforms", self.tool("run", ok=False, params={"pw": "x"}, require_window="firefox")["error"])
        self.app.reset()
        self.app.log.clear()
        self.app.active = False
        self.assertTrue(self.tool("run", ok=False, params={"pw": "x"})["window_mismatch"])
        self.assertEqual(self.app.log, [])

    def test_a_note_from_the_user_ends_the_wait(self):
        self.fill_form()
        self.tool("save", params={"pw": _PASSWORD})
        self.app.page = "Loading"
        self.app.draw()
        self.rt._busy = True
        self.rt.epoch.advance("test")
        threading.Timer(0.3, lambda: self.rt.epoch.cancel("the user wrote")).start()
        started = time.monotonic()
        with patch("fast_cu.runtime_replay._REACT_S", 10.0):
            self.assertIn("stopped", self.tool("run", ok=False, params={"pw": "x"})["error"])
        self.assertLess(time.monotonic() - started, 4.0)

    def test_cu_start_does_not_click_without_being_told(self):
        self.fill_form()
        self.tool("save", params={"pw": _PASSWORD}, triggers=["fill the form"])
        self.app.reset()
        self.app.log.clear()
        res, _ = self.rt.handle_tool("cu_start", {"input": "please fill the form", "require_window": "kforms"})
        self.assertEqual(res["stage0"]["kind"], "skill_blocked")
        self.assertEqual(self.app.log, [])


class TestWhatIsRemembered(_ReplayTest):
    def test_looking_and_reactions_of_watchers_are_not_steps(self):
        self.batch({"op": "read_text"}, {"op": "sleep_ms", "ms": 1})
        with self.rt.recorder:
            self.batch({"op": "key", "combo": "tab"})
        self.assertIn("nothing was recorded", self.tool("save", ok=False)["error"])

    def test_single_tools_and_steps_inside_steps(self):
        self.rt.handle_tool("cu_click", {**self.app.spot("Name"), "require_window": "kforms", "wait_settled": False})
        time.sleep(0.1)
        inner = {"op": "click", **self.app.spot("Discard")}
        self.batch({"op": "if_text", "text": "City", "then": [inner]})
        self.assertEqual([e.step["op"] for e in self.rt.recorder.entries], ["click", "if_text"])
        self.tool("save")
        self.app.x += 150
        self.app.reset()
        self.tool("run")
        self.assertEqual(self.app.page, "Discard done")

    def test_a_step_that_cannot_be_repeated_is_named_and_can_be_left_out(self):
        self.batch({"op": "key", "combo": "tab"})
        self.batch({"op": "key", "combo": "tab"})
        self.rt._anchors["there"] = tuple(self.app.spot("Name").values())
        self.batch({"op": "if_text", "text": "City", "then": [{"op": "click", "anchor": "there"}]})
        res = self.tool("save", ok=False, drop=[0])
        self.assertEqual([p["step"] for p in res["problems"]], [2])
        self.assertEqual(len(self.tool("save", drop=[0, 2])["steps"]), 1)

    def test_a_new_request_or_a_long_break_starts_over(self):
        self.batch({"op": "key", "combo": "tab"})
        self.rt.handle_tool("cu_start", {"input": "next", "run_skill": False})
        self.assertEqual(self.rt.recorder.entries, [])
        self.batch({"op": "key", "combo": "tab"})
        self.rt.recorder._last -= 1000
        self.batch({"op": "key", "combo": "tab"})
        self.assertEqual(len(self.rt.recorder.entries), 1)

    def test_trouble_with_recording_does_not_stop_the_action(self):
        with patch("fast_cu.look.cut", side_effect=RuntimeError("boom")):
            self.batch({"op": "click", **self.app.spot("Discard")})
        self.assertEqual(self.app.log[-1], "Discard")


class TestSecrets(unittest.TestCase):
    def compile(self, *steps, shown=()):
        with (
            patch("fast_cu.recorder.read", side_effect=lambda pic: pic),
            patch("fast_cu.recorder.cv2.imdecode", side_effect=lambda pic, _f: pic),
        ):
            return _without_secrets(list(steps), [Entry(s, pics=list(shown)) for s in steps], {})

    def test_only_text_that_was_shown_is_kept(self):
        steps, params, _ = self.compile({"op": "type", "text": "martha\tgeheim99"}, shown=["Name martha", "•••••"])
        self.assertEqual(steps[0]["text"], "martha\t{text_1}")
        self.assertEqual(list(params), ["text_1"])
        for hidden in (
            {"op": "dbus", "action": "clipboard_set", "value": "geheim99"},
            {"op": "set_fields", "fields": {"Pass": "geheim99"}},
            {"op": "set_fields", "values": ["geheim99"]},
            {"op": "if_text", "text": "Pass", "then": [{"op": "type", "text": "geheim99"}]},
            {"op": "wait_any", "cases": [{"text": "Pass", "then": [{"op": "type", "text": "geheim99"}]}]},
        ):
            self.assertNotIn("geheim99", repr(self.compile(hidden)), hidden)

    def test_a_pin_typed_key_by_key(self):
        steps, params, _ = self.compile(*({"op": "key", "combo": c} for c in "4711"))
        self.assertEqual(len(params), 4)
        self.assertNotIn("7", repr([s["combo"] for s in steps]))
        self.assertEqual(self.compile(*({"op": "key", "combo": c} for c in "gx5"))[1], {})  # shortcuts stay
        self.assertEqual(_short_runs([{"op": "key", "combo": "ctrl+a"}] * 8), set())

    def test_reading_with_small_mistakes(self):
        self.assertTrue(_is_shown("https://example.com/list", ["https://exarnple.com/list"]))
        self.assertTrue(_is_shown("Illinois 10", ["lllinois lO"]))
        self.assertFalse(_is_shown("geheim99", ["••••••••", "geh"]))
        self.assertFalse(_is_shown("a", ["Name"]))

    def test_places_count_from_the_window(self):
        rect = {"x": 100, "y": 50, "w": 800, "h": 600}
        step, why = _portable({"op": "wait_for_text", "text": "x", "roi": [150, 80, 40, 20]}, rect)
        self.assertEqual((step["wroi"], why), ([50, 30, 40, 20], ""))
        _, why = _portable({"op": "if_text", "text": "x", "then": [{"op": "click", "rx": 3, "ry": 4}]}, rect)
        self.assertIn("known only now", why)


def _button(text: str, fill=(30, 110, 220), at=(300, 100), pointer: bool = False) -> np.ndarray:
    picture = Image.new("RGB", (600, 300), (245, 245, 245))
    d, (x, y) = ImageDraw.Draw(picture), at
    d.rounded_rectangle((x - 60, y - 15, x + 60, y + 15), 5, fill=fill, outline=(120, 120, 120))
    d.text(at, text, fill=(20, 20, 20) if fill[0] > 128 else (240, 240, 240), font=ImageFont.truetype(_FONT, 14), anchor="mm")
    if pointer:
        d.polygon([at, (x, y + 18), (x + 12, y + 12)], fill=(0, 0, 0), outline=(255, 255, 255))
    return np.asarray(picture).copy()


@unittest.skipUnless(grounding.tesseract_available() and Path(_FONT).exists(), "needs tesseract and DejaVu Sans")
class TestLook(unittest.TestCase):
    def test_damaged_picture_is_reported(self):
        self.assertEqual(unpack(pack(np.full((4, 6), 7, np.uint8))).shape, (4, 6))
        with self.assertRaisesRegex(ValueError, "damaged"):
            unpack(base64.b64encode(b"no picture").decode())

    def test_same_shape_with_another_text_is_another_button(self):
        for fill in ((30, 110, 220), (225, 228, 232), (50, 54, 60)):
            for text, other in (("Allow", "Deny"), ("Save", "Send"), ("OK", "No"), ("Invoice 2024", "Invoice 2021")):
                picture, spot = look.cut(_button(text, fill), 300, 100)
                self.assertTrue(look.is_there(_button(text, tuple(c + 15 for c in fill)), picture, spot, 300, 100), f"{text}, hovered")
                self.assertTrue(look.is_there(_button(text, fill, pointer=True), picture, spot, 300, 100, ((0, 0),)))
                self.assertFalse(look.is_there(_button(other, fill), picture, spot, 300, 100), f"{text} / {other}")
                area = (0, 0, 600, 300)
                self.assertEqual(look.find(_button(text, fill, (220, 200)), picture, spot, area)[0], (220, 200))
                self.assertIsNone(look.find(_button(other, fill, (220, 200)), picture, spot, area)[0])
                self.assertIn("several", look.find(np.vstack([_button(text, fill)] * 2), picture, spot, (0, 0, 600, 600))[1])

    def test_an_empty_place(self):
        page = _button("Allow")
        blank, spot = look.cut(page, 120, 220)
        self.assertTrue(look.is_there(page, blank, spot, 120, 220))
        self.assertFalse(look.is_there(page, blank, spot, 300, 100))
        self.assertIsNone(look.find(page, blank, spot, (0, 0, 600, 300))[0])

    def test_text_on_a_button_is_read(self):
        """The question before a click on "Delete" depends on it."""
        rt = FastCuRuntime()
        for fill in ((30, 110, 220), (225, 228, 232), (50, 54, 60)):
            rt.capture.inject_frame(_button("Delete", fill))
            self.assertEqual(rt._read_at(300, 100), "Delete")


if __name__ == "__main__":
    unittest.main()
