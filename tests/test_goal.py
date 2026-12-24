"""The local goal loop (`cu_goal`) and the planner."""

from __future__ import annotations

import json
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from fast_cu import agent_loop, local_vlm
from fast_cu.agent_loop import run_local_goal
from fast_cu.agent_plan import parse_plan_steps, run_local_plan
from fast_cu.atspi_tree import AtSpiCache, TreeNode
from fast_cu.capture import PipeWireFrameCache
from fast_cu.controls import Control, asks_to_open, at, awaited_text, field_beside, meant, named, new_name
from fast_cu.goal_commands import map_action_to_step, parse_agent_action, parse_review
from fast_cu.grounding import OcrMatch, tesseract_available
from fast_cu.server import FastCuRuntime


class TestGoal(unittest.TestCase):
    def _run_goal(
        self, model, on_step=None, review="", reviews=None, screen=(100, 120), goal_reached=None, first=None, must_flip=None, **kwargs
    ):
        """Run cu_goal on a black screen. model(image) gives the next action, on_step(rt, step) plays the program.

        `review` is the model's reply whenever it checks its work; those questions are collected in `reviews`.
        """

        rt = FastCuRuntime()
        rt.capture.inject_frame(np.zeros((*screen, 3), dtype=np.uint8) if first is None else first)
        steps: list[dict] = []
        prompts: list[str] = []
        reviews = [] if reviews is None else reviews

        def _execute(step):
            steps.append(step)
            return (on_step(rt, step) if on_step else None) or {"ok": True}

        def _chat(_url, payload, **_kw):
            text = payload["messages"][-1]["content"][1]["text"]
            if "have to be turned" in text:
                return {"choices": [{"message": {"content": "YES" if must_flip(text) else "NO"}}]}, 1.0
            if "YES or NO" in text:
                return {"choices": [{"message": {"content": "YES" if goal_reached(rt.capture.get_latest().image) else "NO"}}]}, 1.0
            if '"seen"' in text:
                reviews.append(text)
                return {"choices": [{"message": {"content": review}}]}, 1.0
            prompts.append(text)
            action = model(rt.capture.get_latest().image)
            return {"choices": [{"message": {"content": action if isinstance(action, str) else json.dumps(action)}}]}, 1.0

        t0 = time.monotonic()
        with patch.object(rt.safety, "check", return_value=None), patch.object(rt, "execute_step", side_effect=_execute):
            res = run_local_goal(
                rt,
                verify_done=goal_reached is not None,
                post_chat_fn=_chat,
                **{"goal": "Open the launcher", "settle_timeout_ms": 50, **kwargs},
            )
        return res, steps, prompts, time.monotonic() - t0

    @staticmethod
    def _show_after(delay_s):
        """A program that shows its window (a white screen) delay_s after an action."""

        def _on_step(rt, _step):
            threading.Timer(delay_s, rt.capture.inject_frame, [np.full((100, 120, 3), 255, dtype=np.uint8)]).start()

        return _on_step

    def test_goal_holds_back_a_repeat_while_the_program_reacts(self):
        def _impatient(image):
            return {"op": "done"} if image.mean() > 100 else {"op": "key", "combo": "meta"}

        res, steps, prompts, _ = self._run_goal(_impatient, self._show_after(0.6))
        self.assertEqual(res["status"], "done")
        self.assertEqual(len(steps), 1)  # a second press would close the launcher again
        self.assertTrue(res["trace"][1]["held_back"])
        self.assertIn("reply wait", prompts[1])
        self.assertIn("after key meta", prompts[2])
        self.assertNotIn("IMPORTANT", prompts[2])

    def test_goal_wait_action_ends_at_the_change(self):
        replies = iter([{"op": "key", "combo": "meta"}, {"op": "wait"}, {"op": "done"}])
        res, steps, _, took = self._run_goal(lambda _image: next(replies), self._show_after(0.6))
        self.assertEqual(res["status"], "done")
        self.assertEqual(len(steps), 1)
        self.assertTrue(res["trace"][1]["changed"])
        self.assertLess(took, 1.5)  # not the full 2 s of a wait

    def test_goal_still_stops_when_nothing_ever_happens(self):
        with (
            patch.object(agent_loop, "_REACT_S", 0.15),
            patch.object(agent_loop, "_WAIT_S", 0.05),
            patch.object(agent_loop, "_WAIT_MIN_S", 0.0),
        ):
            res, steps, _, took = self._run_goal(lambda _image: {"op": "key", "combo": "meta"})
            self.assertEqual((res["status"], len(steps)), ("stuck", 3))
            self.assertGreaterEqual(took, 0.45)  # every try got its time
            res, steps, _, _ = self._run_goal(lambda _image: {"op": "wait"})
            self.assertEqual((res["status"], res["steps_run"], steps), ("stuck", 3, []))

    def test_goal_does_not_wait_for_an_action_that_failed(self):
        res, steps, prompts, took = self._run_goal(
            lambda _image: {"op": "click_text", "text": "OK"}, lambda _rt, _step: {"ok": False, "error": "not found"}
        )
        self.assertEqual((res["status"], len(steps)), ("stuck", 3))
        self.assertLess(took, 1.0)
        self.assertNotIn("may still be reacting", prompts[1])

    def test_goal_checks_its_work_before_giving_up(self):
        review = '{"seen":"an unticked box","done":false,"next":"tick the box"}'
        for first in ({"op": "key", "combo": "meta"}, {"op": "stuck", "reason": "no idea"}):
            asked: list[str] = []
            seen: list[str] = []

            def _model(image, first=first, seen=seen):
                if image.mean() > 100:
                    return {"op": "done"}
                return {"op": "click", "x": 1, "y": 1} if asked else first

            def _program(rt, step):
                if step["op"] == "click":
                    rt.capture.inject_frame(np.full((100, 120, 3), 255, dtype=np.uint8))

            with patch("fast_cu.agent_loop._REACT_S", 0.05):
                res, steps, prompts, _ = self._run_goal(_model, _program, review=review, reviews=asked)
            self.assertEqual(res["status"], "done", res)
            self.assertEqual(len(asked), 1)
            self.assertEqual(steps[-1]["op"], "click")
            self.assertEqual(sum("tick the box" in p for p in prompts), 1)  # gone once an action worked

    def test_goal_done_needs_the_yes_no_check(self):
        res, steps, _, _ = self._run_goal(lambda _image: {"op": "done"}, goal_reached=lambda _image: True)
        self.assertEqual((res["status"], res["verified"], steps), ("done", True, []))
        res, steps, _, _ = self._run_goal(lambda _image: {"op": "done"}, goal_reached=lambda _image: False)
        self.assertEqual((res["ok"], steps), (False, []))

    def test_goal_notices_that_it_is_done_when_nothing_works_any_more(self):
        def _open(rt, _step):
            rt.capture.inject_frame(np.full((100, 120, 3), 255, dtype=np.uint8))

        click = {"op": "click", "x": 500, "y": 500}
        res, steps, _, _ = self._run_goal(lambda _image: click, _open, goal_reached=lambda image: image.mean() > 100)
        self.assertEqual((res["status"], res.get("verified")), ("done", True), res)
        self.assertLessEqual(len(steps), 4)
        # Without any effect so far, nothing can be done unnoticed.
        res, _, _, _ = self._run_goal(lambda _image: click, goal_reached=lambda _image: True)
        self.assertEqual(res["status"], "stuck")

    def test_goal_tells_the_model_what_it_clicked_and_which_text_appeared(self):
        if not tesseract_available():
            self.skipTest("tesseract is not installed")

        def _picture(cart):
            img = np.full((400, 800, 3), 255, dtype=np.uint8)
            for text, place in (("Add", (200, 100)), (cart, (60, 300))):
                cv2.putText(img, text, place, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
            return img

        actions = iter([{"op": "click", "x": 275, "y": 230}, {"op": "stuck"}])
        _, _, prompts, _ = self._run_goal(
            lambda _image: next(actions),
            lambda rt, _step: rt.capture.inject_frame(_picture("Cart: Lamp")) and None,
            first=_picture("Cart: empty"),
        )
        self.assertIn('click on "Add"', prompts[1])
        self.assertIn("new on the screen: Cart: Lamp", prompts[1])

    def test_goal_types_after_a_click_into_a_field(self):
        def _field(frame):
            img = np.full((400, 800, 3), 255, dtype=np.uint8)
            cv2.rectangle(img, (100, 100), (400, 130), frame, 2)
            return img

        actions = iter([{"op": "click", "x": 200, "y": 287}, {"op": "stuck"}])
        _, _, prompts, _ = self._run_goal(
            lambda _image: next(actions),
            lambda rt, _step: rt.capture.inject_frame(_field((0, 90, 255))) and None,
            first=_field((120, 120, 120)),
        )
        self.assertIn("type the text that belongs into it", prompts[1])

    def test_goal_does_not_repeat_a_risky_click_that_worked(self):
        rows = [3]

        def _files():
            img = np.full((400, 800, 3), 255, dtype=np.uint8)
            for k in range(rows[0]):
                cv2.putText(img, "Delete", (200, 100 + 60 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
            return img

        def _delete(rt, _step):
            rows[0] -= 1
            rt.capture.inject_frame(_files())

        click = {"op": "click", "x": 290, "y": 232}
        with patch("fast_cu.goal_screen.label_at", return_value=("Delete", "")):
            res, steps, _, _ = self._run_goal(lambda _image: click, _delete, first=_files(), goal_reached=lambda _image: True)
            self.assertEqual((res["status"], len(steps)), ("done", 1))
            rows[0] = 3
            res, steps, prompts, _ = self._run_goal(lambda _image: click, _delete, first=_files(), goal_reached=lambda _image: False)
        self.assertEqual((res["status"], len(steps)), ("stuck", 1))
        self.assertIn("worked already", prompts[2])

    def test_goal_does_not_delete_the_next_row(self):
        if not tesseract_available():
            self.skipTest("tesseract is not installed")
        rows = ["Milk", "Report", "Stamps"]

        def _list():
            img = np.full((400, 800, 3), 255, dtype=np.uint8)
            for k, name in enumerate(rows):
                cv2.putText(img, name, (60, 100 + 80 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
            return img

        def _delete(rt, step):
            rows.pop((step["y"] - 60) // 80)
            rt.capture.inject_frame(_list())

        def _label(_image, _x, y):
            return "Delete", rows[(y - 60) // 80]

        # The second row is right. After that the model goes on with the first one.
        actions = iter([{"op": "click", "x": 500, "y": 420}, *[{"op": "click", "x": 500, "y": 220}] * 3])
        with patch("fast_cu.goal_screen.label_at", side_effect=_label):
            res, steps, _, _ = self._run_goal(lambda _image: next(actions), _delete, first=_list(), goal="Delete the report")
        self.assertEqual((res["status"], len(steps), rows), ("stuck", 1, ["Milk", "Stamps"]))
        self.assertIn('beside "Milk"', res["reason"])

    def test_goal_clicks_in_the_right_row_and_only_once(self):
        if not tesseract_available():
            self.skipTest("tesseract is not installed")
        cart = []

        def _shop():
            img = np.full((400, 800, 3), 255, dtype=np.uint8)
            for k, name in enumerate(("Table", "Lamp", "Chair")):
                cv2.putText(img, name, (60, 80 + 80 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(img, "Order", (400, 80 + 80 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(img, f"Cart {len(cart)}", (60, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
            return img

        def _add(rt, step):
            cart.append((step["y"] - 40) // 80)
            rt.capture.inject_frame(_shop())

        chair = {"op": "click_text", "text": "Order", "beside": "Chair"}
        res, steps, _, _ = self._run_goal(lambda _image: chair, _add, first=_shop(), goal="Put a chair into the cart")
        self.assertEqual((res["status"], cart), ("stuck", [2]))
        self.assertEqual({s["op"] for s in steps}, {"click"})

    def test_goal_does_not_share_what_the_goal_does_not_name(self):
        if not tesseract_available():
            self.skipTest("tesseract is not installed")
        shared = []

        def _albums(names):
            img = np.full((400, 800, 3), 255, dtype=np.uint8)
            for k, name in enumerate(names):
                for text, x in ((name, 60), ("Share", 400)):
                    cv2.putText(img, text, (x, 80 + 100 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
            return img

        def _program(rt, step):
            if step["op"] == "scroll":
                rt.capture.inject_frame(_albums(("Lake", "Garden", "Train")))
            else:
                shared.append(round((step["y"] - 72) / 100))

        first = _albums(("Beach", "Winter", "City"))
        beach, garden = ({"op": "click_text", "text": "Share", "beside": name} for name in ("Beach", "Garden"))
        replies = iter([beach, {"op": "scroll", "direction": "down", "count": 5}, garden, {"op": "done"}])
        _, _, prompts, _ = self._run_goal(lambda _image: next(replies), _program, first=first, goal='Share the album "Garden"')
        self.assertIn("scroll down", prompts[1])
        self.assertEqual(shared, [1])
        shared.clear()
        for insists in (beach, {"op": "click_text", "text": "Share"}):
            res, _, _, _ = self._run_goal(lambda _image, a=insists: a, _program, first=first, goal='Share the album "Garden"')
            self.assertEqual((res["status"], shared), ("stuck", []))
            self.assertIn("Garden", res["reason"])

    def test_goal_leaves_the_next_file_alone(self):
        if not tesseract_available():
            self.skipTest("tesseract is not installed")
        files = ["song.mp3", "plan.pdf", "photo.png", "list.txt"]

        def _list():
            img = np.full((500, 800, 3), 255, dtype=np.uint8)
            for k, name in enumerate(files):
                for text, x in ((name, 60), ("Stop sharing", 400)):
                    cv2.putText(img, text, (x, 80 + 100 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
            return img

        def _program(rt, step):
            files.pop(round((step["y"] - 72) / 100))
            rt.capture.inject_frame(_list())

        clicks = iter([{"op": "click_text", "text": "Stop sharing", "beside": name} for name in ("plan.pdf", "song.mp3", "song.mp3")])
        # Text recognition may have missed the other file before.
        with patch("fast_cu.goal_screen.is_another_row", return_value=False):
            res, _, _, _ = self._run_goal(lambda _image: next(clicks), _program, first=_list(), goal='Stop sharing "plan.pdf"')
        self.assertEqual((res["status"], files), ("stuck", ["song.mp3", "photo.png", "list.txt"]))

    def _run_goal_with_switches(self, clicks, on, goal="Turn on Wi-Fi", **kwargs):
        """Two switches in one window; the program tells their names, places and states."""

        def _screen():
            img = np.zeros((400, 800, 3), dtype=np.uint8)
            for k, value in enumerate(on.values()):
                img[100 + 100 * k : 120 + 100 * k, 100:120] = 255 if value else 90
            return img

        def _program(rt, step):
            for k, name in enumerate(on):
                if 100 <= step["x"] <= 120 and 100 + 100 * k <= step["y"] <= 120 + 100 * k:
                    on[name] = not on[name]
            rt.capture.inject_frame(_screen())

        def _controls(_rt):
            return [Control("check box", name, (100, 100 + 100 * k, 20, 20), value) for k, (name, value) in enumerate(on.items())]

        with patch.object(FastCuRuntime, "visible_controls", _controls):
            return self._run_goal(lambda _image: next(clicks), _program, first=_screen(), goal=goal, **kwargs)

    def test_goal_hits_the_real_control_and_knows_its_state(self):
        on = {"Wi-Fi": False, "Bluetooth": True}
        clicks = iter([{"op": "click", "x": 162, "y": 275}, {"op": "stuck"}])  # 10 pixels beside the switch
        _, steps, prompts, _ = self._run_goal_with_switches(clicks, on)
        self.assertEqual((steps[0]["x"], steps[0]["y"]), (110, 110))
        self.assertIn('Switches now: On: "Bluetooth". Off: "Wi-Fi".', prompts[0])
        self.assertIn('"Wi-Fi" is now on', prompts[1])

    def test_goal_leaves_a_switch_alone_that_is_right(self):
        wifi_off = {"must_flip": lambda question: '"Wi-Fi" is off' in question, "goal_reached": lambda _image: False}
        by_place, by_name = {"op": "click", "x": 137, "y": 275}, {"op": "click_text", "text": "wi-fi"}
        for already_on, second in ((False, by_place), (False, by_name), (True, by_place)):
            on = {"Wi-Fi": already_on, "Bluetooth": True}
            res, steps, prompts, _ = self._run_goal_with_switches(iter([by_place] + [second] * 4), on, **wifi_off)
            self.assertEqual((res["status"], len(steps), on["Wi-Fi"]), ("stuck", 0 if already_on else 1, True))
            self.assertIn("Leave it as it is", prompts[-1])
        # Nothing to do at all is a finished goal.
        res, steps, _, _ = self._run_goal_with_switches(
            iter([by_place]), {"Wi-Fi": True}, **{**wifi_off, "goal_reached": lambda _image: True}
        )
        self.assertEqual((res["status"], steps), ("done", []))

    def test_goal_may_turn_a_switch_back_that_ended_up_wrong(self):
        on = {"Wi-Fi": True}
        clicks = iter([{"op": "click", "x": 137, "y": 275}] * 2 + [{"op": "stuck"}] * 5)
        self._run_goal_with_switches(clicks, on, must_flip=lambda _question: True, goal_reached=lambda _image: False)
        self.assertTrue(on["Wi-Fi"])

    def test_goal_does_not_type_the_same_text_over_and_over(self):
        lines = []

        def _editor(rt, step):
            lines.append(step["text"])
            img = np.zeros((400, 800, 3), dtype=np.uint8)
            img[: 30 * len(lines)] = 200
            rt.capture.inject_frame(img)

        res, _, _, _ = self._run_goal(lambda _image: {"op": "type", "text": "Buy milk"}, _editor, screen=(400, 800), max_steps=12)
        self.assertEqual((res["status"], len(lines)), ("stuck", 2))

    def test_a_click_that_hits_the_next_row_is_meant_for_the_named_switch(self):
        popup, history, far = (
            Control("check box", n, (100, y, 20, 20), False)
            for n, y in (("Show popup", 100), ("Show in history", 130), ("Play sound", 400))
        )
        shown = [popup, history, far]
        self.assertEqual(meant(shown, history, 'Turn on "Show popup"'), popup)
        self.assertEqual(meant(shown, far, 'Turn on "Show popup"'), far)
        self.assertEqual(meant(shown, history, "Turn on Show popup and Show in history"), history)

    def test_goal_says_that_a_file_is_only_selected(self):
        for changed_rows, selected in ((20, True), (300, False)):  # 300: its page has opened

            def _program(rt, _step, rows=changed_rows):
                img = np.zeros((400, 800, 3), dtype=np.uint8)
                img[100 : 100 + rows, 100:300] = 200
                rt.capture.inject_frame(img)

            replies = iter([{"op": "click", "x": 187, "y": 275}, {"op": "stuck"}])
            with patch.object(FastCuRuntime, "visible_controls", return_value=[Control("list item", "Photos", (100, 100, 200, 20))]):
                _, _, prompts, _ = self._run_goal(lambda _image, r=replies: next(r), _program, screen=(400, 800))
            self.assertEqual("key enter opens it" in prompts[1], selected)

    def test_goal_clicks_the_word_in_an_open_list(self):
        blue = OcrMatch("Blue", 1.0, 110, 160, 40, 20, 90.0)
        with (
            patch.object(FastCuRuntime, "visible_controls", return_value=[Control("menu", "Red", (100, 100, 80, 90))]),
            patch("fast_cu.agent_loop.grounding.find_text_in_image", return_value=[blue]),
        ):
            replies = iter([{"op": "click_text", "text": "Blue"}, {"op": "stuck"}])
            _, steps, _, _ = self._run_goal(lambda _image: next(replies), screen=(400, 800))
        self.assertEqual((steps[0]["x"], steps[0]["y"]), (130, 170))

    def test_a_click_on_a_label_is_meant_for_its_field(self):
        place, save = Control("entry", "", (100, 100, 200, 24)), Control("button", "Save", (100, 140, 60, 24))
        self.assertEqual(field_beside([place, save], 40, 110), place)
        self.assertIsNone(field_beside([place, save], 40, 150))  # a button is not named by the text beside it
        self.assertIsNone(field_beside([place, save], 40, 60))

    def test_a_click_goes_to_a_close_control_only_if_it_is_clear_which(self):
        a, b = Control("button", "A", (100, 100, 50, 20)), Control("button", "B", (100, 126, 50, 20))
        row = Control("list item", "Row", (0, 90, 400, 40))
        self.assertEqual(at([a, b], 120, 92), a)
        self.assertIsNone(at([a, b], 120, 123))  # between the two
        self.assertIsNone(at([a, b], 120, 70))
        self.assertEqual(at([row, a], 110, 110), a)

    def test_goal_understands_a_number_as_a_name(self):
        self.assertEqual(parse_agent_action("click 2025"), {"op": "click_text", "text": "2025"})
        self.assertEqual(parse_agent_action("click 20 25")["op"], "click")

    def _run_goal_on_folder(self, model, goal, on_click):
        """A program with one folder. on_click(step) gives the height of what a step changes on the screen, 0 for nothing."""

        state = {"open": False, "selected": False}

        def _program(rt, step):
            state["selected"] = state["selected"] or step["op"] == "click"
            rows = on_click(step)
            state["open"] = state["open"] or rows > 100
            if rows:
                img = np.zeros((400, 800, 3), dtype=np.uint8)
                img[100 : 100 + rows, 100:300] = 200
                rt.capture.inject_frame(img)

        def _shown(_rt):
            return [] if state["open"] else [Control("list item", "Fotos", (100, 100, 200, 20), selected=state["selected"])]

        with patch.object(FastCuRuntime, "visible_controls", _shown):
            return self._run_goal(model, _program, screen=(400, 800), goal=goal)

    def test_goal_opens_a_folder_that_a_click_only_selects(self):
        click = {"op": "click", "x": 187, "y": 275}
        for selecting in (20, 0):  # 0: it was selected before, so nothing changes
            replies = iter([click] + [{"op": "stuck"}] * 5)
            _, steps, _, _ = self._run_goal_on_folder(
                lambda _image, r=replies: next(r), "Open the folder Fotos", lambda step, n=selecting: n if step["op"] == "click" else 300
            )
            self.assertEqual([s.get("combo", s["op"]) for s in steps], ["click", "enter"])

    def test_goal_presses_enter_only_where_it_is_needed(self):
        for goal, rows in (("Open the folder Fotos", 300), ("Delete the folder Fotos", 20)):
            replies = iter([{"op": "click", "x": 187, "y": 275}] + [{"op": "stuck"}] * 5)
            _, steps, _, _ = self._run_goal_on_folder(lambda _image, r=replies: next(r), goal, lambda _step, n=rows: n)
            self.assertEqual([s["op"] for s in steps], ["click"])

    def test_goal_presses_no_enter_if_the_page_beside_the_list_has_opened(self):
        def _program(rt, step):  # the entry is marked at once, its page follows, and the list stays
            for delay_s, width in ((0, 300), (0.15, 700)):
                img = np.zeros((400, 800, 3), dtype=np.uint8)
                img[100 : 120 if width == 300 else 350, 100:width] = 200
                threading.Timer(delay_s, rt.capture.inject_frame, [img]).start()

        with patch.object(
            FastCuRuntime, "visible_controls", return_value=[Control("list item", "Sounds", (100, 100, 200, 20), selected=True)]
        ):
            replies = iter([{"op": "click", "x": 187, "y": 275}] + [{"op": "stuck"}] * 5)
            _, steps, _, _ = self._run_goal(lambda _image: next(replies), _program, screen=(400, 800), goal="Open the page Sounds")
        self.assertEqual([s["op"] for s in steps], ["click"])

    def test_goal_opens_a_folder_whose_selection_shows_in_a_panel_too(self):
        replies = iter([{"op": "click", "x": 187, "y": 275}] + [{"op": "stuck"}] * 5)
        _, steps, _, _ = self._run_goal_on_folder(
            lambda _image: next(replies), "Open the folder Fotos", lambda step: 60 if step["op"] == "click" else 300
        )
        self.assertEqual([s.get("combo", s["op"]) for s in steps], ["click", "enter"])  # 60 rows are 3.75 % of the picture

    def test_goal_types_the_new_name_without_its_ending(self):
        names = ["brief.txt", "other.txt"]

        def _program(rt, step):
            if step["op"] == "type":
                names[0] = step["text"] + ".txt"
            rt.capture.inject_frame(
                np.full((400, 800, 3), 0 if step["op"] == "type" else 60, dtype=np.uint8) if step["op"] != "click" else _selected
            )

        _selected = np.zeros((400, 800, 3), dtype=np.uint8)
        _selected[100:120, 100:300] = 200
        with patch.object(
            FastCuRuntime,
            "visible_controls",
            lambda _rt: [Control("list item", n, (100, 100 + 40 * k, 200, 20)) for k, n in enumerate(names)],
        ):
            replies = iter([{"op": "click", "x": 187, "y": 275}])
            res, steps, _, _ = self._run_goal(
                lambda _image: next(replies), _program, screen=(400, 800), goal="Rename the file brief.txt to letter.txt"
            )
        self.assertEqual([s.get("text", s.get("combo", s["op"])) for s in steps], ["click", "f2", "letter"])
        self.assertEqual((res["status"], names), ("done", ["letter.txt", "other.txt"]))

    def test_goal_prepares_renaming(self):
        replies = iter([{"op": "click", "x": 187, "y": 275}] + [{"op": "stuck"}] * 5)
        _, steps, prompts, _ = self._run_goal_on_folder(
            lambda _image: next(replies), "Rename the folder Fotos to Bilder", lambda step: 20 if step["op"] == "click" else 30
        )
        self.assertEqual([s.get("combo", s["op"]) for s in steps], ["click", "f2"])
        self.assertIn("Type the new name", prompts[1])

    def test_goal_is_reached_when_the_title_names_the_folder(self):
        for selects, wanted in ((True, ["click", "enter"]), (False, ["click"])):
            window = {"caption": "test"}

            def _react(step, only_selects=selects, win=window):
                if only_selects and step["op"] == "click":
                    return 20
                win["caption"] = "Fotos"
                return 300

            replies = iter([{"op": "click", "x": 187, "y": 275}])
            with patch.object(FastCuRuntime, "_active_window", lambda _rt, win=window: dict(win)):
                res, steps, _, _ = self._run_goal_on_folder(lambda _image, r=replies: next(r), "Open the folder Fotos", _react)
            self.assertEqual((res["status"], [s.get("combo", s["op"]) for s in steps]), ("done", wanted))

    def test_goal_ends_when_the_screen_goes_while_a_folder_opens(self):
        replies = iter([{"op": "click", "x": 187, "y": 275}] + [{"op": "stuck"}] * 5)
        clicked, ended = [], []

        def _react(step):
            clicked.append(step)
            return 20

        def _window(_rt):  # asked for its title right before the second look at the screen
            if clicked:
                ended.append(True)
            return {"caption": "test"}

        real = PipeWireFrameCache.get_latest
        with (
            patch.object(PipeWireFrameCache, "get_latest", lambda capture: None if ended else real(capture)),
            patch.object(FastCuRuntime, "_active_window", _window),
        ):
            res, steps, _, _ = self._run_goal_on_folder(lambda _image: next(replies), "Open the folder Fotos", _react)
        self.assertEqual([s["op"] for s in steps], ["click"])
        self.assertFalse(res["ok"])

    def test_goal_stops_at_the_text_it_waits_for(self):
        def _program(rt, step):
            rt.capture.inject_frame(np.full((400, 800, 3), 60 if step["op"] == "scroll" else 200, dtype=np.uint8))

        def _words(picture, *_a, **_kw):
            return [("56", 0, 0, 9, 9, 90.0)] if picture[0, 0, 0] == 200 else [("560", 0, 0, 9, 9, 90.0)]

        goal = "Calculate 7 × 8 until the result 56 is shown"
        for last, status in (
            ({"op": "key", "combo": "enter"}, "done"),
            ({"op": "type", "text": "56"}, "stuck"),
        ):  # typed, it proves nothing
            replies = iter([{"op": "scroll", "direction": "down"}, last] + [{"op": "stuck"}] * 5)
            with patch("fast_cu.goal_screen.read_words", side_effect=_words):
                res, steps, _, _ = self._run_goal(lambda _image, r=replies: next(r), _program, screen=(400, 800), goal=goal)
            self.assertEqual((res["status"], len(steps)), (status, 2))

    def test_what_a_goal_waits_for_and_renames(self):
        for goal, text in (
            ("Calculate 7 × 8, until the result 56 is shown", "56"),
            ("Wait until the display shows 56.", "56"),
            ('Wait until "Done" appears', "Done"),
            ("Scroll until 5 items are shown", ""),
            ("Press next until 56 is shown and click OK", ""),
            ("Show 56", ""),
        ):
            self.assertEqual(awaited_text(goal), text, goal)
        for goal, name in (
            ("Rename the file plan.txt to todo.txt", "todo.txt"),
            ('Benenne "plan.txt" in "todo.txt" um', "todo.txt"),
            ("Open plan.txt", ""),
        ):
            self.assertEqual(new_name(goal, "plan.txt"), name, goal)

    def test_goal_presses_a_corrected_key_only_once(self):
        keys = [Control("button", n, (300 + 90 * k, 100, 80, 50)) for k, n in enumerate(("Dividieren", "Multiplizieren"))]
        divide, times = {"op": "click", "x": 425, "y": 312}, {"op": "click", "x": 537, "y": 312}
        replies = iter([times, divide] + [{"op": "stuck"}] * 5)

        def _program(rt, _step):
            rt.capture.inject_frame(np.full((400, 800, 3), 60, dtype=np.uint8))

        with patch.object(FastCuRuntime, "visible_controls", return_value=keys):
            _, steps, prompts, _ = self._run_goal(lambda _image: next(replies), _program, screen=(400, 800), goal="Calculate 7 × 8")
        self.assertEqual([(s["x"], s["y"]) for s in steps], [(430, 125)])
        self.assertIn("is pressed already", prompts[2])

    def test_what_counts_as_just_opening(self):
        for goal in ("Open the folder Fotos", 'Öffne den Ordner "Fotos"', "go to Fotos"):
            self.assertTrue(asks_to_open(goal, "Fotos"), goal)
        for goal in (
            "Rename Fotos",
            "Open the context menu of Fotos",
            "Open Dolphin and delete Fotos",
            "Open Fotos with Gwenview",
            "Open Fotos2",
        ):
            self.assertFalse(asks_to_open(goal, "Fotos"), goal)

    def test_goal_presses_only_enter_if_the_text_is_there_already(self):
        def _field(rt, step):
            img = np.zeros((400, 800, 3), dtype=np.uint8)
            img[: 60 if step["op"] == "type" else 200] = 200
            rt.capture.inject_frame(img)

        replies = iter([{"op": "type", "text": "todo"}, {"op": "type", "text": "todo", "submit": True}] + [{"op": "stuck"}] * 5)
        _, steps, _, _ = self._run_goal(lambda _image: next(replies), _field, screen=(400, 800))
        self.assertEqual([(s["op"], s.get("text", s.get("combo"))) for s in steps], [("type", "todo"), ("key", "enter")])

    def test_goal_clicks_a_key_by_its_digit(self):
        replies = iter(["click 8\nclick 8"] + [{"op": "stuck"}] * 5)
        with patch.object(FastCuRuntime, "visible_controls", return_value=[Control("button", "Acht", (300, 100, 80, 50))]):
            _, steps, _, _ = self._run_goal(lambda _image: next(replies), screen=(400, 800))
        self.assertEqual((steps[0]["x"], steps[0]["y"]), (340, 125))

    def test_calculator_keys_are_known_by_their_sign(self):
        names = ["Sieben", "Acht", "Dividieren", "Multiplizieren", "Subtrahieren", "+/−", "Ist gleich"]
        seven, eight, divide, times, minus, _, equals = keys = [Control("button", n, (90 * k, 0, 80, 50)) for k, n in enumerate(names)]
        for text, key in (
            ("8", eight),
            ("×", times),
            ("x", times),
            ("Mal", times),
            ("−", minus),
            ("=", equals),
            ("Sieben", seven),
            ("Neun", None),
        ):
            self.assertEqual(named(keys, text), key, text)
        nodes = [TreeNode(key=n, index=k, role="button", name=n, text="", states=[], actions=[]) for k, n in enumerate(names)]
        self.assertEqual([n.name for n in AtSpiCache().find_semantic("-", nodes=nodes)][:1], ["Subtrahieren"])
        self.assertEqual(meant(keys, divide, "Calculate 7 × 8"), times)
        self.assertEqual(meant(keys, divide, "Calculate 7 × 8 / 2"), divide)
        self.assertEqual(meant(keys, divide, "Calculate 8 / 2"), divide)

    def test_goal_notices_that_typing_only_marked_a_button(self):
        def _program(rt, step):
            img = np.zeros((800, 1280, 3), dtype=np.uint8)
            cv2.rectangle(img, (100, 100), (220, 135), (255, 255, 255), 2)
            rt.capture.inject_frame(img)

        replies = iter([{"op": "type", "text": "Buy stamps"}, {"op": "stuck"}])
        _, _, prompts, _ = self._run_goal(lambda _image: next(replies), _program, screen=(800, 1280))
        self.assertIn("no input field has the focus", prompts[1])

    def test_goal_sends_a_message_once_even_if_the_button_moves(self):
        sent = []

        def _chat(rt, _step):
            sent.append(1)
            img = np.zeros((800, 800, 3), dtype=np.uint8)
            img[: 60 * len(sent)] = 200
            rt.capture.inject_frame(img)

        clicks = iter([{"op": "click", "x": 100, "y": 300 + 60 * k} for k in range(9)])
        with (
            patch("fast_cu.goal_screen.label_at", return_value=("Send", "")),
            patch("fast_cu.goal_screen.is_same_button", return_value=True),
        ):
            res, _, _, _ = self._run_goal(lambda _image: next(clicks), _chat, screen=(800, 800))
        self.assertEqual((res["status"], len(sent)), ("stuck", 1))

    def test_goal_sees_a_small_change(self):
        def _tick(rt, _step):
            img = np.zeros((800, 1280, 3), dtype=np.uint8)
            cv2.line(img, (101, 107), (105, 111), (255, 255, 255), 2)
            cv2.line(img, (105, 111), (111, 101), (255, 255, 255), 2)
            rt.capture.inject_frame(img)

        def _caret(rt, _step):
            img = np.zeros((800, 1280, 3), dtype=np.uint8)
            img[100:120, 100:102] = 255
            rt.capture.inject_frame(img)

        for program, changed in ((_tick, True), (_caret, False)):
            replies = iter([{"op": "click", "x": 80, "y": 130}, {"op": "done"}])
            res, _, prompts, _ = self._run_goal(lambda _image, replies=replies: next(replies), program, screen=(800, 1280))
            self.assertEqual(res["trace"][0]["changed"], changed)
            self.assertIn("click on a spot without text", prompts[1])
            self.assertNotIn("80 130", prompts[1])  # small models would click there again

    def test_goal_notices_that_it_goes_in_circles(self):
        def _toggle(rt, _step):
            old = rt.capture.get_latest().image
            rt.capture.inject_frame(np.full((100, 120, 3), 0 if old.mean() > 100 else 255, dtype=np.uint8))

        asked: list[str] = []
        res, steps, _, _ = self._run_goal(lambda _image: {"op": "key", "combo": "meta"}, _toggle, reviews=asked, max_steps=5)
        self.assertEqual(res["status"], "max_steps")
        self.assertIn("going in circles: key meta", asked[0])
        self.assertEqual(
            [t.get("op") for t in res["trace"]].index("review"), 3
        )  # open, one question whether to repeat that, close, and not open again
        self.assertLess(len(steps), 5)

    def test_goal_reads_words_only_after_a_missed_text_click(self):
        def _run():
            replies = iter(
                [{"op": "key", "combo": "a"}, {"op": "click_text", "text": "Oke"}, {"op": "click", "x": 1, "y": 1}, {"op": "done"}]
            )
            with patch("fast_cu.goal_screen.ocr_labels_hint", return_value="OK") as ocr:
                _, _, prompts, _ = self._run_goal(lambda _image: next(replies), lambda _rt, step: {"ok": step["op"] != "click_text"})
            return ocr.call_count, ["OCR" in p for p in prompts]

        self.assertEqual(_run(), (1, [False, False, True, False]))
        with patch.dict("os.environ", {"FAST_CU_GOAL_OCR": "1"}):
            self.assertEqual(_run()[0], 4)
        with patch.dict("os.environ", {"FAST_CU_GOAL_OCR": "0"}):
            self.assertEqual(_run()[0], 0)

    def test_goal_reads_short_commands(self):
        for raw, want in {
            "click 47 150": {"op": "click", "x": 47, "y": 150},
            "Click (47, 150) right": {"op": "click", "x": 47, "y": 150, "button": "right"},
            'click_text "Say \\"OK\\""': {"op": "click_text", "text": 'Say "OK"'},
            'type "C:\\\\new" enter': {"op": "type", "text": "C:\\new", "submit": True},
            '```\ntype "a\\nb"\n```': {"op": "type", "text": "a\nb", "submit": False},
            'click_text("Next page")': {"op": "click_text", "text": "Next page"},
            "click(47, 150)": {"op": "click", "x": 47, "y": 150},
            "key ctrl+s": {"op": "key", "combo": "ctrl+s"},
            "key_hold w 400": {"op": "key_hold", "combo": "w", "hold_ms": 400},
            "move_rel -120 0": {"op": "move_rel", "dx": -120, "dy": 0},
            "mouse_hold left 40": {"op": "mouse_hold", "button": "left", "hold_ms": 40},
            "scroll down 3": {"op": "scroll", "direction": "down", "count": 3},
            "<think>click 1 1</think>\nwait": {"op": "wait"},
            'done "saved"': {"op": "done", "reason": "saved"},
            'stuck "Save" is grey': {"op": "stuck", "reason": 'Save" is grey'},
            "click 1 2\nclick 3 4": {"op": "click", "x": 1, "y": 2},
            '{"op":"click","x":5,"y":6}': {"op": "click", "x": 5, "y": 6},
        }.items():
            self.assertEqual(parse_agent_action(raw), want, raw)
        for raw in ("click", "click the button", "click 5", 'type "unfinished', "I am done now", "run ls", '{"op":"click","x":187,557'):
            self.assertIsNone(parse_agent_action(raw), raw)

    def test_goal_review_reply_is_read_safely(self):
        self.assertEqual(parse_review('ok {"seen":"a {b}","done":true,"next":""}'), (True, ""))
        for bad in ("", "no", "[1]", '{"done":"yes","next":["x"]}', '{"done":'):
            self.assertEqual(parse_review(bad), (False, ""))
        self.assertEqual(len(parse_review('{"next":"' + "x" * 900 + '"}')[1]), 200)

    def test_goal_cancel_ends_a_wait_at_once(self):
        def _cancel_soon(rt, _step):
            threading.Timer(0.1, rt.epoch.cancel, ["test"]).start()

        replies = iter([{"op": "key", "combo": "meta"}, {"op": "wait"}])
        res, _, _, took = self._run_goal(lambda _image: next(replies), _cancel_soon)
        self.assertTrue(res["epoch_mismatch"])
        self.assertLess(took, 1.0)

    def test_agent_loop_goal_and_parser(self):
        self.assertEqual(parse_agent_action('{"op":"click","x":500,"y":250}')["op"], "click")
        self.assertEqual(parse_agent_action('Here: {"op":"done","reason":"ok"}')["op"], "done")
        self.assertIsNone(parse_agent_action('{"op":"rm_rf"}'))
        self.assertIsNone(parse_agent_action("not json"))

        step = map_action_to_step({"op": "click", "x": 500, "y": 500}, 100, 50, 800, 600)
        self.assertEqual((step["x"], step["y"]), (500, 350))

        rt = FastCuRuntime()
        rt.capture.inject_frame(np.zeros((100, 120, 3), dtype=np.uint8))
        replies = iter(
            [
                ({"choices": [{"message": {"content": '{"op":"key","combo":"enter"}'}}]}, 42.0),
                ({"choices": [{"message": {"content": '{"op":"done","reason":"menu closed"}'}}]}, 38.0),
                ({"choices": [{"message": {"content": "NO"}}]}, 20.0),  # reject premature done
                ({"choices": [{"message": {"content": '{"seen":"a dialog","done":false,"next":"press Escape"}'}}]}, 60.0),
                ({"choices": [{"message": {"content": "YES"}}]}, 19.0),  # the new picture shows that the goal is reached
            ]
        )

        def _reply(*_a, **_k):
            data, ms = next(replies)
            if "press Escape" in str(data):  # the dialog closes now; the same picture is not checked twice
                rt.capture.inject_frame(np.full((100, 120, 3), 255, dtype=np.uint8))
            return data, ms

        with patch.object(rt.safety, "check", return_value=None), patch.object(rt, "execute_step", return_value={"ok": True}) as ex:
            res = run_local_goal(
                rt,
                goal="Close the dialog",
                max_steps=5,
                verify_done=True,
                settle_timeout_ms=30,
                post_chat_fn=_reply,
            )
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "done")
        self.assertTrue(res["verified"])
        self.assertEqual(res["steps_run"], 3)
        self.assertEqual(res["trace"][1]["op"], "done_rejected")
        self.assertEqual(res["trace"][2]["next"], "press Escape")
        self.assertEqual(ex.call_args[0][0]["op"], "key")

        with patch.object(rt.safety, "check", return_value={"ok": False, "paused": True}):
            res_p = run_local_goal(rt, goal="Stop immediately", post_chat_fn=lambda *_a, **_k: next(replies))
        self.assertFalse(res_p["ok"])
        self.assertTrue(res_p.get("paused"))

    def test_cu_plan_and_dual_model_routing(self):
        steps = parse_plan_steps('```json\n[{"op":"key","combo":"f3"},{"op":"wait_for_dirty","timeout_ms":300}]\n```')
        self.assertIsNotNone(steps)
        assert steps is not None
        self.assertEqual(len(steps), 2)
        self.assertIsNone(parse_plan_steps('[{"op":"shell_exec","cmd":"rm"}]'))

        rt = FastCuRuntime()
        rt.capture.inject_frame(np.zeros((100, 120, 3), dtype=np.uint8))
        reply = ({"choices": [{"message": {"content": '[{"op":"sleep_ms","ms":1}]'}}]}, 120.0)
        with patch.object(rt, "handle_tool", return_value=({"ok": True, "ran": 1}, None)) as ht:
            res = run_local_plan(rt, goal="Wait briefly", execute=True, post_chat_fn=lambda *_a, **_k: reply)
        self.assertTrue(res["ok"])
        self.assertTrue(res["executed"])
        self.assertEqual(res["plan_steps"], 1)
        self.assertEqual(ht.call_args[0][0], "cu_batch")

        with patch.dict(
            "os.environ",
            {
                "FAST_CU_VLM_URL": "http://127.0.0.1:8096/v1",
                "FAST_CU_VLM_MODEL": "Qwen4-35B",
                "FAST_CU_VLM_FAST_URL": "http://127.0.0.1:11435/v1",
                "FAST_CU_VLM_FAST_MODEL": "qwen3-vl:4b",
            },
        ):
            st = local_vlm.vlm_status()
            self.assertEqual(st["fast_url"], "http://127.0.0.1:11435/v1")
            self.assertEqual(st["fast_model"], "qwen3-vl:4b")
            seen = []
            with patch(
                "fast_cu.local_vlm._post_chat",
                side_effect=lambda u, p, timeout_s=4.0: (
                    seen.append((u, p["model"])),
                    ({"choices": [{"message": {"content": "YES"}}]}, 10.0),
                )[1],
            ):
                local_vlm.check_with_local_vlm(np.zeros((60, 60, 3), dtype=np.uint8), "Is it dark?")
            self.assertEqual(seen, [("http://127.0.0.1:11435/v1", "qwen3-vl:4b")])

            # 2-pass zoom-in crop on GUI-Owl-1.5-4B (normalized 0..1000 auto-detected)
            with patch.dict("os.environ", {"FAST_CU_VLM_MODEL": "GUI-Owl-1.5-4B-Instruct"}):
                replies = iter(
                    [
                        ({"choices": [{"message": {"content": "500,500"}}]}, 50.0),
                        ({"choices": [{"message": {"content": "250,750"}}]}, 40.0),
                    ]
                )
                with patch("fast_cu.local_vlm._post_chat", side_effect=lambda *_a, **_k: next(replies)):
                    zr = local_vlm.ground_with_local_vlm(np.zeros((500, 1000, 3), dtype=np.uint8), "Button", zoom_pass=True)
            self.assertTrue(zr["ok"])
            self.assertTrue(zr["zoom_pass"])
            self.assertEqual(zr["method"], "local_vlm_2pass")
            self.assertEqual(zr["latency_ms"], 90.0)
            self.assertTrue(zr["normalized_1000"])
