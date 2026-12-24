"""Behaviour of single steps on rendered pictures with real OCR: which word is clicked, what is read again, what stops."""

from __future__ import annotations

import socket
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fast_cu import grounding, local_vlm, vision
from fast_cu.atspi_tree import AtSpiCache, TreeNode
from fast_cu.policy import Denied
from fast_cu.runtime import FastCuRuntime
from fast_cu.servo import servo_scroll_to
from fast_cu.skills import SkillStore
from fast_cu.ui_map import UiMapStore

_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_RIGHT_HALF = {"app_id": "kate", "caption": "doc", "x": 800, "y": 0, "w": 800, "h": 900, "active": True}
_UNGUARDED = {"require_window": False, "unguarded_reason": "test"}


def _screen(*texts: tuple[str, int, int]) -> np.ndarray:
    picture = Image.new("RGB", (1600, 900), (245, 245, 245))
    try:
        font = ImageFont.truetype(_FONT, 18)
    except OSError:
        font = ImageFont.load_default(18)
    draw = ImageDraw.Draw(picture)
    for text, x, y in texts:
        draw.text((x, y), text, fill=(20, 20, 20), font=font)
    return np.asarray(picture).copy()


def _clear_ocr() -> None:
    for cache in (grounding._OCR_CACHE, grounding._OCR_FB_CACHE, grounding._INCR_STATE):
        cache.clear()


class _StepTest(unittest.TestCase):
    def setUp(self):
        _clear_ocr()
        self.rt = FastCuRuntime()
        self.rt.policy.confirm = False
        self.rt.ui_map = UiMapStore(Path(tempfile.mkdtemp()) / "map.json")
        self.clicks: list[tuple[int, int]] = []
        self.rt.uinput.move_and_click = self._click

    def _click(self, x, y, button="left", count=1, **_kw):
        self.clicks.append((x, y))
        return {"ok": True, "x": x, "y": y}

    def show(self, *texts):
        self.rt.capture.inject_frame(_screen(*texts))


@unittest.skipUnless(grounding.tesseract_available(), "needs tesseract")
class TestFindingText(_StepTest):
    def test_active_window_wins_over_the_same_word_elsewhere(self):
        self.show(("Save", 100, 100), ("Save", 1000, 500), ("Menu", 100, 700))
        with (
            patch("fast_cu.deps.active_window_kwin", return_value=_RIGHT_HALF),
            patch("fast_cu.deps.list_windows_kwin", return_value=[_RIGHT_HALF]),
        ):
            for op in ("click_text", "smart_click"):
                res, _ = self.rt.handle_tool("cu_batch", {"steps": [{"op": op, "text": "Save", "learn": False}], "require_window": "kate"})
                self.assertTrue(res["ok"], res)
                self.assertGreater(self.clicks[-1][0], 800, op)
            # popups may reach out of the window, so the rest of the screen still counts
            self.assertTrue(self.rt.click_text({"text": "Menu"})["ok"])
            self.assertLess(self.clicks[-1][0], 800)
            # occurrence numbers keep counting on the whole screen
            self.rt.click_text({"text": "Save", "occurrence": 0})
            self.assertLess(self.clicks[-1][0], 800)

    def test_exact_text_in_a_menu_wins_over_similar_text_in_the_window(self):
        with patch("fast_cu.deps.active_window_kwin", return_value=_RIGHT_HALF):
            self.show(("Zebra", 900, 100), ("Hold", 960, 100), ("Zebra tools", 300, 400))
            self.assertTrue(self.rt.click_text({"text": "Zebra tools", "dx": 1})["ok"])
            self.assertLess(self.clicks[-1][0], 800)
            # something similar elsewhere is no reason to leave the window
            self.show(("Zebra", 900, 100), ("Hold", 960, 100), ("Zebra", 300, 400), ("Hold", 360, 400))
            self.assertTrue(self.rt.click_text({"text": "Zebra tools", "dx": 1})["ok"])
            self.assertGreater(self.clicks[-1][0], 800)

    def test_menu_next_to_the_window_is_read_without_the_whole_screen(self):
        self.show(("Zebra", 900, 100), ("Hold", 960, 100), ("Zebra tools", 640, 400))
        seen = []

        def find(image, query, roi=None, **kw):
            seen.append(roi)
            return grounding.find_text_in_image(image, query, roi=roi, **kw)

        with patch("fast_cu.deps.active_window_kwin", return_value=_RIGHT_HALF), patch("fast_cu.deps.find_text_in_image", find):
            self.assertTrue(self.rt.click_text({"text": "Zebra tools", "dx": 1})["ok"])
        self.assertTrue(640 < self.clicks[-1][0] < 800, self.clicks)
        self.assertNotIn(None, seen)

    def test_second_reading_is_limited_to_where_it_can_find_something(self):
        page = _screen(*(("plain words in a paragraph", 50, y) for y in range(50, 800, 30)))
        self.assertIsNone(grounding._areas_for_tophat(page))
        page[400:436, 900:1020] = (33, 120, 220)
        areas = grounding._areas_for_tophat(page)
        self.assertTrue((areas[:, :800] == 255).all())
        self.assertTrue((areas[404:432, 904:1016] == (33, 120, 220)).all())
        page[600:615, 900:990] = (200, 60, 50)  # a small button that touches a frame line
        page[600, 700:1500] = 40
        self.assertTrue((grounding._areas_for_tophat(page)[602:613, 904:986] == (200, 60, 50)).all())
        dark = 255 - page
        self.assertIs(grounding._areas_for_tophat(dark), dark)

    @unittest.skipUnless(Path(_FONT).exists(), "needs DejaVu Sans")
    def test_light_menu_on_a_dark_screen(self):
        font = ImageFont.truetype(_FONT, 13)
        for left in (300, 701):  # the menu opens in one place, then in another
            picture = Image.new("RGB", (1920, 1080))
            draw = ImageDraw.Draw(picture)
            draw.rectangle((left, 300, left + 190, 395), fill=(239, 239, 239))
            draw.rectangle((900, 600, 1300, 800), fill=(239, 239, 239))
            for text, x, y in (
                ("Open file", left + 28, 306),
                ("Zebra tools", left + 28, 335),
                ("Rename all", left + 28, 364),
                ("Zebra", 930, 620),
                ("Hold", 1100, 620),
            ):
                draw.text((x, y), text, fill=(35, 38, 41), font=font)
            hits = grounding.find_text_in_image(np.asarray(picture).copy(), "Rename all")
        self.assertEqual(hits[0].text, "Rename all")
        self.assertAlmostEqual(hits[0].center[1], 372, delta=6)

    def test_smart_click_offset_is_added_once(self):
        self.show(("Width", 100, 100), ("120", 300, 100))
        for _ in range(4):  # the spot counts as learned after two clicks
            res = self.rt.execute_step({"op": "smart_click", "text": "Width", "dx": 190, "allow_vlm": False})
        self.assertEqual(res["source"], "ui_map")
        self.assertEqual(len(set(self.clicks)), 1, self.clicks)

    def test_smart_click_offset_from_a_remembered_spot(self):
        self.show(("Width", 100, 100))
        for _ in range(2):
            self.rt.execute_step({"op": "remember_ui", "key": "w", "x": 120, "y": 110})
        self.rt.execute_step({"op": "smart_click", "key": "w", "dx": 50, "allow_vlm": False})
        self.assertEqual(self.clicks, [(170, 110)])

    def test_set_fields_does_not_reuse_a_label_that_moved(self):
        self.rt.uinput.press_combo = lambda _combo: {"ok": True}
        self.rt.type_text = lambda _args: {"ok": True}
        step = {"op": "set_fields", "label": "Width", "values": ["5"], "check_change": False}
        self.show(("Width", 100, 100))
        self.rt.execute_step(step)
        self.assertTrue(self.rt.execute_step(step).get("label_cache_hit"))
        self.show(("Width", 100, 300), ("Height", 100, 100))
        self.assertFalse(self.rt.execute_step(step).get("label_cache_hit"))
        self.assertGreater(self.clicks[-1][1], 300)

    def test_phrases_survive_an_update_elsewhere(self):
        for y in range(100, 108):  # word tops differ by a few pixels within the line
            _clear_ocr()
            line = ("Status some Text Go", 100, y)
            grounding.find_text_in_image(_screen(line), "some Text", allow_tophat=False)
            hits = grounding.find_text_in_image(_screen(line, ("9", 400, 600)), "some Text", allow_tophat=False)
            self.assertTrue(hits, f"y={y}")

    def test_one_picture_is_read_once_whatever_the_confidence_limit(self):
        img = _screen(("Save", 1000, 100))
        self.rt.capture.inject_frame(img)
        with (
            patch.object(grounding, "preprocess_for_ocr", wraps=grounding.preprocess_for_ocr) as runs,
            patch("fast_cu.deps.active_window_kwin", return_value=_RIGHT_HALF),
        ):
            self.rt.prefetch.start(self.rt, sync=True)
            self.assertTrue(grounding.find_text_in_image(img, "Save", roi=[800, 0, 800, 900]))
            self.assertEqual(runs.call_count, 1)
            # read_text looks at a light page more closely, once, and the others then use that reading
            for _ in range(2):
                self.assertIn("Save", grounding.ocr_read_text(img, roi=[800, 0, 800, 900])["text"])
                self.assertTrue(grounding.find_text_in_image(img, "Save", roi=[800, 0, 800, 900]))
        self.assertEqual(runs.call_count, 2)

    def test_a_dark_picture_is_read_once_for_read_text_too(self):
        img = 255 - _screen(("Save", 100, 100))
        _clear_ocr()
        with patch.object(grounding, "preprocess_for_ocr", wraps=grounding.preprocess_for_ocr) as runs:
            self.assertTrue(grounding.find_text_in_image(img, "Save", allow_tophat=False))
            self.assertIn("Save", grounding.ocr_read_text(img)["text"])
        self.assertEqual(runs.call_count, 1)

    def test_highlight_by_text(self):
        self.show(("Save", 100, 100))
        rect = self.rt.execute_step({"op": "highlight", "text": "Save"})["rect"]
        self.assertAlmostEqual(rect[0], 100, delta=5)

    def test_wait_for_text_reads_each_frame_once(self):
        self.show(("Save", 100, 100))
        with patch("fast_cu.deps.find_text_in_image", return_value=[]) as find:
            self.rt.execute_step({"op": "wait_for_text", "text": "Done", "timeout_ms": 300, "poll_ms": 25})
        self.assertEqual(find.call_count, 1)


class TestShortWords(unittest.TestCase):
    def test_short_words_stand_alone(self):
        def found(query, text):
            return bool(grounding.fuzzy_find_boxes(query, [(text, 0, 0, 9, 9, 90.0)]))

        for query, text in (("OK", "Bookmarks"), ("No", "Now"), ("No", "Notes"), ("On", "Icon")):
            self.assertFalse(found(query, text), (query, text))
        for query, text in (("OK", "OK."), ("No", "(No)"), ("kg", "12kg"), ("Save", "Unsaved"), ("设置", "打开设置页")):
            self.assertTrue(found(query, text), (query, text))
        nodes = [TreeNode("a", 0, "push button", "Bookmarks"), TreeNode("b", 1, "push button", "OK, close")]
        self.assertEqual([n.name for n in AtSpiCache().find_semantic(text="ok", nodes=nodes)], ["OK, close"])


class TestStepErrors(_StepTest):
    def test_batch_reports_what_ran_before_an_error(self):
        self.show()
        bad = {"op": "click", "x": "abc", "y": 5}
        good = {"op": "click", "x": 5, "y": 5}
        res, _ = self.rt.handle_tool("cu_batch", {"steps": [good, bad, good], **_UNGUARDED})
        self.assertEqual((res["ok"], res["ran"], len(self.clicks)), (False, 2, 1))
        self.assertIn("ValueError", res["steps"][-1]["result"]["error"])

    def test_refused_step_ends_the_batch(self):
        self.show()

        def refuse(**_kw):
            raise Denied("not allowed")

        self.rt.uinput.scroll = refuse
        steps = [{"op": "click", "x": 5, "y": 5}, {"op": "scroll", "x": 5, "y": 5, "dy": 1}, {"op": "click", "x": 9, "y": 9}]
        res, _ = self.rt.handle_tool("cu_batch", {"steps": steps, "stop_on_error": False, "observe_end": "full", **_UNGUARDED})
        self.assertEqual((res["denied"], res["error"], res["ran"]), (True, "not allowed", 2))
        self.assertNotIn("observation", res)
        self.assertEqual(self.clicks, [(5, 5)])

        store = SkillStore(Path(tempfile.mkdtemp()))
        store.save("s", steps)
        res = store.run("s", {}, self.rt.execute_step)
        self.assertEqual((res["denied"], res["failed_step"], len(res["completed"])), (True, 1, 1))

    def test_skill_expands_repeat(self):
        store = SkillStore(Path(tempfile.mkdtemp()))
        store.save("s", [{"op": "repeat", "steps": [{"op": "click", "x": "$x", "y": "{row}"}], "each": [{"x": 1}, {"x": 2}]}])
        self.assertTrue(store.run("s", {"row": 7}, self.rt.execute_step)["ok"])
        self.assertEqual(self.clicks, [(1, 7), (2, 7)])

    def test_cancel_ends_a_held_click(self):
        self.show()
        threading.Timer(0.1, lambda: self.rt.epoch.cancel("test")).start()
        t0 = time.monotonic()
        res, _ = self.rt.handle_tool("cu_click", {"button": "left", "hold_ms": 3000, "count": 5, **_UNGUARDED})
        self.assertTrue(res.get("cancelled"))
        self.assertLess(time.monotonic() - t0, 1.0)


class TestWaitingAndRetries(unittest.TestCase):
    def test_scroll_target_is_reported_where_it_comes_to_rest(self):
        t_scroll = [0.0]

        class Capture:
            def get_latest(self):  # the list glides for 0.2 s after each wheel step
                moved = min(1.0, (time.monotonic() - t_scroll[0]) / 0.2) if t_scroll[0] else 0.0
                img = np.zeros((300, 100, 3), np.uint8)
                if moved > 0:
                    y = 250 - int(200 * moved)
                    img[y : y + 20, 20:80] = 255
                return types.SimpleNamespace(image=img, seq=int(time.monotonic() * 1000))

        def scroll(**_kw):
            t_scroll[0] = time.monotonic()
            return {"ok": True}

        def find(img, *_a, **_kw):
            ys = np.flatnonzero(img[:, 50, 0])
            return [types.SimpleNamespace(text="Row", score=1.0, center=(50, int(ys.mean())))] if ys.size else []

        res = servo_scroll_to(Capture(), types.SimpleNamespace(scroll=scroll), find_text_fn=find, text="Row")
        self.assertTrue(res["ok"])
        self.assertAlmostEqual(res["match"]["cy"], 59, delta=1)

    def test_scrolling_does_not_run_past_the_target(self):
        moves = []  # the page glides 200 px per wheel step, in view are 300 px

        def position():
            return sum(200 * min(1.0, (time.monotonic() - t) / 0.2) for t in moves)

        class Capture:
            def get_latest(self):
                img = np.zeros((300, 100, 3), np.uint8)
                img[:, 90, 0] = (np.arange(300) + int(position())) % 251
                y = 450 - int(position())
                if 0 <= y < 280:
                    img[y : y + 20, 20:80] = 255
                return types.SimpleNamespace(image=img, seq=int(time.monotonic() * 1000))

        def scroll(**_kw):
            moves.append(time.monotonic())
            return {"ok": True}

        def find(img, *_a, **_kw):
            ys = np.flatnonzero(img[:, 50, 0])
            return [types.SimpleNamespace(text="Row", score=1.0, center=(50, int(ys.mean())))] if ys.size else []

        res = servo_scroll_to(Capture(), types.SimpleNamespace(scroll=scroll), find_text_fn=find, text="Row")
        self.assertTrue(res["ok"], res)
        self.assertEqual((res["scrolls"], res["match"]["cy"]), (1, 259))

    def test_local_model_timeout_is_not_doubled(self):
        with socket.socket() as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(5)
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                local_vlm._post_chat(f"http://127.0.0.1:{srv.getsockname()[1]}/v1", {}, timeout_s=0.4)
            self.assertLess(time.monotonic() - t0, 0.7)

    def test_unmatched_layout_is_not_asked_for_every_time(self):
        ui = FastCuRuntime().uinput
        answer = types.SimpleNamespace(
            returncode=0, stdout='{"outputs": [{"connected": true, "enabled": true, "size": {"width": 1920, "height": 1080}}]}'
        )
        with (
            patch("fast_cu.input_ctrl.shutil.which", return_value="/usr/bin/kscreen-doctor"),
            patch("fast_cu.input_ctrl.subprocess.run", return_value=answer) as run,
        ):
            for _ in range(3):
                self.assertFalse(ui.detect_kde_layout(700, 500))
            self.assertEqual(run.call_count, 1)
            self.assertTrue(ui.detect_kde_layout(1920, 1080))


class TestFasterVersionsAgree(unittest.TestCase):
    def test_changed_pixels_and_find_color(self):
        rng = np.random.default_rng(0)
        for shape in ((50, 70, 3), (50, 70, 4), (640, 700, 3)):
            a = rng.integers(0, 256, shape, np.uint8)
            b = np.clip(a.astype(int) + rng.integers(-16, 17, shape), 0, 255).astype(np.uint8)
            for limit in (0, 12):
                want = np.count_nonzero(np.any(np.abs(a.astype(int) - b) > limit, axis=2))
                self.assertEqual(vision.count_changed_pixels(a, b, limit), want)
        rt = FastCuRuntime()
        img = rng.integers(0, 256, (200, 300, 3), np.uint8)
        rt.capture.inject_frame(img)
        for color, tol in (((250, 5, 128), 30), ((0, 0, 0), 60)):
            want = np.count_nonzero(np.all(np.abs(img[20:170, 10:210].astype(int) - color) <= tol, axis=2))
            res = rt.execute_step({"op": "find_color", "hex": bytes(color).hex(), "tol": tol, "roi": [10, 20, 200, 150]})
            self.assertEqual(res["total_count"], want)


if __name__ == "__main__":
    unittest.main()
