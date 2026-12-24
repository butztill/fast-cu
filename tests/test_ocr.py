"""Reading and finding text."""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from helpers import KWinFreeTestCase, watching_runtime
from PIL import Image, ImageDraw, ImageFont

from fast_cu import grounding, local_vlm
from fast_cu.atspi_tree import AtSpiCache, TreeNode
from fast_cu.batch_helpers import compare_read_values
from fast_cu.grounding import (
    extract_key_values,
    extract_text_lines,
    fuzzy_find_boxes,
    numbers_present,
    ocr_boxes_to_marks,
    parse_tesseract_tsv,
    preprocess_for_ocr,
)
from fast_cu.hybrid import resolve_palette
from fast_cu.input_ctrl import CHAR_NAMES, KEY_ALIASES, NUMPAD_CHAR_MAP
from fast_cu.server import FastCuRuntime
from fast_cu.tess_ffi import _one_openmp_thread, get_tess_engine
from fast_cu.vision import (
    changed_rect,
    compute_dirty_rect,
    compute_frame_diff_ratio,
    render_coord_grid,
    same_pixels,
)


class TestLanguage(unittest.TestCase):
    def test_environment_sets_the_language(self):
        with (
            patch.object(grounding, "_DEFAULT_LANG", None),
            patch.object(grounding, "_FALLBACK_LANG", None),
            patch.dict(os.environ, {"FAST_CU_OCR_LANG": "deu"}),
        ):
            self.assertEqual(grounding.detect_default_lang(), "deu")

    def test_finding_text_uses_the_default_language(self):
        with patch("fast_cu.grounding._run_tesseract_cached", return_value=[("Einstellungen", 10, 10, 50, 12, 90.0)]) as ocr:
            hits = grounding.find_text_in_image(np.zeros((40, 80, 3), dtype=np.uint8), "Einstellungen")
        self.assertEqual(len(hits), 1)
        self.assertEqual(ocr.call_args.kwargs["lang"], "auto")


class TestGrounding(unittest.TestCase):
    def test_tsv_parse_and_fuzzy_match(self):
        sample_tsv = "\n".join(
            [
                "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
                "5\t1\t1\t1\t1\t1\t100\t200\t80\t22\t95\tSpeichern",
                "5\t1\t1\t1\t1\t2\t200\t200\t70\t22\t92\tAbbrechen",
                "5\t1\t1\t1\t2\t1\t100\t250\t60\t20\t90\tDatei",
                "5\t1\t1\t1\t2\t2\t170\t250\t90\t20\t89\texportieren",
            ]
        )
        boxes = parse_tesseract_tsv(sample_tsv)
        self.assertEqual(len(boxes), 4)

        m1 = fuzzy_find_boxes("speichern", boxes)
        self.assertTrue(m1)
        self.assertEqual(m1[0].center, (140, 211))

        m2 = fuzzy_find_boxes("datei exportieren", boxes)
        self.assertTrue(m2)
        self.assertEqual(m2[0].text, "Datei exportieren")


class TestReading(KWinFreeTestCase):
    def test_rx_ry_roi_grid_and_dark_ocr(self):
        # Key aliases & numpad
        for k in ("dot", "comma", "minus", "kpdot", "kpminus", "kpenter"):
            self.assertIn(k, {**CHAR_NAMES, **KEY_ALIASES})
        for ch in "0123456789.-+":
            self.assertIn(ch, NUMPAD_CHAR_MAP)

        # Zero-math rx/ry resolution with crop offset and downscale
        rt = FastCuRuntime()
        frame = np.full((600, 800, 3), 30, dtype=np.uint8)
        rt.capture.inject_frame(frame)
        obs, img = rt.observe(
            {"mode": "roi", "roi": [200, 100, 400, 300], "grid": True, "max_width": 200, "tree": "none", "wait_settled": False}
        )
        self.assertTrue(obs["ok"])
        self.assertIsNotNone(img)
        self.assertEqual(obs["image_meta"]["offset"], [200, 100])
        self.assertAlmostEqual(obs["image_meta"]["scale"], 0.5, places=3)
        pt = rt._resolve_point({"rx": 50, "ry": 25})
        self.assertEqual(pt, (300, 150))

        # Grid overlay modifies dark frame
        gridded = render_coord_grid(frame[:200, :200], offset=(100, 50), step=50)
        self.assertGreater(compute_frame_diff_ratio(frame[:200, :200], gridded), 0.0)

        # Dark-UI preprocessing inverts and 2x upscales
        proc, scale, is_dark = preprocess_for_ocr(frame[:100, :120])
        self.assertTrue(is_dark)
        self.assertEqual(scale, 2.0)
        self.assertEqual(proc.shape, (200, 240))

        # TSV coord_scale reversal
        tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n5\t1\t1\t1\t1\t1\t200\t400\t120\t40\t92\tRotation"
        boxes = parse_tesseract_tsv(tsv, coord_scale=2.0)
        self.assertEqual(boxes[0][:5], ("Rotation", 100, 200, 60, 20))

    def test_ocr_marks_palettes_and_assert_changed(self):
        self.assertEqual(resolve_palette("blender")["combo"], "f3")
        self.assertEqual(resolve_palette("blender_n_panel")["combo"], "n")
        self.assertEqual(resolve_palette("konsole_paste")["combo"], "ctrl+shift+v")

        marks = ocr_boxes_to_marks([("Transform", 10, 20, 80, 20, 91.0)], offset=(2000, 100))
        self.assertEqual(len(marks), 1)
        self.assertEqual(marks[0]["x"], 2010)
        self.assertEqual(marks[0]["y"], 120)
        self.assertEqual(marks[0]["role"], "ocr_label")

        rt = FastCuRuntime()
        base = np.zeros((80, 80, 3), dtype=np.uint8)
        rt.capture.inject_frame(base)
        rt._last_sent_frame = base.copy()

        no_chg = rt.execute_step({"op": "assert_changed", "threshold": 0.01})
        self.assertFalse(no_chg["ok"])

        changed = base.copy()
        changed[10:40, 10:40] = 255
        rt.capture.inject_frame(changed)
        yes_chg = rt.execute_step({"op": "assert_changed", "threshold": 0.01})
        self.assertTrue(yes_chg["ok"])

    def test_ocr_noise_filter_and_anchor_resolve(self):
        raw = [
            ("©", 10, 10, 16, 16, 95.0),  # dropped: non-alnum symbol
            ("M", 30, 10, 14, 14, 90.0),  # dropped: 1-char non-axis
            ("X", 50, 10, 10, 14, 88.0),  # kept: high-conf axis label
            ("low", 70, 10, 30, 14, 40.0),  # dropped: below min_conf=55
            ("Transform", 90, 10, 70, 16, 92.0),  # kept & sorted first by conf
        ]
        marks = ocr_boxes_to_marks(raw, offset=(2000, 100), min_conf=55.0)
        labels = [m["label"] for m in marks]
        self.assertEqual(labels, ["Transform", "X"])

        rt = FastCuRuntime()
        rt._anchors["transform"] = (2200, 440)
        self.assertEqual(rt._resolve_point({"anchor": "transform", "dx": 190, "dy": 35}), (2390, 475))

    def test_universal_kv_parser_and_reading_order_lines(self):
        # Mixed-order OCR word boxes across 2 lines (works for any HUD, panel, or dialog)
        boxes = [
            ("12.5", 130, 100, 40, 16, 90.0),
            ("Position:", 10, 102, 62, 16, 92.0),
            ("-10.25", 76, 101, 48, 16, 88.0),
            ("/", 124, 100, 6, 16, 80.0),
            ("/", 174, 100, 6, 16, 80.0),
            ("-56.0", 184, 100, 44, 16, 91.0),
            ("Location", 10, 130, 60, 16, 93.0),
            ("X:", 72, 130, 16, 16, 90.0),
            ("3.50", 92, 130, 34, 16, 85.0),
        ]
        lines = extract_text_lines(boxes, min_conf=45.0, y_tol=12)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], "Position: -10.25 / 12.5 / -56.0")
        self.assertEqual(lines[1], "Location X: 3.50")

        # Generic auto key:value extraction (no app-specific parser)
        kv = extract_key_values("\n".join(lines))
        self.assertTrue(kv["ok"])
        self.assertEqual(kv["fields"]["position"], "-10.25 / 12.5 / -56.0")
        self.assertEqual(kv["fields"]["location_x"], "3.50")

        # Custom caller-supplied regex patterns
        custom = extract_key_values(
            "\n".join(lines),
            patterns={"coords": r"Position:\s*(-?[\d.]+)\s*/\s*(-?[\d.]+)\s*/\s*(-?[\d.]+)"},
        )
        self.assertTrue(custom["ok"])
        self.assertEqual(custom["fields"]["coords"], ["-10.25", "12.5", "-56.0"])

    def test_compare_read_values(self):
        vals = [0.1, 1.55, 0.8, -90, 0, -20, 0.03, 0.03, 0.2]
        # real OCR of Blender's panel: decimal points and zero rows lost
        ocr = ["Location X 01m", "Y: 155m", "Z 08m", "Rotation X -90\u00b0", "Y", "z -20\u00b0", "Scale X 0.030", "0.030", "0.200"]
        self.assertEqual(compare_read_values(vals, ocr), [])
        bad = [ln.replace("-90", "0") for ln in ocr]  # rotation did not land
        self.assertEqual([m["i"] for m in compare_read_values(vals, bad)], [3])
        self.assertEqual([m["i"] for m in compare_read_values(vals, ocr[:2] + ocr[3:])], [2])


class TestSmallText(unittest.TestCase):
    def test_ocr_stays_on_one_thread(self):
        eng = get_tess_engine("eng")
        if eng is None or not hasattr(eng._lib, "omp_get_max_active_levels"):
            self.skipTest("no libtesseract with OpenMP")
        before = eng._lib.omp_get_max_active_levels()
        with _one_openmp_thread(eng._lib):
            self.assertEqual(eng._lib.omp_get_max_active_levels(), 0)
        self.assertEqual(eng._lib.omp_get_max_active_levels(), before)

        lib, seen = eng._lib, []

        class Spy:
            def __getattr__(self, name):
                return getattr(lib, name)

            def TessBaseAPIRecognize(self, *args):
                seen.append(lib.omp_get_max_active_levels())
                return lib.TessBaseAPIRecognize(*args)

        with patch.object(eng, "_lib", Spy()):
            eng.recognize_gray(np.full((60, 200), 255, np.uint8))
        self.assertEqual(seen, [0])

    def test_small_text_changes_are_not_read_from_the_cache(self):
        if not grounding.tesseract_available():
            self.skipTest("tesseract is not installed")
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 14)
        except OSError:
            self.skipTest("DejaVu Sans is not installed")

        def page(text):
            img = Image.new("RGB", (900, 700), (250, 250, 250))
            ImageDraw.Draw(img).text((60, 120), text, font=font, fill=(30, 30, 30))
            return np.array(img)

        a, b = page("Step 1 of 9"), page("Step 7 of 9")
        self.assertIsNone(compute_dirty_rect(a, b))  # thin strokes: this one misses the change
        self.assertIsNotNone(changed_rect(a, b))
        self.assertFalse(same_pixels(a, b))
        self.assertIsNone(changed_rect(a, a.copy()))
        grounding._OCR_CACHE.clear()
        grounding._INCR_STATE.clear()
        self.assertIn("1", grounding.ocr_read_text(a)["text"])
        self.assertIn("7", grounding.ocr_read_text(b)["text"])
        local_vlm._ENC_CACHE.clear()
        self.assertIsNot(local_vlm._encode_aligned_cached(a, None), local_vlm._encode_aligned_cached(b, None))
        rt = watching_runtime()
        rt.capture.inject_frame(a)
        rt.observe({"mode": "dirty", "tree": "none", "wait_settled": False})
        rt.capture.inject_frame(b)
        res, img = rt.observe({"mode": "dirty", "tree": "none", "wait_settled": False})
        self.assertIsNotNone(img, res)
        self.assertIn("frame_age_ms", res)

    def _table(self, cells, *, dark=False, size=14, ink=None):
        """A picture of a table: `cells` are (x, y, text)."""

        if not grounding.tesseract_available():
            self.skipTest("tesseract is not installed")
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            self.skipTest("DejaVu Sans is not installed")
        img = Image.new("RGB", (900, 600), (24, 24, 28) if dark else (255, 255, 255))
        draw = ImageDraw.Draw(img)
        for x, y, text in cells:
            draw.text((x, y), text, font=font, fill=ink or ((225, 225, 225) if dark else (60, 60, 65)))
        for cache in (grounding._OCR_CACHE, grounding._INCR_STATE, grounding._READ_IN_PARTS):
            cache.clear()
        return img, draw

    def test_read_text_finds_single_digits_in_table_cells(self):
        names = ["Bericht", "Notizen", "Entwurf", "Rechnung", "Musik", "Projekt", "Archiv", "Backup", "Vorlage", "Kalender"]
        cells = [
            cell
            for i, name in enumerate(names)
            for cell in ((20, 20 + 50 * i, name), (300, 20 + 50 * i, str(137 + i)), (500, 20 + 50 * i, str(i)))
        ]
        for dark in (False, True):
            with self.subTest(dark=dark):
                img, _draw = self._table(cells, dark=dark)
                lines = grounding.ocr_read_text(np.array(img))["lines"]
                self.assertEqual(lines, [f"{name} {137 + i} {i}" for i, name in enumerate(names)])

    def test_read_text_does_not_take_icons_for_digits(self):
        img, draw = self._table([(20, 20, "Bericht"), (20, 70, "Notizen"), (20, 120, "Entwurf"), (20, 170, "Musik")])
        ink = (60, 60, 65)
        draw.ellipse((300, 21, 313, 34), outline=ink, width=2)
        draw.rectangle((300, 71, 312, 83), outline=ink, width=2)
        draw.line((306, 120, 306, 135), fill=ink, width=2)
        draw.polygon([(300, 171), (300, 184), (311, 177)], fill=ink)
        self.assertEqual(grounding.ocr_read_text(np.array(img))["lines"], ["Bericht", "Notizen", "Entwurf", "Musik"])

    def test_a_lone_digit_that_is_read_in_two_ways_is_left_out(self):
        image = np.full((60, 60, 3), 255, dtype=np.uint8)
        cases = [
            ([("7", 90.0)], [("7", 80.0)], [("", 0.0)], ["7"]),
            ([("2", 92.0)], [("7", 60.0)], [("2", 90.0)], []),
            ([("2", 92.0)], [("", 0.0)], [("", 0.0)], []),
        ]
        for *readings, expected in cases:
            with (
                self.subTest(readings=readings),
                patch("fast_cu.grounding._find_lone_digits", return_value=[(20, 20, 8, 12)]),
                patch("fast_cu.grounding._read_three_times", side_effect=readings),
            ):
                self.assertEqual([b[0] for b in grounding._lone_digits(image, [])], expected)

    def test_read_text_reads_small_gray_dates_on_a_light_page(self):
        dates = ["17. Nov., 17:48", "3. Dez., 09:05", "21. Dez., 20:31", "9. Okt., 08:16"]
        img, _draw = self._table([(20, 20 + 60 * i, date) for i, date in enumerate(dates)], size=11, ink=(117, 118, 123))
        small = cv2.resize(np.array(img), None, fx=0.9, fy=0.9, interpolation=cv2.INTER_AREA)  # a scaled screen
        self.assertEqual(grounding.ocr_read_text(small)["lines"], dates)

    def test_text_missed_in_a_partial_reading_is_found_by_a_full_one(self):
        before = np.full((800, 1200, 3), 255, dtype=np.uint8)
        after = before.copy()
        after[200:230, 60:200] = 0
        engine = MagicMock()
        # The strip with the change comes back empty, the whole picture has the word.
        engine.recognize_gray.side_effect = lambda gray, **_kw: [("Folder", 60, 200, 60, 20, 90.0)] if gray.shape[0] >= 800 else []
        for cache in (grounding._OCR_CACHE, grounding._INCR_STATE, grounding._READ_IN_PARTS):
            cache.clear()
        with (
            patch("fast_cu.tess_ffi.get_tess_engine", return_value=engine),
            patch("fast_cu.grounding.detect_fallback_lang", return_value=None),
        ):
            grounding._run_tesseract_cached(before, "auto", 20.0, roi_key=(0, 0))

            def _find(**kw):
                return grounding.find_text_in_image(after, "Folder", allow_tophat=False, **kw)

            self.assertEqual(_find(), [])
            self.assertEqual(len(_find(full=True)), 1)
            self.assertEqual(len(_find()), 1)  # the better reading stays
            reads = engine.recognize_gray.call_count
            _find(full=True)
            self.assertEqual(engine.recognize_gray.call_count, reads)  # everything has been read already

    def test_numbers_must_match_exactly(self):
        def boxes(text):
            return [(w, i * 50, 0, 40, 12, 90.0) for i, w in enumerate(text.split())]

        for query, shown in (
            ("Status 119", "Status 118"),
            ("Status 11", "Status 118"),
            ("5", "15"),
            ("Total 1", "Total 1.5"),
            ("Total 1.5", "Total 15"),
            ("19", "1,119"),
        ):
            self.assertEqual(fuzzy_find_boxes(query, boxes(shown), min_score=0.1), [], (query, shown))
        for query, shown in (
            ("Status 119", "Status 119"),
            ("Status 119", "Statvs 119."),
            ("119", "id:119/200"),
            ("10", "10px"),
            ("Schritt 7", "Schr1tt (7)"),
            ("Speichern", "Speichem"),
            ("v1.6", "v1.6"),
        ):
            self.assertTrue(fuzzy_find_boxes(query, boxes(shown), min_score=0.5), (query, shown))
        self.assertTrue(numbers_present("no digits", "anything"))
        nodes = [TreeNode(key=str(i), index=i, role="list item", name=n) for i, n in enumerate(("Item 10", "Item 1 (new)"))]
        self.assertEqual([n.name for n in AtSpiCache().find_semantic("Item 1", nodes=nodes)], ["Item 1 (new)"])
