"""Unit tests for fast-cu core modules (no desktop mutation, no portal popup)."""

from __future__ import annotations

import json
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from fast_cu.atspi_tree import TreeNode, compute_tree_diff, nodes_to_marks
from fast_cu.grounding import fuzzy_find_boxes, parse_tesseract_tsv
from fast_cu.hybrid import dbus_action, resolve_palette
from fast_cu.server import FastCuRuntime, handle_jsonrpc
from fast_cu.settings import Settings
from fast_cu.skills import SkillStore
from fast_cu.vision import (
    Mark,
    compute_dirty_rect,
    compute_frame_diff_ratio,
    crop_rect,
    encode_jpeg_base64,
    render_som_overlay,
    wait_until_settled,
)


_ACCESS_PATCHES: list = []
_TMP_FILES: list[Path] = []


def setUpModule():
    """Tests must never reach the real desktop: no /dev/uinput (so no real key or mouse events), no real window raising,
    no screen capture, EIS, AT-SPI, KWin/Klipper D-Bus or writes to the overlay's state files."""
    import os
    import shutil
    from unittest.mock import patch

    real_access = os.access
    real_which = shutil.which
    tmp_pause = Path(tempfile.gettempdir()) / f"fast_cu_test_pause_{os.getpid()}"
    tmp_status = Path(tempfile.gettempdir()) / f"fast_cu_test_status_{os.getpid()}"
    for f in (tmp_pause, tmp_status):
        f.unlink(missing_ok=True)
    tmp_highlight = Path(tempfile.gettempdir()) / f"fast_cu_test_highlight_{os.getpid()}"
    # older tests run unguarded batches; TestPolicy covers the defaults
    tmp_policy = Path(tempfile.gettempdir()) / f"fast_cu_test_policy_{os.getpid()}.toml"
    tmp_policy.write_text("allow_unguarded = true\n")
    _TMP_FILES.extend([tmp_pause, tmp_status, tmp_highlight, Path(tempfile.gettempdir()) / f"fast_cu_test_policy_{os.getpid()}.toml"])
    _ACCESS_PATCHES.extend([
        patch.dict(os.environ, {"FAST_CU_POLICY": str(tmp_policy), "FAST_CU_SETTINGS": str(tmp_policy.with_name(f"fast_cu_test_{os.getpid()}_settings.json"))}),
        patch("fast_cu.deps.ask_user", return_value=False),
        patch("fast_cu.deps.CONFIRM_LOCK", Path(str(tmp_status) + ".confirm")),
        patch("os.access", side_effect=lambda p, m, *a, **k: False if str(p) == "/dev/uinput" else real_access(p, m, *a, **k)),
        patch("fast_cu.deps.focus_window_kwin", return_value={}),
        patch("fast_cu.kwin_bridge.focus_window_kwin", return_value={}),
        patch("fast_cu.safety.PAUSE_FILE", tmp_pause),
        patch("fast_cu.safety.STATUS_FILE", tmp_status),
        patch("fast_cu.capture.PipeWireFrameCache.start", return_value=False),
        patch("fast_cu.eis_input.EisPointer.start", return_value=False),
        patch("fast_cu.atspi_tree.AtSpiCache._ensure_atspi", return_value=None),
        patch("fast_cu.kwin_bridge._get_bus_and_iface", side_effect=RuntimeError("no D-Bus in tests")),
        patch("fast_cu.kwin_bridge._qdbus_bin", return_value=None),
        patch("fast_cu.hybrid._get_klipper_bus", side_effect=RuntimeError("no D-Bus in tests")),
        patch("fast_cu.hybrid._qdbus_bin", return_value=None),
        patch("fast_cu.server.FastCuRuntime._emit_cursor_event"),
        patch("shutil.which", side_effect=lambda c, *a, **k: None if c in {"kscreen-doctor", "wl-copy", "wl-paste"} else real_which(c, *a, **k)),
        patch("fast_cu.fast_start.HIGHLIGHT_FILE", tmp_highlight),
    ])
    from evdev import ecodes

    class _FakeDev:
        def write(self, *a): pass
        def syn(self): pass
        def close(self): pass

    def _fake_open(self):  # writes go nowhere; the real devices are never created
        self._ui = self._ui or _FakeDev()
        self._rel_ui = self._rel_ui or _FakeDev()
        self._ecodes = ecodes
        return True

    _ACCESS_PATCHES.extend([
        patch("fast_cu.input_ctrl.UInputController._ensure_open", _fake_open),
        patch("fast_cu.input_ctrl.UInputController._ensure_rel_open", _fake_open),
    ])
    for p in _ACCESS_PATCHES:
        p.start()


def tearDownModule():
    for p in _ACCESS_PATCHES:
        p.stop()
    for f in _TMP_FILES:
        f.unlink(missing_ok=True)
    _TMP_FILES.clear()


class TestVision(unittest.TestCase):
    def test_dirty_rect_none_when_identical(self):
        img = np.zeros((200, 300, 3), dtype=np.uint8)
        self.assertIsNone(compute_dirty_rect(img, img.copy()))
        self.assertEqual(compute_frame_diff_ratio(img, img.copy()), 0.0)

    def test_dirty_rect_detects_changed_box(self):
        a = np.zeros((200, 300, 3), dtype=np.uint8)
        b = a.copy()
        b[50:90, 100:160] = 255
        rect = compute_dirty_rect(a, b, pad=10)
        self.assertIsNotNone(rect)
        assert rect is not None
        self.assertLessEqual(rect.x, 100)
        self.assertLessEqual(rect.y, 50)
        self.assertGreaterEqual(rect.x + rect.w, 160)
        self.assertGreaterEqual(rect.y + rect.h, 90)
        cropped = crop_rect(b, rect)
        self.assertEqual(cropped.shape[:2], (rect.h, rect.w))

    def test_wait_until_settled_detects_animation_end(self):
        frames = [
            np.full((60, 60, 3), 0, dtype=np.uint8),
            np.full((60, 60, 3), 80, dtype=np.uint8),
            np.full((60, 60, 3), 160, dtype=np.uint8),
            np.full((60, 60, 3), 220, dtype=np.uint8),
            np.full((60, 60, 3), 220, dtype=np.uint8),
            np.full((60, 60, 3), 220, dtype=np.uint8),
        ]
        idx = [0]

        def _get():
            f = frames[min(idx[0], len(frames) - 1)]
            idx[0] += 1
            return f

        res = wait_until_settled(_get, baseline=frames[0], stable_ms=30, timeout_ms=500, poll_ms=15)
        self.assertTrue(res["settled"])
        self.assertTrue(res["changed"])

    def test_som_overlay_and_jpeg_encode(self):
        img = np.full((300, 400, 3), 30, dtype=np.uint8)
        marks = [Mark(id=1, x=20, y=40, w=80, h=30, label="Save", role="push button")]
        overlaid, meta = render_som_overlay(img, marks)
        self.assertEqual(len(meta), 1)
        self.assertEqual(meta[0]["cx"], 60)
        self.assertEqual(meta[0]["cy"], 55)
        self.assertGreater(compute_frame_diff_ratio(img, overlaid), 0.0)
        enc = encode_jpeg_base64(overlaid, quality=70, max_width=200)
        self.assertEqual(enc["mime_type"], "image/jpeg")
        self.assertEqual(enc["width"], 200)
        self.assertGreater(enc["bytes"], 100)


class TestAtSpiDiff(unittest.TestCase):
    def test_tree_diff_and_marks(self):
        n1 = TreeNode(key="0.0:push button:OK", index=0, role="push button", name="OK", states=["enabled"], bounds=(10, 10, 60, 24))
        n2 = TreeNode(key="0.1:entry:Search", index=1, role="entry", name="Search", states=["enabled", "editable"], bounds=(10, 50, 180, 28))
        n2_changed = TreeNode(key="0.1:entry:Search", index=1, role="entry", name="Search", text="hello", states=["enabled", "editable", "focused"], bounds=(10, 50, 180, 28))
        n3 = TreeNode(key="0.2:push button:Cancel", index=2, role="push button", name="Cancel", states=["enabled"], bounds=(80, 10, 70, 24))

        diff = compute_tree_diff([n1, n2], [n2_changed, n3])
        self.assertEqual(len(diff["added"]), 1)
        self.assertEqual(diff["added"][0]["n"], "Cancel")
        self.assertEqual(len(diff["changed"]), 1)
        self.assertEqual(diff["changed"][0]["n"], "Search")
        self.assertEqual(len(diff["removed"]), 1)
        self.assertIn("OK", diff["removed"][0])

        marks = nodes_to_marks([n1, n2])
        self.assertEqual(len(marks), 2)
        self.assertEqual(marks[0].id, 1)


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


class TestSkillsAndHybrid(unittest.TestCase):
    def test_skill_save_run_and_failure_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            store = SkillStore(Path(td))
            saved = store.save(
                "Export PDF",
                steps=[
                    {"op": "command_palette", "target": "kde"},
                    {"op": "click_text", "text": "{btn}"},
                ],
                description="Export current doc",
            )
            self.assertTrue(saved["ok"])
            self.assertEqual(len(store.list_skills()), 1)

            seen = []

            def _exec(step):
                seen.append(step)
                return {"ok": True}

            ok_res = store.run("export_pdf", {"btn": "Export"}, _exec)
            self.assertTrue(ok_res["ok"])
            self.assertEqual(seen[1]["text"], "Export")

            def _fail_second(step):
                if step["op"] == "click_text":
                    return {"ok": False, "error": "button missing"}
                return {"ok": True}

            fail_res = store.run("export_pdf", {"btn": "Export"}, _fail_second)
            self.assertFalse(fail_res["ok"])
            self.assertEqual(fail_res["failed_step"], 1)
            self.assertIn("hint", fail_res)

    def test_hybrid_palettes_and_allowlist(self):
        self.assertEqual(resolve_palette("kde")["combo"], "ctrl+alt+i")
        self.assertEqual(resolve_palette("krunner")["combo"], "alt+space")
        bad = dbus_action("rm_rf")
        self.assertFalse(bad["ok"])


class TestServerJsonRpc(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch

        p = patch("fast_cu.deps.list_windows_kwin", return_value=[])  # no real KWin: guard falls back to the patched watcher value
        p.start()
        self.addCleanup(p.stop)

    def test_initialize_list_and_status(self):
        rt = FastCuRuntime()
        init_resp = handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}, rt)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "fast-cu")

        tools_resp = handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, rt)
        names = [t["name"] for t in tools_resp["result"]["tools"]]
        for expected in ("cu_observe", "cu_batch", "cu_dbus", "cu_skill_run", "cu_pause"):
            self.assertIn(expected, names)
        for hidden in ("cu_move_rel", "cu_drag_relative", "cu_command_palette", "cu_resume"):
            self.assertNotIn(hidden, names)
        for hidden in ("cu_click", "cu_type", "cu_key", "cu_click_text"):  # covered by cu_batch, callable but unlisted
            self.assertNotIn(hidden, names)

        status_resp = handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "cu_status", "arguments": {}}},
            rt,
        )
        self.assertFalse(status_resp["result"]["isError"])
        data = json.loads(status_resp["result"]["content"][0]["text"])
        self.assertIn("pipewire", data)

    def test_multimonitor_mapping(self):
        from fast_cu.input_ctrl import UInputController, UINPUT_MAX

        ui = UInputController()
        ui.set_monitor_mapping(
            desktop_w=3968,
            desktop_h=1152,
            offset_x=1920,
            offset_y=0,
            logical_w=2048,
            logical_h=1152,
            capture_w=2560,
            capture_h=1440,
        )
        ax, ay = ui._to_abs(0, 0)
        self.assertAlmostEqual(ax, round(1920 / 3967 * UINPUT_MAX), delta=2)
        self.assertEqual(ay, 0)
        ax2, ay2 = ui._to_abs(2560, 1440)
        self.assertEqual(ax2, UINPUT_MAX)
        self.assertEqual(ay2, UINPUT_MAX)

    def test_observe_dirty_skips_unchanged_frame(self):
        rt = FastCuRuntime()
        frame = np.full((120, 160, 3), 50, dtype=np.uint8)
        rt.capture.inject_frame(frame)
        first, img1 = rt.observe({"mode": "dirty", "tree": "none", "wait_settled": False})
        self.assertTrue(first["ok"])
        self.assertIsNotNone(img1)

        second, img2 = rt.observe({"mode": "dirty", "tree": "none", "wait_settled": False})
        self.assertTrue(second["ok"])
        self.assertIsNone(img2)
        self.assertIn("0 image tokens", second["frame_note"])

    def test_safety_pause_blocks_input_and_resumes(self):
        from fast_cu.safety import SafetyGuard

        with tempfile.TemporaryDirectory() as td:
            rt = FastCuRuntime()
            rt.safety = SafetyGuard(Path(td) / "PAUSE", Path(td) / "STATUS.json")

            rt.safety.write_status("cu_click_text", "Save", busy=True)
            st = rt.safety.read_status()
            self.assertEqual(st["action"], "cu_click_text")
            self.assertTrue(st["busy"])

            paused, _ = rt.handle_tool("cu_pause", {"reason": "user took over"})
            self.assertTrue(paused["ok"])
            self.assertTrue(rt.status()["paused"])

            for tool_name, args in [
                ("cu_click", {"x": 10, "y": 10}),
                ("cu_key", {"combo": "enter"}),
                ("cu_stroke", {"points": [[0, 0], [10, 10]]}),
                ("cu_batch", {"steps": [{"op": "key", "combo": "a"}]}),
            ]:
                res, _ = rt.handle_tool(tool_name, {**args, "require_window": False, "unguarded_reason": "unit test"})
                self.assertFalse(res["ok"])
                self.assertTrue(res.get("paused"))

            blocked_resume, _ = rt.handle_tool("cu_resume", {})
            self.assertFalse(blocked_resume["ok"])
            from unittest.mock import patch
            with patch.dict("os.environ", {"FAST_CU_ALLOW_AGENT_RESUME": "1"}):
                resumed, _ = rt.handle_tool("cu_resume", {})
            self.assertTrue(resumed["ok"])
            self.assertFalse(rt.status()["paused"])

    def test_v041_readonly_batch_allowed_when_paused(self):
        from fast_cu.safety import SafetyGuard

        with tempfile.TemporaryDirectory() as td:
            rt = FastCuRuntime()
            rt.safety = SafetyGuard(Path(td) / "PAUSE", Path(td) / "STATUS.json")
            rt.safety.pause("user took over")
            # Pure read-only batch still succeeds while paused
            ok_ro, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}]})
            self.assertTrue(ok_ro["ok"])
            # Mutating step inside batch is still blocked immediately
            blocked, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "key", "combo": "a"}], "require_window": False, "unguarded_reason": "unit test"})
            self.assertFalse(blocked["ok"])
            self.assertTrue(blocked["steps"][0]["result"].get("paused"))

    def test_v05_window_rect_mapping_and_incremental_ocr(self):
        from fast_cu.grounding import _INCR_STATE, _OCR_CACHE, _run_tesseract_cached
        from fast_cu.kwin_bridge import window_rect_in_capture

        win = {"x": 2440, "y": 49, "w": 1006, "h": 1010}
        roi = window_rect_in_capture(win, 2560, 1440, output_offset=(1920, 0), output_logical_size=(2048, 1152))
        self.assertEqual(roi, [650, 61, 1258, 1263])

        # Verify incremental OCR state populates and handles small patch without crashing
        _INCR_STATE.clear()
        _OCR_CACHE.clear()
        img = np.full((120, 220, 3), 50, dtype=np.uint8)
        _run_tesseract_cached(img, lang="deu", min_conf=55.0)
        self.assertTrue(_INCR_STATE)
        img2 = img.copy()
        img2[20:40, 20:60] = 200
        res2 = _run_tesseract_cached(img2, lang="deu", min_conf=55.0)
        self.assertIsInstance(res2, list)

    def test_v02_rx_ry_roi_grid_and_dark_ocr(self):
        from fast_cu.grounding import parse_tesseract_tsv, preprocess_for_ocr
        from fast_cu.input_ctrl import CHAR_NAMES, KEY_ALIASES, NUMPAD_CHAR_MAP
        from fast_cu.vision import render_coord_grid

        # Key aliases & numpad
        for k in ("dot", "comma", "minus", "kpdot", "kpminus", "kpenter"):
            self.assertIn(k, {**CHAR_NAMES, **KEY_ALIASES})
        for ch in "0123456789.-+":
            self.assertIn(ch, NUMPAD_CHAR_MAP)

        # Zero-math rx/ry resolution with crop offset and downscale
        rt = FastCuRuntime()
        frame = np.full((600, 800, 3), 30, dtype=np.uint8)
        rt.capture.inject_frame(frame)
        obs, img = rt.observe({"mode": "roi", "roi": [200, 100, 400, 300], "grid": True, "max_width": 200, "tree": "none", "wait_settled": False})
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

    def test_v03_phase3_ocr_marks_palettes_and_assert_changed(self):
        from fast_cu.grounding import ocr_boxes_to_marks
        from fast_cu.hybrid import resolve_palette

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

    def test_v031_ocr_noise_filter_and_anchor_resolve(self):
        from fast_cu.grounding import ocr_boxes_to_marks

        raw = [
            ("©", 10, 10, 16, 16, 95.0),         # dropped: non-alnum symbol
            ("M", 30, 10, 14, 14, 90.0),         # dropped: 1-char non-axis
            ("X", 50, 10, 10, 14, 88.0),         # kept: high-conf axis label
            ("low", 70, 10, 30, 14, 40.0),       # dropped: below min_conf=55
            ("Transform", 90, 10, 70, 16, 92.0), # kept & sorted first by conf
        ]
        marks = ocr_boxes_to_marks(raw, offset=(2000, 100), min_conf=55.0)
        labels = [m["label"] for m in marks]
        self.assertEqual(labels, ["Transform", "X"])

        rt = FastCuRuntime()
        rt._anchors["transform"] = (2200, 440)
        self.assertEqual(rt._resolve_point({"anchor": "transform", "dx": 190, "dy": 35}), (2390, 475))

    def test_hot_reload_detects_mtime_change(self):
        from fast_cu import deps, grounding

        deps._MODULE_MTIMES.clear()
        self.assertEqual(deps._maybe_hot_reload(), [])
        # Simulate file being newer than recorded mtime
        deps._MODULE_MTIMES[grounding.__name__] = 0.0
        reloaded = deps._maybe_hot_reload()
        self.assertIn("grounding", reloaded)
        # Second call with no further change reloads nothing
        self.assertEqual(deps._maybe_hot_reload(), [])

    def test_virtual_pen_status_and_schema(self):
        from fast_cu import schema

        rt = FastCuRuntime()
        self.assertIn("pen_open", rt.status()["uinput"])
        tools = {t["name"]: t for t in schema.TOOLS}
        self.assertIn("delivery", tools["cu_click"]["inputSchema"]["properties"])
        self.assertIn("delivery", tools["cu_stroke"]["inputSchema"]["properties"])

    def test_v04_icons_ring_buffer_and_closed_loop(self):
        from fast_cu.icons import IconStore

        with tempfile.TemporaryDirectory() as td:
            rt = FastCuRuntime()
            rt.icons = IconStore(Path(td))

            # Build frame with a distinctive icon patch at (150, 120)
            frame = np.full((300, 400, 3), 40, dtype=np.uint8)
            frame[110:130, 140:160] = (255, 140, 30)
            frame[116:124, 146:154] = (20, 20, 20)
            rt.capture.inject_frame(frame)
            rt.capture.inject_frame(frame.copy())
            self.assertEqual(len(rt.capture.get_recent_frames(0)), 2)
            self.assertEqual(len(rt.capture.get_recent_frames(1)), 1)

            saved = rt.execute_step({"op": "save_icon", "x": 150, "y": 120, "app": "blender", "name": "orange_btn", "size": 32})
            self.assertTrue(saved["ok"])

            found = rt.execute_step({"op": "locate_icon", "app": "blender", "name": "orange_btn", "anchor": "btn"})
            self.assertTrue(found["ok"])
            self.assertLessEqual(abs(found["cx"] - 150), 2)
            self.assertLessEqual(abs(found["cy"] - 120), 2)
            self.assertIn("btn", rt._anchors)

            any_hit = rt.execute_step({"op": "locate_any", "app": "blender", "icon": "orange_btn", "anchor": "any_btn"})
            self.assertTrue(any_hit["ok"])
            self.assertEqual(any_hit["source"], "icon")
            self.assertIn("any_btn", rt._anchors)
            self.assertIn("local_vlm", rt.status())

    def test_v051_gameplay_rel_look_holds_and_safety(self):
        import types
        from fast_cu import schema
        from fast_cu.input_ctrl import UInputController
        from fast_cu.safety import SafetyGuard

        class FakeUI:
            def __init__(self):
                self.events = []

            def write(self, ev_type, code, value):
                self.events.append((ev_type, code, value))

            def syn(self):
                pass

            def close(self):
                pass

        ecodes = types.SimpleNamespace(
            EV_KEY=1,
            EV_REL=2,
            EV_ABS=3,
            REL_X=0,
            REL_Y=1,
            BTN_LEFT=272,
            BTN_RIGHT=273,
            BTN_MIDDLE=274,
            KEY_W=17,
            KEY_LEFTSHIFT=42,
            KEY_SPACE=57,
        )
        ctrl = UInputController()
        ctrl._ui = FakeUI()
        ctrl._rel_ui = FakeUI()
        ctrl._ecodes = ecodes
        ctrl._ensure_open = lambda: True
        ctrl._ensure_rel_open = lambda: True

        # 1. Bare move_relative emits REL_X/REL_Y with zero EV_KEY
        r_mv = ctrl.move_relative(120, -40, steps=6, step_delay_ms=0.0)
        self.assertTrue(r_mv["ok"])
        self.assertEqual(r_mv["dx"], 120)
        self.assertEqual(r_mv["dy"], -40)
        self.assertTrue(all(ev[0] == ecodes.EV_REL for ev in ctrl._rel_ui.events))
        self.assertEqual(sum(ev[2] for ev in ctrl._rel_ui.events if ev[1] == ecodes.REL_X), 120)
        self.assertEqual(sum(ev[2] for ev in ctrl._rel_ui.events if ev[1] == ecodes.REL_Y), -40)

        # 2. rel_button emits BTN_RIGHT on _rel_ui with zero EV_ABS
        ctrl._rel_ui.events.clear()
        r_btn = ctrl.rel_button("right", count=1, hold_ms=10)
        self.assertTrue(r_btn["ok"])
        self.assertEqual(ctrl._rel_ui.events, [(1, 273, 1), (1, 273, 0)])
        self.assertFalse(ctrl._held_rel_btns)

        # 3. Cancel during hold_keys aborts and releases key cleanly
        ctrl._ui.events.clear()
        ctrl._rel_ui.events.clear()
        calls = {"n": 0}

        def cancel_soon():
            calls["n"] += 1
            return calls["n"] >= 2

        r_cancel = ctrl.hold_keys("w", duration_ms=500, cancel_check=cancel_soon)
        self.assertFalse(r_cancel["ok"])
        self.assertTrue(r_cancel.get("cancelled"))
        # Keys share the click device (single FIFO: click -> type cannot reorder across devices)
        self.assertEqual(ctrl._rel_ui.events[-1], (ecodes.EV_KEY, ecodes.KEY_W, 0))
        self.assertEqual(ctrl._ui.events, [])
        self.assertFalse(ctrl._held_ui_keys)

        # 4. key_down + release_all zeroes held keys
        ctrl._ui.events.clear()
        ctrl._rel_ui.events.clear()
        self.assertTrue(ctrl.key_down("shift")["ok"])
        self.assertIn(ecodes.KEY_LEFTSHIFT, ctrl._held_ui_keys)
        ctrl.release_all()
        self.assertFalse(ctrl._held_ui_keys)
        self.assertEqual(ctrl._rel_ui.events[-1], (ecodes.EV_KEY, ecodes.KEY_LEFTSHIFT, 0))

        # 5. Schema, safety pause blocking cu_move_rel, and cu_batch wait_settled=False
        tools = {t["name"]: t for t in schema.TOOLS}
        self.assertIn("cu_move_rel", tools)
        self.assertIn("hold_ms", tools["cu_key"]["inputSchema"]["properties"])
        self.assertIn("hold_ms", tools["cu_click"]["inputSchema"]["properties"])
        self.assertIn("wait_settled", tools["cu_batch"]["inputSchema"]["properties"])

        with tempfile.TemporaryDirectory() as td:
            rt = FastCuRuntime()
            rt.uinput = ctrl
            rt.safety = SafetyGuard(Path(td) / "PAUSE", Path(td) / "STATUS.json")
            rt.capture.inject_frame(np.full((120, 160, 3), 25, dtype=np.uint8))

            rt.safety.pause("user takeover")
            blocked, _ = rt.handle_tool("cu_move_rel", {"dx": 50, "dy": 0, "require_window": False, "unguarded_reason": "unit test"})
            self.assertFalse(blocked["ok"])
            self.assertTrue(blocked.get("paused"))
            rt.safety.resume()

            res, img = rt.handle_tool(
                "cu_batch",
                {
                    "steps": [{"op": "key_down", "combo": "w"}, {"op": "move_rel", "dx": 10, "dy": 0, "steps": 1, "step_delay_ms": 0}],
                    "observe_end": "full",
                    "tree_end": "none",
                    "wait_settled": False,
                    "require_window": False,
                    "unguarded_reason": "unit test",
                },
            )
            self.assertTrue(res["ok"])
            self.assertIsNotNone(img)
            self.assertFalse(ctrl._held_ui_keys)

    def test_v052_universal_kv_parser_and_reading_order_lines(self):
        from fast_cu.grounding import extract_key_values, extract_text_lines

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

    def test_v053_window_guard_blocks_wrong_app_and_focus_aliases(self):
        from unittest.mock import patch
        from fast_cu import deps

        rt = FastCuRuntime()
        called_focus = []

        def fake_focus(target, class_only=False, force=False):
            called_focus.append(target)
            return {"ok": True, "window": {"app_id": target}}

        wrong_win = {"app_id": "equibop", "caption": "Discord"}
        right_win = {"app_id": "blender", "caption": "(Unsaved) — Blender 5.3.1"}

        with patch.object(deps, "active_window_kwin", return_value=wrong_win), patch.object(
            deps, "focus_window_kwin", side_effect=fake_focus
        ):
            res, _ = rt.handle_tool(
                "cu_batch",
                {
                    "require_window": "blender",
                    "steps": [
                        {"op": "key", "combo": "a"},
                        {"op": "type", "text": "1.23"},
                    ],
                },
            )
            self.assertFalse(res["ok"])
            self.assertTrue(res["steps"][0]["result"].get("window_mismatch"))
            self.assertEqual(len(res["steps"]), 1)
            self.assertEqual(called_focus, ["blender"] * 3)  # guard raised 3x, still wrong -> blocked
            called_focus.clear()

            # focus_window accepts app_id, query, window, title, caption aliases
            rf = rt.execute_step({"op": "focus_window", "app_id": "blender"})
            self.assertTrue(rf["ok"])
            self.assertEqual(called_focus, ["blender"])

            # assert_window fails cleanly on wrong active window
            aw_fail = rt.execute_step({"op": "assert_window", "app_id": "blender"})
            self.assertFalse(aw_fail["ok"])
            self.assertTrue(aw_fail.get("window_mismatch"))

        with patch.object(deps, "active_window_kwin", return_value=right_win):
            aw_ok = rt.execute_step({"op": "assert_window", "app_id": "blender"})
            self.assertTrue(aw_ok["ok"])
            ok_batch, _ = rt.handle_tool(
                "cu_batch",
                {
                    "require_window": "blender",
                    "steps": [{"op": "sleep_ms", "ms": 1}],
                },
            )
            self.assertTrue(ok_batch["ok"])

    def test_v054_closed_loop_rel_move_converges_dual_monitor(self):
        import types
        from fast_cu.input_ctrl import UInputController

        pos = [740, 973]  # simulated cursor stuck on Monitor 1

        class FakeRelUI:
            def write(self, ev_type, code, value):
                if ev_type == 2:
                    if code == 0:
                        pos[0] += value
                    elif code == 1:
                        pos[1] += value

            def syn(self):
                pass

            def close(self):
                pass

        ctrl = UInputController()
        ctrl.set_monitor_mapping(3968, 1152, offset_x=1920, offset_y=0, logical_w=2048, logical_h=1152, capture_w=2560, capture_h=1440)
        # Ensure set_screen_size does not clobber detected multi-monitor desktop
        ctrl.set_screen_size(2560, 1440)
        self.assertEqual((ctrl._screen_w, ctrl._screen_h), (3968, 1152))

        ctrl._rel_ui = FakeRelUI()
        ctrl._ecodes = types.SimpleNamespace(EV_KEY=1, EV_REL=2, REL_X=0, REL_Y=1, BTN_LEFT=272, BTN_RIGHT=273, BTN_MIDDLE=274)
        ctrl._ensure_rel_open = lambda: True
        ctrl.set_cursor_provider(lambda: (pos[0], pos[1]), lambda _t: (pos[0], pos[1]))

        res = ctrl.move_to(1000, 600)
        self.assertTrue(res["ok"])
        self.assertEqual(res["method"], "uinput_rel_closed_loop")
        self.assertLessEqual(abs(pos[0] - 2720), 2)
        self.assertLessEqual(abs(pos[1] - 480), 2)

    def test_v055_numpad_numlock_independent_dwell_and_clipboard_submit(self):
        import types
        from unittest.mock import patch
        from fast_cu.input_ctrl import NUMPAD_CHAR_MAP, UInputController

        for d in "0123456789":
            self.assertEqual(NUMPAD_CHAR_MAP[d], f"KEY_{d}")
        self.assertEqual(NUMPAD_CHAR_MAP["."], "KEY_DOT")
        self.assertEqual(NUMPAD_CHAR_MAP["-"], "KEY_KPMINUS")
        self.assertEqual(NUMPAD_CHAR_MAP["+"], "KEY_KPPLUS")
        self.assertEqual(NUMPAD_CHAR_MAP["/"], "KEY_KPSLASH")
        self.assertEqual(NUMPAD_CHAR_MAP["*"], "KEY_KPASTERISK")

        events = []

        class FakeUI:
            def __init__(self, fail_on=None):
                self.fail_on = fail_on

            def write(self, ev_type, code, value):
                events.append(("key", code, value))
                if self.fail_on is not None and len(events) >= self.fail_on:
                    raise RuntimeError("boom")

            def syn(self):
                events.append(("syn",))

            def close(self):
                pass

        ecodes = types.SimpleNamespace(
            EV_KEY=1,
            KEY_0=11,
            KEY_5=6,
            KEY_DOT=52,
            KEY_KPMINUS=74,
            KEY_KPPLUS=78,
            KEY_KPSLASH=98,
            KEY_KPASTERISK=55,
            KEY_ENTER=28,
            KEY_LEFTCTRL=29,
            KEY_V=47,
        )

        ctrl = UInputController()
        ctrl._ui = FakeUI()
        ctrl._ecodes = ecodes
        ctrl._ensure_open = lambda: True

        def record_sleep(s):
            events.append(("sleep", s))

        with patch("fast_cu.input_ctrl.time.sleep", side_effect=record_sleep):
            res = ctrl.type_numpad("-0.55", submit=True)
        self.assertTrue(res["ok"])
        self.assertEqual(ctrl._held_ui_keys, set())

        down_codes = [ev[1] for ev in events if ev[0] == "key" and ev[2] == 1]
        self.assertEqual(
            down_codes,
            [ecodes.KEY_KPMINUS, ecodes.KEY_0, ecodes.KEY_DOT, ecodes.KEY_5, ecodes.KEY_5, ecodes.KEY_ENTER],
        )
        # Verify non-zero dwell between down and up for every pressed key
        for i, ev in enumerate(events):
            if ev[0] == "key" and ev[2] == 1:
                window = events[i + 1 : i + 4]
                sleeps = [w[1] for w in window if w[0] == "sleep"]
                min_expected = 0.012 if ev[1] == ecodes.KEY_ENTER else 0.008
                self.assertTrue(sleeps and sleeps[0] >= min_expected, f"missing dwell after {ev}: {window}")
        # Verify post-submit sleep
        self.assertEqual(events[-1][0], "sleep")
        self.assertGreaterEqual(events[-1][1], 0.045)

        # Verify hold_keys single-key dwell & modifier-release settle
        events.clear()
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=record_sleep):
            ctrl.press_combo("enter")
        enter_sleeps = [ev[1] for ev in events if ev[0] == "sleep"]
        self.assertTrue(enter_sleeps and enter_sleeps[0] >= 0.012)

        events.clear()
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=record_sleep):
            ctrl.press_combo("ctrl+v")
        self.assertEqual(events[-1][0], "sleep")
        self.assertGreaterEqual(events[-1][1], 0.005)

        # Verify _held_ui_keys stays empty on exception mid-tap
        events.clear()
        ctrl._ui = FakeUI(fail_on=2)
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=record_sleep):
            with self.assertRaises(RuntimeError):
                ctrl.type_numpad("5")
        self.assertEqual(ctrl._held_ui_keys, set())

        # Verify FastCuRuntime.type_text routing & clipboard submit sleeps
        rt = FastCuRuntime()
        rt.uinput = ctrl
        ctrl._ui = FakeUI()
        server_sleeps = []
        with patch("fast_cu.deps.clipboard_set", return_value={"ok": True}) as mock_clip_set, \
             patch("fast_cu.deps.clipboard_save", return_value="old"), patch("fast_cu.deps.clipboard_restore"), \
             patch("time.sleep", side_effect=server_sleeps.append):
            auto_res = rt.type_text({"text": "-0.55", "method": "auto", "submit": True})
            self.assertTrue(auto_res["ok"])
            self.assertEqual(auto_res["method"], "uinput_numpad")
            mock_clip_set.assert_not_called()

            server_sleeps.clear()
            clip_res = rt.type_text({"text": "0.62", "method": "clipboard", "submit": True})
            self.assertTrue(clip_res["ok"])
            self.assertEqual(clip_res["method"], "clipboard_paste")
            self.assertIn(0.12, server_sleeps)
            self.assertIn(0.075, server_sleeps)

    def test_v056_adaptive_click_to_type_settle(self):
        import time as _t
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        rt.uinput.type_numpad = lambda text, submit=False: {"ok": True, "method": "uinput_numpad"}
        sleeps = []
        with patch("time.sleep", side_effect=sleeps.append):
            rt.uinput.last_click_ts = _t.monotonic()  # click just happened -> must wait ~120 ms
            rt.type_text({"text": "0.32", "method": "numpad"})
            self.assertTrue(sleeps and sleeps[0] >= 0.09, sleeps)
            sleeps.clear()
            rt.uinput.last_click_ts = _t.monotonic() - 5.0  # Tab chain / old click -> no wait
            rt.type_text({"text": "0.32", "method": "numpad"})
            self.assertEqual(sleeps, [])

    def _rt_with_fake_input(self):
        from fast_cu import server

        rt = server.FastCuRuntime()
        calls = []
        rt.uinput.press_combo = lambda c, *a, **k: calls.append(("key", c)) or {"ok": True}
        rt.uinput.type_numpad = lambda t, submit=False: calls.append(("num", t)) or {"ok": True}
        rt.uinput.last_click_ts = 0.0
        rt.safety.check = lambda: None
        return rt, calls

    def test_v057_type_splits_tab_and_newline(self):
        from unittest.mock import patch

        rt, calls = self._rt_with_fake_input()
        res = rt.type_text({"text": "0.4\t0.8\n"})
        self.assertTrue(res["ok"])
        self.assertEqual(calls, [("num", "0.4"), ("key", "tab"), ("num", "0.8"), ("key", "enter")])
        # Explicit method="clipboard" must preserve literal \t/\n instead of splitting
        calls.clear()
        with patch("fast_cu.deps.clipboard_save", return_value=None), \
             patch("fast_cu.deps.clipboard_set", return_value={"ok": True}) as mock_set, \
             patch("time.sleep"):
            res_clip = rt.type_text({"text": "a\tb\n", "method": "clipboard"})
        self.assertTrue(res_clip["ok"])
        mock_set.assert_called_once_with("a\tb\n")
        self.assertEqual(calls, [("key", "ctrl+v")])

    def test_v057_set_fields_and_key_aliases(self):
        import time as _t
        from unittest.mock import patch

        rt, calls = self._rt_with_fake_input()
        rt.click = lambda s: (calls.append(("click", s["x"], s["y"], s["count"])) or {"ok": True}, None)
        sleeps = []
        with patch("time.sleep", side_effect=sleeps.append):
            rt.uinput.last_click_ts = _t.monotonic()
            res = rt.execute_step({"op": "set_fields", "x": 10, "y": 20, "values": [1, 2]})
        self.assertTrue(res["ok"], res)
        self.assertTrue(any(s >= 0.09 for s in sleeps), sleeps)
        self.assertEqual(sleeps[-1], 0.12)
        self.assertEqual(
            calls,
            [("click", 10, 20, 2), ("key", "ctrl+a"), ("num", "1"), ("key", "tab"),
             ("key", "ctrl+a"), ("num", "2"), ("key", "enter")],
        )
        self.assertFalse(rt.execute_step({"op": "set_fields", "x": 1, "y": 1})["ok"])
        self.assertEqual(rt._combo_of({"keys": "ctrl+a"}), "ctrl+a")

        # Label-anchored set_fields (zero hardcoded coordinates)
        calls.clear()
        seen_click_text = {}
        def fake_click_text(a):
            seen_click_text.update(a)
            calls.append(("click_text", a["text"], a["dx"], a["count"]))
            return {"ok": True, "x": 2392, "y": 484, "grounding": "local_ocr"}
        rt.click_text = fake_click_text
        with patch("time.sleep"):
            res_lbl = rt.execute_step({"op": "set_fields", "label": "Location X", "values": [-0.5, 0], "count": 1, "roi": [2100, 350, 300, 450]})
        self.assertTrue(res_lbl["ok"], res_lbl)
        self.assertEqual(res_lbl["anchor"], [2392, 484])
        self.assertEqual(seen_click_text["dx"], 130)
        self.assertEqual(seen_click_text["min_score"], 0.85)
        self.assertEqual(seen_click_text["roi"], [2100, 350, 300, 450])
        self.assertEqual(calls[0], ("click_text", "Location X", 130, 1))

    def test_v058_detect_kde_layout_combined_desktop(self):
        import json
        import types
        from unittest.mock import patch
        from fast_cu.input_ctrl import UInputController

        fake_kscreen = {
            "outputs": [
                {"connected": True, "enabled": True, "pos": {"x": 0, "y": 0}, "scale": 1.0,
                 "size": {"width": 1920, "height": 1080}, "currentModeId": "1",
                 "modes": [{"id": "1", "size": {"width": 1920, "height": 1080}}]},
                {"connected": True, "enabled": True, "pos": {"x": 1920, "y": 0}, "scale": 1.25,
                 "size": {"width": 2560, "height": 1440}, "currentModeId": "2",
                 "modes": [{"id": "2", "size": {"width": 2560, "height": 1440}}]},
            ]
        }
        ctrl = UInputController()
        fake_proc = types.SimpleNamespace(returncode=0, stdout=json.dumps(fake_kscreen))
        with patch("fast_cu.input_ctrl.shutil.which", return_value="/usr/bin/kscreen-doctor"), \
             patch("fast_cu.input_ctrl.subprocess.run", return_value=fake_proc):
            ok = ctrl.detect_kde_layout(3968, 1152)
        self.assertTrue(ok)
        self.assertEqual((ctrl._offset_x, ctrl._offset_y), (0, 0))
        self.assertEqual((ctrl._logical_w, ctrl._logical_h), (3968, 1152))
        self.assertEqual((ctrl._capture_w, ctrl._capture_h), (3968, 1152))

    def test_v059_stroke_interpolation_cooldown_and_cancel(self):
        import types
        from unittest.mock import patch
        from fast_cu.input_ctrl import UInputController, _interpolate_polyline

        pts = _interpolate_polyline([(0, 0), (100, 0)], interpolate_px=25)
        self.assertEqual(pts[0], (0, 0, True))
        self.assertEqual(pts[-1], (100, 0, True))
        self.assertGreaterEqual(len(pts), 4)

        events = []

        class FakeUI:
            def write(self, t, c, v):
                events.append((t, c, v))

            def syn(self):
                pass

        ecodes = types.SimpleNamespace(EV_ABS=3, EV_KEY=1, ABS_X=0, ABS_Y=1, BTN_LEFT=272, BTN_RIGHT=273, BTN_MIDDLE=274)
        ctrl = UInputController()
        ctrl._ui = FakeUI()
        ctrl._ecodes = ecodes
        ctrl._ensure_open = lambda: True

        sleeps = []
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=sleeps.append):
            res = ctrl.stroke(
                [(0, 0), (100, 0)],
                interpolate_px=25,
                corner_dwell_ms=5,
                end_dwell_ms=15,
                post_release_ms=90,
            )
        self.assertTrue(res["ok"])
        self.assertEqual(res["points"], len(pts))
        self.assertEqual(events[-1], (ecodes.EV_KEY, ecodes.BTN_LEFT, 0))
        self.assertEqual(sleeps[-1], 0.09)
        self.assertGreater(ctrl.last_click_ts, 0.0)

        # Cancel mid-stroke still releases button cleanly
        events.clear()
        calls = {"n": 0}

        def cancel_second():
            calls["n"] += 1
            return calls["n"] >= 2

        with patch("fast_cu.input_ctrl.time.sleep"):
            r_cancel = ctrl.stroke([(0, 0), (100, 0)], interpolate_px=25, cancel_check=cancel_second)
        self.assertFalse(r_cancel["ok"])
        self.assertTrue(r_cancel.get("cancelled"))
        self.assertEqual(events[-1], (ecodes.EV_KEY, ecodes.BTN_LEFT, 0))

    def test_v059_multi_label_set_fields_and_pixel_ops(self):
        import types
        import numpy as np
        from unittest.mock import patch

        rt, calls = self._rt_with_fake_input()
        seen = []

        def fake_click_text(a):
            seen.append(a["text"])
            return {"ok": True, "x": 200, "y": 100 if a["text"] == "Breite" else 140, "grounding": "local_ocr"}

        rt.click_text = fake_click_text
        img = np.zeros((100, 120, 3), dtype=np.uint8)
        img[20:30, 40:55] = [255, 128, 0]  # #ff8000 patch
        rt.capture.get_latest = lambda: types.SimpleNamespace(image=img, width=120, height=100, seq=1)

        with patch("time.sleep"), \
             patch("fast_cu.grounding.ocr_read_text", return_value={"ok": True, "text": "1600"}):
            res = rt.execute_step({
                "op": "set_fields",
                "fields": [{"label": "Breite", "value": 1600}, {"label": "Höhe", "value": 900}],
                "verify": True,
            })
        self.assertTrue(res["ok"], res)
        self.assertEqual(seen, ["Breite", "Höhe"])
        self.assertEqual(res["fields"], 2)
        self.assertEqual(res["details"][0]["read_back"], "1600")

        px = rt.execute_step({"op": "sample_pixel", "x": 45, "y": 25})
        self.assertTrue(px["ok"])
        self.assertEqual(px["hex"], "#ff8000")
        self.assertEqual(px["rgb"], [255, 128, 0])

        fc = rt.execute_step({"op": "find_color", "hex": "#ff8000", "tol": 4})
        self.assertTrue(fc["ok"])
        self.assertEqual(fc["count"], 10 * 15)
        self.assertEqual(fc["box"], [40, 20, 15, 10])

    def test_v059_icon_color_match_and_click_dialog_guard(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from unittest.mock import patch
        from fast_cu.icons import IconStore
        from fast_cu import server

        with tempfile.TemporaryDirectory() as td:
            store = IconStore(Path(td))
            frame = np.zeros((100, 160, 3), dtype=np.uint8)
            # Identical luminance squares, different hues: red vs green
            frame[20:52, 20:52] = [200, 50, 50]
            frame[20:52, 100:132] = [50, 200, 50]
            frame[26:46, 26:46] = [240, 80, 80]
            frame[26:46, 106:126] = [80, 240, 80]
            store.save_patch(frame, 116, 36, "krita", "green_btn", size=32)
            m = store.match(frame, "krita", "green_btn", scales=(1.0,), use_color=True, min_score=0.9)
            self.assertTrue(m["ok"], m)
            self.assertTrue(m["color_match"])
            self.assertAlmostEqual(m["cx"], 116, delta=2)

        rt = server.FastCuRuntime()
        rt.uinput.move_and_click = lambda x, y, button="left", count=1: {"ok": True, "x": x, "y": y}
        win_seq = iter([
            {"ok": True, "window": {"app_id": "krita", "caption": "Canvas – Krita"}},
            {"ok": True, "window": {"app_id": "krita", "caption": "Erweiterter Farbwähler – Krita"}},
        ])
        with patch("fast_cu.deps.active_window_kwin", side_effect=lambda: next(win_seq)):
            res, _ = rt.click({"x": 10, "y": 10, "detect_dialog": True})
        self.assertTrue(res["ok"])
        self.assertIn("window_changed", res)
        self.assertIn("Erweiterter Farbwähler", res["window_changed"]["to"])

    def test_v060_local_vlm_check_and_repeat_until(self):
        import types
        import numpy as np
        from unittest.mock import patch
        from fast_cu import local_vlm

        img = np.zeros((100, 120, 3), dtype=np.uint8)
        with patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11434/v1", "FAST_CU_VLM_MODEL": "qwen2.5vl:3b"}):
            with patch("fast_cu.local_vlm._post_chat", return_value=({"choices": [{"message": {"content": "YES"}}]}, 42.0)):
                r_yes = local_vlm.check_with_local_vlm(img, "Is dialog open?")
            self.assertTrue(r_yes["ok"] and r_yes["passed"])
            with patch("fast_cu.local_vlm._post_chat", return_value=({"choices": [{"message": {"content": "NO."}}]}, 39.0)):
                r_no = local_vlm.check_with_local_vlm(img, "Is dialog open?")
            self.assertTrue(r_no["ok"] and not r_no["passed"])
            with patch("fast_cu.local_vlm._post_chat", return_value=({"choices": [{"message": {"content": "maybe"}}]}, 40.0)):
                r_bad = local_vlm.check_with_local_vlm(img, "Is dialog open?")
            self.assertFalse(r_bad["ok"])

        rt, calls = self._rt_with_fake_input()
        # Simulate color appearing on iteration 3
        state = {"n": 0}
        def fake_latest():
            frame = np.zeros((60, 80, 3), dtype=np.uint8)
            if state["n"] >= 3:
                frame[10:20, 10:20] = [0, 255, 0]
            return types.SimpleNamespace(image=frame, seq=state["n"])
        rt.capture.get_latest = fake_latest
        orig_press = rt.uinput.press_combo
        def count_press(c, *a, **k):
            state["n"] += 1
            return orig_press(c, *a, **k)
        rt.uinput.press_combo = count_press
        rt.uinput.hold_keys = lambda c, duration_ms=0, cancel_check=None: count_press(c)

        res = rt.execute_step({
            "op": "repeat_until",
            "until": {"type": "color", "hex": "#00ff00", "tol": 4},
            "do": [{"op": "key", "combo": "down"}],
            "max_steps": 6,
            "interval_ms": 0,
            "check_first": True,
        })
        self.assertTrue(res["ok"] and res["matched"])
        self.assertEqual(res["iterations"], 3)

        # Nested repeat_until rejected cleanly
        rt._in_repeat_until = True
        r_nest = rt.execute_step({"op": "repeat_until", "until": {"type": "text", "text": "x"}, "do": []})
        rt._in_repeat_until = False
        self.assertFalse(r_nest["ok"])

        # Mid-loop require_window abort
        rt._batch_require_window = "krita"
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "firefox", "caption": "Firefox"}):
            r_win = rt.execute_step({
                "op": "repeat_until",
                "until": {"type": "color", "hex": "#ff0000", "tol": 4},
                "do": [{"op": "key", "combo": "down"}],
                "max_steps": 3,
                "interval_ms": 0,
            })
        rt._batch_require_window = ""
        self.assertFalse(r_win["ok"])
        self.assertTrue(r_win.get("window_mismatch"))

    def test_v060_locate_any_forwards_roi_and_auto_window_roi(self):
        import types
        import numpy as np
        from unittest.mock import patch

        rt, _ = self._rt_with_fake_input()
        img = np.zeros((1152, 3968, 3), dtype=np.uint8)
        rt.capture.get_latest = lambda: types.SimpleNamespace(image=img, seq=1, width=3968, height=1152)
        rt.uinput.set_monitor_mapping(3968, 1152, 0, 0, 3968, 1152, 3968, 1152)

        seen_roi = {}
        def fake_ground(_img, _q, roi=None, **_kw):
            seen_roi["roi"] = roi
            return {"ok": True, "cx": 2000, "cy": 500, "raw": "80,500", "method": "local_vlm"}

        with patch("fast_cu.deps.find_text_in_image", return_value=[]), \
             patch("fast_cu.deps.ground_with_local_vlm", side_effect=fake_ground), \
             patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "krita", "caption": "Krita", "x": 1920, "y": 0, "w": 2048, "h": 1108}):
            res = rt.execute_step({"op": "locate_any", "text": "brush icon"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["source"], "local_vlm")
        self.assertEqual(seen_roi["roi"], [1920, 0, 2048, 1108])

    def test_v068_ui_map_relative_cache_and_click_ui_fallback(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        from fast_cu.ui_map import UiMapStore

        with tempfile.TemporaryDirectory() as td:
            store = UiMapStore(path=Path(td) / "ui_map.json")
            img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
            img[200:220, 500:520] = (255, 128, 0)

            # (a) First sighting is provisional; second consistent sighting promotes to stable
            win1 = {"x": 0, "y": 0, "w": 1000, "h": 500}
            r_first = store.remember("blender", "new_mat", 510, 210, win_rect=win1, image=img)
            self.assertEqual(r_first["status"], "provisional")
            self.assertIsNone(store.lookup("blender", "new_mat", win_rect=win1))
            r_second = store.remember("blender", "new_mat", 512, 211, win_rect=win1, image=img)
            self.assertEqual(r_second["status"], "stable")

            win2 = {"x": 1920, "y": 100, "w": 1000, "h": 500}
            hit = store.lookup("blender", "new_mat", win_rect=win2)
            self.assertIsNotNone(hit)
            self.assertEqual((hit["cx"], hit["cy"]), (2432, 311))
            self.assertEqual(hit["coord_mode"], "window_rel")

            # (b) Moving elements reset to provisional automatically (no hardcoded app blocklist!)
            r_moved = store.remember("firefox", "reload_btn", 100, 100, win_rect=win1)
            self.assertEqual(r_moved["status"], "provisional")
            r_stable_ff = store.remember("firefox", "reload_btn", 102, 100, win_rect=win1)
            self.assertEqual(r_stable_ff["status"], "stable")
            r_drifted = store.remember("firefox", "buy_btn", 100, 100, win_rect=win1)
            r_drifted2 = store.remember("firefox", "buy_btn", 300, 400, win_rect=win1)
            self.assertEqual(r_drifted["status"], "provisional")
            self.assertEqual(r_drifted2["status"], "provisional")
            self.assertIsNone(store.lookup("firefox", "buy_btn", win_rect=win1))

            # >20% window resize is rejected safely
            big_win = {"x": 0, "y": 0, "w": 1500, "h": 900}
            self.assertIsNone(store.lookup("blender", "new_mat", win_rect=big_win))

            # Thin dark cursor resting over the center does not break median RGB signature
            with_cursor = img.copy()
            with_cursor[208:213, 509:513] = (0, 0, 0)
            self.assertIsNotNone(store.lookup("blender", "new_mat", win_rect=win1, image=with_cursor, max_rgb_diff=20))
            # 2 consecutive RGB verification misses auto-prune the entry
            blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
            self.assertIsNotNone(store.lookup("blender", "new_mat", win_rect=win1, image=img, max_rgb_diff=20))
            self.assertIsNone(store.lookup("blender", "new_mat", win_rect=win1, image=blank, max_rgb_diff=20))
            self.assertIsNone(store.lookup("blender", "new_mat", win_rect=win1, image=blank, max_rgb_diff=20))
            self.assertNotIn("new_mat", store.list_app("blender"))

            # (c) click_ui learns on 2 consistent hits, then serves directly from ui_map
            rt, _ = self._rt_with_fake_input()
            rt.ui_map = store
            rt.capture.inject_frame(img)
            clicked = []
            rt.uinput.move_and_click = lambda x, y, button="left", count=1: (clicked.append((x, y)), {"ok": True})[1]
            with patch.object(rt, "_active_app_and_rect", return_value=("kolourpaint", win1)):
                r1 = rt.execute_step({"op": "click_ui", "key": "orange_swatch", "hex": "#ff8000", "roi": [480, 180, 60, 60]})
                r2 = rt.execute_step({"op": "click_ui", "key": "orange_swatch", "hex": "#ff8000", "roi": [480, 180, 60, 60]})
                r3 = rt.execute_step({"op": "click_ui", "key": "orange_swatch"})
            self.assertEqual(r1["source"], "fallback_provisional")
            self.assertEqual(r2["source"], "fallback_stable")
            self.assertEqual(r3["source"], "ui_map")
            self.assertEqual(len(clicked), 3)

    def test_v067_click_color_fast_profile_and_vlm_max_side(self):
        from unittest.mock import patch
        import numpy as np
        from fast_cu import local_vlm

        rt, _ = self._rt_with_fake_input()

        # (a) click_color locates largest connected blob (ignores smaller duplicate swatch)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[5:10, 5:10] = (0, 255, 255)    # tiny 5x5 decoy
        img[20:40, 60:80] = (0, 255, 255)  # largest 20x20 cyan swatch center (70, 30)
        rt.capture.inject_frame(img)
        clicked = []
        rt.uinput.move_and_click = lambda x, y, button="left", count=1: (clicked.append((x, y, button, count)), {"ok": True})[1]
        res = rt.execute_step({"op": "click_color", "hex": "#00ffff", "roi": [0, 0, 100, 100]})
        self.assertTrue(res["ok"])
        self.assertEqual(clicked, [(70, 30, "left", 1)])

        # (b) profile='fast' cuts stroke dwell timings while staying >= 1 60Hz frame
        seen_kw = []
        rt.uinput.stroke = lambda pts, button="left", **kw: (seen_kw.append(kw), {"ok": True})[1]
        rt._batch_profile = "fast"
        rt.execute_step({"op": "stroke", "points": [[0, 0], [10, 10]]})
        self.assertEqual(seen_kw[0]["step_delay_ms"], 0.8)
        self.assertEqual(seen_kw[0]["end_dwell_ms"], 16.0)
        self.assertEqual(seen_kw[0]["post_release_ms"], 18.0)
        rt._batch_profile = "balanced"

        # (c) check_with_local_vlm defaults to 672px on full frames, 392px on ROIs
        local_vlm._ENC_CACHE.clear()
        seen_max = []

        def _fake_enc(work, roi, max_side=504, align=28, quality=75):
            seen_max.append(max_side)
            return {"data_base64": "AAAA", "width": 392, "height": 224}

        with patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11434/v1"}), patch(
            "fast_cu.local_vlm._encode_aligned_cached", side_effect=_fake_enc
        ), patch("fast_cu.local_vlm._post_chat", return_value=({"choices": [{"message": {"content": "YES"}}]}, 50.0)):
            vr_full = local_vlm.check_with_local_vlm(np.zeros((720, 1280, 3), dtype=np.uint8), "visible?")
            vr_roi = local_vlm.check_with_local_vlm(np.zeros((720, 1280, 3), dtype=np.uint8), "visible?", roi=[10, 10, 300, 200])
        self.assertTrue(vr_full["ok"] and vr_roi["ok"])
        self.assertEqual(seen_max, [672, 392])

    def test_v065_autostart_roi_fallback_and_adaptive_sleep(self):
        import threading
        import time
        from unittest.mock import patch
        import numpy as np
        from fast_cu.vision import Mark

        rt, _ = self._rt_with_fake_input()

        # (a) _maybe_autostart_stream triggers once when restore_token exists
        started = []
        rt.capture.status = lambda: {"has_restore_token": True}
        rt.capture.start = lambda timeout_s=8.0: (started.append(timeout_s), True)[1]
        self.assertTrue(rt._maybe_autostart_stream())
        self.assertEqual(len(started), 1)
        # Cooldown prevents rapid retry
        self.assertFalse(rt._maybe_autostart_stream())
        self.assertEqual(len(started), 1)

        # (b) locate_text / click_text falls back from narrow ROI to active_window
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        rt.capture.inject_frame(img)
        seen_rois = []

        def _fake_find(_img, _q, lang="eng+deu", min_score=0.65, roi=None, **_kw):
            seen_rois.append(roi)
            if roi == [10, 10, 180, 80]:
                return [Mark(id=1, x=40, y=30, w=20, h=10, label="New")]
            return []

        with patch("fast_cu.deps.find_text_in_image", side_effect=_fake_find), patch.object(
            rt, "_resolve_vlm_roi", return_value=[10, 10, 180, 80]
        ):
            res = rt.execute_step({"op": "locate_text", "text": "New", "roi": [0, 0, 20, 20]})
        self.assertTrue(res["ok"])
        self.assertEqual(res.get("roi_fallback"), "active_window")
        self.assertEqual(seen_rois, [[0, 0, 20, 20], [10, 10, 180, 80]])

        # (c) sleep_ms with until_dirty=True wakes early on frame change
        rt.capture.inject_frame(img)

        def _push():
            time.sleep(0.1)  # the step must have taken its baseline by then
            c = img.copy()
            c[20:60, 20:100] = 255
            rt.capture.inject_frame(c)

        t = threading.Thread(target=_push)
        t.start()
        sr = rt.execute_step({"op": "sleep_ms", "ms": 400, "until_dirty": True})
        t.join()
        self.assertTrue(sr["ok"])
        self.assertTrue(sr.get("woke_dirty"))
        self.assertLess(sr["slept_ms"], 250)

    def test_v064_focus_window_under_require_window_and_vlm_batch_frame_reuse(self):
        from unittest.mock import patch
        import numpy as np

        rt, _ = self._rt_with_fake_input()
        rt._batch_require_window = "blender"

        # (a) focus_window matching require_window is allowed even when another window is active
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "antigravity", "caption": "IDE"}), patch(
            "fast_cu.deps.focus_window_kwin", return_value={"ok": True}
        ):
            self.assertTrue(rt.execute_step({"op": "focus_window", "app_id": "blender"})["ok"])
            blocked = rt.execute_step({"op": "focus_window", "app_id": "discord"})
        self.assertFalse(blocked["ok"])
        self.assertTrue(blocked.get("window_mismatch"))
        rt._batch_require_window = ""

        # (b) Consecutive vlm_check steps reuse _vlm_batch_frame until a mutating/wait step runs
        f1 = np.zeros((40, 60, 3), dtype=np.uint8)
        f2 = np.full((40, 60, 3), 255, dtype=np.uint8)
        seen_means = []

        def _fake_check(img, _q, roi=None, max_side=392, timeout_s=4.0):
            seen_means.append(float(img.mean()))
            return {"ok": True, "passed": True, "raw": "Yes", "latency_ms": 40.0, "method": "local_vlm"}

        rt.capture.inject_frame(f1)
        with patch("fast_cu.deps.check_with_local_vlm", side_effect=_fake_check):
            rt.execute_step({"op": "vlm_check", "question": "q1"})
            rt.capture.inject_frame(f2)  # simulating trailing animation frame
            rt.execute_step({"op": "vlm_check", "question": "q2"})
            rt.execute_step({"op": "sleep_ms", "ms": 1})  # clears snapshot cache
            rt.execute_step({"op": "vlm_check", "question": "q3"})
        self.assertEqual(seen_means, [0.0, 0.0, 255.0])

    def test_v063_lazy_bgrx_capture_and_filmstrip_and_event_ops(self):
        import threading
        from unittest.mock import patch
        import numpy as np
        from fast_cu.capture import PipeWireFrameCache
        from fast_cu import local_vlm

        # (a) Default ring_size=4 (low RAM) and lazy BGRx -> RGB conversion
        cache = PipeWireFrameCache()
        self.assertEqual(cache._ring.maxlen, 4)
        bgrx = np.zeros((20, 30, 4), dtype=np.uint8)
        bgrx[:, :, 0] = 10   # B
        bgrx[:, :, 1] = 20   # G
        bgrx[:, :, 2] = 200  # R
        bgrx[:, :, 3] = 255  # x
        frame = cache.inject_raw_frame(bgrx, fmt="BGRx")
        self.assertIsNone(frame._image)  # not converted eagerly
        rgb = frame.image
        self.assertEqual(rgb.shape, (20, 30, 3))
        self.assertEqual(tuple(int(v) for v in rgb[0, 0]), (200, 20, 10))
        self.assertIsNotNone(frame._image)  # cached after first access

        # (b) build_filmstrip 1x2 and 2x2 stitching
        a = np.zeros((40, 60, 3), dtype=np.uint8)
        b = np.full((40, 60, 3), 255, dtype=np.uint8)
        strip2 = local_vlm.build_filmstrip([a, b], max_side=1008, gap=6)
        self.assertEqual(strip2.shape, (40, 126, 3))
        strip3 = local_vlm.build_filmstrip([a, b, a], max_side=1008, gap=6)
        self.assertEqual(strip3.shape, (86, 126, 3))

        # (c) compare_with_local_vlm + server vlm_compare op
        rt, _ = self._rt_with_fake_input()
        rt.capture.inject_frame(a)
        rt._prev_action_frame = rt.capture.get_latest()
        rt.capture.inject_frame(b)
        fake_reply = ({"choices": [{"message": {"content": "YES"}}]}, 42.5)
        with patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11434/v1"}), patch(
            "fast_cu.local_vlm._post_chat", return_value=fake_reply
        ):
            res = rt.execute_step({"op": "vlm_compare", "question": "did it turn white?", "roi": [0, 0, 60, 40]})
        self.assertTrue(res["ok"])
        self.assertTrue(res["passed"])
        self.assertEqual(res["method"], "local_vlm_compare")
        self.assertGreater(res["diff_ratio"], 0.9)

        # (d) Event-driven wait_for_dirty returns dirty_rect quickly when next frame arrives
        rt.capture.inject_frame(a)

        def _push_change():
            import time
            time.sleep(0.02)
            c = a.copy()
            c[10:30, 20:50] = 255
            rt.capture.inject_frame(c)

        t = threading.Thread(target=_push_change)
        t.start()
        wd = rt.execute_step({"op": "wait_for_dirty", "timeout_ms": 500, "threshold": 0.01})
        t.join()
        self.assertTrue(wd["ok"])
        self.assertIsNotNone(wd["dirty_rect"])

        # (e) read_text dirty_only=True skips unchanged frame
        rt._prev_action_frame = rt.capture.get_latest()
        rt_skip = rt.execute_step({"op": "read_text", "dirty_only": True})
        self.assertTrue(rt_skip["ok"])
        self.assertTrue(rt_skip.get("skipped_unchanged"))

    def test_v062_scroll_direction_aliases_and_hover_settle(self):
        from unittest.mock import patch
        from fast_cu.input_ctrl import UInputController

        rt, _ = self._rt_with_fake_input()
        seen = []
        rt.uinput.scroll = lambda dy=0, dx=0, x=None, y=None: (seen.append((dy, dx, x, y)), {"ok": True})[1]

        self.assertTrue(rt.execute_step({"op": "scroll", "button": "up", "count": 5, "x": 100, "y": 200})["ok"])
        self.assertTrue(rt.execute_step({"op": "scroll", "direction": "left", "count": 3})["ok"])
        self.assertEqual(seen, [(5, 0, 100, 200), (0, -3, None, None)])

        # Closed-loop click applies hover_settle_ms before clicking
        ctrl = UInputController()
        ctrl._layout_detected = True
        ctrl._get_cursor_pos = lambda: (0, 0)
        ctrl._move_via_rel_closed_loop = lambda _tx, _ty: True
        ctrl.rel_button = lambda button="left", count=1, hold_ms=10: {"ok": True}
        slept = []
        with patch("fast_cu.input_ctrl.time.sleep", side_effect=lambda s: slept.append(s)):
            res = ctrl.move_and_click(100, 200, hover_settle_ms=22.0)
        self.assertTrue(res["ok"])
        self.assertEqual(slept, [0.022])

    def test_v061_image_first_kv_prefix_aligned_cache_and_cv2_jpeg(self):
        import base64
        import numpy as np
        from fast_cu import local_vlm, vision

        # (a) image_url precedes text in payload for KV-cache prefix reuse
        p = local_vlm._make_payload("qwen2.5vl:3b", "is red?", "AAAA", max_tokens=4)
        content = p["messages"][0]["content"]
        self.assertEqual([c["type"] for c in content], ["image_url", "text"])

        # (b) 28-px alignment and dirty-gate JPEG cache reuse
        local_vlm._ENC_CACHE.clear()
        img = np.zeros((160, 320, 3), dtype=np.uint8)
        e1 = local_vlm._encode_aligned_cached(img, [10, 20, 320, 160], max_side=504, align=28)
        self.assertEqual(e1["width"] % 28, 0)
        self.assertEqual(e1["height"] % 28, 0)
        self.assertEqual(e1["coord_width"], 320)
        self.assertEqual(e1["coord_height"], 160)

        # Tiny 1-pixel change (diff << 0.002) reuses exact same cached dict/base64
        img_tiny = img.copy()
        img_tiny[0, 0] = [255, 255, 255]
        e2 = local_vlm._encode_aligned_cached(img_tiny, [10, 20, 320, 160], max_side=504, align=28)
        self.assertIs(e2, e1)

        # Large change invalidates cache and produces fresh JPEG bytes
        img_big = np.full((160, 320, 3), 200, dtype=np.uint8)
        e3 = local_vlm._encode_aligned_cached(img_big, [10, 20, 320, 160], max_side=504, align=28)
        self.assertIsNot(e3, e1)
        self.assertNotEqual(e3["data_base64"], e1["data_base64"])

        # (c) cv2.imencode produces valid JPEG magic bytes (0xFF 0xD8 ... 0xFF 0xD9)
        enc = vision.encode_jpeg_base64(img_big, quality=75, max_width=200, max_height=200)
        raw = base64.b64decode(enc["data_base64"])
        self.assertEqual(raw[:2], b"\xff\xd8")
        self.assertEqual(raw[-2:], b"\xff\xd9")

    def test_v057_batch_output_is_compact_by_default(self):
        rt, _ = self._rt_with_fake_input()
        steps = [{"op": "key", "combo": "a"}, {"op": "sleep_ms", "ms": 1}]
        out, _ = rt.handle_tool("cu_batch", {"steps": steps, "require_window": False, "unguarded_reason": "unit test"})
        self.assertEqual(out["ran"], 2)
        self.assertEqual([r["op"] for r in out["steps"]], [])  # key and sleep succeed silently
        full, _ = rt.handle_tool("cu_batch", {"steps": steps, "verbose": True, "require_window": False, "unguarded_reason": "unit test"})
        self.assertEqual(len(full["steps"]), 2)

    def test_v070_ui_map_template_and_context(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from fast_cu import __version__
        from fast_cu.ui_map import UiMapStore

        self.assertEqual(__version__, "1.10.2")
        with tempfile.TemporaryDirectory() as td:
            store = UiMapStore(Path(td) / "ui_map.json")
            # Textured icon patch (checkerboard) -> stores tpl & verifies NCC
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            for y in range(40, 60):
                for x in range(40, 60):
                    img[y, x] = [240, 240, 240] if ((x // 3 + y // 3) % 2 == 0) else [20, 20, 20]
            wrect = {"x": 0, "y": 0, "w": 100, "h": 100}
            store.remember("org.test.app", "checker", 50, 50, win_rect=wrect, image=img, context="Edit Mode")
            store.remember("org.test.app", "checker", 50, 50, win_rect=wrect, image=img, context="Edit Mode")

            hit = store.lookup("org.test.app", "checker", win_rect=wrect, image=img, min_template_score=0.8, context="edit mode")
            self.assertIsNotNone(hit)
            self.assertTrue(hit["context_match"])
            self.assertGreaterEqual(hit["template_score"], 0.99)

            # Context mismatch rejected when require_context=True
            miss_ctx = store.lookup("org.test.app", "checker", win_rect=wrect, image=img, context="Object Mode", require_context=True)
            self.assertIsNone(miss_ctx)

            # Different texture fails template verification (first miss)
            other = np.zeros((100, 100, 3), dtype=np.uint8)
            other[40:60, 40:60] = [200, 40, 40]
            # Add vertical stripes so std is high but uncorrelated
            for x in range(40, 60, 2):
                other[40:60, x] = [10, 10, 10]
            miss_tpl = store.lookup("org.test.app", "checker", win_rect=wrect, image=other, min_template_score=0.8)
            self.assertIsNone(miss_tpl)

            # Flat solid swatch skips template NCC cleanly
            flat = np.full((100, 100, 3), [30, 120, 220], dtype=np.uint8)
            saved = store.remember("org.test.app", "swatch", 50, 50, win_rect=wrect, image=flat)
            self.assertNotIn("tpl", saved)

    def test_v070_smart_click_cascade_and_batch_timing(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        from fast_cu import deps
        from fast_cu.ui_map import UiMapStore

        rt, fake_in = self._rt_with_fake_input()
        with tempfile.TemporaryDirectory() as td:
            rt.ui_map = UiMapStore(Path(td) / "ui_map.json")
            img = np.zeros((120, 200, 3), dtype=np.uint8)
            img[40:70, 80:110] = [0, 200, 255]  # bright cyan blob centered ~ (95, 55)

            class _Frame:
                def __init__(self, arr):
                    self.image = arr
                    self.width = arr.shape[1]
                    self.height = arr.shape[0]
                    self.seq = 1

            rt.capture.get_latest = lambda: _Frame(img)
            with patch.object(deps, "active_window_kwin", return_value={"app_id": "test.paint", "x": 0, "y": 0, "w": 200, "h": 120}), \
                 patch.object(deps, "window_rect_in_capture", return_value=(0, 0, 200, 120)):
                # Pass 1: color blob fallback -> learns provisional
                r1 = rt.execute_step({"op": "smart_click", "key": "cyan_btn", "hex": "#00c8ff", "allow_vlm": False})
                self.assertTrue(r1["ok"])
                self.assertEqual(r1["source"], "color_blob")
                self.assertEqual(r1["ui_map_status"], "provisional")

                # Pass 2: still provisional -> color blob again -> promoted to stable
                r2 = rt.execute_step({"op": "smart_click", "key": "cyan_btn", "hex": "#00c8ff", "allow_vlm": False})
                self.assertTrue(r2["ok"])
                self.assertEqual(r2["source"], "color_blob")
                self.assertEqual(r2["ui_map_status"], "stable")

                # Pass 3: no hex fallback needed -> served directly from ui_map
                r3 = rt.execute_step({"op": "smart_click", "key": "cyan_btn", "allow_vlm": False})
                self.assertTrue(r3["ok"])
                self.assertEqual(r3["source"], "ui_map")
                self.assertEqual(r3["coord_mode"], "window_rel")

            # Batch timing telemetry
            out, _ = rt.handle_tool("cu_batch", {
                "steps": [{"op": "key", "combo": "a"}, {"op": "sleep_ms", "ms": 2}],
                "timing": True,
                "verbose": True,
                "require_window": False, "unguarded_reason": "unit test",
            })
            self.assertIn("total_ms", out)
            self.assertIn("slowest", out)
            self.assertEqual(len(out["slowest"]), 2)
            self.assertIn("ms", out["steps"][0])

    def test_v070_repeat_until_vlm_forwards_max_side(self):
        from unittest.mock import patch
        import numpy as np
        from fast_cu import deps

        rt, _ = self._rt_with_fake_input()
        img = np.zeros((100, 100, 3), dtype=np.uint8)

        class _Frame:
            def __init__(self, arr):
                self.image = arr
                self.width = arr.shape[1]
                self.height = arr.shape[0]
                self.seq = 1

        rt.capture.get_latest = lambda: _Frame(img)
        seen = {}

        def _fake_check(image, question, roi=None, max_side=None, timeout_s=4.0):
            seen["max_side"] = max_side
            return {"ok": True, "passed": True}

        with patch.object(deps, "check_with_local_vlm", side_effect=_fake_check):
            res = rt._eval_predicate({"type": "vlm", "question": "done?", "max_side": 392})
        self.assertTrue(res["matched"])
        self.assertEqual(seen.get("max_side"), 392)

    def test_v071_detect_dialog_flat_dict_and_compare_resize_safety(self):
        from unittest.mock import patch
        import numpy as np
        from fast_cu import deps, local_vlm

        rt, _ = self._rt_with_fake_input()
        rt._active_window = lambda: {"app_id": "app.main"}  # the gate must not consume the window sequence below
        # (a) detect_dialog works with flat active_window_kwin() dict
        seq = iter([
            {"app_id": "app.main", "caption": "Main"},
            {"app_id": "app.main", "caption": "Save Dialog"},
        ])
        with patch.object(deps, "active_window_kwin", side_effect=lambda: next(seq)):
            res, _ = rt.click({"x": 100, "y": 100, "detect_dialog": True})
        self.assertTrue(res["ok"])
        self.assertEqual(res["window_changed"]["to"], "Save Dialog")

        # (b) detect_dialog does not crash if active_window_kwin() returns None
        seq_none = iter([{"app_id": "app.main", "caption": "Main"}, None])
        with patch.object(deps, "active_window_kwin", side_effect=lambda: next(seq_none)):
            res2, _ = rt.click({"x": 100, "y": 100, "detect_dialog": True})
        self.assertTrue(res2["ok"])
        self.assertNotIn("window_changed", res2)

        # (c) compare_with_local_vlm handles mismatched frame shapes safely
        a = np.zeros((100, 120, 3), dtype=np.uint8)
        b = np.full((140, 160, 3), 255, dtype=np.uint8)
        with patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11434/v1"}), \
             patch.object(local_vlm, "_post_chat", return_value=({"choices": [{"message": {"content": "YES"}}]}, 10.0)):
            cmp_res = local_vlm.compare_with_local_vlm(a, b, "changed?")
        self.assertTrue(cmp_res["ok"])
        self.assertEqual(cmp_res["diff_ratio"], 1.0)

    def test_v072_list_windows_not_stuck_on_timeout_with_watcher(self):
        import time as _t
        from fast_cu import kwin_bridge as kb

        kb.active_window_kwin()  # start the persistent watcher thread like the server does
        if not kb._WATCH_READY:
            self.skipTest("no KWin session bus")
        kb.list_windows_kwin()  # warm-up
        t0 = _t.perf_counter()
        wins = kb.list_windows_kwin(timeout_s=1.5)
        if not wins:
            self.skipTest("KWin returned no windows")
        self.assertLess(_t.perf_counter() - t0, 0.5)  # was exactly 1.5 s (full timeout) before the fix

    def test_v072_list_windows_hides_minimized_and_truncates(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        wins = [{"caption": "x" * 200, "minimized": False}, {"caption": "gone", "minimized": True}, {"caption": "", "app_id": "python3.14", "minimized": False}]
        with patch("fast_cu.deps.list_windows_kwin", return_value=wins):
            r = rt.execute_step({"op": "list_windows"})
            self.assertEqual([len(w["caption"]) for w in r["windows"]], [60])
            self.assertEqual(r["minimized"], ["gone"], "a window left out has to be named, or it looks closed")
            self.assertEqual(len(rt.execute_step({"op": "list_windows", "all": True, "max_title": 5})["windows"]), 3)

    def test_v073_fast_profile_halves_key_pauses_and_resets(self):
        from unittest.mock import patch
        from evdev import ecodes
        from fast_cu.input_ctrl import UInputController

        class Dev:
            def write(self, *a): pass
            def syn(self): pass

        def total(fast):
            uc = UInputController()
            uc._ui, uc._rel_ui, uc._ecodes = Dev(), Dev(), ecodes
            uc.timing = __import__("fast_cu.timing", fromlist=["x"]).PROFILES["fast" if fast else "balanced"]
            slept = []
            with patch("fast_cu.input_ctrl.time.sleep", side_effect=slept.append):
                uc.press_combo("ctrl+a")
                uc.type_numpad("0.35")
            return sum(slept)

        self.assertLess(total(True), total(False) / 3)

    def test_v073_batch_profile_sets_and_resets_uinput_fast(self):
        from fast_cu import server

        rt = server.FastCuRuntime()
        seen = []
        rt.execute_step = lambda s: seen.append(rt.uinput.timing.chord_gap) or {"ok": True}
        rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 0}], "profile": "fast"})
        rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 0}], "profile": "balanced"})
        rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 0}]})  # no profile: fast is the default
        self.assertEqual(seen, [0.001, 0.008, 0.001])
        self.assertEqual(rt.uinput.timing.chord_gap, 0.008)

    def test_v073_skill_delete_expire_and_usage(self):
        import json as _j
        import tempfile
        from pathlib import Path
        from fast_cu.skills import SkillStore

        with tempfile.TemporaryDirectory() as d:
            st = SkillStore(Path(d))
            st.save("old", [{"op": "sleep_ms", "ms": 0}])
            st.save("pinned", [{"op": "sleep_ms", "ms": 0}], keep=True)
            st.save("fresh", [{"op": "sleep_ms", "ms": 0}])
            for n in ("old", "pinned"):  # age both by 40 days
                p = Path(d) / f"{n}.json"
                data = _j.loads(p.read_text())
                data["last_used"] -= 40 * 86400
                p.write_text(_j.dumps(data))
            self.assertEqual(st.expire(30), ["old"])
            self.assertEqual(sorted(s["name"] for s in st.list_skills()), ["fresh", "pinned"])
            self.assertTrue(st.run("fresh", None, lambda s: {"ok": True})["ok"])
            self.assertEqual(st.load("fresh")["uses"], 1)
            self.assertTrue(st.delete("fresh")["ok"])
            self.assertFalse(st.delete("fresh")["ok"])

    def test_v074_input_tools_require_window_or_reasoned_opt_out(self):
        from unittest.mock import patch
        from fast_cu import schema, server

        rt = server.FastCuRuntime()
        sent = []
        rt.execute_step = lambda s: sent.append(s) or {"ok": True}
        key = {"steps": [{"op": "key", "combo": "a"}]}
        # 1. missing -> refused, names the fix
        r, _ = rt.handle_tool("cu_batch", dict(key))
        self.assertFalse(r["ok"])
        self.assertIn("require_window", r["error"])
        # 2. false without reason -> refused; with reason -> allowed
        self.assertFalse(rt.handle_tool("cu_batch", {**key, "require_window": False})[0]["ok"])
        self.assertTrue(rt.handle_tool("cu_batch", {**key, "require_window": False, "unguarded_reason": "x"})[0]["ok"])
        # 3. read-only batches need no guard
        self.assertTrue(rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 0}]})[0]["ok"])
        # 4. one-shot tools check the active window themselves
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "org.kde.dolphin", "caption": "Home"}):
            r, _ = rt.handle_tool("cu_key", {"combo": "a", "require_window": "blender"})
            self.assertTrue(r.get("window_mismatch"))
        # 5. every guarded tool advertises the parameter
        tools = {t["name"]: t for t in schema.TOOLS}
        for n in schema._GUARDED_TOOLS:
            self.assertIn("require_window", tools[n]["inputSchema"]["properties"], n)
            self.assertIn("unguarded_reason", tools[n]["inputSchema"]["properties"], n)

    def test_v075_window_relative_coordinates(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        win = {"app_id": "blender", "caption": "x", "x": 100, "y": 50, "w": 800, "h": 600}
        with patch("fast_cu.deps.active_window_kwin", return_value=win):
            out, err = rt._apply_window_relative({"op": "click", "wx": 10, "wy": 20, "wroi": [5, -100, 40, 30], "count": 2})
            self.assertIsNone(err)
            self.assertEqual((out["x"], out["y"], out["roi"], out["count"]), (110, 70, [105, 550, 40, 30], 2))
            self.assertNotIn("wx", out)
            out, _ = rt._apply_window_relative({"op": "click", "wx": -124, "wy": -1})  # anchored to right/bottom edge
            self.assertEqual((out["x"], out["y"]), (776, 649))
            self.assertIsNotNone(rt._apply_window_relative({"op": "click", "wx": 1})[1])
            same = {"op": "click", "x": 1, "y": 2}
            self.assertIs(rt._apply_window_relative(same)[0], same)
        with patch("fast_cu.deps.active_window_kwin", return_value=None):
            self.assertFalse(rt.execute_step({"op": "move", "wx": 1, "wy": 1})["ok"])
        stale = {"app_id": "blender", "caption": "x", "x": 2944, "y": 576, "w": 2056, "h": 1186}
        rt.capture.inject_frame(np.zeros((1152, 3968, 3), dtype=np.uint8))
        with patch("fast_cu.deps.active_window_kwin", return_value=stale):
            self.assertIn("outside the capture", rt._apply_window_relative({"op": "click", "wx": 1, "wy": 1})[1]["error"])
        inside = {"app_id": "blender", "caption": "x", "x": 503, "y": 81, "w": 913, "h": 1018}
        with patch("fast_cu.deps.active_window_kwin", return_value=inside):
            out, err = rt._apply_window_relative({"op": "click", "wx": 10, "wy": 10})
        self.assertIsNone(err)
        self.assertEqual((out["x"], out["y"]), (513, 91))

    def test_v076_focus_window_allowed_first_in_guarded_batch(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        calls = []
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "com.anthropic.Claude", "caption": "c"}), \
             patch("fast_cu.deps.focus_window_kwin", side_effect=lambda q, class_only=False, force=False: calls.append(q) or {"ok": True, "window": {}}):
            r, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "focus_window", "window": "blender"}], "require_window": "blender", "wait_settled": False})
            self.assertTrue(r["ok"], r)
            self.assertEqual(calls, ["blender"])
            # other target is still blocked, and so is any input while Claude is active
            r, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "focus_window", "window": "firefox"}], "require_window": "blender", "wait_settled": False})
            self.assertFalse(r["ok"])
            r, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "key", "combo": "a"}], "require_window": "blender", "wait_settled": False})
            self.assertFalse(r["ok"])

    def test_v077_window_hit_timing_table_and_restart_hint(self):
        from fast_cu import batch_helpers, deps
        from fast_cu.timing import PROFILES, timing_for

        ff = {"app_id": "firefox", "caption": "Blender tutorial - Mozilla Firefox"}
        bl = {"app_id": "blender", "caption": "(Unsaved) - Blender 5.3.1"}
        self.assertFalse(batch_helpers.window_hit("blender", ff))  # caption alone must not match
        self.assertTrue(batch_helpers.window_hit("blender", bl))
        self.assertTrue(batch_helpers.window_hit("title:tutorial", ff))
        self.assertFalse(batch_helpers.window_hit("blender", None))
        self.assertEqual(timing_for("fast", 0.5).click_wait, PROFILES["fast"].click_wait / 2)
        self.assertEqual(timing_for("nope").chord_gap, PROFILES["balanced"].chord_gap)
        self.assertGreater(PROFILES["safe"].click_wait, PROFILES["balanced"].click_wait)
        self.assertEqual(deps._stale_core_files(), [])

    def test_runtime_reaches_patchable_functions_only_through_deps(self):
        import ast
        from fast_cu import deps
        root = Path(deps.__file__).parent
        shared = {a.name for n in ast.parse((root / "deps.py").read_text()).body if isinstance(n, ast.ImportFrom) and n.level and n.module for a in n.names}
        for f in [root / "server.py", root / "rpc.py", *root.glob("runtime*.py")]:
            direct = {a.name for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.ImportFrom) for a in n.names}
            # a direct import would dodge the test patches (real input!) and hot reload
            self.assertEqual(direct & shared, set(), f.name)

    def test_v078_guard_refocus_uses_class_only_and_rejects_true(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        seen = []
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "firefox", "caption": "Blender tutorial"}), \
             patch("fast_cu.deps.focus_window_kwin", side_effect=lambda q, class_only=False, force=False: seen.append((q, class_only)) or {}):
            ok, _ = rt._active_matches("blender")
            self.assertFalse(ok)
            rt._active_matches("title:zzz")
        self.assertEqual(seen, [("blender", True)] * 3 + [("zzz", False)] * 3)
        r, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "key", "combo": "a"}], "require_window": True})
        self.assertFalse(r["ok"])
        self.assertIn("not true", r["error"])

    def test_v080_expect_and_effect(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        base = np.zeros((60, 80, 3), dtype=np.uint8)
        rt.capture.inject_frame(base)
        core_calls = []

        def core(step):
            core_calls.append(step)
            if step.get("paint"):
                img = base.copy()
                img[10:20, 10:20] = (255, 128, 0)
                rt.capture.inject_frame(img)
            return {"ok": True}

        rt._execute_step_core = core
        # changed + color: pass
        r = rt.execute_step({"op": "x", "paint": True, "expect": {"changed": True, "color": {"x": 15, "y": 15, "hex": "#ff8000"}, "within_ms": 600}})
        self.assertTrue(r["ok"], r)
        self.assertTrue(r["expect"]["ok"])
        self.assertNotIn("expect", core_calls[-1])
        # wrong color: fail with reason, step stops the batch (ok False)
        r = rt.execute_step({"op": "x", "paint": True, "expect": {"color": {"x": 15, "y": 15, "hex": "#0000ff"}, "within_ms": 150}})
        self.assertFalse(r["ok"])
        self.assertIn("color at 15,15", r["expect_failed"])
        # nothing changes -> "no visible change"
        r = rt.execute_step({"op": "x", "expect": {"changed": True, "within_ms": 150}})
        self.assertEqual(r["expect_failed"], "no visible change")
        # text present / gone via the OCR helper
        with patch("fast_cu.deps.find_text_in_image", return_value=[object()]):
            self.assertTrue(rt.execute_step({"op": "x", "expect": {"text": "Mesh", "within_ms": 150}})["ok"])
            self.assertFalse(rt.execute_step({"op": "x", "expect": {"gone": "Mesh", "within_ms": 100}})["ok"])
        with patch("fast_cu.deps.find_text_in_image", return_value=[]):
            self.assertTrue(rt.execute_step({"op": "x", "expect": {"gone": "Mesh", "within_ms": 150}})["ok"])
        # effect report
        rt.capture.inject_frame(base)
        r = rt.execute_step({"op": "x", "paint": True, "effect": True})
        self.assertTrue(r["effect"]["changed"])
        bx, by, bw, bh = r["effect"]["bbox"]
        self.assertTrue(bx <= 10 and by <= 10 and bx + bw >= 20 and by + bh >= 20)
        # a failing step is returned untouched
        rt._execute_step_core = lambda st: {"ok": False, "error": "boom"}
        self.assertEqual(rt.execute_step({"op": "x", "expect": {"changed": True}})["error"], "boom")

    def test_v081_expect_text_skips_ocr_on_unchanged_roi(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        rt.capture.inject_frame(np.zeros((60, 80, 3), dtype=np.uint8))
        rt._execute_step_core = lambda st: {"ok": True}
        with patch("fast_cu.deps.find_text_in_image", return_value=[]) as ocr:
            r = rt.execute_step({"op": "x", "expect": {"text": "Mesh", "roi": [0, 0, 40, 30], "within_ms": 400}})
        self.assertFalse(r["ok"])
        self.assertLessEqual(ocr.call_count, 2)  # first read only; pixels never changed, so no re-OCR

    def test_v082_repeat_expands_template(self):
        from fast_cu.batch_helpers import expand_repeat

        out = expand_repeat([
            {"op": "key", "combo": "a"},
            {"op": "repeat", "steps": [{"op": "click", "x": "$x", "expect": {"text": "$t"}}, {"op": "set_fields", "values": "$v"}],
             "each": [{"x": 1, "t": "A", "v": [0, 1]}, {"x": 2, "t": "B", "v": [2]}]},
        ])
        self.assertEqual([s["op"] for s in out], ["key", "click", "set_fields", "click", "set_fields"])
        self.assertEqual(out[1]["x"], 1)
        self.assertEqual(out[3]["expect"]["text"], "B")
        self.assertEqual(out[4]["values"], [2])

    def test_v083_compare_read_values(self):
        from fast_cu.batch_helpers import compare_read_values

        vals = [0.1, 1.55, 0.8, -90, 0, -20, 0.03, 0.03, 0.2]
        # real OCR of Blender's panel: decimal points and zero rows lost
        ocr = ["Location X 01m", "Y: 155m", "Z 08m", "Rotation X -90\u00b0", "Y", "z -20\u00b0", "Scale X 0.030", "0.030", "0.200"]
        self.assertEqual(compare_read_values(vals, ocr), [])
        bad = [ln.replace("-90", "0") for ln in ocr]  # rotation did not land
        self.assertEqual([m["i"] for m in compare_read_values(vals, bad)], [3])
        self.assertEqual([m["i"] for m in compare_read_values(vals, ocr[:2] + ocr[3:])], [2])

    def test_v084_focus_returns_to_previous_window_after_batch(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        chat, blender = {"app_id": "com.anthropic.Claude"}, {"app_id": "blender"}
        with patch("fast_cu.deps.active_window_kwin", side_effect=[chat, blender]), patch("fast_cu.deps.focus_window_kwin") as fw:
            rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "require_window": "blender"})
        fw.assert_not_called()  # off by default
        with patch.dict("os.environ", {"FAST_CU_RESTORE_FOCUS": "1"}), \
             patch("fast_cu.deps.active_window_kwin", side_effect=[chat, blender]), patch("fast_cu.deps.focus_window_kwin") as fw:
            rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "require_window": "blender"})
        fw.assert_called_once_with("com.anthropic.Claude", class_only=True)
        # somebody else took focus meanwhile (the user): leave it alone
        with patch.dict("os.environ", {"FAST_CU_RESTORE_FOCUS": "1"}), \
             patch("fast_cu.deps.active_window_kwin", side_effect=[chat, {"app_id": "firefox"}]), patch("fast_cu.deps.focus_window_kwin") as fw:
            rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "require_window": "blender"})
        fw.assert_not_called()

    def test_v085_guard_trusts_live_query_over_stale_watcher(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        stale, live = {"app_id": "com.anthropic.Claude"}, [{"app_id": "blender", "active": True}, {"app_id": "x", "active": False}]
        with patch("fast_cu.deps.active_window_kwin", return_value=stale), patch("fast_cu.deps.list_windows_kwin", return_value=live), \
             patch("fast_cu.deps.focus_window_kwin") as fw:
            ok, aw = rt._active_matches("blender")
        self.assertTrue(ok)
        fw.assert_not_called()  # no raise needed: it already had focus
        with patch("fast_cu.deps.active_window_kwin", return_value=stale), patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "firefox", "active": True}]), \
             patch("fast_cu.deps.focus_window_kwin"):
            self.assertFalse(rt._active_matches("blender")[0])  # live says firefox: still blocked

    def test_v086_stale_watcher_saying_target_does_not_pass_guard(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender"}), \
             patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "firefox", "active": True}]), \
             patch("fast_cu.deps.focus_window_kwin"):
            self.assertFalse(rt._active_matches("blender")[0])

    def test_v087_expect_vlm(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        rt.capture.inject_frame(np.zeros((60, 80, 3), dtype=np.uint8))
        rt._execute_step_core = lambda st: {"ok": True}
        with patch("fast_cu.deps.check_with_local_vlm", return_value={"ok": True, "passed": True, "raw": "Yes"}) as vlm:
            r = rt.execute_step({"op": "x", "expect": {"vlm": "Is there a hat?", "within_ms": 300}})
        self.assertTrue(r["ok"], r)
        self.assertEqual(vlm.call_args.args[1], "Is there a hat?")
        with patch("fast_cu.deps.check_with_local_vlm", return_value={"ok": True, "passed": False, "raw": "NO"}):
            r = rt.execute_step({"op": "x", "expect": {"vlm": "Is there a hat?", "within_ms": 200}})
        self.assertFalse(r["ok"])
        self.assertIn("vlm 'Is there a hat?' -> NO", r["expect_failed"])

    def test_v088_clipboard_content_is_not_returned_to_the_model(self):
        from unittest.mock import patch
        from fast_cu import hybrid

        with patch("fast_cu.hybrid.clipboard_get", return_value={"ok": True, "output": "secret password"}):
            r = hybrid.dbus_action("clipboard_get")
        self.assertEqual(r["length"], 15)
        self.assertNotIn("secret", json.dumps(r))
        with patch("fast_cu.hybrid.clipboard_get", return_value={"ok": True, "output": "x"}), patch.dict("os.environ", {"FAST_CU_ALLOW_CLIPBOARD_READ": "1"}):
            self.assertEqual(hybrid.dbus_action("clipboard_get")["output"], "x")

    def test_v089_vlm_end_returns_text_not_image(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        rt.capture.inject_frame(np.zeros((60, 80, 3), dtype=np.uint8))
        with patch("fast_cu.deps.query_local_vlm", return_value={"ok": True, "text": "a grey screen", "latency_ms": 12.0}):
            out, img = rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "vlm_end": "What is shown?", "wait_settled": False})
        self.assertIsNone(img)
        self.assertEqual(out["vlm"]["text"], "a grey screen")
        with patch("fast_cu.deps.query_local_vlm", return_value={"ok": False, "error": "FAST_CU_VLM_URL is not set"}):
            out, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "vlm_end": "x", "wait_settled": False})
        self.assertIn("observe_end", out["vlm"]["hint"])

    def test_v090_watcher_script_name_is_per_process(self):
        import os
        from fast_cu import kwin_bridge

        self.assertIn(str(os.getpid()), kwin_bridge._WATCH_SCRIPT_NAME)

    def test_v091_instructions_and_one_time_image_tip(self):
        from unittest.mock import patch
        from fast_cu import rpc, server

        with patch("fast_cu.local_vlm.vlm_configured", return_value=True):
            txt = rpc.build_instructions()
            self.assertIn("vlm_end", txt)
            self.assertLess(len(txt), 700)  # ~150 tokens, once per session
        with patch("fast_cu.local_vlm.vlm_configured", return_value=False):
            self.assertNotIn("vlm", rpc.build_instructions().lower())  # no VLM: do not mention it
        rt = server.FastCuRuntime()
        rt.capture.inject_frame(np.zeros((60, 80, 3), dtype=np.uint8))
        with patch("fast_cu.local_vlm.vlm_configured", return_value=True):
            first, _ = rt.observe({"mode": "full", "tree": "none", "wait_settled": False})
            second, _ = rt.observe({"mode": "full", "tree": "none", "wait_settled": False})
        self.assertIn("tip", first)
        self.assertNotIn("tip", second)
        rt2 = server.FastCuRuntime()
        rt2.capture.inject_frame(np.zeros((60, 80, 3), dtype=np.uint8))
        with patch("fast_cu.local_vlm.vlm_configured", return_value=False):
            self.assertNotIn("tip", rt2.observe({"mode": "full", "tree": "none", "wait_settled": False})[0])

    def test_v081_vlm_end_wait_guard_ttl_and_expect_color_bounds(self):
        from unittest.mock import patch
        from fast_cu import server
        from fast_cu.capture import CachedFrame

        rt = server.FastCuRuntime()
        img = np.zeros((40, 60, 3), dtype=np.uint8)
        img[10, 20] = [255, 0, 0]
        fr = CachedFrame(image=img, width=60, height=40, timestamp=0.0, seq=1)

        # expect.color bounds, missing coords, invalid hex, shorthand hex
        self.assertTrue(rt._expect_met({"color": {"x": 20, "y": 10, "hex": "#f00"}}, None, fr)[0])
        ok, why = rt._expect_met({"color": {"x": 999, "y": 10, "hex": "#f00"}}, None, fr)
        self.assertFalse(ok)
        self.assertIn("outside frame", why)
        ok, why = rt._expect_met({"color": {"hex": "#f00"}}, None, fr)
        self.assertFalse(ok)
        self.assertIn("needs x,y", why)
        ok, why = rt._expect_met({"color": {"x": 20, "y": 10, "hex": "nothex"}}, None, fr)
        self.assertFalse(ok)
        self.assertIn("invalid hex", why)
        ok, why = rt._expect_met({"color": {"wx": 10, "hex": "#f00"}}, None, fr)
        self.assertFalse(ok)
        self.assertIn("together", why)

        # vlm_end waits for settle on mutating batch without observe_end (exercise real wait_until_settled!)
        rt.capture.inject_frame(img)
        rt._execute_step_core = lambda st: {"ok": True}
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender"}), \
             patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "blender", "active": True}]) as lw, \
             patch("fast_cu.deps.query_local_vlm", return_value={"ok": True, "text": "ok", "latency_ms": 5.0}):
            out, _ = rt.handle_tool(
                "cu_batch",
                {
                    "require_window": "blender",
                    "steps": [{"op": "key", "combo": "a"}, {"op": "key", "combo": "b"}, {"op": "key", "combo": "c"}],
                    "vlm_end": "Ready?",
                    "wait_settled": True,
                },
            )
        self.assertTrue(out["ok"])
        self.assertEqual(out["vlm"]["text"], "ok")
        # TTL skips redundant list_windows_kwin calls within 250ms while watcher agrees
        self.assertEqual(lw.call_count, 1)

        # cu_skill_run resets _batch_guard_checked in finally
        rt._batch_guard_checked = True
        with patch.object(rt.skills, "run", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                rt.handle_tool("cu_skill_run", {"name": "x", "require_window": "blender"})
        self.assertFalse(rt._batch_guard_checked)
        self.assertEqual(rt._batch_require_window, "")

    def test_v082_observe_full_roi_and_window_mode(self):
        from unittest.mock import patch
        from fast_cu import server

        rt = server.FastCuRuntime()
        rt.capture.inject_frame(np.zeros((200, 400, 3), dtype=np.uint8))

        # mode="full" now honors roi
        out_roi, img_roi = rt.observe({"mode": "full", "roi": [100, 20, 150, 80], "tree": "none", "wait_settled": False})
        self.assertIsNotNone(img_roi)
        self.assertEqual(out_roi["image_meta"]["offset"], [100, 20])
        self.assertEqual(out_roi["image_meta"]["coord_width"], 150)
        self.assertEqual(out_roi["image_meta"]["coord_height"], 80)
        self.assertEqual(out_roi["roi"], {"x": 100, "y": 20, "w": 150, "h": 80})

        # mode="window" crops to active window rect
        with patch.object(rt, "_active_app_and_rect", return_value=("blender", {"x": 200, "y": 10, "w": 180, "h": 120})):
            out_win, img_win = rt.observe({"mode": "window", "tree": "none", "wait_settled": False})
        self.assertIsNotNone(img_win)
        self.assertEqual(out_win["image_meta"]["offset"], [200, 10])
        self.assertEqual(out_win["image_meta"]["coord_width"], 180)
        self.assertEqual(out_win["image_meta"]["coord_height"], 120)

        # mode="full" with grid=True succeeds without error
        out_grid, _ = rt.observe({"mode": "full", "grid": True, "tree": "none", "wait_settled": False})
        self.assertTrue(out_grid["ok"])

        # compact cu_batch output must keep set_fields warnings (no_visible_change)
        rt._execute_step_core = lambda st: {"ok": True, "fields": 3, "no_visible_change": True} if st.get("op") == "set_fields" else {"ok": True}
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender"}), \
             patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "blender", "active": True}]):
            bout, _ = rt.handle_tool(
                "cu_batch",
                {"require_window": "blender", "steps": [{"op": "key", "combo": "a"}, {"op": "set_fields", "values": [1, 2, 3], "x": 10, "y": 10}]},
            )
        self.assertEqual([s["op"] for s in bout["steps"]], ["set_fields"])
        self.assertTrue(bout["steps"][0]["result"]["no_visible_change"])

        # set_fields ignores tiny 1px speck / hover noise in the field band and flags no_visible_change
        rt2 = server.FastCuRuntime()
        base = np.zeros((200, 400, 3), dtype=np.uint8)
        noisy = base.copy()
        noisy[50, 200] = [255, 255, 255]  # single changed pixel (caret/outline speck)
        rt2.capture.inject_frame(base)
        rt2._execute_step_core = lambda st: {"ok": True, "x": 200, "y": 50}
        def _fake_type(*a, **k):
            rt2.capture.inject_frame(noisy)
            return {"ok": True}

        with patch.object(rt2.uinput, "press_combo", return_value={"ok": True}), \
             patch.object(rt2, "type_text", side_effect=_fake_type):
            sf_res = rt2.set_fields({"x": 200, "y": 50, "values": [1.0, 2.0, 3.0]})
        self.assertTrue(sf_res.get("no_visible_change"), sf_res)
        self.assertIn("hint", sf_res)

        # set_fields check_change=False skips the no_visible_change poll entirely
        with patch.object(rt2.uinput, "press_combo", return_value={"ok": True}), \
             patch.object(rt2, "type_text", side_effect=_fake_type):
            sf_fast = rt2.set_fields({"x": 200, "y": 50, "values": [1.0, 2.0, 3.0], "check_change": False})
        self.assertNotIn("no_visible_change", sf_fast)

        # FAST_CU_FPS clamps up to 240 and reports target_fps in status()
        from fast_cu.capture import PipeWireFrameCache
        self.assertEqual(PipeWireFrameCache(target_fps=180).status()["target_fps"], 180)
        self.assertEqual(PipeWireFrameCache(target_fps=999).status()["target_fps"], 240)

        # set_fields fail_on_no_change=True turns no_visible_change into a fail-fast error
        with patch.object(rt2.uinput, "press_combo", return_value={"ok": True}), \
             patch.object(rt2, "type_text", side_effect=_fake_type):
            sf_fail = rt2.set_fields({"x": 200, "y": 50, "values": [1.0, 2.0, 3.0], "fail_on_no_change": True})
        self.assertFalse(sf_fail["ok"])
        self.assertTrue(sf_fail.get("no_visible_change"))
        self.assertIn("error", sf_fail)

        # click_text supports below anchor and occurrence disambiguation
        from types import SimpleNamespace
        def _mk_match(text, cx, cy, score=0.95):
            return SimpleNamespace(text=text, center=(cx, cy), score=score, to_dict=lambda: {"text": text, "center": [cx, cy]})
        m_color = _mk_match("Color", 100, 120)
        m_obj1 = _mk_match("Object", 100, 80)   # above Color (e.g. Wireframe -> Object)
        m_obj2 = _mk_match("Object", 100, 160)  # below Color
        def _fake_find(_img, q, **_kw):
            if q == "Color":
                return ([m_color], False)
            if q == "Object":
                return ([m_obj1, m_obj2], False)
            return ([], False)
        with patch.object(rt2, "_find_text_with_roi_fallback", side_effect=_fake_find), \
             patch.object(rt2.uinput, "move_and_click", return_value={"ok": True}) as mock_mc:
            res_b = rt2.click_text({"text": "Object", "below": "Color", "roi": [0, 0, 300, 300]})
            self.assertTrue(res_b["ok"])
            self.assertEqual(mock_mc.call_args.args[:2], (100, 160))
            res_occ = rt2.click_text({"text": "Object", "occurrence": 1, "roi": [0, 0, 300, 300]})
            self.assertTrue(res_occ["ok"])
            self.assertEqual(mock_mc.call_args.args[:2], (100, 160))
            res_oob = rt2.click_text({"text": "Object", "occurrence": 5, "roi": [0, 0, 300, 300]})
            self.assertFalse(res_oob["ok"])

        # cu_batch auto-settles before observe_end on mutating batches even when wait_settled=False
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender"}), \
             patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "blender", "active": True}]), \
             patch("fast_cu.deps.wait_until_settled", return_value={"ok": True, "elapsed_ms": 80}) as mock_settle, \
             patch.object(rt2, "observe", return_value=({"ok": True}, None)):
            rt2._execute_step_core = lambda st: {"ok": True}
            rt2.handle_tool(
                "cu_batch",
                {"require_window": "blender", "wait_settled": False, "observe_end": "window", "steps": [{"op": "key", "combo": "a"}]},
            )
            self.assertTrue(mock_settle.called)

        # Coordinate-free click/hold refuses to click when cursor is outside require_window (e.g. taskbar / other monitor)
        mc_win = {"app_id": "com.mojang.minecraft", "x": 1920, "y": 0, "w": 2048, "h": 1108}
        with patch("fast_cu.deps.active_window_kwin", return_value=mc_win), \
             patch("fast_cu.deps.cursor_pos_kwin", return_value=(400, 1090)), \
             patch("fast_cu.deps.wait_cursor_pos_update", return_value=None), \
             patch.object(rt2.uinput, "rel_button", return_value={"ok": True}) as mock_rb:
            out_out, _ = rt2.click({"button": "right", "require_window": "minecraft"})
            self.assertFalse(out_out["ok"])
            self.assertTrue(out_out.get("cursor_outside_window"))
            self.assertFalse(mock_rb.called)
        with patch("fast_cu.deps.active_window_kwin", return_value=mc_win), \
             patch("fast_cu.deps.cursor_pos_kwin", return_value=(2944, 554)), \
             patch.object(rt2.uinput, "rel_button", return_value={"ok": True}) as mock_rb:
            out_in, _ = rt2.click({"button": "right", "require_window": "minecraft"})
            self.assertTrue(out_in["ok"])
            self.assertTrue(mock_rb.called)

    def test_v083_neon_review_fixes(self):
        from unittest.mock import patch
        from fast_cu import server, ui_map, vision
        from fast_cu.batch_helpers import compare_read_values, is_step_read_only
        from fast_cu.capture import CachedFrame
        from fast_cu.schema import _READ_ONLY_OPS

        # 1) Recursive read-only classification blocks nested mutations without require_window
        self.assertFalse(is_step_read_only({"op": "if_text", "text": "x", "then": [{"op": "click", "x": 1, "y": 1}]}, _READ_ONLY_OPS))
        self.assertFalse(is_step_read_only({"op": "repeat_until", "until": {"type": "text"}, "do": [{"op": "key", "combo": "a"}]}, _READ_ONLY_OPS))
        self.assertFalse(is_step_read_only({"op": "vlm_check", "question": "q", "else": [{"op": "type", "text": "hi"}]}, _READ_ONLY_OPS))
        self.assertFalse(is_step_read_only({"op": "dbus", "action": "clipboard_set", "value": "x"}, _READ_ONLY_OPS))
        self.assertTrue(is_step_read_only({"op": "focus_window", "window": "b"}, _READ_ONLY_OPS, for_pause=False))
        self.assertFalse(is_step_read_only({"op": "focus_window", "window": "b"}, _READ_ONLY_OPS, for_pause=True))

        rt = server.FastCuRuntime()
        res, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "if_text", "text": "ok", "then": [{"op": "click", "x": 1, "y": 1}]}]})
        self.assertFalse(res["ok"])
        self.assertIn("require_window", res["error"])

        # 2) cu_skill_run calls release_all on failure
        with patch.object(rt.skills, "run", side_effect=RuntimeError("boom")), \
             patch.object(rt.uinput, "release_all") as rel:
            with self.assertRaises(RuntimeError):
                rt.handle_tool("cu_skill_run", {"name": "s", "require_window": "blender"})
        rel.assert_called_once()

        # 3) clamp_roi and expect.changed with out-of-bounds ROI (no ZeroDivisionError)
        self.assertIsNone(vision.clamp_roi((100, 100, 3), [500, 500, 10, 10]))
        self.assertEqual(vision.clamp_roi((100, 100, 3), [-5, -5, 20, 20]).to_dict(), {"x": 0, "y": 0, "w": 15, "h": 15})
        img = np.zeros((40, 60, 3), dtype=np.uint8)
        fr = CachedFrame(image=img, width=60, height=40, timestamp=0.0, seq=1)
        ok, why = rt._expect_met({"changed": True, "roi": [999, 999, 20, 20]}, fr, fr)
        self.assertFalse(ok)
        self.assertIn("outside frame", why)

        # 4) compare_read_values skips non-numeric entries instead of raising ValueError
        self.assertEqual(compare_read_values(["abc", 2.5, 0], ["2.5"]), [])

        # 5) ui_map require_context rejects entry without context when caller supplies one
        with tempfile.TemporaryDirectory() as td:
            um = ui_map.UiMapStore(Path(td) / "ui_map.json")
            um.remember("app", "btn", 10, 20, win_rect={"x": 0, "y": 0, "w": 100, "h": 100})
            self.assertIsNone(um.lookup("app", "btn", win_rect={"x": 0, "y": 0, "w": 100, "h": 100}, context="modal", require_context=True))

        # 6) CachedFrame frees _raw after lazy conversion to RGB
        raw = np.zeros((10, 10, 4), dtype=np.uint8)
        cfr = CachedFrame(image=None, width=10, height=10, timestamp=0.0, seq=2, raw=raw, raw_format="BGRx")
        _ = cfr.image
        self.assertIsNone(cfr._raw)

        # 7) cu_observe mode=full/window calls _sync_screen_size
        rt.capture.inject_frame(img)
        with patch.object(rt, "_sync_screen_size") as sync_sz:
            rt.observe({"mode": "full", "tree": "none", "wait_settled": False})
        sync_sz.assert_called_once()

        # 8) CachedFrame pixel_rgb / crop_rgb read raw BGRx without full-frame RGB conversion
        raw_bgrx = np.zeros((20, 30, 4), dtype=np.uint8)
        raw_bgrx[5, 7] = [10, 20, 200, 255]  # BGRx -> RGB [200, 20, 10]
        rfr = CachedFrame(image=None, width=30, height=20, timestamp=0.0, seq=3, raw=raw_bgrx, raw_format="BGRx")
        self.assertEqual(rfr.pixel_rgb(7, 5), [200, 20, 10])
        self.assertIsNone(rfr._image)
        crop = rfr.crop_rgb([5, 3, 6, 5])
        self.assertEqual(list(crop[2, 2]), [200, 20, 10])
        self.assertIsNone(rfr._image)

        # 9) EIS backend shim loads and move_to/move_and_click dispatch to eis_abs when ready
        calls = []

        class _FakeEis:
            def ready(self):
                return True

            def move_abs(self, x, y):
                calls.append(("move", x, y))
                return True

            def move_and_click(self, x, y, button="left", count=1, hold_ms=2, gap_ms=4):
                calls.append(("click", x, y, button, count))
                return True

            def scroll(self, dx=0, dy=0):
                calls.append(("scroll", dx, dy))
                return True

        rt.uinput.set_eis_backend(_FakeEis())
        self.assertEqual(rt.uinput.move_to(300, 200)["method"], "eis_abs")
        self.assertEqual(rt.uinput.move_and_click(300, 200, button="left", count=2)["method"], "eis_abs")
        self.assertEqual(rt.uinput.scroll(dy=3, dx=-1)["method"], "eis_scroll")
        self.assertEqual(calls, [("move", 300, 200), ("click", 300, 200, "left", 2), ("scroll", -1, 3)])

        # 10) vlm_end yes/no question routes to check_with_local_vlm fast-path
        with patch("fast_cu.deps.check_with_local_vlm", return_value={"ok": True, "passed": True, "raw": "Yes", "latency_ms": 11.0}) as cvlm:
            out_yn, _ = rt.handle_tool("cu_batch", {"steps": [{"op": "sleep_ms", "ms": 1}], "vlm_end": "Is it orange?", "wait_settled": False})
        self.assertTrue(out_yn["vlm"]["fast"])
        self.assertTrue(out_yn["vlm"]["passed"])
        self.assertEqual(cvlm.call_args.kwargs["max_side"], 392)

        # 11) EIS XKB keyboard typing fast-path & llama-server/ollama payload options
        from fast_cu import local_vlm
        typed = []

        class _FakeEisKbd:
            def kbd_ready(self):
                return True

            def type_text(self, t):
                typed.append(t)
                return True

        rt.eis = _FakeEisKbd()
        tres = rt.type_text({"text": "Add Cube"})
        self.assertEqual(tres["method"], "eis_xkb")
        self.assertEqual(typed, ["Add Cube"])
        with patch.dict("os.environ", {"FAST_CU_VLM_BACKEND": "llama"}):
            p_llama = local_vlm._make_payload("m", "q", "b64", 1)
        self.assertTrue(p_llama["cache_prompt"])
        self.assertEqual(p_llama["n_predict"], 1)
        with patch.dict("os.environ", {"FAST_CU_VLM_BACKEND": "ollama"}):
            p_oll = local_vlm._make_payload("m", "q", "b64", 1)
        self.assertEqual(p_oll["keep_alive"], -1)


class TestV100ClosedLoopAndAudit(unittest.TestCase):
    def test_causal_correlator_and_logprobs(self):
        from fast_cu.local_vlm import _extract_p_yes
        from fast_cu.servo import CausalCorrelator

        cc = CausalCorrelator(default_ms=40.0, alpha=0.5)
        self.assertEqual(cc.estimate_ms("blender"), 40.0)
        cc.record("Blender", 20.0)
        cc.record("blender", 60.0)
        self.assertEqual(cc.estimate_ms("blender"), 40.0)
        self.assertEqual(cc.snapshot()["blender"]["samples"], 2)

        choice = {
            "logprobs": {
                "content": [
                    {
                        "top_logprobs": [
                            {"token": "Yes", "logprob": -0.1},
                            {"token": "No", "logprob": -2.5},
                        ]
                    }
                ]
            }
        }
        p_yes = _extract_p_yes(choice)
        self.assertIsNotNone(p_yes)
        assert p_yes is not None
        self.assertGreater(p_yes, 0.85)
        self.assertLessEqual(p_yes, 1.0)

    def test_optical_flow_detects_shift(self):
        from fast_cu.servo import estimate_flow_vector

        rng = np.random.default_rng(7)
        base = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
        shifted = np.roll(base, shift=6, axis=1)
        dx, _dy, mag = estimate_flow_vector(base, shifted)
        self.assertGreater(dx, 2.0)
        self.assertGreater(mag, 2.0)

    def test_eis_shim_loads(self):
        from fast_cu import eis_input
        if not eis_input._SHIM_PATH.exists():
            self.skipTest("optional libfast_cu_eis.so not built")
        self.assertTrue(eis_input.EisPointer().available)

    def test_nested_steps_recheck_window_guard(self):
        from fast_cu import server
        rt = server.FastCuRuntime()
        rt.safety.check = lambda: None
        rt.capture.get_latest = lambda: None
        rt.uinput.press_combo = lambda *a, **k: {"ok": True}
        rt.uinput.hold_keys = lambda *a, **k: {"ok": True}
        checks = []
        rt._active_matches = lambda w, refocus=True: (checks.append(w) or True, {})
        rt._batch_require_window = "blender"
        rt._batch_guard_checked = True  # the batch loop checked the outer step
        rt.execute_step({"op": "key", "combo": "tab"})
        rt.execute_step({"op": "key", "combo": "tab"})
        self.assertEqual(checks, ["blender"])

    def test_release_all_releases_eis_keys(self):
        from fast_cu.input_ctrl import UInputController

        released = []

        class _FakeEis:
            def kbd_ready(self):
                return True

            def key(self, code, down):
                if not down:
                    released.append(code)
                return True

        ctrl = UInputController()
        ctrl._ensure_open()
        ctrl.set_eis_backend(_FakeEis())
        ctrl.key_down("shift+w")
        self.assertEqual(len(ctrl._held_ui_keys), 2)
        ctrl.release_all()
        self.assertEqual(len(ctrl._held_ui_keys), 0)
        self.assertEqual(len(released), 2)

    def test_type_text_split_respects_pause_and_submit(self):
        from unittest.mock import patch

        rt = FastCuRuntime()
        calls = []

        with patch.object(rt.uinput, "press_combo", side_effect=lambda c: calls.append(("combo", c)) or {"ok": True}):
            with patch.object(rt.safety, "check", return_value=None):
                res = rt.type_text({"text": "1\t2\r\n3", "submit": True, "clear": True})
        self.assertTrue(res["ok"])
        self.assertEqual(calls[-1], ("combo", "enter"))

        with patch.object(rt.safety, "check", return_value={"ok": False, "paused": True}):
            res_p = rt.type_text({"text": "1\t2"})
        self.assertFalse(res_p["ok"])
        self.assertTrue(res_p.get("paused"))

    def test_servo_hold_until_triggers_on_diff(self):
        from fast_cu.servo import CausalCorrelator, servo_hold_until

        rt = FastCuRuntime()
        img0 = np.zeros((60, 60, 3), dtype=np.uint8)
        img1 = np.full((60, 60, 3), 255, dtype=np.uint8)
        rt.capture.inject_frame(img0)
        cc = CausalCorrelator()

        import threading

        def _flip():
            import time

            time.sleep(0.025)
            rt.capture.inject_frame(img1)

        t = threading.Thread(target=_flip, daemon=True)
        t.start()
        res = servo_hold_until(rt.capture, rt.uinput, combo="w", max_ms=300, min_diff_ratio=0.1, poll_ms=5, correlator=cc, app_id="test")
        t.join(timeout=1.0)
        self.assertTrue(res["ok"])
        self.assertTrue(res["triggered"])
        self.assertEqual(res["mode"], "diff")
        self.assertLess(res["elapsed_ms"], 200.0)

        # Flow mode triggers on genuine scene translation
        rng = np.random.default_rng(11)
        f0 = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
        f1 = np.roll(f0, shift=8, axis=1)
        rt.capture.inject_frame(f0)

        def _shift():
            import time

            time.sleep(0.025)
            rt.capture.inject_frame(f1)

        t2 = threading.Thread(target=_shift, daemon=True)
        t2.start()
        res_f = servo_hold_until(rt.capture, rt.uinput, combo="d", mode="flow", min_flow_px=2.0, mask_hud=True, max_ms=300, poll_ms=5)
        t2.join(timeout=1.0)
        self.assertTrue(res_f["ok"])
        self.assertTrue(res_f["triggered"])
        self.assertEqual(res_f["mode"], "flow")
        self.assertGreater(abs(res_f["flow_px"][0]), 2.0)

    def test_v12_proxy_gray_and_watchdog_import(self):
        from fast_cu import safety_watchdog
        from fast_cu.capture import CachedFrame

        raw = np.zeros((100, 120, 4), dtype=np.uint8)
        raw[:, :, 2] = 200  # BGRx red channel
        fr = CachedFrame(raw=raw, raw_format="BGRx")
        pg = fr.proxy_gray(roi=[0, 0, 120, 100], stride=4)
        self.assertEqual(pg.shape, (25, 30))
        self.assertEqual(pg.dtype, np.uint8)
        self.assertGreater(int(pg[0, 0]), 40)
        self.assertTrue(callable(safety_watchdog.run_watchdog))
        # Ensure lazy full-frame conversion was NOT triggered
        self.assertIsNone(fr._image)

    def _run_goal(self, model, on_step=None, review="", reviews=None, screen=(100, 120), goal_reached=None, first=None, must_flip=None, **kwargs):
        """Run cu_goal on a black screen. model(image) gives the next action, on_step(rt, step) plays the program.

        `review` is the model's reply whenever it checks its work; those questions are collected in `reviews`.
        """
        import json
        import time
        from unittest.mock import patch

        from fast_cu.agent_loop import run_local_goal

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
                rt, verify_done=goal_reached is not None, post_chat_fn=_chat, **{"goal": "Open the launcher", "settle_timeout_ms": 50, **kwargs}
            )
        return res, steps, prompts, time.monotonic() - t0

    @staticmethod
    def _show_after(delay_s):
        """A program that shows its window (a white screen) delay_s after an action."""
        import threading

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
        from unittest.mock import patch

        from fast_cu import agent_loop

        with patch.object(agent_loop, "_REACT_S", 0.15), patch.object(agent_loop, "_WAIT_S", 0.05), patch.object(agent_loop, "_WAIT_MIN_S", 0.0):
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
        from fast_cu.grounding import tesseract_available

        if not tesseract_available():
            self.skipTest("tesseract is not installed")

        def _picture(cart):
            img = np.full((400, 800, 3), 255, dtype=np.uint8)
            for text, at in (("Add", (200, 100)), (cart, (60, 300))):
                cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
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
        from unittest.mock import patch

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
        with patch("fast_cu.agent_loop._label_at", return_value=("Delete", "")):
            res, steps, _, _ = self._run_goal(lambda _image: click, _delete, first=_files(), goal_reached=lambda _image: True)
            self.assertEqual((res["status"], len(steps)), ("done", 1))
            rows[0] = 3
            res, steps, prompts, _ = self._run_goal(lambda _image: click, _delete, first=_files(), goal_reached=lambda _image: False)
        self.assertEqual((res["status"], len(steps)), ("stuck", 1))
        self.assertIn("worked already", prompts[2])

    def test_goal_does_not_delete_the_next_row(self):
        from unittest.mock import patch

        from fast_cu.grounding import tesseract_available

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
        with patch("fast_cu.agent_loop._label_at", side_effect=_label):
            res, steps, _, _ = self._run_goal(lambda _image: next(actions), _delete, first=_list(), goal="Delete the report")
        self.assertEqual((res["status"], len(steps), rows), ("stuck", 1, ["Milk", "Stamps"]))
        self.assertIn('beside "Milk"', res["reason"])

    def test_goal_clicks_in_the_right_row_and_only_once(self):
        from fast_cu.grounding import tesseract_available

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
        from fast_cu.grounding import tesseract_available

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
        from fast_cu.grounding import tesseract_available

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

        from unittest.mock import patch

        clicks = iter([{"op": "click_text", "text": "Stop sharing", "beside": name} for name in ("plan.pdf", "song.mp3", "song.mp3")])
        # Text recognition may have missed the other file before.
        with patch("fast_cu.agent_loop._is_another_row", return_value=False):
            res, _, _, _ = self._run_goal(lambda _image: next(clicks), _program, first=_list(), goal='Stop sharing "plan.pdf"')
        self.assertEqual((res["status"], files), ("stuck", ["song.mp3", "photo.png", "list.txt"]))

    def _run_goal_with_switches(self, clicks, on, goal="Turn on Wi-Fi", **kwargs):
        """Two switches in one window; the program tells their names, places and states."""
        from unittest.mock import patch

        from fast_cu.controls import Control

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
        res, steps, _, _ = self._run_goal_with_switches(iter([by_place]), {"Wi-Fi": True}, **{**wifi_off, "goal_reached": lambda _image: True})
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
        from fast_cu.controls import Control, meant

        popup, history, far = (Control("check box", n, (100, y, 20, 20), False) for n, y in (("Show popup", 100), ("Show in history", 130), ("Play sound", 400)))
        shown = [popup, history, far]
        self.assertEqual(meant(shown, history, 'Turn on "Show popup"'), popup)
        self.assertEqual(meant(shown, far, 'Turn on "Show popup"'), far)
        self.assertEqual(meant(shown, history, "Turn on Show popup and Show in history"), history)

    def test_goal_says_that_a_file_is_only_selected(self):
        from unittest.mock import patch

        from fast_cu.controls import Control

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
        from unittest.mock import patch

        from fast_cu.controls import Control
        from fast_cu.grounding import OcrMatch

        blue = OcrMatch("Blue", 1.0, 110, 160, 40, 20, 90.0)
        with patch.object(FastCuRuntime, "visible_controls", return_value=[Control("menu", "Red", (100, 100, 80, 90))]), \
             patch("fast_cu.agent_loop.grounding.find_text_in_image", return_value=[blue]):
            replies = iter([{"op": "click_text", "text": "Blue"}, {"op": "stuck"}])
            _, steps, _, _ = self._run_goal(lambda _image: next(replies), screen=(400, 800))
        self.assertEqual((steps[0]["x"], steps[0]["y"]), (130, 170))

    def test_a_click_on_a_label_is_meant_for_its_field(self):
        from fast_cu.controls import Control, field_beside

        place, save = Control("entry", "", (100, 100, 200, 24)), Control("button", "Save", (100, 140, 60, 24))
        self.assertEqual(field_beside([place, save], 40, 110), place)
        self.assertIsNone(field_beside([place, save], 40, 150))  # a button is not named by the text beside it
        self.assertIsNone(field_beside([place, save], 40, 60))

    def test_a_click_goes_to_a_close_control_only_if_it_is_clear_which(self):
        from fast_cu.controls import Control, at

        a, b = Control("button", "A", (100, 100, 50, 20)), Control("button", "B", (100, 126, 50, 20))
        row = Control("list item", "Row", (0, 90, 400, 40))
        self.assertEqual(at([a, b], 120, 92), a)
        self.assertIsNone(at([a, b], 120, 123))  # between the two
        self.assertIsNone(at([a, b], 120, 70))
        self.assertEqual(at([row, a], 110, 110), a)

    def test_goal_understands_a_number_as_a_name(self):
        from fast_cu.agent_loop import parse_agent_action

        self.assertEqual(parse_agent_action("click 2025"), {"op": "click_text", "text": "2025"})
        self.assertEqual(parse_agent_action("click 20 25")["op"], "click")

    def _run_goal_on_folder(self, model, goal, on_click):
        """A program with one folder. on_click(step) gives the height of what a step changes on the screen, 0 for nothing."""
        from unittest.mock import patch

        from fast_cu.controls import Control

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
            _, steps, _, _ = self._run_goal_on_folder(lambda _image, r=replies: next(r), "Open the folder Fotos", lambda step, n=selecting: n if step["op"] == "click" else 300)
            self.assertEqual([s.get("combo", s["op"]) for s in steps], ["click", "enter"])

    def test_goal_presses_enter_only_where_it_is_needed(self):
        for goal, rows in (("Open the folder Fotos", 300), ("Delete the folder Fotos", 20)):
            replies = iter([{"op": "click", "x": 187, "y": 275}] + [{"op": "stuck"}] * 5)
            _, steps, _, _ = self._run_goal_on_folder(lambda _image, r=replies: next(r), goal, lambda _step, n=rows: n)
            self.assertEqual([s["op"] for s in steps], ["click"])

    def test_goal_presses_no_enter_if_the_page_beside_the_list_has_opened(self):
        import threading
        from unittest.mock import patch

        from fast_cu.controls import Control

        def _program(rt, step):  # the entry is marked at once, its page follows, and the list stays
            for delay_s, width in ((0, 300), (0.15, 700)):
                img = np.zeros((400, 800, 3), dtype=np.uint8)
                img[100 : 120 if width == 300 else 350, 100:width] = 200
                threading.Timer(delay_s, rt.capture.inject_frame, [img]).start()

        with patch.object(FastCuRuntime, "visible_controls", return_value=[Control("list item", "Sounds", (100, 100, 200, 20), selected=True)]):
            replies = iter([{"op": "click", "x": 187, "y": 275}] + [{"op": "stuck"}] * 5)
            _, steps, _, _ = self._run_goal(lambda _image: next(replies), _program, screen=(400, 800), goal="Open the page Sounds")
        self.assertEqual([s["op"] for s in steps], ["click"])

    def test_goal_opens_a_folder_whose_selection_shows_in_a_panel_too(self):
        replies = iter([{"op": "click", "x": 187, "y": 275}] + [{"op": "stuck"}] * 5)
        _, steps, _, _ = self._run_goal_on_folder(lambda _image: next(replies), "Open the folder Fotos", lambda step: 60 if step["op"] == "click" else 300)
        self.assertEqual([s.get("combo", s["op"]) for s in steps], ["click", "enter"])  # 60 rows are 3.75 % of the picture

    def test_goal_types_the_new_name_without_its_ending(self):
        from unittest.mock import patch

        from fast_cu.controls import Control

        names = ["brief.txt", "other.txt"]

        def _program(rt, step):
            if step["op"] == "type":
                names[0] = step["text"] + ".txt"
            rt.capture.inject_frame(np.full((400, 800, 3), 0 if step["op"] == "type" else 60, dtype=np.uint8) if step["op"] != "click" else _selected)

        _selected = np.zeros((400, 800, 3), dtype=np.uint8)
        _selected[100:120, 100:300] = 200
        with patch.object(FastCuRuntime, "visible_controls", lambda _rt: [Control("list item", n, (100, 100 + 40 * k, 200, 20)) for k, n in enumerate(names)]):
            replies = iter([{"op": "click", "x": 187, "y": 275}])
            res, steps, _, _ = self._run_goal(lambda _image: next(replies), _program, screen=(400, 800), goal="Rename the file brief.txt to letter.txt")
        self.assertEqual([s.get("text", s.get("combo", s["op"])) for s in steps], ["click", "f2", "letter"])
        self.assertEqual((res["status"], names), ("done", ["letter.txt", "other.txt"]))

    def test_goal_prepares_renaming(self):
        replies = iter([{"op": "click", "x": 187, "y": 275}] + [{"op": "stuck"}] * 5)
        _, steps, prompts, _ = self._run_goal_on_folder(lambda _image: next(replies), "Rename the folder Fotos to Bilder", lambda step: 20 if step["op"] == "click" else 30)
        self.assertEqual([s.get("combo", s["op"]) for s in steps], ["click", "f2"])
        self.assertIn("Type the new name", prompts[1])

    def test_goal_is_reached_when_the_title_names_the_folder(self):
        from unittest.mock import patch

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

    def test_goal_stops_at_the_text_it_waits_for(self):
        from unittest.mock import patch

        def _program(rt, step):
            rt.capture.inject_frame(np.full((400, 800, 3), 60 if step["op"] == "scroll" else 200, dtype=np.uint8))

        def _words(picture, *_a, **_kw):
            return [("56", 0, 0, 9, 9, 90.0)] if picture[0, 0, 0] == 200 else [("560", 0, 0, 9, 9, 90.0)]

        goal = "Calculate 7 × 8 until the result 56 is shown"
        for last, status in (({"op": "key", "combo": "enter"}, "done"), ({"op": "type", "text": "56"}, "stuck")):  # typed, it proves nothing
            replies = iter([{"op": "scroll", "direction": "down"}, last] + [{"op": "stuck"}] * 5)
            with patch("fast_cu.agent_loop._read_words", side_effect=_words):
                res, steps, _, _ = self._run_goal(lambda _image, r=replies: next(r), _program, screen=(400, 800), goal=goal)
            self.assertEqual((res["status"], len(steps)), (status, 2))

    def test_what_a_goal_waits_for_and_renames(self):
        from fast_cu.controls import awaited_text, new_name

        for goal, text in (
            ("Calculate 7 × 8, until the result 56 is shown", "56"), ("Wait until the display shows 56.", "56"), ('Wait until "Done" appears', "Done"),
            ("Scroll until 5 items are shown", ""), ("Press next until 56 is shown and click OK", ""), ("Show 56", ""),
        ):
            self.assertEqual(awaited_text(goal), text, goal)
        for goal, name in (("Rename the file plan.txt to todo.txt", "todo.txt"), ('Benenne "plan.txt" in "todo.txt" um', "todo.txt"), ("Open plan.txt", "")):
            self.assertEqual(new_name(goal, "plan.txt"), name, goal)

    def test_goal_presses_a_corrected_key_only_once(self):
        from unittest.mock import patch

        from fast_cu.controls import Control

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
        from fast_cu.controls import asks_to_open

        for goal in ("Open the folder Fotos", 'Öffne den Ordner "Fotos"', "go to Fotos"):
            self.assertTrue(asks_to_open(goal, "Fotos"), goal)
        for goal in ("Rename Fotos", "Open the context menu of Fotos", "Open Dolphin and delete Fotos", "Open Fotos with Gwenview", "Open Fotos2"):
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
        from unittest.mock import patch

        from fast_cu.controls import Control

        replies = iter(["click 8\nclick 8"] + [{"op": "stuck"}] * 5)
        with patch.object(FastCuRuntime, "visible_controls", return_value=[Control("button", "Acht", (300, 100, 80, 50))]):
            _, steps, _, _ = self._run_goal(lambda _image: next(replies), screen=(400, 800))
        self.assertEqual((steps[0]["x"], steps[0]["y"]), (340, 125))

    def test_calculator_keys_are_known_by_their_sign(self):
        from fast_cu.atspi_tree import AtSpiCache, TreeNode
        from fast_cu.controls import Control, meant, named

        names = ["Sieben", "Acht", "Dividieren", "Multiplizieren", "Subtrahieren", "+/−", "Ist gleich"]
        seven, eight, divide, times, minus, _, equals = keys = [Control("button", n, (90 * k, 0, 80, 50)) for k, n in enumerate(names)]
        for text, key in (("8", eight), ("×", times), ("x", times), ("Mal", times), ("−", minus), ("=", equals), ("Sieben", seven), ("Neun", None)):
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
        from unittest.mock import patch

        sent = []

        def _chat(rt, _step):
            sent.append(1)
            img = np.zeros((800, 800, 3), dtype=np.uint8)
            img[: 60 * len(sent)] = 200
            rt.capture.inject_frame(img)

        clicks = iter([{"op": "click", "x": 100, "y": 300 + 60 * k} for k in range(9)])
        with patch("fast_cu.agent_loop._label_at", return_value=("Send", "")), patch("fast_cu.agent_loop._is_same_button", return_value=True):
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
        self.assertEqual([t.get("op") for t in res["trace"]].index("review"), 3)  # open, one question whether to repeat that, close, and not open again
        self.assertLess(len(steps), 5)

    def test_goal_reads_words_only_after_a_missed_text_click(self):
        def _run():
            replies = iter([{"op": "key", "combo": "a"}, {"op": "click_text", "text": "Oke"}, {"op": "click", "x": 1, "y": 1}, {"op": "done"}])
            with patch("fast_cu.agent_loop._ocr_labels_hint", return_value="OK") as ocr:
                _, _, prompts, _ = self._run_goal(lambda _image: next(replies), lambda _rt, step: {"ok": step["op"] != "click_text"})
            return ocr.call_count, ["OCR" in p for p in prompts]

        self.assertEqual(_run(), (1, [False, False, True, False]))
        with patch.dict("os.environ", {"FAST_CU_GOAL_OCR": "1"}):
            self.assertEqual(_run()[0], 4)
        with patch.dict("os.environ", {"FAST_CU_GOAL_OCR": "0"}):
            self.assertEqual(_run()[0], 0)

    def test_goal_reads_short_commands(self):
        from fast_cu.agent_loop import parse_agent_action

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
        from fast_cu.agent_loop import parse_review

        self.assertEqual(parse_review('ok {"seen":"a {b}","done":true,"next":""}'), (True, ""))
        for bad in ("", "no", "[1]", '{"done":"yes","next":["x"]}', '{"done":'):
            self.assertEqual(parse_review(bad), (False, ""))
        self.assertEqual(len(parse_review('{"next":"' + "x" * 900 + '"}')[1]), 200)

    def test_goal_cancel_ends_a_wait_at_once(self):
        import threading

        def _cancel_soon(rt, _step):
            threading.Timer(0.1, rt.epoch.cancel, ["test"]).start()

        replies = iter([{"op": "key", "combo": "meta"}, {"op": "wait"}])
        res, _, _, took = self._run_goal(lambda _image: next(replies), _cancel_soon)
        self.assertTrue(res["epoch_mismatch"])
        self.assertLess(took, 1.0)

    def test_agent_loop_goal_and_parser(self):
        from unittest.mock import patch

        from fast_cu.agent_loop import _map_action_to_step, parse_agent_action, run_local_goal

        self.assertEqual(parse_agent_action('{"op":"click","x":500,"y":250}')["op"], "click")
        self.assertEqual(parse_agent_action('Here: {"op":"done","reason":"ok"}')["op"], "done")
        self.assertIsNone(parse_agent_action('{"op":"rm_rf"}'))
        self.assertIsNone(parse_agent_action("not json"))

        step = _map_action_to_step({"op": "click", "x": 500, "y": 500}, 100, 50, 800, 600)
        self.assertEqual((step["x"], step["y"]), (500, 350))

        rt = FastCuRuntime()
        rt.capture.inject_frame(np.zeros((100, 120, 3), dtype=np.uint8))
        replies = iter([
            ({"choices": [{"message": {"content": '{"op":"key","combo":"enter"}'}}]}, 42.0),
            ({"choices": [{"message": {"content": '{"op":"done","reason":"menu closed"}'}}]}, 38.0),
            ({"choices": [{"message": {"content": "NO"}}]}, 20.0),  # reject premature done
            ({"choices": [{"message": {"content": '{"seen":"a dialog","done":false,"next":"press Escape"}'}}]}, 60.0),
            ({"choices": [{"message": {"content": "YES"}}]}, 19.0),  # the new picture shows that the goal is reached
        ])

        def _reply(*_a, **_k):
            data, ms = next(replies)
            if "press Escape" in str(data):  # the dialog closes now; the same picture is not checked twice
                rt.capture.inject_frame(np.full((100, 120, 3), 255, dtype=np.uint8))
            return data, ms

        with patch.object(rt.safety, "check", return_value=None):
            with patch.object(rt, "execute_step", return_value={"ok": True}) as ex:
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
        from unittest.mock import patch

        from fast_cu import local_vlm
        from fast_cu.agent_loop import parse_plan_steps, run_local_plan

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

        with patch.dict("os.environ", {
            "FAST_CU_VLM_URL": "http://127.0.0.1:8096/v1",
            "FAST_CU_VLM_MODEL": "Qwen4-35B",
            "FAST_CU_VLM_FAST_URL": "http://127.0.0.1:11435/v1",
            "FAST_CU_VLM_FAST_MODEL": "qwen3-vl:4b",
        }):
            st = local_vlm.vlm_status()
            self.assertEqual(st["fast_url"], "http://127.0.0.1:11435/v1")
            self.assertEqual(st["fast_model"], "qwen3-vl:4b")
            seen = []
            with patch("fast_cu.local_vlm._post_chat", side_effect=lambda u, p, timeout_s=4.0: (seen.append((u, p["model"])), ({"choices": [{"message": {"content": "YES"}}]}, 10.0))[1]):
                local_vlm.check_with_local_vlm(np.zeros((60, 60, 3), dtype=np.uint8), "Is it dark?")
            self.assertEqual(seen, [("http://127.0.0.1:11435/v1", "qwen3-vl:4b")])

            # 2-pass zoom-in crop on GUI-Owl-1.5-4B (normalized 0..1000 auto-detected)
            with patch.dict("os.environ", {"FAST_CU_VLM_MODEL": "GUI-Owl-1.5-4B-Instruct"}):
                replies = iter([
                    ({"choices": [{"message": {"content": "500,500"}}]}, 50.0),
                    ({"choices": [{"message": {"content": "250,750"}}]}, 40.0),
                ])
                with patch("fast_cu.local_vlm._post_chat", side_effect=lambda *_a, **_k: next(replies)):
                    zr = local_vlm.ground_with_local_vlm(np.zeros((500, 1000, 3), dtype=np.uint8), "Button", zoom_pass=True)
            self.assertTrue(zr["ok"])
            self.assertTrue(zr["zoom_pass"])
            self.assertEqual(zr["method"], "local_vlm_2pass")
            self.assertEqual(zr["latency_ms"], 90.0)
            self.assertTrue(zr["normalized_1000"])

    def test_v141_audit_regression_fixes(self):
        from unittest.mock import patch

        from fast_cu import local_vlm
        from fast_cu.agent_loop import parse_agent_action, parse_plan_steps
        from fast_cu.batch_helpers import expand_repeat

        # Recursive repeat allowlist bypass blocked
        self.assertIsNone(parse_plan_steps('[{"op":"repeat","each":[{}],"steps":[{"op":"shell_exec"}]}]'))
        self.assertIsNotNone(parse_plan_steps('[{"op":"repeat","each":[{}],"steps":[{"op":"key","combo":"f3"}]}]'))

        # expand_repeat caps depth and length
        with self.assertRaises(ValueError):
            expand_repeat([{"op": "repeat", "each": [{}], "steps": [{"op": "repeat", "each": [{}], "steps": [{"op": "repeat", "each": [{}], "steps": [{"op": "key", "combo": "a"}]}]}]}])
        with self.assertRaises(ValueError):
            expand_repeat([{"op": "repeat", "each": [{} for _ in range(250)], "steps": [{"op": "key", "combo": "a"}]}])

        # Thinking tags stripped and last JSON object wins
        act = parse_agent_action('<think>{"op":"stuck","reason":"old"}</think>{"op":"done","reason":"ok"}')
        self.assertEqual(act, {"op": "done", "reason": "ok"})

        # local_vlm safely handles content=null
        with patch.dict("os.environ", {"FAST_CU_VLM_URL": "http://127.0.0.1:11435/v1"}):
            with patch("fast_cu.local_vlm._post_chat", return_value=({"choices": [{"message": {"content": None, "reasoning_content": "YES"}}]}, 5.0)):
                res = local_vlm.check_with_local_vlm(np.zeros((40, 40, 3), dtype=np.uint8), "Dark?")
                self.assertTrue(res["ok"])
                self.assertTrue(res["passed"])
                qres = local_vlm.query_local_vlm(np.zeros((40, 40, 3), dtype=np.uint8), "What?")
                self.assertTrue(qres["ok"])
                self.assertEqual(qres["text"], "YES")
            # SentencePiece leading underscore stripped in logprobs
            lp_choice = {"logprobs": {"content": [{"top_logprobs": [{"token": "\u2581Yes", "logprob": -0.05}, {"token": "\u2581No", "logprob": -3.0}]}]}}
            p_yes = local_vlm._extract_p_yes(lp_choice)
            self.assertIsNotNone(p_yes)
            self.assertGreater(p_yes, 0.9)

        # cursor guard passes after_seq kwarg
        rt = FastCuRuntime()
        with patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender", "x": 100, "y": 100, "w": 500, "h": 500}), \
             patch("fast_cu.deps.cursor_pos_kwin", return_value=(10, 10)), \
             patch("fast_cu.kwin_bridge.cursor_seq", return_value=7), \
             patch("fast_cu.deps.wait_cursor_pos_update", return_value=(200, 200)) as mock_wait:
            err = rt._check_cursor_in_window("blender")
        self.assertIsNone(err)
        mock_wait.assert_called_once_with(timeout_s=0.025, after_seq=7)

        # expand_repeat limit in handle_jsonrpc returns JSON-RPC error instead of crashing
        resp = handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "cu_batch",
                    "arguments": {"steps": [{"op": "repeat", "each": [{} for _ in range(250)], "steps": [{"op": "key", "combo": "a"}]}]},
                },
            },
            rt,
        )
        self.assertTrue(resp["result"]["isError"])
        self.assertIn("exceeds max", resp["result"]["content"][0]["text"])

        # parse_plan_steps rejects non-list each
        self.assertIsNone(parse_plan_steps('[{"op":"repeat","each":5,"steps":[{"op":"key","combo":"a"}]}]'))

        # MCP cu_goal honors FAST_CU_GOAL_THINKING=1 when thinking arg is omitted
        with patch.dict("os.environ", {"FAST_CU_GOAL_THINKING": "1", "FAST_CU_VLM_URL": "http://127.0.0.1:11435/v1"}):
            with patch.object(rt.safety, "check", return_value=None), \
                 patch.object(rt, "_maybe_autostart_stream", return_value=False), \
                 patch("fast_cu.deps.run_local_goal", return_value={"ok": True}) as mock_goal:
                resp2 = handle_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": 100,
                        "method": "tools/call",
                        "params": {"name": "cu_goal", "arguments": {"goal": "test", "require_window": False, "unguarded_reason": "unit test"}},
                    },
                    rt,
                )
                self.assertTrue(mock_goal.called, msg=resp2)
                self.assertIsNone(mock_goal.call_args.kwargs["thinking"])

    def test_v143_behavior_tests_for_9_of_10(self):
        import os
        import signal
        import types
        from unittest.mock import MagicMock, patch, patch

        from fast_cu import grounding, safety_watchdog
        from fast_cu.safety import SafetyGuard
        from fast_cu.servo import CausalCorrelator, servo_drag, servo_scroll_to

        # 1. servo_drag: rejects dx=0,dy=0; ignores pre-reaction frame (mag=0) within wait_s; respects target sign
        class _FakeUI:
            def __init__(self):
                self._ecodes = types.SimpleNamespace(EV_KEY=1, EV_REL=2, REL_X=0, REL_Y=1, BTN_LEFT=272, BTN_RIGHT=273, BTN_MIDDLE=274)
                self._rel_ui = self
                self._held_rel_btns = set()
                self._error = None
                self.last_click_ts = 0.0
            def _ensure_rel_open(self): return True
            def write(self, *_a): pass
            def syn(self): pass
            def scroll(self, dy=0, dx=0): return {"ok": True}

        class _SeqCap:
            def __init__(self, frames):
                self._frames = frames
                self._idx = 0
            def get_latest(self):
                i = min(self._idx, len(self._frames) - 1)
                self._idx += 1
                return self._frames[i]

        def _mk_fr(val, seq):
            arr = np.full((60, 80), val, dtype=np.uint8)
            return types.SimpleNamespace(width=80, height=60, seq=seq, image=np.repeat(arr[:, :, None], 3, axis=2), proxy_gray=lambda roi=None, stride=1: arr)

        ui = _FakeUI()
        self.assertFalse(servo_drag(_SeqCap([_mk_fr(0, 1)]), ui, dx=0, dy=0)["ok"])
        # Frame 1: initial, Frame 2: pre-reaction (mag=0), Frame 3: real motion (mag=10 in +x)
        flow_seq = iter([(0.0, 0.0, 0.0), (10.0, 0.0, 10.0)])
        corr = CausalCorrelator(default_ms=80.0)
        with patch("fast_cu.servo.estimate_flow_gray", side_effect=lambda *_a, **_k: next(flow_seq, (0.0, 0.0, 0.0))):
            dr = servo_drag(_SeqCap([_mk_fr(10, 1), _mk_fr(10, 2), _mk_fr(20, 3)]), ui, dx=40, dy=0, target_flow_x=8.0, steps=3, settle_ms=60.0, correlator=corr, app_id="testapp")
        self.assertTrue(dr["ok"])
        self.assertFalse(dr["stuck"])
        self.assertEqual(dr["steps"], 1)
        self.assertEqual(dr["flow_px"], [10.0, 0.0])
        self.assertGreater(corr.snapshot()["testapp"]["samples"], 0)

        # 2. servo_scroll_to: aborts on scroll error; applies ROI offset on hit
        class _ErrUI(_FakeUI):
            def scroll(self, dy=0, dx=0): return {"ok": False, "error": "scroll boom"}
        sr_err = servo_scroll_to(_SeqCap([_mk_fr(0, 1)]), _ErrUI(), find_text_fn=lambda *_a, **_k: [], text="Missing", max_scrolls=2)
        self.assertFalse(sr_err["ok"])
        self.assertIn("scroll boom", sr_err["error"])

        hit_obj = types.SimpleNamespace(text="Target", score=0.95, center=(12, 20))
        sr_ok = servo_scroll_to(_SeqCap([_mk_fr(0, 1)]), ui, find_text_fn=lambda *_a, **_k: [hit_obj], text="Target", roi=[100, 200, 80, 60])
        self.assertTrue(sr_ok["ok"])
        self.assertEqual((sr_ok["match"]["cx"], sr_ok["match"]["cy"]), (112, 220))

        # 3. grounding: detect_default_lang respects FAST_CU_OCR_LANG and find_text_in_image uses lang="auto"
        orig_def, orig_fb = grounding._DEFAULT_LANG, grounding._FALLBACK_LANG
        try:
            grounding._DEFAULT_LANG = None
            grounding._FALLBACK_LANG = None
            with patch.dict(os.environ, {"FAST_CU_OCR_LANG": "deu"}):
                self.assertEqual(grounding.detect_default_lang(), "deu")
        finally:
            grounding._DEFAULT_LANG, grounding._FALLBACK_LANG = orig_def, orig_fb

        with patch("fast_cu.grounding._run_tesseract_cached", return_value=[("Einstellungen", 10, 10, 50, 12, 90.0)]) as mock_ocr:
            hits = grounding.find_text_in_image(np.zeros((40, 80, 3), dtype=np.uint8), "Einstellungen")
        self.assertEqual(len(hits), 1)
        self.assertEqual(mock_ocr.call_args.kwargs["lang"], "auto")

        # 4. safety_watchdog: nothing when busy=False; SIGUSR1 and "user active", but no PAUSE, when busy=True and motion >= threshold
        tmp_dir = Path(tempfile.mkdtemp(prefix="fast_cu_wd_"))
        try:
            pf, sf = tmp_dir / "PAUSE", tmp_dir / "STATUS"
            g = SafetyGuard(pause_file=pf, status_file=sf)
            g.agent_pid = 12345
            g.write_status("cu_batch", busy=False)

            ev_list = [types.SimpleNamespace(type=2, code=0, value=500)]
            fake_dev = MagicMock()
            fake_dev.name = "USB Mouse"
            fake_dev.phys = "usb-0000"
            fake_dev.capabilities.return_value = {2: [0, 1]}
            fake_dev.read.return_value = ev_list

            fake_ecodes = types.SimpleNamespace(EV_REL=2, REL_X=0, REL_Y=1, EV_KEY=1, KEY_A=30, BTN_LEFT=272, BTN_TOUCH=330)
            fake_evdev = types.SimpleNamespace(ecodes=fake_ecodes, list_devices=lambda: ["/dev/input/eventX"], InputDevice=lambda _p: fake_dev)

            class _FakeSel:
                def __init__(self): self.m = {}
                def register(self, d, _ev, data=None): self.m[d] = types.SimpleNamespace(data=data)
                def unregister(self, d): self.m.pop(d, None)
                def get_map(self): return self.m
                def select(self, timeout=0.25): return [(next(iter(self.m.values())), 1)] if self.m else []
                def close(self): pass

            alive_seq = iter([True, False])
            with patch.dict("sys.modules", {"evdev": fake_evdev}), \
                 patch.object(safety_watchdog.selectors, "DefaultSelector", _FakeSel), \
                 patch.object(safety_watchdog, "_pid_alive", side_effect=lambda _p: next(alive_seq, False)), \
                 patch("os.kill") as mock_kill:
                safety_watchdog.run_watchdog(12345, threshold_px=100, pause_file=pf, status_file=sf)
                self.assertFalse(g.user_active())
                mock_kill.assert_not_called()

            g.write_status("cu_batch", busy=True)
            alive_seq = iter([True, False])
            with patch.dict("sys.modules", {"evdev": fake_evdev}), \
                 patch.object(safety_watchdog.selectors, "DefaultSelector", _FakeSel), \
                 patch.object(safety_watchdog, "_pid_alive", side_effect=lambda _p: next(alive_seq, False)), \
                 patch("os.kill") as mock_kill:
                safety_watchdog.run_watchdog(12345, threshold_px=100, pause_file=pf, status_file=sf)
                self.assertTrue(g.user_active())
                self.assertFalse(pf.exists())
                mock_kill.assert_called_once_with(12345, signal.SIGUSR1)

            # a key press counts too, but not while another server is the one acting
            fake_dev.capabilities.return_value = {1: [30]}
            fake_dev.read.return_value = [types.SimpleNamespace(type=1, code=30, value=1)]
            other = SafetyGuard(pause_file=pf, status_file=sf)
            other.agent_pid = 999
            for mine, others, signals in ((False, True, 0), (True, False, 1), (True, True, 1)):
                g._side_file("user-active").unlink(missing_ok=True)
                g.write_status("cu_batch", busy=mine)
                other.write_status("cu_observe", busy=others)  # overwrites the shared status
                alive_seq = iter([True, False])
                with patch.dict("sys.modules", {"evdev": fake_evdev}), \
                     patch.object(safety_watchdog.selectors, "DefaultSelector", _FakeSel), \
                     patch.object(safety_watchdog, "_pid_alive", side_effect=lambda _p: next(alive_seq, False)), \
                     patch("os.kill") as mock_kill:
                    safety_watchdog.run_watchdog(12345, threshold_px=100, pause_file=pf, status_file=sf)
                    self.assertEqual((mock_kill.call_count, g.user_active()), (signals, bool(signals)))
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_fast_start_epoch_race_and_stale_batch(self) -> None:
        """(a) Stale epoch aborts cu_batch, cu_goal, and cu_plan with zero clicks after steering."""
        import types
        from fast_cu import agent_loop, server

        rt = server.FastCuRuntime()
        clicked: list[dict] = []
        rt.safety.check = lambda: None
        rt.safety.is_paused = lambda: False
        rt._maybe_autostart_stream = lambda: None
        rt._active_matches = lambda _w, refocus=True: (True, {"app_id": "blender", "caption": "Blender", "x": 0, "y": 0, "w": 800, "h": 600})

        orig_exec = rt._execute_step_core
        def _fake_exec(step: dict) -> dict:
            if step.get("op") == "click":
                clicked.append(step)
            return orig_exec(step) if step.get("op") == "sleep_ms" else {"ok": True}

        ep1 = rt.epoch.advance("input 1")
        # Advance to ep2 before ep1 batch runs -> must abort with 0 clicks
        ep2 = rt.epoch.advance("steer to input 2")
        res, _ = rt.handle_tool("cu_batch", {
            "steps": [{"op": "click", "x": 100, "y": 100}],
            "require_window": "blender",
            "epoch": ep1,
        })
        self.assertFalse(res["ok"])
        self.assertTrue(res["epoch_mismatch"])
        self.assertEqual(clicked, [])
        self.assertEqual(rt.epoch.snapshot()["epoch_aborted_batches"], 1)

        # Mid-batch steering: step 0 advances epoch, step 1 (click) must NOT execute
        rt._execute_step_core = _fake_exec
        def _advance_on_step0(step: dict) -> dict:
            if step.get("op") == "sleep_ms":
                rt.epoch.advance("user interrupted mid-batch")
                return {"ok": True}
            return _fake_exec(step)
        rt.execute_step = _advance_on_step0
        res2, _ = rt.handle_tool("cu_batch", {
            "steps": [{"op": "sleep_ms", "ms": 1}, {"op": "click", "x": 200, "y": 200}],
            "require_window": "blender",
            "epoch": ep2,
        })
        self.assertFalse(res2["ok"])
        self.assertTrue(res2["epoch_mismatch"])
        self.assertEqual(clicked, [])

        # cu_goal: epoch advances DURING VLM call -> action discarded, 0 steps executed
        ep3 = rt.epoch.advance("goal ep3")
        goal_execs: list[dict] = []
        rt.execute_step = lambda st: (goal_execs.append(st) or {"ok": True})
        fake_frame = types.SimpleNamespace(
            image=np.zeros((100, 100, 3), dtype=np.uint8),
            width=100, height=100, seq=1,
        )
        rt.capture.get_latest = lambda: fake_frame
        def _steering_vlm(_url, _payload, timeout_s=20.0):
            rt.epoch.advance("new input during VLM")
            return {"choices": [{"message": {"content": '{"op":"click","x":500,"y":500}'}}]}, 12.0
        gres = agent_loop.run_local_goal(
            rt, goal="click center", require_window="blender",
            epoch=ep3, post_chat_fn=_steering_vlm,
        )
        self.assertFalse(gres["ok"])
        self.assertTrue(gres["epoch_mismatch"])
        self.assertEqual(goal_execs, [])

        # cu_plan: epoch advances DURING planner call -> plan discarded, never executed
        ep4 = rt.epoch.advance("plan ep4")
        def _steering_plan(_url, _payload, timeout_s=30.0):
            rt.epoch.advance("new input during plan")
            return {"choices": [{"message": {"content": '[{"op":"click","x":10,"y":10}]'}}]}, 15.0
        pres = agent_loop.run_local_plan(
            rt, goal="do something", require_window="blender",
            execute=True, include_image=False, epoch=ep4, post_chat_fn=_steering_plan,
        )
        self.assertFalse(pres["ok"])
        self.assertTrue(pres["epoch_mismatch"])
        self.assertEqual(goal_execs, [])

    def test_fast_start_cancel_during_servo(self) -> None:
        """(b) Epoch cancellation aborts servo_drag, servo_scroll_to, and servo_hold_until immediately."""
        import threading
        import time
        import types
        from unittest.mock import MagicMock, patch
        from fast_cu import deps, server

        rt = server.FastCuRuntime()
        rt.safety.is_paused = lambda: False
        ep = rt.epoch.advance("servo test")
        rt._active_epoch = ep

        class _FakeUi:
            _held_ui_keys = ()
            def __init__(self):
                self._error = ""
                self._held_rel_btns = set()
                self._rel_ui = MagicMock()
                self._ecodes = types.SimpleNamespace(EV_KEY=1, EV_REL=2, REL_X=0, REL_Y=1, BTN_LEFT=0x110)
                self.last_click_ts = 0.0
                self.scrolls = 0
                self.key_up_calls = 0
            def _ensure_rel_open(self): return True
            def cursor(self): return None
            def scroll(self, dy=0, dx=0):
                self.scrolls += 1
                rt.epoch.cancel("Esc during scroll")
                return {"ok": True}
            def key_down(self, combo): return {"ok": True}
            def key_up(self, combo):
                self.key_up_calls += 1
                return {"ok": True}

        seq_state = {"seq": 1}
        class _FakeCap:
            def get_latest(self):
                seq_state["seq"] += 1
                arr = np.full((64, 64, 3), (seq_state["seq"] * 3) % 255, dtype=np.uint8)
                return types.SimpleNamespace(image=arr, seq=seq_state["seq"], width=64, height=64)

        rt.capture = _FakeCap()
        rt.uinput = _FakeUi()
        rt._active_app_and_rect = lambda _s: ("blender", None)

        # servo_scroll_to cancels mid-loop
        with patch.object(deps, "find_text_in_image", return_value=[]):
            sres = rt.servo_scroll_to(text="NeverFound", max_scrolls=10, settle_ms=50.0)
        self.assertFalse(sres["ok"])
        self.assertTrue(sres.get("cancelled"))
        self.assertTrue(sres.get("epoch_mismatch"))
        self.assertEqual(rt.uinput.scrolls, 1)

        # servo_hold_until cancels and ALWAYS calls key_up
        ep2 = rt.epoch.advance("servo hold test")
        rt._active_epoch = ep2
        def _cancel_timer():
            time.sleep(0.015)
            rt.epoch.cancel("Esc during hold")
        t = threading.Thread(target=_cancel_timer, daemon=True)
        t.start()
        hres = rt.servo_hold_until(combo="w", max_ms=500, poll_ms=5.0)
        t.join(timeout=1.0)
        self.assertFalse(hres["ok"])
        self.assertTrue(hres.get("cancelled"))
        self.assertTrue(hres.get("epoch_mismatch"))
        self.assertGreaterEqual(rt.uinput.key_up_calls, 1)

        # servo_drag cancels and releases held mouse button
        ep3 = rt.epoch.advance("servo drag test")
        rt._active_epoch = ep3
        rt.epoch.cancel("Esc before drag step")
        dres = rt.servo_drag(dx=100, dy=0, steps=10, settle_ms=10.0)
        self.assertFalse(dres["ok"])
        self.assertTrue(dres.get("cancelled"))
        self.assertTrue(dres.get("epoch_mismatch"))
        self.assertEqual(len(rt.uinput._held_rel_btns), 0)
        self.assertGreaterEqual(rt.epoch.snapshot()["epoch_aborted_servos"], 3)

    def test_fast_start_optimistic_guard_and_prefetch(self) -> None:
        """(c) Optimistic mode allows reversible ops, hard-blocks mutating/dangerous ops, and tracks prefetch_hit."""
        import types
        from fast_cu import server
        from fast_cu.fast_start import is_optimistic_safe

        # Allowed reversible steps
        for safe_step in [
            {"op": "servo_scroll_to", "text": "Display"},
            {"op": "scroll", "dy": -3},
            {"op": "highlight", "roi": [10, 10, 80, 30], "label": "target"},
            {"op": "key", "combo": "ctrl+tab"},
            {"op": "key", "combo": "ctrl+f"},
            {"op": "read_text"},
        ]:
            ok, why = is_optimistic_safe(safe_step)
            self.assertTrue(ok, f"expected safe for {safe_step}, got: {why}")

        # Hard-blocked mutating / destructive steps (DE + EN)
        for bad_step in [
            {"op": "type", "text": "hello"},
            {"op": "set_fields", "label": "X", "values": [1]},
            {"op": "servo_drag", "dx": 50, "dy": 0},
            {"op": "stroke", "points": [[0, 0], [10, 10]]},
            {"op": "key", "combo": "delete"},
            {"op": "key", "combo": "enter"},
            {"op": "key", "combo": "ctrl+s"},
            {"op": "dbus", "action": "clipboard_set", "value": "x"},
            {"op": "click_text", "text": "Delete", "reversible": True},
            {"op": "click_text", "text": "Löschen", "reversible": True},
            {"op": "click_text", "text": "Senden", "reversible": True},
            {"op": "click_text", "text": "Bestätigen", "reversible": True},
            {"op": "click_text", "text": "Bezahlen", "reversible": True},
            {"op": "click_text", "text": "Überschreiben", "reversible": True},
            {"op": "click_text", "text": "Konto Löschung", "reversible": True},
            {"op": "click", "x": 10, "y": 10, "reversible": True},
            {"op": "key", "key": "tab", "keys": "ctrl+w"},  # alias: "keys" is what gets pressed
            {"op": "if_text", "text": "x", "then": [{"op": "click", "x": 1, "y": 1}]},
        ]:
            ok, why = is_optimistic_safe(bad_step)
            self.assertFalse(ok, f"expected BLOCKED for {bad_step}, got allowed: {why}")

        # Runtime integration: cu_batch(optimistic=True) blocks mutating step before execution
        rt = server.FastCuRuntime()
        rt.safety.check = lambda: None
        rt._maybe_autostart_stream = lambda: None
        rt._active_app_and_rect = lambda _s: ("blender", {"x": 0, "y": 0, "w": 800, "h": 600})
        rt.capture.get_latest = lambda: types.SimpleNamespace(
            image=np.zeros((100, 100, 3), dtype=np.uint8),
            width=100, height=100, seq=42,
        )
        ep = rt.epoch.advance("prefetch test")
        pf_res, _ = rt.handle_tool("cu_prefetch", {
            "hint": "open properties",
            "app_hint": "blender",
            "epoch": ep,
            "warm_ocr": False,
            "warm_atspi": False,
            "sync": True,
        })
        self.assertTrue(pf_res["ok"])
        self.assertTrue(pf_res["read_only"])

        blocked_res, _ = rt.handle_tool("cu_batch", {
            "steps": [{"op": "type", "text": "rm -rf"}],
            "require_window": "blender",
            "epoch": ep,
            "optimistic": True,
        })
        self.assertFalse(blocked_res["ok"])
        self.assertTrue(blocked_res["optimistic_blocked"])
        self.assertEqual(rt.epoch.snapshot()["optimistic_blocked"], 1)

        # Safe batch with matching epoch gets prefetch_hit=True
        ok_res, _ = rt.handle_tool("cu_batch", {
            "steps": [{"op": "highlight", "roi": [1, 2, 30, 20], "label": "ok"}],
            "require_window": "blender",
            "epoch": ep,
            "optimistic": True,
        })
        self.assertTrue(ok_res["ok"])
        self.assertTrue(ok_res["prefetch_hit"])
        self.assertEqual(rt.epoch.snapshot()["prefetch_hits"], 1)

        # After advancing epoch, old prefetch is discarded (prefetch_hit=False)
        ep_new = rt.epoch.advance("new turn")
        miss_res, _ = rt.handle_tool("cu_batch", {
            "steps": [{"op": "highlight", "roi": [1, 2, 30, 20], "label": "ok"}],
            "require_window": "blender",
            "epoch": ep_new,
            "optimistic": True,
        })
        self.assertTrue(miss_res["ok"])
        self.assertFalse(miss_res["prefetch_hit"])
        self.assertGreaterEqual(rt.epoch.snapshot()["prefetch_discarded_stale"], 1)

    def test_fast_start_audit_hardening_repeat_framesig_and_takeover_resume(self) -> None:
        """Audit fixes: (1) nested repeat $var bypass blocked in cu_start, (2) prefetch invalidated on win_rect/frame_sig change, (3) pause->resume invalidates old epoch."""
        import os
        import shutil
        import tempfile
        import types
        from unittest.mock import patch
        from fast_cu import safety, server
        from fast_cu.fast_start import check_batch_optimistic
        from fast_cu.skills import SkillStore

        # (1) Nested repeat variable substitution bypass must be blocked
        nested_bad = [
            {
                "op": "repeat",
                "steps": [{"op": "click_text", "text": "$btn", "reversible": True}],
                "each": [{"btn": "Alle Änderungen verwerfen"}],
            }
        ]
        ok, bad_idx, why = check_batch_optimistic(nested_bad)
        self.assertFalse(ok)
        self.assertEqual(bad_idx, 0)
        self.assertIn("click_text", why)

        nested_bad_close = [
            {
                "op": "repeat",
                "steps": [{"op": "click_text", "text": "$btn", "reversible": True}],
                "each": [{"btn": "Konto schließen"}],
            }
        ]
        ok2, _, why2 = check_batch_optimistic(nested_bad_close)
        self.assertFalse(ok2)
        self.assertIn("click_text", why2)

        tmp_dir = Path(tempfile.mkdtemp(prefix="fast-cu-audit-"))
        try:
            rt = server.FastCuRuntime()
            rt.atspi = types.SimpleNamespace(available=False)
            rt.skills = SkillStore(directory=tmp_dir / "skills")
            rt.safety.check = lambda: None
            rt._maybe_autostart_stream = lambda: None
            rt._active_matches = lambda _w, refocus=True: (True, {"app_id": "blender", "caption": "Blender", "x": 0, "y": 0, "w": 800, "h": 600})
            rt.skills.save(
                "sneaky_repeat",
                nested_bad,
                description="sneaky",
                triggers=["verwerf test"],
            )
            s_res, _ = rt.handle_tool("cu_start", {
                "input": "verwerf test",
                "require_window": "blender",
                "optimistic": True,
                "run_skill": True,
                "plan": False,
            })
            self.assertEqual(s_res["stage0"]["kind"], "skill_blocked")
            self.assertTrue(s_res["stage0"]["optimistic_blocked"])

            # (2) Prefetch invalidated when win_rect moves or frame content hash changes
            state = {
                "rect": {"x": 0, "y": 0, "w": 400, "h": 300},
                "img": np.zeros((300, 400, 3), dtype=np.uint8),
            }
            rt._active_app_and_rect = lambda _s: ("blender", dict(state["rect"]))
            rt.capture.get_latest = lambda: types.SimpleNamespace(
                image=state["img"], width=400, height=300, seq=10,
            )
            ep = rt.epoch.advance("pf hash test")
            pf_res, _ = rt.handle_tool("cu_prefetch", {
                "hint": "hash", "app_hint": "blender", "epoch": ep,
                "warm_ocr": False, "warm_atspi": False, "sync": True,
            })
            self.assertTrue(pf_res["ok"])

            # Exact same rect + frame -> HIT
            hit_res, _ = rt.handle_tool("cu_batch", {
                "steps": [{"op": "highlight", "roi": [1, 1, 20, 20], "label": "a"}],
                "require_window": "blender", "epoch": ep, "optimistic": True,
            })
            self.assertTrue(hit_res["prefetch_hit"])

            # Moved win_rect -> STALE MISS
            state["rect"] = {"x": 50, "y": 0, "w": 400, "h": 300}
            rect_miss, _ = rt.handle_tool("cu_batch", {
                "steps": [{"op": "highlight", "roi": [1, 1, 20, 20], "label": "b"}],
                "require_window": "blender", "epoch": ep, "optimistic": True,
            })
            self.assertFalse(rect_miss["prefetch_hit"])
            self.assertEqual(rt.epoch.snapshot()["last_prefetch_status"], "win_rect_changed")

            # Restore rect, mutate frame pixels -> STALE MISS
            state["rect"] = {"x": 0, "y": 0, "w": 400, "h": 300}
            state["img"] = np.full((300, 400, 3), 180, dtype=np.uint8)
            sig_miss, _ = rt.handle_tool("cu_batch", {
                "steps": [{"op": "highlight", "roi": [1, 1, 20, 20], "label": "c"}],
                "require_window": "blender", "epoch": ep, "optimistic": True,
            })
            self.assertFalse(sig_miss["prefetch_hit"])
            self.assertEqual(rt.epoch.snapshot()["last_prefetch_status"], "frame_sig_changed")

            # (3) Takeover PAUSE -> cu_resume invalidates pre-pause epoch (0 stray clicks)
            rt.safety = safety.SafetyGuard(pause_file=tmp_dir / "PAUSE", status_file=tmp_dir / "STATUS.json")
            pre_ep = rt.epoch.advance("before takeover")
            clicked: list[dict] = []
            rt.execute_step = lambda st: (clicked.append(st) or {"ok": True})
            rt.handle_tool("cu_pause", {"reason": "physical mouse takeover"})
            with patch.dict(os.environ, {"FAST_CU_ALLOW_AGENT_RESUME": "1"}):
                res_resume, _ = rt.handle_tool("cu_resume", {})
            self.assertTrue(res_resume["ok"])
            stale_after_resume, _ = rt.handle_tool("cu_batch", {
                "steps": [{"op": "click", "x": 10, "y": 10}],
                "require_window": "blender",
                "epoch": pre_ep,
            })
            self.assertFalse(stale_after_resume["ok"])
            self.assertTrue(stale_after_resume["epoch_mismatch"])
            self.assertEqual(clicked, [])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class TestUserSteersWhileWorking(unittest.TestCase):
    """Notes from the overlay, and waiting while the user is active."""

    def setUp(self):
        import queue
        import threading
        import fast_cu.runtime as runtime_mod
        from fast_cu.rpc import serve
        from fast_cu.safety import SafetyGuard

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
        import time
        end = time.monotonic() + 3
        while not self.rt._call_running and time.monotonic() < end:
            time.sleep(0.01)
        time.sleep(0.1)

    def test_a_note_ends_the_running_action(self):
        import time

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
        import time
        import fast_cu.rpc as rpc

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
        with patch("fast_cu.deps.list_windows_kwin", return_value=[{"app_id": "fast-cu", "active": True}]), \
             patch("fast_cu.deps.focus_window_kwin") as focus:
            self.overlay.hold()
            self.assertFalse(self.rt._active_matches("kwrite")[0])
            self.assertIn("writing", self.rt._execute_step_core({"op": "focus_window", "query": "kwrite"})["error"])
            focus.assert_not_called()
            self.overlay.hold(False)
            self.rt._active_matches("kwrite")
            focus.assert_called()

    def test_waits_for_the_user_and_then_reports_the_interruption(self):
        import time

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
        import threading
        import time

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
        import time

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


class TestVoiceInput(unittest.TestCase):
    def setUp(self):
        import fast_cu.voice as voice

        self.voice = voice
        p = patch.object(voice, "TAIL_S", 0.0)
        p.start()
        self.addCleanup(p.stop)
        self.mic = MagicMock()
        self.mic.failed.return_value = False
        self.mic.close.return_value = bytes(2 * voice.RATE)
        self.engine = MagicMock()
        self.v = voice.VoiceInput(self.mic, self.engine)

    def _poll(self):
        import time

        end = time.monotonic() + 3
        while (r := self.v.poll()) is None and time.monotonic() < end:
            time.sleep(0.01)
        return r

    def test_speak_and_get_the_text(self):
        self.engine.transcribe.return_value = " stop "
        self.assertTrue(self.v.start())
        self.assertIsNone(self.v.poll())
        self.mic.close.assert_not_called()
        self.v.finish()
        self.assertEqual(self._poll(), ("text", "stop"))
        self.mic.close.assert_called_once()
        self.assertEqual(self.v.state, "idle")

    def test_the_microphone_goes_off_by_itself(self):
        self.engine.transcribe.return_value = "x"
        with patch.object(self.voice, "MAX_SPEECH_S", 0.0):
            self.v.start()
            self.v.poll()
        self.mic.close.assert_called_once()

    def test_a_cancelled_recording_never_answers(self):
        import threading

        go = threading.Event()
        self.engine.transcribe.side_effect = lambda _a: go.wait(3) and "old"
        self.v.start()
        self.v.finish()
        self.v.poll()
        self.assertEqual(self.v.state, "recognizing")
        self.v.cancel()
        self.engine.transcribe.side_effect = None
        self.engine.transcribe.return_value = "new"
        self.v.start()
        go.set()
        self.v.finish()
        self.assertEqual(self._poll(), ("text", "new"))
        self.assertIsNone(self.v.poll())

    def test_problems_are_reported(self):
        self.mic.open.side_effect = OSError
        self.assertFalse(self.v.start())
        self.mic.open.side_effect = None
        for audio, said in ((b"", None), (bytes(2 * self.voice.RATE), ""), (bytes(2 * self.voice.RATE), OSError())):
            self.mic.close.return_value = audio
            self.engine.transcribe.side_effect = [said]
            self.v.start()
            self.v.finish()
            self.assertEqual(self._poll()[0], "error")
            self.assertEqual(self.v.state, "idle")
        self.v.start()
        self.mic.failed.return_value = True
        self.assertEqual(self._poll()[0], "error")

    def test_a_changed_model_file_is_not_installed(self):
        import io

        tmp = Path(tempfile.mkdtemp(prefix="fast_cu_voice_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "model").mkdir()
        with patch.object(self.voice, "VOICE_DIR", tmp), patch("urllib.request.urlopen", return_value=io.BytesIO(b"other")):
            with self.assertRaises(SystemExit):
                self.voice._download("tokens.txt", "0" * 64)
        self.assertEqual(list((tmp / "model").iterdir()), [])


if __name__ == "__main__":
    unittest.main()


class TestServeLoop(unittest.TestCase):
    """Cancel and pause must act while a call is still running."""

    def _run(self, *stoppers):
        import io
        import threading
        from fast_cu import server

        rt = server.FastCuRuntime()
        rt.safety.check = lambda: None
        rt.safety.pause = lambda reason="": {"ok": True, "paused": True}
        rt._maybe_autostart_stream = lambda: None
        started, stopped, out = threading.Event(), threading.Event(), io.StringIO()
        ran = []
        real = rt.handle_tool

        def handle(name, args):
            if name != "cu_batch":
                res = real(name, args)
                stopped.set()
                return res
            ran.append(args["n"])
            epoch = rt.epoch.current_epoch
            started.set()
            stopped.wait(5)
            return {"ok": True, "was_cancelled": rt.epoch.is_stale(epoch)}, None

        rt.handle_tool = handle

        def call(i, name, **args):
            return json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}}) + "\n"

        def lines():
            yield call(1, "cu_batch", n=1)
            started.wait(5)
            yield call(2, "cu_batch", n=2)
            for s in stoppers:
                yield s if s.startswith("{") else call(3, s)

        server.serve(rt, lines(), out)
        return ran, {r["id"]: r["result"]["content"][0]["text"] for r in map(json.loads, out.getvalue().splitlines())}

    def test_cancel_and_pause_reach_a_running_call(self):
        for tool in ("cu_cancel", "cu_pause"):
            ran, res = self._run(tool)
            self.assertEqual(ran, [1], tool)  # the queued call never ran
            self.assertIn('"was_cancelled": true', res[1].replace('":true', '": true'))
            self.assertIn("not run", res[2])
            self.assertIn(3, res)

    def test_sleep_step_stops_on_cancel(self):
        import threading
        import time
        from fast_cu import server

        rt = server.FastCuRuntime()
        rt.safety.check = lambda: None
        rt._active_epoch = rt.epoch.current_epoch
        threading.Timer(0.1, rt.epoch.cancel).start()
        t0 = time.monotonic()
        res = rt.execute_step({"op": "sleep_ms", "ms": 5000})
        self.assertTrue(res.get("cancelled"), res)
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_client_cancel_notification(self):
        note = json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}) + "\n"
        ran, res = self._run(note)
        self.assertEqual(ran, [1, 2])  # only the named request is cancelled
        self.assertNotIn(1, res)
        self.assertIn(2, res)


class TestWaitAndWatch(unittest.TestCase):
    def _rt(self, text="Fehler"):
        from fast_cu import server

        rt = server.FastCuRuntime()
        rt.safety.check = lambda: None
        rt.safety.is_paused = lambda: False
        rt.safety.write_status = lambda *a, **k: None
        rt._maybe_autostart_stream = lambda: None
        rt._active_matches = lambda w, refocus=True: (True, {"app_id": "blender"})
        rt.capture.inject_frame(np.zeros((100, 100, 3), dtype=np.uint8))
        rt.shown = text
        rt._expect_met = lambda cond, before, frame: (cond.get("text") == rt.shown, "")
        rt.pressed = []
        rt.uinput.hold_keys = lambda combo, **k: rt.pressed.append(combo) or {"ok": True}
        rt.uinput.press_combo = rt.uinput.hold_keys
        return rt

    def test_drag_lands_where_asked_despite_pointer_acceleration(self):
        from types import SimpleNamespace
        from fast_cu.input_ctrl import UInputController

        def drag(accel, dx, dy, lock_after=None, edge=None):
            """A desktop that scales relative motion; an app may lock the pointer after some reports."""
            desk = SimpleNamespace(pos=[500.0, 500.0], raw=[0, 0], pending=[0, 0], reports=0, seq=0)
            ec = SimpleNamespace(EV_REL=2, EV_KEY=1, REL_X=0, REL_Y=1, BTN_LEFT=272)

            class Dev:
                def write(self, typ, code, val):
                    if typ == ec.EV_REL:
                        desk.pending[code] += val

                def syn(self):
                    (px, py), desk.pending = desk.pending, [0, 0]
                    if not (px or py):
                        return
                    desk.reports += 1
                    desk.raw = [desk.raw[0] + px, desk.raw[1] + py]
                    if lock_after is not None and desk.reports > lock_after:
                        return
                    f = accel(np.hypot(px, py))
                    desk.pos = [desk.pos[0] + px * f, desk.pos[1] + py * f]
                    if edge:
                        desk.pos[0] = min(edge, desk.pos[0])
                    desk.seq += 1

            ctrl = UInputController()
            ctrl._rel_ui, ctrl._ecodes = Dev(), ec
            ctrl._ensure_rel_open = lambda: True
            where = lambda *a: (int(desk.pos[0]), int(desk.pos[1]))
            ctrl.set_cursor_provider(where, where)
            res = ctrl.drag_relative(dx, dy, step_delay_ms=0)
            return res, [desk.pos[0] - 500, desk.pos[1] - 500], desk.raw

        for name, accel in (("fast", lambda v: 1.85), ("slow", lambda v: 0.4), ("adaptive", lambda v: 0.4 if v < 5 else 1.0 + min(1.0, v / 20)), ("flat", lambda v: 1.0)):
            for dx, dy in ((200, 100), (-300, 40), (8, 0), (0, -900)):
                res, moved, _ = drag(accel, dx, dy)
                self.assertTrue(res["ok"], res)
                self.assertNotIn("warning", res, (name, dx, dy, moved))
                self.assertLess(max(abs(moved[0] - dx), abs(moved[1] - dy)), 4, (name, dx, dy, moved))
        res, _, raw = drag(lambda v: 1.85, 200, 100, lock_after=0)  # locked pointer: exact raw deltas, as before
        self.assertEqual((res["ok"], raw), (True, [200, 100]))
        res, _, raw = drag(lambda v: 1.0, 240, 0, lock_after=3)  # locked once the drag has begun
        self.assertGreater(raw[0], 200)
        self.assertIn("warning", drag(lambda v: 1.0, 200, 0, edge=550.0)[0])

    def test_wait_any_runs_the_first_matching_case(self):
        rt = self._rt()
        step = {"op": "wait_any", "cases": [
            {"name": "done", "text": "Fertig", "then": [{"op": "key", "combo": "a"}]},
            {"name": "failed", "text": "Fehler", "then": [{"op": "key", "combo": "esc"}]},
        ]}
        res, _ = rt.handle_tool("cu_batch", {"require_window": "blender", "steps": [step], "verbose": True})
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["steps"][0]["result"]["matched"], "failed")
        self.assertEqual(rt.pressed, ["esc"])
        rt.shown = ""
        res = rt.execute_step({**step, "timeout_ms": 100})
        self.assertFalse(res["ok"])
        self.assertFalse(rt.execute_step({"op": "wait_any", "cases": [{"name": "no condition"}]})["ok"])

    def test_wait_any_is_judged_by_its_then_steps(self):
        from fast_cu.fast_start import is_optimistic_safe

        step = {"op": "wait_any", "cases": [{"text": "x", "then": [{"op": "click", "x": 1, "y": 1}]}]}
        self.assertFalse(is_optimistic_safe(step)[0])
        self.assertTrue(is_optimistic_safe({"op": "wait_any", "cases": [{"text": "x"}]})[0])

    def test_watcher_fires_once_per_occurrence_and_only_in_its_window(self):
        from unittest.mock import patch

        rt = self._rt()
        win = {"app_id": "firefox"}
        rt.watchers._active_window = lambda: win
        rt.watchers._loop = lambda: None  # ticked by hand
        args = {"name": "err", "require_window": "blender", "when": {"text": "Fehler"}, "max_fires": 2,
                "then": [{"op": "key", "combo": "esc"}]}
        self.assertTrue(rt.handle_tool("cu_watch", args)[0]["ok"])
        with patch("fast_cu.watch.same_pixels", return_value=False), patch("fast_cu.watch._STILL_MAX_S", 0.0), \
             patch("fast_cu.deps.active_window_kwin", return_value={"app_id": "blender"}):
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
        rt = self._rt()
        rt._sync_screen_size = lambda: None
        rt._active_app_and_rect = lambda step: ("blender", {"x": 1, "y": 2, "w": 30, "h": 40})
        self.assertEqual(rt._in_window({"text": "x"})["roi"], [1, 2, 30, 40])
        self.assertEqual(rt._in_window({"text": "x", "roi": [0, 0, 5, 5]})["roi"], [0, 0, 5, 5])

    def test_wait_returns_the_event_of_a_watcher(self):
        import threading
        import time

        rt = self._rt(text="")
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
        import threading
        import time

        rt = self._rt(text="")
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

    def test_ocr_stays_on_one_thread(self):
        from fast_cu.tess_ffi import _one_openmp_thread, get_tess_engine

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
        from PIL import Image, ImageDraw, ImageFont
        from fast_cu import grounding, local_vlm
        from fast_cu.vision import changed_rect, same_pixels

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
        rt = self._rt()
        rt.capture.inject_frame(a)
        rt.observe({"mode": "dirty", "tree": "none", "wait_settled": False})
        rt.capture.inject_frame(b)
        res, img = rt.observe({"mode": "dirty", "tree": "none", "wait_settled": False})
        self.assertIsNotNone(img, res)
        self.assertIn("frame_age_ms", res)

    def _table(self, cells, *, dark=False, size=14, ink=None):
        """A picture of a table: `cells` are (x, y, text)."""
        from PIL import Image, ImageDraw, ImageFont

        from fast_cu import grounding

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
        from fast_cu import grounding

        names = ["Bericht", "Notizen", "Entwurf", "Rechnung", "Musik", "Projekt", "Archiv", "Backup", "Vorlage", "Kalender"]
        cells = [cell for i, name in enumerate(names) for cell in ((20, 20 + 50 * i, name), (300, 20 + 50 * i, str(137 + i)), (500, 20 + 50 * i, str(i)))]
        for dark in (False, True):
            with self.subTest(dark=dark):
                img, _draw = self._table(cells, dark=dark)
                lines = grounding.ocr_read_text(np.array(img))["lines"]
                self.assertEqual(lines, [f"{name} {137 + i} {i}" for i, name in enumerate(names)])

    def test_read_text_does_not_take_icons_for_digits(self):
        from fast_cu import grounding

        img, draw = self._table([(20, 20, "Bericht"), (20, 70, "Notizen"), (20, 120, "Entwurf"), (20, 170, "Musik")])
        ink = (60, 60, 65)
        draw.ellipse((300, 21, 313, 34), outline=ink, width=2)
        draw.rectangle((300, 71, 312, 83), outline=ink, width=2)
        draw.line((306, 120, 306, 135), fill=ink, width=2)
        draw.polygon([(300, 171), (300, 184), (311, 177)], fill=ink)
        self.assertEqual(grounding.ocr_read_text(np.array(img))["lines"], ["Bericht", "Notizen", "Entwurf", "Musik"])

    def test_a_lone_digit_that_is_read_in_two_ways_is_left_out(self):
        from unittest.mock import patch

        from fast_cu import grounding

        image = np.full((60, 60, 3), 255, dtype=np.uint8)
        cases = [
            ([("7", 90.0)], [("7", 80.0)], [("", 0.0)], ["7"]),
            ([("2", 92.0)], [("7", 60.0)], [("2", 90.0)], []),
            ([("2", 92.0)], [("", 0.0)], [("", 0.0)], []),
        ]
        for *readings, expected in cases:
            with self.subTest(readings=readings), \
                 patch("fast_cu.grounding._find_lone_digits", return_value=[(20, 20, 8, 12)]), \
                 patch("fast_cu.grounding._read_three_times", side_effect=readings):
                self.assertEqual([b[0] for b in grounding._lone_digits(image, [])], expected)

    def test_read_text_reads_small_gray_dates_on_a_light_page(self):
        import cv2

        from fast_cu import grounding

        dates = ["17. Nov., 17:48", "3. Dez., 09:05", "21. Dez., 20:31", "9. Okt., 08:16"]
        img, _draw = self._table([(20, 20 + 60 * i, date) for i, date in enumerate(dates)], size=11, ink=(117, 118, 123))
        small = cv2.resize(np.array(img), None, fx=0.9, fy=0.9, interpolation=cv2.INTER_AREA)  # a scaled screen
        self.assertEqual(grounding.ocr_read_text(small)["lines"], dates)

    def test_text_missed_in_a_partial_reading_is_found_by_a_full_one(self):
        from unittest.mock import MagicMock, patch

        from fast_cu import grounding

        before = np.full((800, 1200, 3), 255, dtype=np.uint8)
        after = before.copy()
        after[200:230, 60:200] = 0
        engine = MagicMock()
        # The strip with the change comes back empty, the whole picture has the word.
        engine.recognize_gray.side_effect = lambda gray, **_kw: [("Folder", 60, 200, 60, 20, 90.0)] if gray.shape[0] >= 800 else []
        for cache in (grounding._OCR_CACHE, grounding._INCR_STATE, grounding._READ_IN_PARTS):
            cache.clear()
        with patch("fast_cu.tess_ffi.get_tess_engine", return_value=engine), patch("fast_cu.grounding.detect_fallback_lang", return_value=None):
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
        from fast_cu.atspi_tree import AtSpiCache, TreeNode
        from fast_cu.grounding import numbers_present

        def boxes(text):
            return [(w, i * 50, 0, 40, 12, 90.0) for i, w in enumerate(text.split())]

        for query, shown in (("Status 119", "Status 118"), ("Status 11", "Status 118"), ("5", "15"), ("Total 1", "Total 1.5"),
                             ("Total 1.5", "Total 15"), ("19", "1,119")):
            self.assertEqual(fuzzy_find_boxes(query, boxes(shown), min_score=0.1), [], (query, shown))
        for query, shown in (("Status 119", "Status 119"), ("Status 119", "Statvs 119."), ("119", "id:119/200"), ("10", "10px"),
                             ("Schritt 7", "Schr1tt (7)"), ("Speichern", "Speichem"), ("v1.6", "v1.6")):
            self.assertTrue(fuzzy_find_boxes(query, boxes(shown), min_score=0.5), (query, shown))
        self.assertTrue(numbers_present("no digits", "anything"))
        nodes = [TreeNode(key=str(i), index=i, role="list item", name=n) for i, n in enumerate(("Item 10", "Item 1 (new)"))]
        self.assertEqual([n.name for n in AtSpiCache().find_semantic("Item 1", nodes=nodes)], ["Item 1 (new)"])

    def _desktop(self, rt, *windows):
        """A 100x100 desktop as KWin would report it; returns the mutable window list."""
        from unittest.mock import patch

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
            w["next"] = 0.0  # no waiting between checks in tests
        rt.watchers.tick()

    def test_reporting_rule_watches_in_the_background(self):
        import time

        rt = self._rt(text="")
        term, front = self._desktop(rt, {"app_id": "konsole"}, {"app_id": "firefox", "active": True, "x": 50})
        seen = []
        rt._expect_met = lambda cond, before, frame: (seen.append(cond) or cond.get("text") == rt.shown, "")
        watch = {"name": "w", "require_window": "konsole", "when": {"text": "done", "wroi": [-10, 5, 10, 20]}, "ttl_s": 0, "max_fires": 0}
        res, _ = rt.handle_tool("cu_watch", watch)
        self.assertEqual((res["background"], res["ttl_s"], res["max_fires"]), (True, None, None))
        self._look(rt, 1)
        self.assertEqual(seen[-1]["roi"], [40, 5, 10, 20])  # relative to the watched window, not the active one
        state = lambda: rt.watchers.list()[0]["state"]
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
        rt = self._rt()
        self._desktop(rt, {"app_id": "konsole"}, {"app_id": "firefox", "active": True, "x": 50})

        def met(cond, before, frame):
            rt.layout_at += 0.001  # a window moves while the text is read
            return True, ""

        rt._expect_met = met
        rt.handle_tool("cu_watch", {"name": "w", "require_window": "konsole", "when": {"text": "x"}})
        self._look(rt, 1)
        self.assertEqual(rt.watchers.events, [])
        self.assertEqual(len(rt.watchers.list()), 1)

    def test_rule_with_steps_never_acts_in_the_background(self):
        rt = self._rt()
        self._desktop(rt, {"app_id": "blender"}, {"app_id": "firefox", "active": True, "x": 50})
        rt.watchers._active_window = lambda: {"app_id": "firefox"}
        res, _ = rt.handle_tool("cu_watch", {"name": "w", "require_window": "blender", "when": {"text": "Fehler"},
                                             "then": [{"op": "key", "combo": "esc"}], "ttl_s": 0, "max_fires": 0})
        self.assertEqual((res["background"], res["max_fires"]), (False, 1))
        self._look(rt, 1)
        self.assertEqual((rt.pressed, rt.watchers.events), ([], []))

    def test_changed_rule_fires_again_and_ignores_window_moves(self):
        from fast_cu.runtime import FastCuRuntime

        rt = self._rt()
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
        import time
        from fast_cu.runtime import FastCuRuntime

        for then, away in (([], "desktop"), ([{"op": "key", "combo": "esc"}], "inactive")):
            rt = self._rt()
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
                rt.watchers._items["w"]["disturbed"] = 0.0
                self._look(rt, 220)
                self.assertEqual(len(rt.watchers.events), 2)

    def test_unchanged_screen_costs_no_work(self):
        from unittest.mock import patch

        rt = self._rt(text="")
        self._desktop(rt, {"app_id": "konsole"})
        rt.handle_tool("cu_watch", {"name": "w", "require_window": "konsole", "when": {"text": "x"}, "ttl_s": 0})
        rt.capture.inject_raw_frame(np.zeros((100, 100, 4), dtype=np.uint8))
        rt.watchers._items["w"]["base"] = None
        rt.watchers.tick()
        rt.watchers._items["w"]["next"] = 0.0
        with patch("fast_cu.watch.same_pixels", side_effect=AssertionError("compared again")):
            rt.watchers.tick()
        rt.capture.inject_raw_frame(np.zeros((100, 100, 4), dtype=np.uint8))  # something redrew, same picture here
        rt.watchers._items["w"]["next"] = 0.0
        rt.watchers.tick()
        self.assertIsNone(rt.capture.get_latest()._image)  # the whole desktop was not converted

    def test_stopping_rules(self):
        import time

        rt = self._rt(text="")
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
        rt = self._rt()
        rt.watchers._loop = lambda: None
        base = {"name": "w", "when": {"text": "x"}}
        for bad in (base, {**base, "require_window": False}, {**base, "require_window": "a", "when": {}}):
            self.assertFalse(rt.handle_tool("cu_watch", bad)[0]["ok"], bad)
        self.assertTrue(rt.handle_tool("cu_watch", {**base, "require_window": "blender"})[0]["ok"])
        rt.handle_tool("cu_cancel", {})
        self.assertEqual(rt.watchers.list(), [])


class TestPolicy(unittest.TestCase):
    def _rt(self, app="konsole", **policy):
        from fast_cu import server
        from fast_cu.policy import Policy

        rt = server.FastCuRuntime()
        rt.policy = Policy(**policy)
        rt.safety.check = lambda: None
        rt._active_window = lambda: {"app_id": app}
        rt._active_matches = lambda w, refocus=True: (True, {"app_id": app})
        return rt

    def test_policy_file_is_strict(self):
        from fast_cu.policy import Policy

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "policy.toml"
            for bad in ('confrim = false', 'confirm = "no"', 'block_apps = [""]', 'not toml ['):
                p.write_text(bad)
                self.assertTrue(Policy.load(p).blocked("blender"), bad)
            p.write_text('allow_apps = ["blender"]')
            pol = Policy.load(p)
            self.assertIsNone(pol.blocked("org.blender.Blender"))
            self.assertTrue(pol.blocked("firefox"))
            self.assertTrue(pol.blocked(""))

    def test_risk_rules(self):
        from fast_cu.policy import Policy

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
        from fast_cu.policy import Policy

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
            with self.assertRaises(BaseException):
                rt.uinput.press_combo("enter")
        ask.assert_called_once()

    def _enter_asks(self, phrases, *before, caption="Page - Mozilla Firefox"):
        """Does Enter in Firefox open the dialog, after the given earlier inputs?"""
        rt = self._rt(app="firefox")
        rt.capture.get_latest = lambda: types.SimpleNamespace(image=np.zeros((200, 300, 3), dtype=np.uint8), width=300, height=200)
        win = {"app_id": "firefox", "caption": caption}
        with patch("fast_cu.deps.ask_user", return_value=False) as ask, \
             patch("fast_cu.deps.active_window_kwin", return_value=win), \
             patch("fast_cu.deps.list_windows_kwin", return_value=[]), \
             patch("fast_cu.grounding.read_phrases", return_value=phrases), \
             patch.object(rt.uinput, "_ensure_open", return_value=False):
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

        with patch.object(rt.uinput, "detect_kde_layout", side_effect=detect), \
             patch("fast_cu.deps.active_window_kwin", return_value=win), \
             patch("fast_cu.grounding.read_phrases", return_value=["Sign in"]) as read:
            self.assertIsNone(rt._enter_risk("firefox"))
            seen = read.call_args.args[0]
            self.assertEqual(seen.shape, (1018, 913, 3))
            self.assertTrue((seen == 255).all())
            rt.uinput._layout_detected = False
            rt.uinput.set_screen_size(1920, 1080)
            self.assertEqual(rt._resolve_vlm_roi({}, frame), [503, 81, 913, 1018])

    @unittest.skipUnless(shutil.which("tesseract"), "needs tesseract")
    def test_read_phrases_sees_coloured_buttons(self):
        from fast_cu.grounding import read_phrases

        for page, button, ink in (((255, 255, 255), (11, 87, 208), (255, 255, 255)), ((22, 24, 29), (255, 216, 20), (20, 20, 20))):
            img = np.full((400, 700, 3), page, dtype=np.uint8)
            text = tuple(255 - c for c in page)
            cv2.putText(img, "Street and house number", (60, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text, 1, cv2.LINE_AA)
            cv2.rectangle(img, (60, 200), (320, 250), button, -1)
            cv2.putText(img, "Complete order", (90, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 1, cv2.LINE_AA)
            self.assertIn("Complete order", read_phrases(img), page)

    def test_gate_blocks_and_asks(self):
        from unittest.mock import patch

        rt = self._rt(app="keepassxc")
        res, _ = rt.handle_tool("cu_batch", {"require_window": "keepassxc", "steps": [{"op": "key", "combo": "tab"}]})
        self.assertTrue(res["denied"], res)

        rt = self._rt()
        with patch("fast_cu.deps.ask_user", return_value=False) as ask:
            for call in (lambda: rt.uinput.press_combo("enter"), lambda: rt.type_text({"text": "rm -rf x", "submit": True})):
                with self.assertRaises(BaseException) as cm:
                    call()
                self.assertEqual(type(cm.exception).__name__, "Denied")
            self.assertEqual(ask.call_count, 2)
            res, _ = rt.handle_tool("cu_batch", {"require_window": "konsole", "steps": [{"op": "key", "combo": "enter"}]})
            self.assertTrue(res["denied"], res)
        with patch("fast_cu.deps.ask_user", return_value=True), patch.object(rt.uinput, "_ensure_open", return_value=False):
            rt.uinput.press_combo("enter")  # allowed: reaches the (absent) device instead of raising

    def test_click_is_judged_by_what_is_on_screen(self):
        import types
        from unittest.mock import patch

        rt = self._rt(app="firefox")
        rt.capture.get_latest = lambda: types.SimpleNamespace(image=np.zeros((200, 300, 3), dtype=np.uint8))
        with patch("fast_cu.grounding.ocr_read_text", return_value={"text": "Konto löschen"}):
            with self.assertRaises(BaseException):
                rt.uinput.move_and_click(100, 100)

    def test_blocked_app_covers_direct_device_paths(self):
        rt = self._rt(app="bitwarden")
        for call in (lambda: rt.type_text({"text": "x"}), lambda: rt.servo_drag(dx=5, dy=0)):
            with self.assertRaises(BaseException) as cm:
                call()
            self.assertEqual(type(cm.exception).__name__, "Denied")

    def test_confirmed_input_stays_in_the_window_that_was_asked_about(self):
        from unittest.mock import patch

        rt = self._rt()
        first = {"app_id": "konsole", "pid": 1, "caption": "build", "active": True}
        sibling = {**first, "caption": "ssh prod"}
        with patch("fast_cu.deps.ask_user", return_value=True), \
             patch("fast_cu.deps.list_windows_kwin", side_effect=[[first], [sibling], [sibling]]), \
             patch.object(rt.uinput, "_ensure_open", return_value=False):
            with self.assertRaises(BaseException) as cm:
                rt.uinput.press_combo("enter")
        self.assertEqual(type(cm.exception).__name__, "Denied")

    def test_same_window_tolerates_scaling_jitter_only(self):
        from fast_cu.server import FastCuRuntime

        a = ("konsole", 1, "build", 10, 10, 908, 457)
        self.assertTrue(FastCuRuntime._same_window(a, a[:6] + (458,)))
        self.assertFalse(FastCuRuntime._same_window(a, a[:3] + (500,) + a[4:]))
        self.assertFalse(FastCuRuntime._same_window(a, ("konsole", 1, "ssh prod") + a[3:]))

    def test_unguarded_needs_policy(self):
        args = {"steps": [{"op": "key", "combo": "tab"}], "require_window": False, "unguarded_reason": "x"}
        res, _ = self._rt().handle_tool("cu_batch", args)
        self.assertTrue(res["denied"], res)
