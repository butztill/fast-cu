"""Skills, palettes and D-Bus."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from helpers import KWinFreeTestCase

from fast_cu import hybrid
from fast_cu.hybrid import dbus_action, resolve_palette
from fast_cu.skills import SkillStore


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


class TestSkillStore(KWinFreeTestCase):
    def test_skill_delete_expire_and_usage(self):
        with tempfile.TemporaryDirectory() as d:
            st = SkillStore(Path(d))
            st.save("old", [{"op": "sleep_ms", "ms": 0}])
            st.save("pinned", [{"op": "sleep_ms", "ms": 0}], keep=True)
            st.save("fresh", [{"op": "sleep_ms", "ms": 0}])
            for n in ("old", "pinned"):  # age both by 40 days
                p = Path(d) / f"{n}.json"
                data = json.loads(p.read_text())
                data["last_used"] -= 40 * 86400
                p.write_text(json.dumps(data))
            self.assertEqual(st.expire(30), ["old"])
            self.assertEqual(sorted(s["name"] for s in st.list_skills()), ["fresh", "pinned"])
            self.assertTrue(st.run("fresh", None, lambda s: {"ok": True})["ok"])
            self.assertEqual(st.load("fresh")["uses"], 1)
            self.assertTrue(st.delete("fresh")["ok"])
            self.assertFalse(st.delete("fresh")["ok"])

    def test_clipboard_content_is_not_returned_to_the_model(self):
        with patch("fast_cu.hybrid.clipboard_get", return_value={"ok": True, "output": "secret password"}):
            r = hybrid.dbus_action("clipboard_get")
        self.assertEqual(r["length"], 15)
        self.assertNotIn("secret", json.dumps(r))
        with (
            patch("fast_cu.hybrid.clipboard_get", return_value={"ok": True, "output": "x"}),
            patch.dict("os.environ", {"FAST_CU_ALLOW_CLIPBOARD_READ": "1"}),
        ):
            self.assertEqual(hybrid.dbus_action("clipboard_get")["output"], "x")
