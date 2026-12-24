"""`cu_start`, epochs and prefetching."""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from fast_cu import agent_loop, agent_plan, deps, safety, server
from fast_cu.fast_start import check_batch_optimistic, is_optimistic_safe
from fast_cu.skills import SkillStore


class TestFastStart(unittest.TestCase):
    def test_fast_start_epoch_race_and_stale_batch(self) -> None:
        """(a) Stale epoch aborts cu_batch, cu_goal, and cu_plan with zero clicks after steering."""

        rt = server.FastCuRuntime()
        clicked: list[dict] = []
        rt.safety.check = lambda: None
        rt.safety.is_paused = lambda: False
        rt._maybe_autostart_stream = lambda: None
        rt._active_matches = lambda _w, refocus=True: (
            True,
            {"app_id": "blender", "caption": "Blender", "x": 0, "y": 0, "w": 800, "h": 600},
        )

        orig_exec = rt._execute_step_core

        def _fake_exec(step: dict) -> dict:
            if step.get("op") == "click":
                clicked.append(step)
            return orig_exec(step) if step.get("op") == "sleep_ms" else {"ok": True}

        ep1 = rt.epoch.advance("input 1")
        # Advance to ep2 before ep1 batch runs -> must abort with 0 clicks
        ep2 = rt.epoch.advance("steer to input 2")
        res, _ = rt.handle_tool(
            "cu_batch",
            {
                "steps": [{"op": "click", "x": 100, "y": 100}],
                "require_window": "blender",
                "epoch": ep1,
            },
        )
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
        res2, _ = rt.handle_tool(
            "cu_batch",
            {
                "steps": [{"op": "sleep_ms", "ms": 1}, {"op": "click", "x": 200, "y": 200}],
                "require_window": "blender",
                "epoch": ep2,
            },
        )
        self.assertFalse(res2["ok"])
        self.assertTrue(res2["epoch_mismatch"])
        self.assertEqual(clicked, [])

        # cu_goal: epoch advances DURING VLM call -> action discarded, 0 steps executed
        ep3 = rt.epoch.advance("goal ep3")
        goal_execs: list[dict] = []
        rt.execute_step = lambda st: goal_execs.append(st) or {"ok": True}
        fake_frame = types.SimpleNamespace(
            image=np.zeros((100, 100, 3), dtype=np.uint8),
            width=100,
            height=100,
            seq=1,
        )
        rt.capture.get_latest = lambda: fake_frame

        def _steering_vlm(_url, _payload, timeout_s=20.0):
            rt.epoch.advance("new input during VLM")
            return {"choices": [{"message": {"content": '{"op":"click","x":500,"y":500}'}}]}, 12.0

        gres = agent_loop.run_local_goal(
            rt,
            goal="click center",
            require_window="blender",
            epoch=ep3,
            post_chat_fn=_steering_vlm,
        )
        self.assertFalse(gres["ok"])
        self.assertTrue(gres["epoch_mismatch"])
        self.assertEqual(goal_execs, [])

        # cu_plan: epoch advances DURING planner call -> plan discarded, never executed
        ep4 = rt.epoch.advance("plan ep4")

        def _steering_plan(_url, _payload, timeout_s=30.0):
            rt.epoch.advance("new input during plan")
            return {"choices": [{"message": {"content": '[{"op":"click","x":10,"y":10}]'}}]}, 15.0

        pres = agent_plan.run_local_plan(
            rt,
            goal="do something",
            require_window="blender",
            execute=True,
            include_image=False,
            epoch=ep4,
            post_chat_fn=_steering_plan,
        )
        self.assertFalse(pres["ok"])
        self.assertTrue(pres["epoch_mismatch"])
        self.assertEqual(goal_execs, [])

    def test_fast_start_cancel_during_servo(self) -> None:
        """(b) Epoch cancellation aborts servo_drag, servo_scroll_to, and servo_hold_until immediately."""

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

            def _ensure_rel_open(self):
                return True

            def cursor(self):
                return None

            def scroll(self, dy=0, dx=0):
                self.scrolls += 1
                rt.epoch.cancel("Esc during scroll")
                return {"ok": True}

            def key_down(self, combo):
                return {"ok": True}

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
            width=100,
            height=100,
            seq=42,
        )
        ep = rt.epoch.advance("prefetch test")
        pf_res, _ = rt.handle_tool(
            "cu_prefetch",
            {
                "hint": "open properties",
                "app_hint": "blender",
                "epoch": ep,
                "warm_ocr": False,
                "warm_atspi": False,
                "sync": True,
            },
        )
        self.assertTrue(pf_res["ok"])
        self.assertTrue(pf_res["read_only"])

        blocked_res, _ = rt.handle_tool(
            "cu_batch",
            {
                "steps": [{"op": "type", "text": "rm -rf"}],
                "require_window": "blender",
                "epoch": ep,
                "optimistic": True,
            },
        )
        self.assertFalse(blocked_res["ok"])
        self.assertTrue(blocked_res["optimistic_blocked"])
        self.assertEqual(rt.epoch.snapshot()["optimistic_blocked"], 1)

        # Safe batch with matching epoch gets prefetch_hit=True
        ok_res, _ = rt.handle_tool(
            "cu_batch",
            {
                "steps": [{"op": "highlight", "roi": [1, 2, 30, 20], "label": "ok"}],
                "require_window": "blender",
                "epoch": ep,
                "optimistic": True,
            },
        )
        self.assertTrue(ok_res["ok"])
        self.assertTrue(ok_res["prefetch_hit"])
        self.assertEqual(rt.epoch.snapshot()["prefetch_hits"], 1)

        # After advancing epoch, old prefetch is discarded (prefetch_hit=False)
        ep_new = rt.epoch.advance("new turn")
        miss_res, _ = rt.handle_tool(
            "cu_batch",
            {
                "steps": [{"op": "highlight", "roi": [1, 2, 30, 20], "label": "ok"}],
                "require_window": "blender",
                "epoch": ep_new,
                "optimistic": True,
            },
        )
        self.assertTrue(miss_res["ok"])
        self.assertFalse(miss_res["prefetch_hit"])
        self.assertGreaterEqual(rt.epoch.snapshot()["prefetch_discarded_stale"], 1)

    def test_fast_start_audit_hardening_repeat_framesig_and_takeover_resume(self) -> None:
        """Audit fixes: (1) nested repeat $var bypass blocked in cu_start, (2) prefetch invalidated on win_rect/frame_sig change, (3) pause->resume invalidates old epoch."""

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
            rt._active_matches = lambda _w, refocus=True: (
                True,
                {"app_id": "blender", "caption": "Blender", "x": 0, "y": 0, "w": 800, "h": 600},
            )
            rt.skills.save(
                "sneaky_repeat",
                nested_bad,
                description="sneaky",
                triggers=["verwerf test"],
            )
            s_res, _ = rt.handle_tool(
                "cu_start",
                {
                    "input": "verwerf test",
                    "require_window": "blender",
                    "optimistic": True,
                    "run_skill": True,
                    "plan": False,
                },
            )
            self.assertEqual(s_res["stage0"]["kind"], "skill_blocked")
            self.assertTrue(s_res["stage0"]["optimistic_blocked"])

            # (2) Prefetch invalidated when win_rect moves or frame content hash changes
            state = {
                "rect": {"x": 0, "y": 0, "w": 400, "h": 300},
                "img": np.zeros((300, 400, 3), dtype=np.uint8),
            }
            rt._active_app_and_rect = lambda _s: ("blender", dict(state["rect"]))
            rt.capture.get_latest = lambda: types.SimpleNamespace(
                image=state["img"],
                width=400,
                height=300,
                seq=10,
            )
            ep = rt.epoch.advance("pf hash test")
            pf_res, _ = rt.handle_tool(
                "cu_prefetch",
                {
                    "hint": "hash",
                    "app_hint": "blender",
                    "epoch": ep,
                    "warm_ocr": False,
                    "warm_atspi": False,
                    "sync": True,
                },
            )
            self.assertTrue(pf_res["ok"])

            # Exact same rect + frame -> HIT
            hit_res, _ = rt.handle_tool(
                "cu_batch",
                {
                    "steps": [{"op": "highlight", "roi": [1, 1, 20, 20], "label": "a"}],
                    "require_window": "blender",
                    "epoch": ep,
                    "optimistic": True,
                },
            )
            self.assertTrue(hit_res["prefetch_hit"])

            # Moved win_rect -> STALE MISS
            state["rect"] = {"x": 50, "y": 0, "w": 400, "h": 300}
            rect_miss, _ = rt.handle_tool(
                "cu_batch",
                {
                    "steps": [{"op": "highlight", "roi": [1, 1, 20, 20], "label": "b"}],
                    "require_window": "blender",
                    "epoch": ep,
                    "optimistic": True,
                },
            )
            self.assertFalse(rect_miss["prefetch_hit"])
            self.assertEqual(rt.epoch.snapshot()["last_prefetch_status"], "win_rect_changed")

            # Restore rect, mutate frame pixels -> STALE MISS
            state["rect"] = {"x": 0, "y": 0, "w": 400, "h": 300}
            state["img"] = np.full((300, 400, 3), 180, dtype=np.uint8)
            sig_miss, _ = rt.handle_tool(
                "cu_batch",
                {
                    "steps": [{"op": "highlight", "roi": [1, 1, 20, 20], "label": "c"}],
                    "require_window": "blender",
                    "epoch": ep,
                    "optimistic": True,
                },
            )
            self.assertFalse(sig_miss["prefetch_hit"])
            self.assertEqual(rt.epoch.snapshot()["last_prefetch_status"], "frame_sig_changed")

            # (3) Takeover PAUSE -> cu_resume invalidates pre-pause epoch (0 stray clicks)
            rt.safety = safety.SafetyGuard(pause_file=tmp_dir / "PAUSE", status_file=tmp_dir / "STATUS.json")
            pre_ep = rt.epoch.advance("before takeover")
            clicked: list[dict] = []
            rt.execute_step = lambda st: clicked.append(st) or {"ok": True}
            rt.handle_tool("cu_pause", {"reason": "physical mouse takeover"})
            with patch.dict(os.environ, {"FAST_CU_ALLOW_AGENT_RESUME": "1"}):
                res_resume, _ = rt.handle_tool("cu_resume", {})
            self.assertTrue(res_resume["ok"])
            stale_after_resume, _ = rt.handle_tool(
                "cu_batch",
                {
                    "steps": [{"op": "click", "x": 10, "y": 10}],
                    "require_window": "blender",
                    "epoch": pre_ep,
                },
            )
            self.assertFalse(stale_after_resume["ok"])
            self.assertTrue(stale_after_resume["epoch_mismatch"])
            self.assertEqual(clicked, [])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
