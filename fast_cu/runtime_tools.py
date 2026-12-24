"""MCP tool calls: the window guard and one branch per cu_* tool."""

from __future__ import annotations

import os

from . import deps
from .batch_helpers import expand_repeat, is_step_read_only, window_hit
from .policy import Denied
from .runtime_base import RuntimeBase
from .schema import _BATCH_COVERED, _GUARDED_TOOLS, _READ_ONLY_OPS


class ToolMixin(RuntimeBase):
    """Part of FastCuRuntime."""

    def _active_matches(self, want: str, refocus: bool = True) -> tuple[bool, dict | None]:
        """Is the active window `want`? If not, raise `want` once and re-check at once (the host app may steal focus back)."""

        def _check() -> tuple[bool, dict | None]:
            # The watcher's cached state can go stale in BOTH directions (seen live: it said Claude while Blender had focus,
            # so it could just as well say Blender while the user is in Firefox): KWin's direct answer is the truth for input.
            live = next((w for w in deps.list_windows_kwin() if w.get("active")), None)
            truth = live or deps.active_window_kwin()
            return window_hit(want, truth), truth

        ok, aw = _check()
        if refocus and not ok:
            self._refuse_raising(want)
        for _attempt in range(3 if refocus else 0):  # the chat app grabs focus back within ms: raise again, check at once
            if ok or self.user_wants_stop():  # the user is typing in the overlay: do not take the keyboard away
                break
            if want.lower().startswith("title:"):
                deps.focus_window_kwin(want[6:].strip(), force=True)
            else:
                deps.focus_window_kwin(want, class_only=True, force=True)  # a caption match could raise e.g. a browser tab
            ok, aw = _check()
        return ok, aw

    def _window_guard(self, name: str, args: dict) -> dict | None:
        """Refuse input tools without an explicit target window; check the active window for one-shot tools."""
        if name not in _GUARDED_TOOLS:
            return None
        if name == "cu_batch" and all(is_step_read_only(st, _READ_ONLY_OPS) for st in expand_repeat(args.get("steps") or [])):
            return None
        if name == "cu_start" and not bool(args.get("run_skill", True)) and not bool(args.get("plan", False)):
            return None
        self.policy.refresh()
        if why := self.policy.broken():
            return {"ok": False, "denied": True, "error": why}
        rw = args.get("require_window")
        if rw is True:
            return {"ok": False, "error": 'require_window must be a window name (e.g. "blender") or false with unguarded_reason, not true'}
        if rw is False:
            if not self.policy.allow_unguarded:
                return {"ok": False, "denied": True, "error": "require_window:false is disabled by policy (allow_unguarded)"}
            if str(args.get("unguarded_reason", "")).strip():
                return None
            return {
                "ok": False,
                "error": 'require_window:false needs a non-empty "unguarded_reason" explaining why input may go to any window',
            }
        want = str(rw or "").strip()
        if not want and name == "cu_skill_run" and (self.skills.load(str(args.get("name", ""))) or {}).get("recorded"):
            return None  # its steps name their windows
        if not want:
            return {
                "ok": False,
                "error": f'{name} sends input and needs "require_window" (substring of the target app_id/caption, e.g. "blender"). '
                'To skip the check on purpose pass require_window:false plus unguarded_reason:"<why>".',
            }
        if name in {"cu_batch", "cu_skill_run"}:
            return None  # checked per step in execute_step / the batch loop
        ok_w, aw = self._active_matches(want, refocus=False)
        if not ok_w:
            return {
                "ok": False,
                "window_mismatch": True,
                "active": aw,
                "error": f"window guard aborted: expected '{want}', active is '{(aw or {}).get('app_id')}' ({(aw or {}).get('caption')})",
            }
        return None

    def handle_tool(self, name: str, args: dict) -> tuple[dict, dict | None]:
        want, before = args.get("require_window"), self._call_require_window
        if name in _GUARDED_TOOLS:  # not cancel and pause, which run next to another call
            self._call_require_window = want.strip() if isinstance(want, str) else ""
        try:
            if name in _BATCH_COVERED:  # one step on its own, named like the step
                return self.recorder.run({**args, "op": name.removeprefix("cu_")}, lambda: self._handle_tool(name, args))
            return self._handle_tool(name, args)
        except Denied as exc:
            self.uinput.release_all()
            return {"ok": False, "denied": True, "error": str(exc)}, None
        finally:
            if name in _GUARDED_TOOLS:
                self._call_require_window = before

    def _handle_tool(self, name: str, args: dict) -> tuple[dict, dict | None]:
        guard_err = self._window_guard(name, args)
        if guard_err is not None:
            return guard_err, None
        if name == "cu_status":
            return self.status(), None
        if name == "cu_cancel":
            reason = str(args.get("reason", "cancelled by user/new input"))
            new_ep = self.epoch.cancel(reason)
            self.prefetch.clear()
            self.uinput.release_all()
            # a client giving up on one call (its timeout, Esc) must not end a rule that only watches
            self.watchers.remove(acting_only=bool(args.get("keep_reporting")))
            return {"ok": True, "cancelled": True, "epoch": new_ep, "reason": reason, "telemetry": self.epoch.snapshot()}, None
        if name == "cu_prefetch":
            if bool(args.get("new_input", False)):
                ep = self.epoch.advance(f"prefetch: {str(args.get('hint', ''))[:40]}")
            else:
                ep = self.epoch.ensure_epoch(args.get("epoch"))
            res = self.prefetch.start(
                self,
                hint=str(args.get("hint", "")),
                app_hint=str(args.get("app_hint", "")),
                epoch=ep,
                warm_ocr=bool(args.get("warm_ocr", True)),
                warm_atspi=bool(args.get("warm_atspi", True)),
                sync=bool(args.get("sync", False)),
            )
            return res, None
        if name == "cu_pause":
            reason = str(args.get("reason", "paused by user"))
            self.epoch.cancel(f"paused: {reason}")
            self.watchers.remove()
            return self.safety.pause(reason), None
        if name == "cu_watch":
            action = str(args.get("action", "add"))
            if action == "remove":
                return self.watchers.remove(str(args.get("name", ""))), None
            if action == "list":
                return {"ok": True, "watchers": self.watchers.list()}, None
            if action == "wait":
                timeout_s = max(0.0, min(300.0, float(args.get("timeout_s", 25))))
                return self.watchers.wait(timeout_s, self._cancel_check(self.epoch.current_epoch)), None
            if action != "add":
                return {"ok": False, "error": "action must be add, wait, remove or list"}, None
            self.policy.refresh()
            if why := self.policy.broken():
                return {"ok": False, "denied": True, "error": why}, None
            self._maybe_autostart_stream()
            return self.watchers.add(args), None
        if name == "cu_resume":
            if os.environ.get("FAST_CU_ALLOW_AGENT_RESUME") != "1":
                return {
                    "ok": False,
                    "error": "cu_resume is disabled for agents; ask the user to resume via the overlay or ./fast-cu-toggle (or set FAST_CU_ALLOW_AGENT_RESUME=1)",
                }, None
            self.epoch.cancel("resume")
            self.prefetch.clear()
            return self.safety.resume(), None
        if name in {
            "cu_click",
            "cu_move",
            "cu_move_rel",
            "cu_scroll",
            "cu_drag_relative",
            "cu_type",
            "cu_click_text",
            "cu_key",
            "cu_stroke",
            "cu_command_palette",
        }:
            blocked = self.safety.check()
            if blocked is not None:
                return blocked, None
        if name == "cu_start_stream":
            ok = self.capture.start(timeout_s=float(args.get("timeout_s", 20.0)))
            return {"ok": ok, **self.capture.status()}, None
        if name in {"cu_observe", "cu_batch", "cu_click_text", "cu_skill_run", "cu_goal", "cu_plan"}:
            self._maybe_autostart_stream()
        if name == "cu_observe":
            return self.observe(args)
        if name == "cu_click":
            return self.click(args)
        if name == "cu_click_text":
            return self.click_text(args), None
        if name == "cu_key":
            return (
                self.uinput.hold_keys(
                    str(args.get("combo", "")),
                    duration_ms=int(args.get("hold_ms", 0)),
                    cancel_check=self._cancel_check(self.epoch.current_epoch),
                ),
                None,
            )
        if name == "cu_type":
            return self.type_text(args), None
        if name == "cu_move":
            pt = self._resolve_point(args)
            if pt is None:
                return {"ok": False, "error": "provide x+y or rx+ry"}, None
            self._sync_screen_size()
            return self.uinput.move_to(pt[0], pt[1]), None
        if name == "cu_move_rel":
            self._sync_screen_size()
            return (
                self.uinput.move_relative(
                    dx=int(args.get("dx", 0)),
                    dy=int(args.get("dy", 0)),
                    steps=int(args.get("steps", 12)),
                    step_delay_ms=float(args.get("step_delay_ms", 4.0)),
                    cancel_check=self._cancel_check(self.epoch.current_epoch),
                ),
                None,
            )
        if name == "cu_scroll":
            pt = self._resolve_point(args)
            self._sync_screen_size()
            return (
                self.uinput.scroll(
                    dy=int(args.get("dy", 0)),
                    dx=int(args.get("dx", 0)),
                    x=pt[0] if pt else None,
                    y=pt[1] if pt else None,
                ),
                None,
            )
        if name == "cu_drag_relative":
            self._sync_screen_size()
            return (
                self.uinput.drag_relative(
                    dx=int(args.get("dx", 0)),
                    dy=int(args.get("dy", 0)),
                    button=str(args.get("button", "left")),
                    steps=int(args.get("steps", 12)),
                    start_x=int(args["start_x"]) if args.get("start_x") is not None else None,
                    start_y=int(args["start_y"]) if args.get("start_y") is not None else None,
                    step_delay_ms=float(args.get("step_delay_ms", 4.0)),
                    cancel_check=self._cancel_check(self.epoch.current_epoch),
                ),
                None,
            )
        if name == "cu_stroke":
            self._sync_screen_size()
            raw_pts = args.get("points") or []
            pts = [(int(p[0]), int(p[1])) for p in raw_pts if isinstance(p, (list, tuple)) and len(p) >= 2]
            stroke_kw = {
                "step_delay_ms": float(args.get("step_delay_ms", 1.5)),
                "interpolate_px": float(args.get("interpolate_px", 0.0)),
                "corner_dwell_ms": float(args.get("corner_dwell_ms", 0.0)),
                "end_dwell_ms": float(args.get("end_dwell_ms", 15.0)),
                "post_release_ms": float(args.get("post_release_ms", 40.0)),
                "cancel_check": self._cancel_check(self.epoch.current_epoch),
            }
            if str(args.get("delivery", "pointer")).lower() == "pen":
                return self.uinput.pen_stroke(pts, **stroke_kw), None
            return self.uinput.stroke(pts, button=str(args.get("button", "left")), **stroke_kw), None
        if name == "cu_command_palette":
            return self.command_palette(str(args.get("target", "kde"))), None
        if name == "cu_batch":
            return self._run_batch(args)
        if name == "cu_dbus":
            action = str(args.get("action", ""))
            if action.strip().lower() == "clipboard_set":
                blocked = self.safety.check()
                if blocked is not None:
                    return blocked, None
            return deps.dbus_action(action, args.get("value")), None
        if name == "cu_skill_save":
            return self._save_skill(args), None
        if name == "cu_skill_run":
            rw = args.get("require_window")
            self._batch_require_window = rw.strip() if isinstance(rw, str) else ""
            self._batch_guard_checked = False
            prev_epoch = self._active_epoch
            self._active_epoch = self.epoch.ensure_epoch(args.get("epoch"))
            try:
                return self._run_skill(args), None
            finally:
                self._active_epoch = prev_epoch
                self._batch_require_window = ""
                self._batch_guard_checked = False
                self.uinput.release_all()
        if name == "cu_start":
            return self._run_start(args)
        if name == "cu_goal":
            res = deps.run_local_goal(
                self,
                goal=str(args.get("goal", "")),
                require_window=str(args.get("require_window", "") or "").strip(),
                roi=args.get("roi"),
                max_steps=int(args.get("max_steps", 12)),
                max_side=int(args.get("max_side", 1288)),
                thinking=None if args.get("thinking") is None else bool(args["thinking"]),
                verify_done=bool(args.get("verify_done", True)),
                settle_timeout_ms=int(args.get("settle_timeout_ms", 250)),
                timeout_s=float(args.get("timeout_s", 20.0)),
                epoch=args.get("epoch"),
            )
            return res, None

        if name == "cu_plan":
            res = deps.run_local_plan(
                self,
                goal=str(args.get("goal", "")),
                require_window=str(args.get("require_window", "") or "").strip(),
                execute=bool(args.get("execute", True)),
                include_image=bool(args.get("include_image", True)),
                roi=args.get("roi"),
                max_side=int(args.get("max_side", 896)),
                max_tokens=int(args.get("max_tokens", 1024)),
                thinking=None if args.get("thinking") is None else bool(args["thinking"]),
                profile=str(args.get("profile", "fast")),
                timeout_s=float(args.get("timeout_s", 30.0)),
                epoch=args.get("epoch"),
            )
            return res, None

        if name == "cu_skill_list":
            expired = self.skills.expire()
            out = {"ok": True, "skills": self.skills.list_skills()}
            if expired:
                out["expired"] = expired
            return out, None
        if name == "cu_skill_delete":
            return self.skills.delete(str(args.get("name", ""))), None
        return {"ok": False, "error": f"unknown tool: {name}"}, None
