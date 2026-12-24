"""MCP tool calls: the window guard and one branch per cu_* tool."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, ClassVar

from . import deps
from .batch_helpers import expand_repeat, is_step_read_only, window_hit, wrong_window
from .policy import Denied
from .runtime_base import RuntimeBase
from .schema import _BATCH_COVERED, _GUARDED_TOOLS, _READ_ONLY_OPS

_CHECKED_FOR_PAUSE = {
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
}
_NEEDS_STREAM = {"cu_observe", "cu_batch", "cu_click_text", "cu_skill_run", "cu_goal", "cu_plan"}


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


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
            return wrong_window(want, aw)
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
        if (refused := self._window_guard(name, args)) is not None:
            return refused, None
        if name in _CHECKED_FOR_PAUSE and (paused := self.safety.check()) is not None:
            return paused, None
        if name in _NEEDS_STREAM:
            self._maybe_autostart_stream()
        if (with_picture := self._TOOLS_WITH_PICTURE.get(name)) is not None:
            return with_picture(self, args)
        if (tool := self._TOOLS.get(name)) is not None:
            return tool(self, args), None
        return {"ok": False, "error": f"unknown tool: {name}"}, None

    def _stopped(self) -> Callable[[], bool]:
        return self._cancel_check(self.epoch.current_epoch)

    # --- the connection, stopping and watching ---

    def _tool_status(self, _args: dict) -> dict:
        return self.status()

    def _tool_cancel(self, args: dict) -> dict:
        reason = str(args.get("reason", "cancelled by user/new input"))
        new_epoch = self.epoch.cancel(reason)
        self.prefetch.clear()
        self.uinput.release_all()
        # a client giving up on one call (its timeout, Esc) must not end a rule that only watches
        self.watchers.remove(acting_only=bool(args.get("keep_reporting")))
        return {"ok": True, "cancelled": True, "epoch": new_epoch, "reason": reason, "telemetry": self.epoch.snapshot()}

    def _tool_prefetch(self, args: dict) -> dict:
        hint = str(args.get("hint", ""))
        is_new = bool(args.get("new_input", False))
        return self.prefetch.start(
            self,
            hint=hint,
            app_hint=str(args.get("app_hint", "")),
            epoch=self.epoch.advance(f"prefetch: {hint[:40]}") if is_new else self.epoch.ensure_epoch(args.get("epoch")),
            warm_ocr=bool(args.get("warm_ocr", True)),
            warm_atspi=bool(args.get("warm_atspi", True)),
            sync=bool(args.get("sync", False)),
        )

    def _tool_pause(self, args: dict) -> dict:
        reason = str(args.get("reason", "paused by user"))
        self.epoch.cancel(f"paused: {reason}")
        self.watchers.remove()
        return self.safety.pause(reason)

    def _tool_resume(self, _args: dict) -> dict:
        if os.environ.get("FAST_CU_ALLOW_AGENT_RESUME") != "1":
            return {
                "ok": False,
                "error": "cu_resume is disabled for agents; ask the user to resume via the overlay or ./fast-cu-toggle "
                "(or set FAST_CU_ALLOW_AGENT_RESUME=1)",
            }
        self.epoch.cancel("resume")
        self.prefetch.clear()
        return self.safety.resume()

    def _tool_watch(self, args: dict) -> dict:
        action = str(args.get("action", "add"))
        if action == "remove":
            return self.watchers.remove(str(args.get("name", "")))
        if action == "list":
            return {"ok": True, "watchers": self.watchers.list()}
        if action == "wait":
            timeout_s = max(0.0, min(300.0, float(args.get("timeout_s", 25))))
            return self.watchers.wait(timeout_s, self._stopped())
        if action != "add":
            return {"ok": False, "error": "action must be add, wait, remove or list"}
        self.policy.refresh()
        if why := self.policy.broken():
            return {"ok": False, "denied": True, "error": why}
        self._maybe_autostart_stream()
        return self.watchers.add(args)

    def _tool_start_stream(self, args: dict) -> dict:
        ok = self.capture.start(timeout_s=float(args.get("timeout_s", 20.0)))
        return {"ok": ok, **self.capture.status()}

    # --- input ---

    def _tool_key(self, args: dict) -> dict:
        return self.uinput.hold_keys(str(args.get("combo", "")), duration_ms=int(args.get("hold_ms", 0)), cancel_check=self._stopped())

    def _tool_move(self, args: dict) -> dict:
        pt = self._resolve_point(args)
        if pt is None:
            return {"ok": False, "error": "provide x+y or rx+ry"}
        self._sync_screen_size()
        return self.uinput.move_to(pt[0], pt[1])

    def _tool_move_rel(self, args: dict) -> dict:
        self._sync_screen_size()
        return self.uinput.move_relative(
            dx=int(args.get("dx", 0)),
            dy=int(args.get("dy", 0)),
            steps=int(args.get("steps", 12)),
            step_delay_ms=float(args.get("step_delay_ms", 4.0)),
            cancel_check=self._stopped(),
        )

    def _tool_scroll(self, args: dict) -> dict:
        x, y = self._resolve_point(args) or (None, None)
        self._sync_screen_size()
        return self.uinput.scroll(dy=int(args.get("dy", 0)), dx=int(args.get("dx", 0)), x=x, y=y)

    def _tool_drag_relative(self, args: dict) -> dict:
        self._sync_screen_size()
        return self.uinput.drag_relative(
            dx=int(args.get("dx", 0)),
            dy=int(args.get("dy", 0)),
            button=str(args.get("button", "left")),
            steps=int(args.get("steps", 12)),
            start_x=_optional_int(args.get("start_x")),
            start_y=_optional_int(args.get("start_y")),
            step_delay_ms=float(args.get("step_delay_ms", 4.0)),
            cancel_check=self._stopped(),
        )

    def _tool_stroke(self, args: dict) -> dict:
        self._sync_screen_size()
        points = [(int(p[0]), int(p[1])) for p in args.get("points") or [] if isinstance(p, (list, tuple)) and len(p) >= 2]
        pace = {
            "step_delay_ms": float(args.get("step_delay_ms", 1.5)),
            "interpolate_px": float(args.get("interpolate_px", 0.0)),
            "corner_dwell_ms": float(args.get("corner_dwell_ms", 0.0)),
            "end_dwell_ms": float(args.get("end_dwell_ms", 15.0)),
            "post_release_ms": float(args.get("post_release_ms", 40.0)),
        }
        if str(args.get("delivery", "pointer")).lower() == "pen":
            return self.uinput.pen_stroke(points, **pace, cancel_check=self._stopped())
        return self.uinput.stroke(points, button=str(args.get("button", "left")), **pace, cancel_check=self._stopped())

    def _tool_command_palette(self, args: dict) -> dict:
        return self.command_palette(str(args.get("target", "kde")))

    def _tool_dbus(self, args: dict) -> dict:
        action = str(args.get("action", ""))
        if action.strip().lower() == "clipboard_set" and (paused := self.safety.check()) is not None:
            return paused
        return deps.dbus_action(action, args.get("value"))

    # --- the local model ---

    def _tool_goal(self, args: dict) -> dict:
        return deps.run_local_goal(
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

    def _tool_plan(self, args: dict) -> dict:
        return deps.run_local_plan(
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

    # --- skills ---

    def _tool_skill_run(self, args: dict) -> dict:
        want = args.get("require_window")
        self._batch_require_window = want.strip() if isinstance(want, str) else ""
        self._batch_guard_checked = False
        prev_epoch = self._active_epoch
        self._active_epoch = self.epoch.ensure_epoch(args.get("epoch"))
        try:
            return self._run_skill(args)
        finally:
            self._active_epoch = prev_epoch
            self._batch_require_window = ""
            self._batch_guard_checked = False
            self.uinput.release_all()

    def _tool_skill_list(self, _args: dict) -> dict:
        expired = self.skills.expire()
        out = {"ok": True, "skills": self.skills.list_skills()}
        if expired:
            out["expired"] = expired
        return out

    def _tool_skill_delete(self, args: dict) -> dict:
        return self.skills.delete(str(args.get("name", "")))

    # The lambdas look the method up on each call, so that the other parts of the runtime and the tests can replace it.
    _TOOLS_WITH_PICTURE: ClassVar[dict[str, Callable[[ToolMixin, dict], tuple[dict, dict | None]]]] = {
        "cu_observe": lambda rt, args: rt.observe(args),
        "cu_click": lambda rt, args: rt.click(args),
        "cu_batch": lambda rt, args: rt._run_batch(args),
        "cu_start": lambda rt, args: rt._run_start(args),
    }
    _TOOLS: ClassVar[dict[str, Callable[[ToolMixin, dict], dict]]] = {
        "cu_status": _tool_status,
        "cu_cancel": _tool_cancel,
        "cu_prefetch": _tool_prefetch,
        "cu_pause": _tool_pause,
        "cu_resume": _tool_resume,
        "cu_watch": _tool_watch,
        "cu_start_stream": _tool_start_stream,
        "cu_click_text": lambda rt, args: rt.click_text(args),
        "cu_key": _tool_key,
        "cu_type": lambda rt, args: rt.type_text(args),
        "cu_move": _tool_move,
        "cu_move_rel": _tool_move_rel,
        "cu_scroll": _tool_scroll,
        "cu_drag_relative": _tool_drag_relative,
        "cu_stroke": _tool_stroke,
        "cu_command_palette": _tool_command_palette,
        "cu_dbus": _tool_dbus,
        "cu_goal": _tool_goal,
        "cu_plan": _tool_plan,
        "cu_skill_save": lambda rt, args: rt._save_skill(args),
        "cu_skill_run": _tool_skill_run,
        "cu_skill_list": _tool_skill_list,
        "cu_skill_delete": _tool_skill_delete,
    }
