"""The two tools that run many steps: cu_batch and cu_start."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from . import deps
from .batch_helpers import expand_repeat, is_step_read_only, window_hit, wrong_window
from .capture import CachedFrame
from .fast_start import check_batch_optimistic, compute_frame_sig, write_highlight
from .policy import Denied
from .runtime_base import RuntimeBase
from .schema import _READ_ONLY_OPS
from .timing import PROFILES, timing_for

# waits and sleeps return nothing worth tokens on success; verbose:true shows them
_SILENT_OPS = {"sleep_ms", "wait_for_dirty", "wait_settled", "wait_for_text"}
_YES_NO_STARTS = tuple(
    f"{word} "
    for word in (
        *("is", "are", "does", "do", "has", "have", "can", "was", "were", "will"),
        *("ist", "sind", "hat", "haben", "kann", "gibt", "sieht"),
    )
)


def _op_of(step: dict) -> str:
    return str(step.get("op", "")).strip().lower()


def _is_worth_reporting(entry: dict) -> bool:
    """Success on a mutating step carries no information; keep failures, warnings, and data-returning ops."""
    op, result = str(entry["op"]).lower(), entry["result"]
    if not result.get("ok", False) or result.get("no_visible_change") or "effect" in result:
        return True
    return op in _READ_ONLY_OPS and op not in _SILENT_OPS


class BatchMixin(RuntimeBase):
    """Part of FastCuRuntime."""

    def _run_batch(self, args: dict) -> tuple[dict, dict | None]:
        steps = expand_repeat(args.get("steps", []))
        require_window = str(args.get("require_window", "") or "").strip()
        optimistic = bool(args.get("optimistic", False))
        epoch = self.epoch.ensure_epoch(args.get("epoch"))
        if self.epoch.is_stale(epoch):
            return self.epoch.abort_dict(epoch, kind="batch", detail="cu_batch start"), None
        if optimistic and (blocked := self._blocked_as_not_reversible(steps)) is not None:
            return {
                "ok": False,
                "optimistic_blocked": True,
                "blocked_step": blocked["blocked_step"],
                "reason": blocked["reason"],
                "epoch": epoch,
                "error": f"optimistic guard blocked step {blocked['blocked_step']}: {blocked['reason']}",
            }, None
        frame = self.capture.get_latest()
        prefetch_hit = self._was_prefetched(epoch, require_window, frame)
        started = time.monotonic()
        window_before = deps.active_window_kwin() if require_window else None  # whoever had focus (usually the chat)
        with self._batch_state(args, require_window, epoch):
            results = self._run_steps(steps, require_window, epoch, bool(args.get("stop_on_error", True)))

        out = self._batch_report(args, results, len(steps))
        if args.get("timing"):
            out["total_ms"] = round((time.monotonic() - started) * 1000.0, 2)
            slowest = sorted(results, key=lambda r: r["ms"], reverse=True)[:3]
            out["slowest"] = [{"step": r["step"], "op": r["op"], "ms": r["ms"]} for r in slowest]
        last = results[-1]["result"] if results else {}
        if last.get("paused"):
            out["paused"] = True
        if last.get("denied"):
            return {**out, "denied": True, "error": last["error"]}, None
        if last.get("epoch_mismatch"):
            out.update(aborted=True, cancelled=True, epoch_mismatch=True, epoch=epoch, current_epoch=self.epoch.current_epoch)
        if prefetch_hit or args.get("epoch") is not None or optimistic:
            out["prefetch_hit"] = prefetch_hit
            out["epoch"] = epoch
        picture = self._look_at_the_end(args, steps, out, frame.seq if frame is not None else -1)
        self._give_focus_back(window_before, require_window)
        return out, picture

    def _blocked_as_not_reversible(self, steps: list) -> dict[str, Any] | None:
        """Optimistic steps run before the agent has thought about them, so each must be reversible."""
        ok, index, why = check_batch_optimistic(steps)
        self.epoch.record_optimistic(ok)
        return None if ok else {"optimistic_blocked": True, "blocked_step": index, "reason": why}

    def _was_prefetched(self, epoch: int, app_id: str, frame: CachedFrame | None) -> bool:
        if not self.prefetch.has_entry():
            return self.prefetch.peek(epoch, app_id=app_id, count_hit=True) is not None
        _, win_rect = self._active_app_and_rect({})
        frame_sig = compute_frame_sig(frame, win_rect)
        return self.prefetch.peek(epoch, app_id=app_id, win_rect=win_rect, frame_sig=frame_sig, count_hit=True) is not None

    @contextmanager
    def _batch_state(self, args: dict, require_window: str, epoch: int) -> Iterator[None]:
        """What the steps of a batch share. The copied text of the user comes back at the end."""
        self._in_batch_clip = True
        self._batch_saved_clip = None
        self._batch_require_window = require_window
        self._batch_guard_checked = False
        prev_epoch = self._active_epoch
        self._active_epoch = epoch
        self._batch_effects = bool(args.get("effects", False))
        self._batch_profile = str(args.get("profile", "fast") or "fast").lower()
        self.uinput.timing = timing_for(self._batch_profile, args.get("timing_scale"))
        self._vlm_batch_frame = None
        try:
            yield
        finally:
            self._active_epoch = prev_epoch
            self._batch_require_window = ""
            self._batch_guard_checked = False
            self._batch_profile = "balanced"
            self._batch_effects = False
            self.uinput.timing = PROFILES["balanced"]
            self._vlm_batch_frame = None
            self.uinput.release_all()
            saved_clip = self._batch_saved_clip
            self._in_batch_clip = False
            self._batch_saved_clip = None
            if saved_clip is not None:
                time.sleep(0.08)
                deps.clipboard_restore(saved_clip)

    def _run_steps(self, steps: list, require_window: str, epoch: int, stop_on_error: bool) -> list[dict[str, Any]]:
        """Run the steps until one says that the batch has to end. Each entry of the result has its time in "ms"."""
        results: list[dict[str, Any]] = []
        guard_ttl_s = max(0.0, float(os.environ.get("FAST_CU_GUARD_TTL_MS", "600")) / 1000.0)
        checked_at = 0.0  # when KWin itself last confirmed the window

        def _add(res: dict, started: float | None = None) -> None:
            ms = 0.0 if started is None else round((time.monotonic() - started) * 1000.0, 2)
            results.append({"step": i, "op": step.get("op"), "result": res, "ms": ms})

        for i, step in enumerate(steps):
            if self.epoch.is_stale(epoch):
                _add(self.epoch.abort_dict(epoch, kind="batch", detail=f"step {i}"))
                break
            op, started = _op_of(step), time.monotonic()
            self._batch_guard_checked = False
            if op == "focus_window":
                checked_at = 0.0  # it checks its own target; the next input asks KWin again
            elif require_window and op not in _READ_ONLY_OPS:
                is_recent = checked_at > 0.0 and started - checked_at < guard_ttl_s
                if not (is_recent and window_hit(require_window, deps.active_window_kwin())):
                    is_active, window = self._active_matches(require_window)
                    if not is_active:
                        _add(wrong_window(require_window, window), started)
                        break
                    checked_at = started
                self._batch_guard_checked = True
            # An error must not hide which steps already ran: the agent would repeat them.
            try:
                res = self.execute_step(step)
            except Denied as exc:
                res = {"ok": False, "denied": True, "error": str(exc)}
            except Exception as exc:
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            _add(res, started)
            if res.get("epoch_mismatch") or not res.get("ok", False) and (stop_on_error or res.get("denied")):
                break
        return results

    @staticmethod
    def _batch_report(args: dict, results: list[dict[str, Any]], count: int) -> dict[str, Any]:
        ok = all(r["result"].get("ok", False) for r in results)
        entries = results if args.get("timing") else [{k: v for k, v in r.items() if k != "ms"} for r in results]
        if args.get("verbose"):
            return {"ok": ok, "steps": entries}
        return {"ok": ok, "ran": len(results), "of": count, "steps": [e for e in entries if _is_worth_reporting(e)]}

    def _look_at_the_end(self, args: dict, steps: list, out: dict, seq_before: int) -> dict | None:
        """observe_end, tree_end and vlm_end: what the screen shows after the last step. Returns the picture, if one was asked for."""
        observe, tree = args.get("observe_end", "none"), args.get("tree_end", "none")
        question = str(args.get("vlm_end") or "").strip()
        wait_settled, settle = bool(args.get("wait_settled", True)), bool(args.get("settle_end", True))
        has_input = any(not is_step_read_only(s, _READ_ONLY_OPS) or _op_of(s) == "focus_window" for s in steps)

        def _wait_for_next() -> None:
            if seq_before >= 0:
                self.capture.wait_for_next(seq_before, timeout_s=0.15)

        picture = None
        if observe != "none" or tree != "none":
            if not wait_settled:  # else observe waits
                if observe != "none" and has_input and settle:
                    self._settle(stable_ms=80, timeout_ms=400)
                else:
                    _wait_for_next()
            options = {k: args[k] for k in ("roi", "grid", "grid_step", "quality", "max_width") if args.get(k) is not None}
            out["observation"], picture = self.observe({"mode": observe, "tree": tree, "wait_settled": wait_settled, **options})
        if question:
            if observe == "none" and has_input:
                if wait_settled:
                    self._settle(stable_ms=100, timeout_ms=800)
                elif settle:
                    self._settle(stable_ms=80, timeout_ms=400)
                else:
                    _wait_for_next()
            out["vlm"] = self._ask_about_the_end(question, args)
        return picture

    def _settle(self, *, stable_ms: int, timeout_ms: int) -> None:
        def _picture() -> Any:
            frame = self.capture.get_latest()
            return None if frame is None else frame.image

        deps.wait_until_settled(get_frame=_picture, stable_ms=stable_ms, timeout_ms=timeout_ms)

    def _ask_about_the_end(self, question: str, args: dict) -> dict[str, Any]:
        """One question to the local model. A yes/no question gets a smaller picture and a faster answer."""
        frame = self.capture.get_latest()
        if frame is None:
            return {"ok": False, "error": "no PipeWire frame cached"}
        roi = self._resolve_vlm_roi({"roi": args.get("roi")}, frame.image)
        max_tokens = args.get("vlm_max_tokens")
        is_yes_no = max_tokens is None and question.endswith("?") and question.lower().startswith(_YES_NO_STARTS)
        if is_yes_no:
            res = deps.check_with_local_vlm(frame.image, question, roi=roi, max_side=392, timeout_s=12.0)
        else:
            max_tokens = int(args.get("vlm_max_tokens", 96))
            res = deps.query_local_vlm(frame.image, question, roi=roi, max_tokens=max_tokens, timeout_s=30.0)
        if not res.get("ok"):
            return {"ok": False, "error": res.get("error"), "hint": "VLM unavailable: use observe_end"}
        if not is_yes_no:
            return {"text": res.get("text"), "ms": res.get("latency_ms")}
        text = res.get("raw") or ("Yes" if res.get("passed") else "No")
        return {"text": text, "passed": res.get("passed"), "ms": res.get("latency_ms"), "fast": True}

    @staticmethod
    def _give_focus_back(window: dict | None, require_window: str) -> None:
        """Opt-in: the user found the focus jumping annoying."""
        if os.environ.get("FAST_CU_RESTORE_FOCUS") != "1" or not window or not window.get("app_id") or not require_window:
            return
        # only if nobody else took focus meanwhile
        if not window_hit(require_window, window) and window_hit(require_window, deps.active_window_kwin()):
            deps.focus_window_kwin(str(window["app_id"]), class_only=True)

    def _run_start(self, args: dict) -> tuple[dict, dict | None]:
        text = str(args.get("input", "")).strip()
        require_window = str(args.get("require_window", "") or "").strip()
        is_new = args.get("epoch") is None
        epoch = self.epoch.advance(f"cu_start: {text[:40]}") if is_new else self.epoch.ensure_epoch(args.get("epoch"))
        if self.epoch.is_stale(epoch):
            return self.epoch.abort_dict(epoch, kind="batch", detail="cu_start"), None
        self.recorder.clear()  # a new request is a new task
        app_id, win_rect = self._active_app_and_rect({})
        frame_sig = compute_frame_sig(self.capture.get_latest(), win_rect)
        prefetched = self.prefetch.peek(epoch, app_id=require_window, win_rect=win_rect, frame_sig=frame_sig, count_hit=True)
        if prefetched is None:
            self.prefetch.start(self, hint=text, app_hint=require_window, epoch=epoch, sync=False)
        out: dict[str, Any] = {
            "ok": True,
            "epoch": epoch,
            "prefetch_hit": prefetched is not None,
            "stage0": {"kind": "focus_check", "app_id": app_id, "win_rect": win_rect},
        }
        skill = self.skills.match_trigger(text, app_id=app_id) if bool(args.get("run_skill", True)) else None
        if skill is not None:
            out["stage0"] = self._start_skill(skill, args, epoch)
            if "result" in out["stage0"]:
                out["ok"] = bool(out["stage0"]["result"].get("ok"))
        elif args.get("highlight_roi"):
            self.epoch.record_stage0("highlight")
            out["stage0"] = {"kind": "highlight", "result": write_highlight(args.get("highlight_roi"), label=text[:40])}
        if bool(args.get("plan", False)) and str(args.get("goal", "")).strip():
            out["stage1"] = self._start_plan(args, require_window, epoch)
            out["ok"] = bool(out["ok"] and out["stage1"].get("ok"))
        out["telemetry"] = self.epoch.snapshot()
        return out, None

    def _start_skill(self, skill: dict, args: dict, epoch: int) -> dict[str, Any]:
        """Run the skill whose trigger matches the request, if its steps may run before the agent has thought."""
        steps, name = skill.get("steps") or [], skill.get("name")
        optimistic = bool(args.get("optimistic", True))
        if skill.get("recorded") and (not optimistic or check_batch_optimistic(steps)[0]):
            guard = {k: args[k] for k in ("require_window", "unguarded_reason") if k in args}
            tool, tool_args = "cu_skill_run", {"name": name, "epoch": epoch, **guard}
        else:
            if optimistic and (blocked := self._blocked_as_not_reversible(steps)) is not None:
                return {"kind": "skill_blocked", "skill": name, **blocked}
            tool, tool_args = (
                "cu_batch",
                {"steps": steps, "epoch": epoch, "profile": str(args.get("profile", "fast")), "wait_settled": False},
            )
            if optimistic:
                tool_args["optimistic"] = True
            if require_window := str(args.get("require_window", "") or "").strip():
                tool_args["require_window"] = require_window
            else:
                why = "cu_start optimistic" if optimistic else "cu_start skill"
                tool_args.update(require_window=False, unguarded_reason=str(args.get("unguarded_reason", why)))
        self.epoch.record_stage0("skill")
        res, _ = self.handle_tool(tool, tool_args)
        return {"kind": "skill", "skill": name, "result": res}

    def _start_plan(self, args: dict, require_window: str, epoch: int) -> dict[str, Any]:
        if self.epoch.is_stale(epoch):
            return self.epoch.abort_dict(epoch, kind="batch", detail="cu_start stage1")
        return deps.run_local_plan(
            self,
            goal=str(args["goal"]),
            require_window=require_window,
            execute=True,
            optimistic=bool(args.get("optimistic", True)),
            profile=str(args.get("profile", "fast")),
            epoch=epoch,
        )
