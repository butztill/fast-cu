"""The two tools that run many steps: cu_batch and cu_start."""

from __future__ import annotations

import os
import time
from typing import Any

from . import deps
from .batch_helpers import expand_repeat, is_step_read_only, window_hit
from .fast_start import check_batch_optimistic, compute_frame_sig, write_highlight
from .policy import Denied
from .runtime_base import RuntimeBase
from .schema import _READ_ONLY_OPS
from .timing import PROFILES, timing_for


class BatchMixin(RuntimeBase):
    """Part of FastCuRuntime."""

    def _run_batch(self, args: dict) -> tuple[dict, dict | None]:
        steps = expand_repeat(args.get("steps", []))
        stop_on_error = bool(args.get("stop_on_error", True))
        wait_settled_end = bool(args.get("wait_settled", True))
        require_window = str(args.get("require_window", "") or "").strip()
        timing = bool(args.get("timing", False))
        optimistic = bool(args.get("optimistic", False))
        batch_epoch = self.epoch.ensure_epoch(args.get("epoch"))
        if self.epoch.is_stale(batch_epoch):
            return self.epoch.abort_dict(batch_epoch, kind="batch", detail="cu_batch start"), None
        if optimistic:
            opt_ok, bad_idx, opt_why = check_batch_optimistic(steps)
            if not opt_ok:
                self.epoch.record_optimistic(False)
                return {
                    "ok": False,
                    "optimistic_blocked": True,
                    "blocked_step": bad_idx,
                    "reason": opt_why,
                    "epoch": batch_epoch,
                    "error": f"optimistic guard blocked step {bad_idx}: {opt_why}",
                }, None
            self.epoch.record_optimistic(True)
        latest_before = self.capture.get_latest()
        if self.prefetch.has_entry():
            _, pf_win_rect = self._active_app_and_rect({})
            pf_frame_sig = compute_frame_sig(latest_before, pf_win_rect)
            pf_entry = self.prefetch.peek(
                batch_epoch,
                app_id=require_window,
                win_rect=pf_win_rect,
                frame_sig=pf_frame_sig,
                count_hit=True,
            )
        else:
            pf_entry = self.prefetch.peek(batch_epoch, app_id=require_window, count_hit=True)
        prefetch_hit = pf_entry is not None
        t_batch = time.monotonic()
        seq_before = latest_before.seq if latest_before is not None else -1
        prev_win = deps.active_window_kwin() if require_window else None  # whoever had focus (usually the chat) gets it back at the end
        results = []
        all_ok = True
        epoch_aborted = False
        self._in_batch_clip = True
        self._batch_saved_clip = None
        self._batch_require_window = require_window
        self._batch_guard_checked = False
        prev_epoch = self._active_epoch
        self._active_epoch = batch_epoch
        guard_ttl_s = max(0.0, float(os.environ.get("FAST_CU_GUARD_TTL_MS", "600")) / 1000.0)
        last_live_guard_ts = 0.0
        has_mutating = any(
            not is_step_read_only(s, _READ_ONLY_OPS) or str(s.get("op", "")).strip().lower() == "focus_window" for s in steps
        )
        self._batch_effects = bool(args.get("effects", False))
        self._batch_profile = str(args.get("profile", "fast") or "fast").lower()
        self.uinput.timing = timing_for(self._batch_profile, args.get("timing_scale"))
        self._vlm_batch_frame = None
        try:
            for i, s in enumerate(steps):
                if self.epoch.is_stale(batch_epoch):
                    r = self.epoch.abort_dict(batch_epoch, kind="batch", detail=f"step {i}")
                    entry = {"step": i, "op": s.get("op"), "result": r}
                    if timing:
                        entry["ms"] = 0.0
                    results.append(entry)
                    all_ok = False
                    epoch_aborted = True
                    break
                op_name = str(s.get("op", "")).strip().lower()
                t_step = time.monotonic() if timing else 0.0
                self._batch_guard_checked = False
                if op_name == "focus_window":
                    last_live_guard_ts = 0.0  # force a live KWin check on the next mutating step
                if (
                    require_window and op_name not in _READ_ONLY_OPS and op_name != "focus_window"
                ):  # focus_window checks its own target below
                    now_g = time.monotonic()
                    watcher_ok = (
                        last_live_guard_ts > 0.0
                        and (now_g - last_live_guard_ts) < guard_ttl_s
                        and window_hit(require_window, deps.active_window_kwin())
                    )
                    if watcher_ok:
                        ok_w, aw = True, None
                    else:
                        ok_w, aw = self._active_matches(require_window)
                        if ok_w:
                            last_live_guard_ts = now_g
                    if not ok_w:
                        r = {
                            "ok": False,
                            "window_mismatch": True,
                            "active": aw,
                            "error": f"window guard aborted: expected '{require_window}', active is '{(aw or {}).get('app_id')}' ({(aw or {}).get('caption')})",
                        }
                        entry: dict[str, Any] = {"step": i, "op": s.get("op"), "result": r}
                        if timing:
                            entry["ms"] = round((time.monotonic() - t_step) * 1000.0, 2)
                        results.append(entry)
                        all_ok = False
                        break
                    self._batch_guard_checked = True
                # An error must not hide which steps already ran: the agent would repeat them.
                try:
                    r = self.execute_step(s)
                except Denied as exc:
                    r = {"ok": False, "denied": True, "error": str(exc)}
                except Exception as exc:
                    r = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                entry = {"step": i, "op": s.get("op"), "result": r}
                if timing:
                    entry["ms"] = round((time.monotonic() - t_step) * 1000.0, 2)
                results.append(entry)
                if r.get("epoch_mismatch"):
                    all_ok = False
                    epoch_aborted = True
                    break
                if not r.get("ok", False):
                    all_ok = False
                    if stop_on_error or r.get("denied"):
                        break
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
        if not bool(args.get("verbose", False)):
            # Success on a mutating step carries no information; keep failures, warnings, and data-returning ops.
            kept = [
                r
                for r in results
                if not r["result"].get("ok", False)
                or r["result"].get("no_visible_change")
                or (
                    str(r["op"]).lower() in _READ_ONLY_OPS
                    and str(r["op"]).lower() not in {"sleep_ms", "wait_for_dirty", "wait_settled", "wait_for_text"}
                )
                or "effect" in r["result"]
            ]  # waits and sleeps return nothing worth tokens on success; use verbose=True to inspect
            out: dict[str, Any] = {"ok": all_ok, "ran": len(results), "of": len(steps), "steps": kept}
        else:
            out = {"ok": all_ok, "steps": results}
        if timing:
            out["total_ms"] = round((time.monotonic() - t_batch) * 1000.0, 2)
            out["slowest"] = [
                {"step": r["step"], "op": r["op"], "ms": r.get("ms", 0.0)}
                for r in sorted(results, key=lambda x: x.get("ms", 0.0), reverse=True)[:3]
            ]
        if results and results[-1]["result"].get("paused"):
            out["paused"] = True
        if results and results[-1]["result"].get("denied"):
            return {**out, "denied": True, "error": results[-1]["result"]["error"]}, None
        if epoch_aborted:
            out["aborted"] = True
            out["cancelled"] = True
            out["epoch_mismatch"] = True
            out["epoch"] = batch_epoch
            out["current_epoch"] = self.epoch.current_epoch
        if prefetch_hit or args.get("epoch") is not None or optimistic:
            out["prefetch_hit"] = prefetch_hit
            out["epoch"] = batch_epoch
        obs_end = args.get("observe_end", "none")
        tree_end = args.get("tree_end", "none")
        settle_end = bool(args.get("settle_end", True))
        img_block = None
        if obs_end != "none" or tree_end != "none":
            if obs_end != "none" and has_mutating and settle_end and not wait_settled_end:
                deps.wait_until_settled(
                    get_frame=lambda: f.image if (f := self.capture.get_latest()) else None,
                    stable_ms=80,
                    timeout_ms=400,
                )
            elif not wait_settled_end and seq_before >= 0 and hasattr(self.capture, "wait_for_next"):
                self.capture.wait_for_next(seq_before, timeout_s=0.15)
            obs_args: dict[str, Any] = {"mode": obs_end, "tree": tree_end, "wait_settled": wait_settled_end}
            for key in ("roi", "grid", "grid_step", "quality", "max_width"):
                if key in args and args[key] is not None:
                    obs_args[key] = args[key]
            obs, img_block = self.observe(obs_args)
            out["observation"] = obs
        vlm_q = str(args.get("vlm_end") or "").strip()
        if vlm_q:
            if obs_end == "none" and has_mutating:
                if wait_settled_end or settle_end:
                    deps.wait_until_settled(
                        get_frame=lambda: f.image if (f := self.capture.get_latest()) else None,
                        stable_ms=100 if wait_settled_end else 80,
                        timeout_ms=800 if wait_settled_end else 400,
                    )
                elif seq_before >= 0 and hasattr(self.capture, "wait_for_next"):
                    self.capture.wait_for_next(seq_before, timeout_s=0.15)
            fr = self.capture.get_latest()
            if fr is None:
                out["vlm"] = {"ok": False, "error": "no PipeWire frame cached"}
            else:
                vlm_roi = self._resolve_vlm_roi({"roi": args.get("roi")}, fr.image)
                ql = vlm_q.lower()
                is_yn = (
                    args.get("vlm_max_tokens") is None
                    and ql.endswith("?")
                    and ql.startswith(
                        (
                            "is ",
                            "are ",
                            "does ",
                            "do ",
                            "has ",
                            "have ",
                            "can ",
                            "was ",
                            "were ",
                            "will ",
                            "ist ",
                            "sind ",
                            "hat ",
                            "haben ",
                            "kann ",
                            "gibt ",
                            "sieht ",
                        )
                    )
                )
                if is_yn:
                    vr = deps.check_with_local_vlm(fr.image, vlm_q, roi=vlm_roi, max_side=392, timeout_s=12.0)
                    out["vlm"] = (
                        {
                            "text": vr.get("raw") or ("Yes" if vr.get("passed") else "No"),
                            "passed": vr.get("passed"),
                            "ms": vr.get("latency_ms"),
                            "fast": True,
                        }
                        if vr.get("ok")
                        else {"ok": False, "error": vr.get("error"), "hint": "VLM unavailable: use observe_end"}
                    )
                else:
                    vr = deps.query_local_vlm(fr.image, vlm_q, roi=vlm_roi, max_tokens=int(args.get("vlm_max_tokens", 96)), timeout_s=30.0)
                    out["vlm"] = (
                        {"text": vr.get("text"), "ms": vr.get("latency_ms")}
                        if vr.get("ok")
                        else {"ok": False, "error": vr.get("error"), "hint": "VLM unavailable: use observe_end"}
                    )
        if (
            prev_win
            and prev_win.get("app_id")
            and require_window
            and not window_hit(require_window, prev_win)
            and os.environ.get("FAST_CU_RESTORE_FOCUS") == "1"  # opt-in: the user found the focus jumping annoying
            and window_hit(require_window, deps.active_window_kwin())  # only if nobody else took focus meanwhile
        ):
            deps.focus_window_kwin(str(prev_win["app_id"]), class_only=True)
        return out, img_block

    def _run_start(self, args: dict) -> tuple[dict, dict | None]:
        input_text = str(args.get("input", "")).strip()
        req_win = str(args.get("require_window", "") or "").strip()
        my_epoch = (
            self.epoch.ensure_epoch(args.get("epoch"))
            if args.get("epoch") is not None
            else self.epoch.advance(f"cu_start: {input_text[:40]}")
        )
        if self.epoch.is_stale(my_epoch):
            return self.epoch.abort_dict(my_epoch, kind="batch", detail="cu_start"), None
        self.recorder.clear()  # a new request is a new task
        app_id, win_rect = self._active_app_and_rect({})
        pf_frame_sig = compute_frame_sig(self.capture.get_latest(), win_rect)
        pf = self.prefetch.peek(
            my_epoch,
            app_id=req_win,
            win_rect=win_rect,
            frame_sig=pf_frame_sig,
            count_hit=True,
        )
        prefetch_hit = pf is not None
        if not prefetch_hit:
            self.prefetch.start(self, hint=input_text, app_hint=req_win, epoch=my_epoch, sync=False)
        stage0: dict[str, Any] = {"kind": "focus_check", "app_id": app_id, "win_rect": win_rect}
        out_s: dict[str, Any] = {
            "ok": True,
            "epoch": my_epoch,
            "prefetch_hit": prefetch_hit,
            "stage0": stage0,
        }
        matched_skill = self.skills.match_trigger(input_text, app_id=app_id) if bool(args.get("run_skill", True)) else None
        if matched_skill is not None:
            skill_steps = matched_skill.get("steps") or []
            optimistic = bool(args.get("optimistic", True))
            if matched_skill.get("recorded") and (not optimistic or check_batch_optimistic(skill_steps)[0]):
                self.epoch.record_stage0("skill")
                sres, _ = self.handle_tool(
                    "cu_skill_run",
                    {
                        "name": matched_skill["name"],
                        "epoch": my_epoch,
                        **{k: args[k] for k in ("require_window", "unguarded_reason") if k in args},
                    },
                )
                out_s["stage0"] = {"kind": "skill", "skill": matched_skill["name"], "result": sres}
                out_s["ok"] = bool(sres.get("ok"))
            elif optimistic:
                opt_ok, bad_idx, opt_why = check_batch_optimistic(skill_steps)
                if not opt_ok:
                    self.epoch.record_optimistic(False)
                    stage0 = {
                        "kind": "skill_blocked",
                        "skill": matched_skill.get("name"),
                        "optimistic_blocked": True,
                        "blocked_step": bad_idx,
                        "reason": opt_why,
                    }
                    out_s["stage0"] = stage0
                else:
                    self.epoch.record_optimistic(True)
                    self.epoch.record_stage0("skill")
                    bargs: dict[str, Any] = {
                        "steps": skill_steps,
                        "epoch": my_epoch,
                        "optimistic": True,
                        "profile": str(args.get("profile", "fast")),
                        "wait_settled": False,
                    }
                    if req_win:
                        bargs["require_window"] = req_win
                    else:
                        bargs["require_window"] = False
                        bargs["unguarded_reason"] = str(args.get("unguarded_reason", "cu_start optimistic"))
                    sres, _ = self.handle_tool("cu_batch", bargs)
                    stage0 = {"kind": "skill", "skill": matched_skill.get("name"), "result": sres}
                    out_s["stage0"] = stage0
                    out_s["ok"] = bool(sres.get("ok"))
            else:
                self.epoch.record_stage0("skill")
                bargs = {
                    "steps": skill_steps,
                    "epoch": my_epoch,
                    "profile": str(args.get("profile", "fast")),
                    "wait_settled": False,
                }
                if req_win:
                    bargs["require_window"] = req_win
                else:
                    bargs["require_window"] = False
                    bargs["unguarded_reason"] = str(args.get("unguarded_reason", "cu_start skill"))
                sres, _ = self.handle_tool("cu_batch", bargs)
                stage0 = {"kind": "skill", "skill": matched_skill.get("name"), "result": sres}
                out_s["stage0"] = stage0
                out_s["ok"] = bool(sres.get("ok"))
        elif args.get("highlight_roi"):
            self.epoch.record_stage0("highlight")
            stage0 = {"kind": "highlight", "result": write_highlight(args.get("highlight_roi"), label=input_text[:40])}
            out_s["stage0"] = stage0
        if bool(args.get("plan", False)) and str(args.get("goal", "")).strip():
            if self.epoch.is_stale(my_epoch):
                out_s["stage1"] = self.epoch.abort_dict(my_epoch, kind="batch", detail="cu_start stage1")
                out_s["ok"] = False
            else:
                pres = deps.run_local_plan(
                    self,
                    goal=str(args["goal"]),
                    require_window=req_win,
                    execute=True,
                    optimistic=bool(args.get("optimistic", True)),
                    profile=str(args.get("profile", "fast")),
                    epoch=my_epoch,
                )
                out_s["stage1"] = pres
                out_s["ok"] = bool(out_s["ok"] and pres.get("ok"))
        out_s["telemetry"] = self.epoch.snapshot()
        return out_s, None
