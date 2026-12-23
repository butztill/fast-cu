"""Universal local VLM closed-loop runner (`cu_goal`) for fast-cu.

Runs a multi-step sense -> decide -> act loop entirely against the local
OpenAI-compatible VLM endpoint (e.g. Qwen3-VL / Qwen4 via llama-server or EXL3)
using only universal desktop primitives, with zero cloud roundtrips per step.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Optional

import numpy as np

from . import local_vlm, vision

_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")

_ALLOWED_OPS = {
    "click",
    "click_text",
    "type",
    "key",
    "key_hold",
    "move_rel",
    "mouse_hold",
    "scroll",
    "wait",
    "done",
    "stuck",
}

_REACT_S = 1.5  # how long a program may take to show the effect of an action before the action counts as failed
_WAIT_S = 2.0  # one "wait" ends at the first change, or after this
_WAIT_MIN_S = 0.3  # a spinner or blinking cursor must not use up all steps within a second
_MAX_IDLE_WAITS = 4
_CHANGED_RATIO = 0.0005

_SYSTEM_PROMPT = (
    "You are a fast local desktop control agent. "
    "Look at the screenshot and choose the SINGLE best next action to reach the goal. "
    "Coordinates x,y are NORMALIZED 0..1000 inside the shown image. "
    "Reply with ONLY one compact JSON object, no markdown, no extra text. "
    "Allowed actions:\n"
    '{"op":"click","x":500,"y":500,"button":"left"}\n'
    '{"op":"click_text","text":"OK"}\n'
    '{"op":"type","text":"hello","submit":true}\n'
    '{"op":"key","combo":"enter"}\n'
    '{"op":"key_hold","combo":"w","hold_ms":400}\n'
    '{"op":"move_rel","dx":120,"dy":0}\n'
    '{"op":"mouse_hold","button":"left","hold_ms":40}\n'
    '{"op":"scroll","direction":"down","count":3}\n'
    '{"op":"wait"}\n'
    '{"op":"done","reason":"short reason"}\n'
    '{"op":"stuck","reason":"short reason"}\n'
    "Programs can take a second or more to react. If the effect of your last action is not visible yet, "
    "or something is still loading, reply wait to look again instead of repeating the action."
)


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def parse_agent_action(raw: str) -> Optional[dict[str, Any]]:
    """Extract and validate a single JSON action object from a VLM reply."""
    text = _THINK_TAG_RE.sub("", raw or "").strip()
    if not text:
        return None
    # Fast path: direct JSON, else prefer the LAST valid JSON object (after any reasoning)
    candidates = [text]
    matches = [m.group(0) for m in _JSON_OBJ_RE.finditer(text)]
    candidates.extend(reversed(matches))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict):
            op = str(obj.get("op", "")).strip().lower()
            if op in _ALLOWED_OPS:
                obj["op"] = op
                return obj
    return None


def _safe_float(val: Any, default: float) -> float:
    try:
        return default if val is None else float(val)
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int) -> int:
    try:
        return default if val is None else int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _map_action_to_step(
    action: dict[str, Any],
    win_ox: int,
    win_oy: int,
    win_w: int,
    win_h: int,
) -> dict[str, Any]:
    """Convert normalized 0..1000 VLM coordinates into absolute capture coordinates."""
    op = action["op"]
    if op == "click":
        nx = max(0.0, min(1000.0, _safe_float(action.get("x"), 500.0)))
        ny = max(0.0, min(1000.0, _safe_float(action.get("y"), 500.0)))
        cx = win_ox + min(max(0, win_w - 1), int(round((nx / 1000.0) * win_w)))
        cy = win_oy + min(max(0, win_h - 1), int(round((ny / 1000.0) * win_h)))
        return {
            "op": "click",
            "x": cx,
            "y": cy,
            "button": str(action.get("button", "left")),
            "count": max(1, min(3, _safe_int(action.get("count"), 1))),
        }
    if op == "click_text":
        return {"op": "click_text", "text": str(action.get("text", "")), "roi": [win_ox, win_oy, win_w, win_h]}
    if op == "type":
        return {"op": "type", "text": str(action.get("text", "")), "submit": bool(action.get("submit", False))}
    if op == "key":
        return {"op": "key", "combo": str(action.get("combo", ""))}
    if op == "key_hold":
        return {
            "op": "key_hold",
            "combo": str(action.get("combo", "")),
            "hold_ms": max(20, min(2000, _safe_int(action.get("hold_ms"), 300))),
        }
    if op == "move_rel":
        return {
            "op": "move_rel",
            "dx": max(-800, min(800, _safe_int(action.get("dx"), 0))),
            "dy": max(-800, min(800, _safe_int(action.get("dy"), 0))),
            "steps": 8,
        }
    if op == "mouse_hold":
        return {
            "op": "mouse_hold",
            "button": str(action.get("button", "left")),
            "hold_ms": max(20, min(1000, _safe_int(action.get("hold_ms"), 40))),
        }
    if op == "scroll":
        return {
            "op": "scroll",
            "direction": str(action.get("direction", "down")),
            "count": max(1, min(8, _safe_int(action.get("count"), 3))),
        }
    return action


def _ocr_labels_hint(image: np.ndarray, max_labels: int = 20) -> str:
    """Best-effort compact list of visible UI labels via local OCR so the VLM avoids guessing pixels."""
    try:
        from .grounding import _run_tesseract_cached

        boxes = _run_tesseract_cached(image, lang="auto", min_conf=55.0, timeout_s=1.0)
        seen: list[str] = []
        used: set[str] = set()
        for text, _x, _y, _w, _h, _c in boxes:
            clean = text.strip()
            if len(clean) < 2 or len(clean) > 28:
                continue
            key = clean.casefold()
            if key in used:
                continue
            used.add(key)
            seen.append(clean)
            if len(seen) >= max_labels:
                break
        return ", ".join(seen)
    except Exception:
        return ""


def _wait_for_change(
    rt: Any,
    seen: np.ndarray,
    seen_seq: int,
    roi: Optional[list[int]],
    timeout_s: float,
    stopped: Callable[[], bool],
) -> bool:
    """Wait until the region differs from `seen`, the picture the model decided on. False on timeout or stop."""
    deadline = time.monotonic() + timeout_s
    seq = seen_seq
    while not stopped():
        fr = rt.capture.get_latest()
        if fr is not None and int(getattr(fr, "seq", -1)) != seq:
            seq = int(getattr(fr, "seq", -1))
            now_img, _, _ = local_vlm._crop_roi(fr.image, roi)
            if vision.compute_frame_diff_ratio(seen, now_img) >= _CHANGED_RATIO:
                return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.015, remaining))
    return False


def run_local_goal(
    rt: Any,
    *,
    goal: str,
    require_window: str = "",
    roi: Optional[list[int]] = None,
    max_steps: int = 12,
    max_side: int = 672,
    thinking: Optional[bool] = None,
    verify_done: bool = True,
    settle_timeout_ms: int = 250,
    timeout_s: float = 20.0,
    epoch: Optional[int] = None,
    post_chat_fn: Optional[Callable[..., tuple[dict, float]]] = None,
) -> dict[str, Any]:
    """Execute a universal goal locally using the configured OpenAI-compatible VLM."""
    goal_text = str(goal or "").strip()
    if not goal_text:
        return {"ok": False, "error": "goal is required"}

    base_url = os.environ.get("FAST_CU_VLM_URL", "").strip().rstrip("/")
    if not base_url and post_chat_fn is None:
        return {"ok": False, "error": "FAST_CU_VLM_URL is not set"}
    model = os.environ.get("FAST_CU_VLM_MODEL", "auto")
    chat_fn = post_chat_fn or local_vlm._post_chat
    use_thinking = (os.environ.get("FAST_CU_GOAL_THINKING") == "1") if thinking is None else bool(thinking)

    epoch_ctrl = getattr(rt, "epoch", None)
    active_epoch = epoch_ctrl.ensure_epoch(epoch) if epoch_ctrl is not None else 0
    prev_epoch = getattr(rt, "_active_epoch", None)
    rt._active_epoch = active_epoch

    t0 = time.monotonic()
    history: list[str] = []
    trace: list[dict[str, Any]] = []
    max_n = max(1, min(40, int(max_steps)))
    prev_require = getattr(rt, "_batch_require_window", "")
    rt._batch_require_window = require_window
    last_sig: Optional[tuple] = None
    repeat_count = 0
    done_rejects = 0
    idle_waits = 0
    extra_warning = ""
    acted_at: Optional[float] = None
    acted_name = ""
    react_until = 0.0  # until then the last action may still show its effect
    unanswered: Optional[np.ndarray] = None  # picture before the last action, while that action shows no effect

    def _stopped() -> bool:
        if epoch_ctrl is not None and epoch_ctrl.is_stale(active_epoch):
            return True
        return rt.safety.check() is not None or bool(getattr(rt, "user_wants_stop", lambda: False)())

    def _action_sig(act: dict[str, Any]) -> tuple:
        op_n = act["op"]
        if op_n == "click":
            return (op_n, round(_safe_float(act.get("x"), 0.0) / 25.0), round(_safe_float(act.get("y"), 0.0) / 25.0))
        if op_n in ("key", "key_hold"):
            return (op_n, str(act.get("combo", "")).lower())
        if op_n in ("type", "click_text"):
            return (op_n, str(act.get("text", "")).lower())
        if op_n == "mouse_hold":
            return (op_n, str(act.get("button", "left")).lower())
        if op_n == "scroll":
            return (op_n, str(act.get("direction", "down")).lower())
        if op_n == "move_rel":
            return (op_n, round(_safe_float(act.get("dx"), 0.0) / 25.0), round(_safe_float(act.get("dy"), 0.0) / 25.0))
        return (op_n,)

    try:
        for i in range(max_n):
            if epoch_ctrl is not None and epoch_ctrl.is_stale(active_epoch):
                return {
                    **epoch_ctrl.abort_dict(active_epoch, kind="batch", detail=f"cu_goal step {i}"),
                    "steps_run": i,
                    "trace": trace,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }
            if (perr := rt.safety.check()) is not None:
                return {
                    **perr,
                    "steps_run": i,
                    "trace": trace,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }

            if require_window:
                ok_w, aw = rt._active_matches(require_window)
                if not ok_w:
                    return {
                        "ok": False,
                        "window_mismatch": True,
                        "active": aw,
                        "steps_run": i,
                        "trace": trace,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    }

            fr = rt.capture.get_latest()
            if fr is None:
                return {"ok": False, "error": "no PipeWire frame cached", "steps_run": i, "trace": trace}

            eff_roi = roi
            if eff_roi is None and require_window:
                eff_roi = rt._resolve_vlm_roi({}, fr.image)
            work, ox, oy = local_vlm._crop_roi(fr.image, eff_roi)
            wh, ww = work.shape[:2]
            enc = local_vlm._encode_aligned_cached(work, eff_roi, max_side=max_side, align=28, quality=75)

            since_s = time.monotonic() - acted_at if acted_at is not None else 0.0
            if unanswered is not None:
                if vision.compute_frame_diff_ratio(unanswered, work) >= _CHANGED_RATIO:
                    history.append(f"screen changed within {since_s:.1f} s after {acted_name}")
                    unanswered = None
                    last_sig = None
                    repeat_count = 0
                elif not extra_warning and time.monotonic() < react_until:
                    extra_warning = (
                        f"No visible effect of {acted_name} yet, only {since_s:.1f} s later. The program may still be reacting: "
                        'reply {"op":"wait"} to look again. Do not repeat the action yet.'
                    )
                elif not extra_warning:
                    extra_warning = (
                        f"{acted_name} caused NO visible change within {since_s:.1f} s. "
                        "Do NOT repeat it — switch to a different tool (e.g. key shortcut like f3/esc/tab, click_text, type, or move_rel) or return 'stuck'."
                    )

            hist_txt = "\n".join(f"- {h}" for h in history[-5:]) if history else "(none yet)"
            labels_txt = _ocr_labels_hint(work) if os.environ.get("FAST_CU_GOAL_OCR", "1") != "0" else ""
            label_block = f"\nVisible OCR labels: {labels_txt}" if labels_txt else ""
            warn_block = f"\nIMPORTANT: {extra_warning}\n" if extra_warning else "\n"
            user_prompt = f"Goal: {goal_text}\nStep {i + 1}/{max_n}.{label_block}\nRecent actions:\n{hist_txt}{warn_block}Next JSON action:"
            payload: dict[str, Any] = {
                "model": model,
                "temperature": 0.0,
                "max_tokens": 512 if use_thinking else 64,
                "chat_template_kwargs": {"enable_thinking": use_thinking},
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{enc['data_base64']}"}},
                            {"type": "text", "text": user_prompt},
                        ],
                    },
                ],
            }
            if os.environ.get("FAST_CU_VLM_BACKEND", "").strip().lower() == "llama":
                payload["cache_prompt"] = True
            if not use_thinking:
                payload["reasoning_effort"] = "none"

            try:
                data, vlm_ms = chat_fn(base_url, payload, timeout_s=timeout_s)
                msg = data["choices"][0]["message"]
                raw = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
            except Exception as exc:
                return {
                    "ok": False,
                    "error": f"local VLM call failed: {exc}",
                    "steps_run": i,
                    "trace": trace,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }

            if epoch_ctrl is not None and epoch_ctrl.is_stale(active_epoch):
                return {
                    **epoch_ctrl.abort_dict(active_epoch, kind="batch", detail=f"cu_goal post-vlm step {i}"),
                    "steps_run": i,
                    "trace": trace,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }

            action = parse_agent_action(raw)
            if action is None:
                trace.append({"step": i, "vlm_ms": vlm_ms, "raw": raw[:120], "error": "invalid action JSON"})
                history.append(f"invalid reply: {raw[:60]}")
                continue

            extra_warning = ""
            op = action["op"]
            if op == "done":
                verified = True
                if verify_done:
                    if done_rejects >= 2:
                        trace.append({"step": i, "op": "done_unverified", "reason": action.get("reason", ""), "vlm_ms": vlm_ms})
                        return {
                            "ok": False,
                            "status": "stuck",
                            "verified": False,
                            "reason": "done rejected twice by independent visual verification",
                            "steps_run": i + 1,
                            "trace": trace,
                            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                        }
                    v_payload: dict[str, Any] = {
                        "model": model,
                        "temperature": 0.0,
                        "max_tokens": 8,
                        "reasoning_effort": "none",
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{enc['data_base64']}"}},
                                    {
                                        "type": "text",
                                        "text": (
                                            "Be strictly honest and judge ONLY from pixels visible in this screenshot. "
                                            f"Is this goal genuinely and visibly completed? Goal: {goal_text}\n"
                                            "Reply ONLY YES or NO:"
                                        ),
                                    },
                                ],
                            }
                        ],
                    }
                    if os.environ.get("FAST_CU_VLM_BACKEND", "").strip().lower() == "llama":
                        v_payload["cache_prompt"] = True
                    try:
                        vdata, _vms = chat_fn(base_url, v_payload, timeout_s=min(timeout_s, 10.0))
                        vmsg = vdata["choices"][0]["message"]
                        vraw = str(vmsg.get("content") or vmsg.get("reasoning_content") or "").strip().lower()
                        verified = bool(re.search(r"\b(yes|ja|true)\b", vraw)) and not bool(re.search(r"\b(no|nein|false)\b", vraw))
                    except Exception:
                        verified = False
                if not verified:
                    done_rejects += 1
                    trace.append({"step": i, "op": "done_rejected", "reason": action.get("reason", ""), "vlm_ms": vlm_ms})
                    history.append("REJECTED done: independent visual check says goal is NOT completed yet!")
                    extra_warning = "Your last 'done' was REJECTED by visual verification. The goal is NOT achieved yet — inspect the screenshot honestly and take a real different action or return 'stuck'."
                    continue
                trace.append({"step": i, "op": "done", "reason": action.get("reason", ""), "vlm_ms": vlm_ms, "verified": verify_done})
                return {
                    "ok": True,
                    "status": "done",
                    "verified": verify_done,
                    "reason": str(action.get("reason", "")),
                    "steps_run": i + 1,
                    "trace": trace,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }
            if op == "stuck":
                trace.append({"step": i, "op": "stuck", "reason": action.get("reason", ""), "vlm_ms": vlm_ms})
                return {
                    "ok": False,
                    "status": "stuck",
                    "reason": str(action.get("reason", "")),
                    "steps_run": i + 1,
                    "trace": trace,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }

            seen_seq = int(getattr(fr, "seq", -1))
            if op == "wait":
                t_wait = time.monotonic()
                changed = _wait_for_change(rt, work, seen_seq, eff_roi, _WAIT_S, _stopped)
                while not _stopped() and (left := t_wait + _WAIT_MIN_S - time.monotonic()) > 0:
                    time.sleep(min(0.015, left))
                waited_ms = round((time.monotonic() - t_wait) * 1000.0, 1)
                trace.append({"step": i, "op": "wait", "changed": changed, "waited_ms": waited_ms, "vlm_ms": vlm_ms})
                idle_waits = 0 if changed or _stopped() else idle_waits + 1
                if idle_waits >= _MAX_IDLE_WAITS:
                    return {
                        "ok": False,
                        "status": "stuck",
                        "reason": f"waited {idle_waits}x in a row and nothing changed on screen",
                        "steps_run": i + 1,
                        "trace": trace,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    }
                continue
            idle_waits = 0

            sig = _action_sig(action)
            if unanswered is not None and sig == last_sig:
                # The same action again before the program had time to react would often undo the first one
                # (a second press of the launcher key closes the launcher), so give it that time first.
                left = react_until - time.monotonic()
                if left > 0 and (_wait_for_change(rt, work, seen_seq, eff_roi, left, _stopped) or _stopped()):
                    trace.append({"step": i, "action": action, "held_back": True, "vlm_ms": vlm_ms})
                    continue

            step_dict = _map_action_to_step(action, ox, oy, ww, wh)
            res = rt.execute_step(step_dict)
            if res.get("paused"):
                trace.append({"step": i, "action": action, "result": res, "vlm_ms": vlm_ms})
                return {
                    "ok": False,
                    "paused": True,
                    "steps_run": i + 1,
                    "trace": trace,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }

            acted_at = time.monotonic()
            react_until = acted_at + (_REACT_S if res.get("ok") else 0.0)  # a refused or failed action has no effect to wait for
            shown = action.get("text") or action.get("combo") or ""
            acted_name = f"{op}({shown})" if shown and op in ("click_text", "type", "key", "key_hold") else op
            # Brief reactive wait for a changed frame before the next VLM call
            changed = _wait_for_change(rt, work, seen_seq, eff_roi, max(0.05, float(settle_timeout_ms) / 1000.0), _stopped)

            tries = repeat_count + 1 if sig == last_sig else 1
            if not changed and tries >= 3:  # the last try gets its full time too
                left = react_until - time.monotonic()
                changed = left > 0 and _wait_for_change(rt, work, seen_seq, eff_roi, left, _stopped)
                if not changed and _stopped():
                    trace.append({"step": i, "action": action, "ok": bool(res.get("ok")), "changed": False, "vlm_ms": vlm_ms})
                    continue
            repeat_count = 0 if changed else tries
            last_sig = None if changed else sig
            unanswered = None if changed else work
            if repeat_count >= 3:
                trace.append({"step": i, "action": action, "ok": False, "changed": changed, "vlm_ms": vlm_ms, "auto_stuck": True})
                return {
                    "ok": False,
                    "status": "stuck",
                    "reason": f"auto-stopped: repeated '{op}' 3x with no visible change",
                    "steps_run": i + 1,
                    "trace": trace,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }

            history.append(f"{acted_name} ok={bool(res.get('ok'))} changed={changed}")
            trace.append(
                {
                    "step": i,
                    "action": action,
                    "ok": bool(res.get("ok")),
                    "changed": changed,
                    "vlm_ms": vlm_ms,
                }
            )

        return {
            "ok": False,
            "status": "max_steps",
            "steps_run": max_n,
            "trace": trace,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }
    finally:
        rt._active_epoch = prev_epoch
        rt._batch_require_window = prev_require
        rt.uinput.release_all()


_PLAN_ALLOWED_OPS = {
    "click",
    "click_text",
    "move",
    "move_rel",
    "mouse_hold",
    "scroll",
    "drag_relative",
    "servo_drag",
    "servo_scroll_to",
    "servo_hold_until",
    "type",
    "key",
    "key_hold",
    "set_fields",
    "wait_for_dirty",
    "wait_settled",
    "sleep_ms",
    "repeat",
}

_PLAN_SYSTEM_PROMPT = (
    "You are a fast desktop automation planner. "
    "Generate a SINGLE JSON array of fast-cu batch step objects to accomplish the user's goal. "
    "Reply with ONLY a JSON array (no markdown fences, no commentary). "
    "Supported step ops:\n"
    '- {"op":"click","x":100,"y":200}  (or "wx","wy" relative to active window)\n'
    '- {"op":"click_text","text":"OK"}\n'
    '- {"op":"move","x":100,"y":200}\n'
    '- {"op":"key","combo":"f3"}\n'
    '- {"op":"wait_for_dirty","timeout_ms":300}\n'
    '- {"op":"type","text":"Add Cube","submit":true}\n'
    '- {"op":"set_fields","label":"Location X","values":[0,0,1]}\n'
    '- {"op":"servo_drag","dx":120,"dy":0,"button":"middle","mask_hud":true}\n'
    '- {"op":"servo_scroll_to","text":"Viewport Display","direction":"down"}\n'
    '- {"op":"sleep_ms","ms":100}\n'
    "Prefer event-driven wait_for_dirty after opening popups/menus instead of sleep_ms."
)


def _validate_plan_list(obj: Any, depth: int = 0) -> Optional[list[dict[str, Any]]]:
    if depth > 2 or not isinstance(obj, list) or not obj:
        return None
    valid: list[dict[str, Any]] = []
    for item in obj:
        if not isinstance(item, dict):
            return None
        op = str(item.get("op", "")).strip().lower()
        if op not in _PLAN_ALLOWED_OPS:
            return None
        if op == "repeat":
            each = item.get("each")
            if not isinstance(each, list) or len(each) > 100:
                return None
            sub = _validate_plan_list(item.get("steps"), depth=depth + 1)
            if sub is None:
                return None
            valid.append({**item, "op": op, "steps": sub})
        else:
            valid.append({**item, "op": op})
    return valid


def parse_plan_steps(raw: str) -> Optional[list[dict[str, Any]]]:
    """Extract and validate a JSON list of safe cu_batch step dicts from a VLM reply."""
    text = (raw or "").strip()
    if not text:
        return None
    # Strip markdown code fences if present
    if "```" in text:
        parts = text.split("```")
        for p in parts:
            ps = p.strip()
            if ps.startswith("json"):
                ps = ps[4:].strip()
            if ps.startswith("["):
                text = ps
                break
    candidates = [text]
    lo = text.find("[")
    hi = text.rfind("]")
    if lo != -1 and hi > lo:
        candidates.append(text[lo : hi + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        valid = _validate_plan_list(obj, depth=0)
        if valid is not None:
            return valid
    return None


def run_local_plan(
    rt: Any,
    *,
    goal: str,
    require_window: str = "",
    execute: bool = True,
    optimistic: bool = False,
    include_image: bool = True,
    roi: Optional[list[int]] = None,
    max_side: int = 896,
    max_tokens: int = 1024,
    thinking: Optional[bool] = None,
    profile: str = "fast",
    timeout_s: float = 30.0,
    epoch: Optional[int] = None,
    post_chat_fn: Optional[Callable[..., tuple[dict, float]]] = None,
) -> dict[str, Any]:
    """Plan-once executor: ask the local VLM once for a cu_batch JSON plan, then execute locally."""
    goal_text = str(goal or "").strip()
    if not goal_text:
        return {"ok": False, "error": "goal is required"}
    base_url = os.environ.get("FAST_CU_VLM_URL", "").strip().rstrip("/")
    if not base_url and post_chat_fn is None:
        return {"ok": False, "error": "FAST_CU_VLM_URL is not set"}
    model = os.environ.get("FAST_CU_VLM_MODEL", "auto")
    chat_fn = post_chat_fn or local_vlm._post_chat

    epoch_ctrl = getattr(rt, "epoch", None)
    active_epoch = epoch_ctrl.ensure_epoch(epoch) if epoch_ctrl is not None else 0
    if epoch_ctrl is not None and epoch_ctrl.is_stale(active_epoch):
        return epoch_ctrl.abort_dict(active_epoch, kind="batch", detail="cu_plan start")

    if (perr := rt.safety.check()) is not None:
        return perr
    t0 = time.monotonic()
    user_content: list[dict[str, Any]] = []
    if include_image:
        fr = rt.capture.get_latest()
        if fr is not None:
            eff_roi = roi
            if eff_roi is None and require_window:
                eff_roi = rt._resolve_vlm_roi({}, fr.image)
            work, ox, oy = local_vlm._crop_roi(fr.image, eff_roi)
            enc = local_vlm._encode_aligned_cached(work, eff_roi, max_side=max_side, align=28, quality=75)
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{enc['data_base64']}"}})
            user_content.append(
                {
                    "type": "text",
                    "text": (
                        f"Active window ROI: offset=[{ox},{oy}], full_size=[{work.shape[1]}x{work.shape[0]}], "
                        f"image_size=[{enc['width']}x{enc['height']}]. "
                        "Prefer click_text for labeled UI controls, or pass full_size x/y coordinates.\n"
                        f"Goal: {goal_text}\nJSON step array:"
                    ),
                }
            )
    if not user_content:
        user_content.append({"type": "text", "text": f"Goal: {goal_text}\nJSON step array:"})

    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max(128, min(4096, int(max_tokens))),
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        "messages": [
            {"role": "system", "content": _PLAN_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    if os.environ.get("FAST_CU_VLM_BACKEND", "").strip().lower() == "llama":
        payload["cache_prompt"] = True
    if not thinking:
        payload["reasoning_effort"] = "none"

    try:
        data, plan_ms = chat_fn(base_url, payload, timeout_s=timeout_s)
        msg = data["choices"][0]["message"]
        raw = str(msg.get("content") or msg.get("reasoning_content") or "").strip()
    except Exception as exc:
        return {"ok": False, "error": f"local planner failed: {exc}", "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1)}

    if epoch_ctrl is not None and epoch_ctrl.is_stale(active_epoch):
        return {
            **epoch_ctrl.abort_dict(active_epoch, kind="batch", detail="cu_plan post-vlm"),
            "plan_ms": plan_ms,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    steps = parse_plan_steps(raw)
    if not steps:
        return {
            "ok": False,
            "error": "local planner did not return a valid cu_batch JSON step array",
            "raw": raw[:400],
            "plan_ms": plan_ms,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    out: dict[str, Any] = {
        "ok": True,
        "plan_steps": len(steps),
        "plan": steps,
        "plan_ms": plan_ms,
    }
    if execute:
        batch_args: dict[str, Any] = {
            "steps": steps,
            "profile": profile,
            "timing": True,
            "wait_settled": False,
            "epoch": active_epoch,
        }
        if require_window:
            batch_args["require_window"] = require_window
        else:
            batch_args["require_window"] = False
            batch_args["unguarded_reason"] = "cu_plan"
        exec_res, _ = rt.handle_tool("cu_batch", {**batch_args, "optimistic": optimistic})
        out["executed"] = True
        out["ok"] = bool(exec_res.get("ok"))
        out["batch"] = exec_res
    else:
        out["executed"] = False
    out["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
    return out
