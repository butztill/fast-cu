"""`cu_plan`: the local model writes one list of steps for a goal, and it runs as a batch."""

from __future__ import annotations

import json
import os
import time
from typing import TYPE_CHECKING, Any

from . import local_vlm
from .goal_model import ChatFn, answer_text, chat_payload, picture_content

if TYPE_CHECKING:
    from .runtime_base import RuntimeBase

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


def _validate_plan_list(obj: Any, depth: int = 0) -> list[dict[str, Any]] | None:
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


def parse_plan_steps(raw: str) -> list[dict[str, Any]] | None:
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
        except (ValueError, RecursionError):
            continue
        valid = _validate_plan_list(obj, depth=0)
        if valid is not None:
            return valid
    return None


def _plan_request(rt: RuntimeBase, goal: str, require_window: str, roi: list[int] | None, max_side: int) -> list[dict[str, Any]]:
    """The question with the current picture, or without one if there is no stream."""
    frame = rt.capture.get_latest()
    if frame is None:
        return [_plain_request(goal)]
    if roi is None and require_window:
        roi = rt._resolve_vlm_roi({}, frame.image)
    work, left, top = local_vlm._crop_roi(frame.image, roi)
    enc = local_vlm._encode_aligned_cached(work, roi, max_side=max_side, align=28, quality=75)
    text = (
        f"Active window ROI: offset=[{left},{top}], full_size=[{work.shape[1]}x{work.shape[0]}], "
        f"image_size=[{enc['width']}x{enc['height']}]. "
        "Prefer click_text for labeled UI controls, or pass full_size x/y coordinates.\n"
        f"Goal: {goal}\nJSON step array:"
    )
    return [picture_content(enc["data_base64"]), {"type": "text", "text": text}]


def _plain_request(goal: str) -> dict[str, Any]:
    return {"type": "text", "text": f"Goal: {goal}\nJSON step array:"}


def run_local_plan(
    rt: RuntimeBase,
    *,
    goal: str,
    require_window: str = "",
    execute: bool = True,
    optimistic: bool = False,
    include_image: bool = True,
    roi: list[int] | None = None,
    max_side: int = 896,
    max_tokens: int = 1024,
    thinking: bool | None = None,
    profile: str = "fast",
    timeout_s: float = 30.0,
    epoch: int | None = None,
    post_chat_fn: ChatFn | None = None,
) -> dict[str, Any]:
    """Plan-once executor: ask the local VLM once for a cu_batch JSON plan, then execute locally."""
    goal_text = str(goal or "").strip()
    if not goal_text:
        return {"ok": False, "error": "goal is required"}
    base_url = os.environ.get("FAST_CU_VLM_URL", "").strip().rstrip("/")
    if not base_url and post_chat_fn is None:
        return {"ok": False, "error": "FAST_CU_VLM_URL is not set"}
    chat_fn = post_chat_fn or local_vlm._post_chat

    active_epoch = rt.epoch.ensure_epoch(epoch)
    if rt.epoch.is_stale(active_epoch):
        return rt.epoch.abort_dict(active_epoch, kind="batch", detail="cu_plan start")
    if (paused := rt.safety.check()) is not None:
        return paused

    t0 = time.monotonic()

    def _timed(result: dict[str, Any]) -> dict[str, Any]:
        return {**result, "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1)}

    content = _plan_request(rt, goal_text, require_window, roi, max_side) if include_image else [_plain_request(goal_text)]
    model = os.environ.get("FAST_CU_VLM_MODEL", "auto")
    payload = chat_payload(model, _PLAN_SYSTEM_PROMPT, content, max(128, min(4096, int(max_tokens))), bool(thinking))
    try:
        data, plan_ms = chat_fn(base_url, payload, timeout_s=timeout_s)
        raw = answer_text(data["choices"][0])
    except Exception as exc:
        return _timed({"ok": False, "error": f"local planner failed: {exc}"})

    if rt.epoch.is_stale(active_epoch):
        return _timed({**rt.epoch.abort_dict(active_epoch, kind="batch", detail="cu_plan post-vlm"), "plan_ms": plan_ms})
    steps = parse_plan_steps(raw)
    if not steps:
        error = "local planner did not return a valid cu_batch JSON step array"
        return _timed({"ok": False, "error": error, "raw": raw[:400], "plan_ms": plan_ms})

    out: dict[str, Any] = {"ok": True, "plan_steps": len(steps), "plan": steps, "plan_ms": plan_ms, "executed": execute}
    if execute:
        guard = {"require_window": require_window} if require_window else {"require_window": False, "unguarded_reason": "cu_plan"}
        batch = {"steps": steps, "profile": profile, "timing": True, "wait_settled": False, "epoch": active_epoch, **guard}
        out["batch"], _ = rt.handle_tool("cu_batch", {**batch, "optimistic": optimistic})
        out["ok"] = bool(out["batch"].get("ok"))
    return _timed(out)
