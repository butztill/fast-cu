"""What the local model may answer in `cu_goal`: short commands, turned into steps."""

from __future__ import annotations

import json
import re
from typing import Any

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


SYSTEM_PROMPT = (
    "You are a fast local desktop control agent. "
    "Look at the screenshot and choose the SINGLE best next action to reach the goal. "
    "Coordinates are x y, NORMALIZED 0..1000 inside the shown image. "
    "Reply with ONLY one short command, no extra text. "
    "Allowed commands:\n"
    "click X Y\n"
    "click X Y right\n"
    'click_text "visible label"\n'
    'type "text"\n'
    'type "text" enter\n'
    "key enter\n"
    "key_hold w 400\n"
    "move_rel 120 0\n"
    "mouse_hold left 40\n"
    "scroll down 3\n"
    "wait\n"
    'done "short reason"\n'
    'stuck "short reason"\n'
    "Programs can take a second or more to react. If the effect of your last action is not visible yet, "
    "or something is still loading, reply wait to look again instead of repeating the action. "
    "If what you need is not on the screen, scroll down. A search field needs enter after the text."
)

_INT = r"(-?\d+)(?:\.\d+)?"
_SEP = r"[\s,]+"
QUOTED = r'"((?:[^"\\]|\\.)*)"'
# The whole line must fit: "click the button" in a sentence is not a command.
_COMMANDS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), keys)
    for pattern, keys in (
        (rf"(click)\s+\(?{_INT}{_SEP}{_INT}\)?(?:\s+(left|right|middle))?(?:\s+\(.*\))?", ("op", "x", "y", "button")),
        (rf"(click_text|type)\s+{QUOTED}(?:\s+(enter))?", ("op", "text", "submit")),
        (r"(key)\s+\"?([^\s\"]+)\"?", ("op", "combo")),
        (rf"(key_hold)\s+\"?([^\s\"]+)\"?(?:\s+{_INT})?", ("op", "combo", "hold_ms")),
        (rf"(move_rel)\s+\(?{_INT}{_SEP}{_INT}\)?", ("op", "dx", "dy")),
        (rf"(mouse_hold)(?:\s+(left|right|middle))?(?:\s+{_INT})?", ("op", "button", "hold_ms")),
        (rf"(scroll)\s+(up|down|left|right)(?:\s+{_INT})?", ("op", "direction", "count")),
        (r"(wait)", ("op",)),
        (r"(done|stuck)(?:\s+(.*))?", ("op", "reason")),
    )
)


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def _parse_command(line: str) -> dict[str, Any] | None:
    """One short command such as `click 500 500` or `type "hello" enter`, also written as a call: `click_text("OK")`."""
    line = line.strip().strip("`").strip()
    if (call := re.fullmatch(r"(\w+)\((.*)\)", line)) is not None:
        line = f"{call.group(1)} {call.group(2)}".strip()
    # Copied from the history, where clicks have names instead of coordinates.
    if (
        named := re.match(rf"click(?:_text)?\s+(?:on\s+)?{QUOTED}\s*(?:beside\s+{QUOTED}|\(([^()]+)\)|in\s.*)?$", line, re.IGNORECASE)
    ) is not None:
        text, beside, in_brackets = named.groups()
        text = re.sub(r"\\(.)", r"\1", text)
        return {"op": "click_text", "text": text, **({"beside": beside or in_brackets} if beside or in_brackets else {})}
    if (
        number := re.fullmatch(r"click(?:_text)?\s+(?:on\s+)?(\d{4,})", line, re.IGNORECASE)
    ) is not None:  # longer than a coordinate: a folder named 2025
        return {"op": "click_text", "text": number.group(1)}
    for pattern, keys in _COMMANDS:
        if (m := pattern.fullmatch(line)) is None:
            continue
        action: dict[str, Any] = {k: v for k, v in zip(keys, m.groups(), strict=True) if v is not None}
        action["op"] = action["op"].lower()
        if "text" in action:
            action["text"] = re.sub(r"\\(.)", lambda e: {"n": "\n", "t": "\t"}.get(e.group(1), e.group(1)), action["text"])
        if "reason" in action:
            action["reason"] = action["reason"].strip('"')
        for key in ("button", "direction"):
            if key in action:
                action[key] = action[key].lower()
        for key in ("x", "y", "dx", "dy", "hold_ms", "count"):
            if key in action:
                action[key] = int(action[key])
        if action["op"] == "type":
            action["submit"] = "submit" in action
        else:
            action.pop("submit", None)
        return action
    return None


def parse_agent_action(raw: str) -> dict[str, Any] | None:
    """The action in a VLM reply: a short command, or a JSON object for models that insist on it."""
    text = _THINK_TAG_RE.sub("", raw or "").strip()
    if not text:
        return None
    for line in text.splitlines():
        if (action := _parse_command(line)) is not None:
            return action
    # Fast path: direct JSON, else prefer the LAST valid JSON object (after any reasoning)
    candidates = [text]
    matches = [m.group(0) for m in _JSON_OBJ_RE.finditer(text)]
    candidates.extend(reversed(matches))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict):
            op = str(obj.get("op", "")).strip().lower()
            if op in _ALLOWED_OPS:
                obj["op"] = op
                return obj
    return None


def parse_review(raw: str) -> tuple[bool, str]:
    """(done, next step) from the model's look back at its own work; (False, "") if the reply is unusable."""
    text = _THINK_TAG_RE.sub("", raw or "")
    try:
        obj = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        return False, ""
    if not isinstance(obj, dict):
        return False, ""
    step = obj.get("next")
    return obj.get("done") is True, " ".join(step.split())[:200] if isinstance(step, str) else ""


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


def map_action_to_step(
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


def signature(action: dict[str, Any]) -> tuple:
    """Equal for two actions that do the same; clicks may lie a few pixels apart."""
    op = action["op"]
    if op == "click":
        return (op, round(_safe_float(action.get("x"), 0.0) / 25.0), round(_safe_float(action.get("y"), 0.0) / 25.0))
    if op in ("key", "key_hold"):
        return (op, str(action.get("combo", "")).lower())
    if op in ("type", "click_text"):
        return (op, str(action.get("text", "")).lower(), str(action.get("beside", "")).lower())
    if op == "mouse_hold":
        return (op, str(action.get("button", "left")).lower())
    if op == "scroll":
        return (op, str(action.get("direction", "down")).lower())
    if op == "move_rel":
        return (op, round(_safe_float(action.get("dx"), 0.0) / 25.0), round(_safe_float(action.get("dy"), 0.0) / 25.0))
    return (op,)


def spelled(action: dict[str, Any]) -> str:
    """The action the way the model writes it, since it copies what it reads."""
    op = action["op"]
    if op == "click":
        return f"click {action.get('x')} {action.get('y')}"
    if action.get("beside"):
        return f'click on "{action.get("text", "")}" beside "{action["beside"]}"'
    if op in ("click_text", "type"):
        return f"{op} {json.dumps(str(action.get('text', '')), ensure_ascii=False)}"
    return f"{op} {action.get('combo')}" if action.get("combo") else op


def described(action: dict[str, Any], label: str = "", beside: str = "") -> str:
    """The action for the history. Without coordinates: small models click them again instead of looking for the next control."""
    if action["op"] != "click":
        return spelled(action)
    return f'click on "{label}"' + (f' beside "{beside}"' if beside else "") if label else "click on a spot without text"
