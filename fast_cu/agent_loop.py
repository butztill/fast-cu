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
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from . import controls, grounding, local_vlm, policy, vision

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

_OPENS_S = 0.3  # how long to see whether a single click opens something
_REACT_S = 1.5  # how long a program may take to show the effect of an action before the action counts as failed
_WAIT_S = 2.0  # one "wait" ends at the first change, or after this
_WAIT_MIN_S = 0.3  # a spinner or blinking cursor must not use up all steps within a second
_MAX_IDLE_WAITS = 3
_CHANGED_PIXELS = 40  # a ticked box is about 100 pixels, a blinking text cursor up to 40
_UNNOTICED = "nothing is left to do, found by checking the screen"
_NOT_TYPED = (
    "The text did not appear anywhere, so no input field has the focus. "
    "Click into the empty box itself with click X Y, not on its label, then type again."
)
_TYPED = "The text is in the field now. Reply key enter to confirm it, or click its button if there is one."
_DONE_QUESTION = (
    "Do not act now. Goal: {goal}\nActions so far:\n{done}\n"
    "Be strictly honest. If the goal is completely reached, reply YES. If any action is still missing, "
    "for example a button that must be pressed, reply NO. Reply ONLY YES or NO:"
)
# Small models say no too often. Measured with bench/goal_judge.py, GUI-Owl-1.5-4B: at most 0.28 for all but one of 117 unfinished states.
_DONE_IF_CLAIMED = 0.2  # enough if the model says itself that it is done
_LIKELY_DONE = 0.3  # enough when nothing works any more, or an action is about to be repeated
_CLEARLY_DONE = 0.8  # enough to stop although the model has not said that it is done
_MUST_FLIP = 0.68  # GUI-Owl-1.5-4B, 86 cases: at least 0.74 where a switch had to change, at most 0.62 where not
_MAX_REVIEWS = 3  # looks back when the model is stuck or goes in circles; a rejected "done" has its own limit
_MAX_READ_AREA = 0.4  # part of the picture that is read after a change; a whole new page takes too long and is seen anyway
_MAX_ZOOM_PIXELS = 300_000
_LINE_PAD = 250
_FIELD_REACH = 40  # how far above or below a click its text cursor can be
_NEW_TEXT = "new on the screen"
_SMALL_CHANGE = 0.02  # part of the picture
_SELECT_CHANGE = 0.08  # selecting a file also fills an info panel or status bar
_FRAME = 6  # thickest line that marks the field with the focus
_MAX_NEW_TEXT = 160
_CIRCLE_STEPS = 8  # how far back the same action on the same picture counts as going in circles

_SYSTEM_PROMPT = (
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
_QUOTED = r'"((?:[^"\\]|\\.)*)"'
# The whole line must fit: "click the button" in a sentence is not a command.
_COMMANDS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), keys)
    for pattern, keys in (
        (rf"(click)\s+\(?{_INT}{_SEP}{_INT}\)?(?:\s+(left|right|middle))?(?:\s+\(.*\))?", ("op", "x", "y", "button")),
        (rf"(click_text|type)\s+{_QUOTED}(?:\s+(enter))?", ("op", "text", "submit")),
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
        named := re.match(rf"click(?:_text)?\s+(?:on\s+)?{_QUOTED}\s*(?:beside\s+{_QUOTED}|\(([^()]+)\)|in\s.*)?$", line, re.IGNORECASE)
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
        except Exception:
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
        boxes = grounding._run_tesseract_cached(image, lang="auto", min_conf=55.0, timeout_s=1.0)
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


def _read_words(crop: np.ndarray, zoom: int = 2) -> list[tuple[str, int, int, int, int, float]]:
    """Words in a part of the picture, enlarged first if it is small: OCR often misreads interface text at its real size."""
    if crop.shape[0] * crop.shape[1] > _MAX_ZOOM_PIXELS:
        zoom = 1
    if zoom > 1:
        crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    boxes = grounding._run_tesseract_cached(crop, lang="auto", min_conf=45.0, timeout_s=1.0)
    # The model copies what it reads, so leave out borders and icons that OCR takes for letters.
    words = ((text.strip(" |[](){}<>_"), x, y, w, h, c) for text, x, y, w, h, c in boxes if re.search(r"\w\w|\d", text))
    return [(text, x // zoom, y // zoom, w // zoom, h // zoom, c) for text, x, y, w, h, c in words]


def _text_change(before: np.ndarray, after: np.ndarray) -> list[str]:
    """What a change did to the text on the screen, such as `new on the screen: Cart: Lamp`. Empty if too much changed to read quickly."""
    rect = vision.changed_rect(before, after)
    h, w = after.shape[:2]
    if rect is None or before.shape != after.shape or rect.w * rect.h > _MAX_READ_AREA * w * h:
        return []
    # Whole lines: a counter that goes from 2 to 3 says nothing without the words beside it.
    part = (slice(rect.y, rect.y + rect.h), slice(max(0, rect.x - _LINE_PAD), rect.x + rect.w + _LINE_PAD))
    try:
        old, new = (grounding.extract_text_lines(_read_words(image[part]), min_conf=0.0) for image in (before, after))
    except Exception:
        return []

    def _key(line: str) -> str:  # a line that only moved is often read a little differently
        return re.sub(r"\W", "", line).casefold()

    result = []
    for what, here, there in ((_NEW_TEXT, new, old), ("gone from the screen", old, new)):
        known = {_key(line) for line in there}
        if text := " / ".join(line for line in here if _key(line) not in known):
            result.append(f"{what}: {text[:_MAX_NEW_TEXT]}")
    return result


def _changed_parts(before: np.ndarray, after: np.ndarray) -> tuple[list[tuple[int, int, int, int]], Callable[..., bool]]:
    """The boxes of all separate changes, and a check whether one of them is just a frame, as around a control with the focus."""
    changed = cv2.inRange(cv2.absdiff(before, after).max(axis=2), 13, 255)
    # Part by part, because one field can lose its frame while another gets one.
    _, _, parts, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)

    def _is_frame(left: int, top: int, w: int, h: int) -> bool:
        inside = changed[top + _FRAME : top + h - _FRAME, left + _FRAME : left + w - _FRAME]
        return w >= 60 and inside.size > 0 and cv2.countNonZero(inside) <= 4 * h  # nothing in it but a text cursor

    return [(int(x), int(y), int(w), int(h)) for x, y, w, h, _area in parts[1:]], _is_frame


def _click_effect(before: np.ndarray, after: np.ndarray, x: int, y: int) -> str:
    """`field` if a click at x, y put the focus into an input field, `missed` if a field only lost it, "" for any other change.

    A field with the focus has a thin frame, a text cursor, or both.
    """
    if not _is_small_change(before, after):
        return ""
    boxes, _is_frame = _changed_parts(before, after)
    # The program may redraw the text around the field a little differently, so other changes do not matter here.
    if any(left <= x < left + w and top <= y < top + h and _is_frame(left, top, w, h) for left, top, w, h in boxes):
        return "field"
    cursors = [box for box in boxes if box[2] <= 4 and box[3] >= 8]
    if not boxes or len(boxes) > 4 or not all(box in cursors or _is_frame(*box) for box in boxes):
        return ""
    return "field" if any(abs(top + h / 2 - y) <= _FIELD_REACH for _, top, _, h in cursors) else "missed"


def _texts_near(image: np.ndarray, x: int, y: int, reach: int) -> list[tuple[str, int, int]]:
    """Phrases in the lines around a point, each with its left and right end relative to the point."""
    h, w = image.shape[:2]
    x0, y0 = max(0, x - 300), max(0, y - reach)
    crop = image[y0 : min(h, y + reach), x0 : min(w, x + 300)]
    try:
        boxes = _read_words(crop)
        # Enlarged, the text on buttons with a border is often missed.
        seen = [b[1:5] for b in boxes]
        boxes += [b for b in _read_words(crop, zoom=1) if not any(grounding._overlaps(b[1:5], s) for s in seen)]
    except Exception:
        return []
    phrases: list[list[tuple]] = []
    for b in sorted((b for b in boxes if re.search(r"\w\w|\d", b[0])), key=lambda b: b[1]):
        for words in phrases:
            _, px, py, pw, ph, _ = words[-1]
            if abs(py + ph / 2 - b[2] - b[4] / 2) <= 0.6 * max(ph, b[4]) and b[1] - (px + pw) <= max(ph, b[4]):
                words.append(b)
                break
        else:
            phrases.append([b])
    return [(" ".join(b[0] for b in words)[:40], words[0][1] + x0 - x, words[-1][1] + words[-1][3] + x0 - x) for words in phrases]


def _way_out(image: np.ndarray, x: int, y: int, goal: str) -> str:
    """What to try after a click at x, y that did nothing."""
    general = (
        'If the control has a visible label, use click_text "label". '
        "If a banner or dialog is in front, close it first. If the control is not on the screen, scroll down."
    )
    if os.environ.get("FAST_CU_GOAL_OCR", "").strip() == "0":
        return general
    here = _texts_near(image, x, y, 60)
    hit = " ".join(text for text, left, right in here if left <= 0 <= right).casefold()
    hints = [text for text, left, right in sorted(here, key=lambda t: max(t[1], -t[2])) if not left <= 0 <= right][:1]
    # Words of the goal that can be read elsewhere are the best guess of all, so they come first.
    wanted = {w.casefold() for w in re.findall(r"\w+", goal) if len(w) >= 4 or w.isdigit()}
    try:
        words = [
            b[0].strip(" |[](){}<>_.,:;!?\"'") for b in grounding._run_tesseract_cached(image, lang="auto", min_conf=50.0, timeout_s=1.5)
        ]
    except Exception:
        return general
    named = list(dict.fromkeys(w for w in words if w.casefold() in wanted and w.casefold() not in hit))[:4]
    if hints := list(dict.fromkeys([*named, *hints])):
        return f"Other text that may be meant: {', '.join(json.dumps(h, ensure_ascii=False) for h in hints)}. {general}"
    return general


def _find_in_row(image: np.ndarray, text: str, beside: str) -> tuple[int, int] | None:
    """The place of a text in the row that also shows `beside`: the Add button of one of several articles."""
    rows, buttons = (grounding.find_text_in_image(image, t) or grounding.find_text_in_image(image, t, full=True) for t in (beside, text))
    places = [(abs(m.center[1] - row.center[1]), m) for row in rows[:1] for m in buttons]
    distance, match = min(places, key=lambda p: p[0], default=(0, None))
    return match.center if match is not None and distance <= max(12, match.h) else None


def _is_same_button(before: np.ndarray, now: np.ndarray, button: str) -> bool:
    """True unless one more button with this name has appeared since, as in the dialog that asks whether to delete."""
    try:
        return len(grounding.find_text_in_image(now, button)) <= len(grounding.find_text_in_image(before, button))
    except Exception:
        return True


def _is_small_change(before: np.ndarray, after: np.ndarray, limit: float = _SMALL_CHANGE) -> bool:
    """True if hardly more than an entry changed, as when it is selected. A page that opened changes much more."""
    return before.shape == after.shape and vision.count_changed_pixels(before, after, 12) <= limit * before.shape[0] * before.shape[1]


def _is_another_row(before: np.ndarray, button: str, beside: str, goal: str, by_text: bool) -> bool:
    """True if a button belongs to something that the goal does not name and that was on the screen before, such as the next file in a list.

    A click by text does not say which row it means, so there it is enough that there were several such buttons.
    """
    if by_text:
        try:
            return len(grounding.find_text_in_image(before, button)) > 1
        except Exception:
            return True
    names = {w.casefold() for w in re.findall(r"\w{3,}", beside)}
    if not names or names & {w.casefold() for w in re.findall(r"\w{3,}", goal)}:
        return False
    try:
        words = {
            w.casefold()
            for b in grounding._run_tesseract_cached(before, lang="auto", min_conf=35.0, timeout_s=1.5)
            for w in re.findall(r"\w{3,}", b[0])
        }
    except Exception:
        return True
    return bool(names & words)


def _other_target(image: np.ndarray, button: str, beside: str, goal: str, by_text: bool) -> tuple[str, bool]:
    """What the goal names, if one of several equal buttons stands in the row of something else, and whether that name is visible.

    Only quoted names and file names count: other words of a goal may well be missing from the right row. ("", False) if the row is fine.
    """
    names = [
        n for n in [*re.findall(_QUOTED, goal), *re.findall(r"\b[\w-]+\.[A-Za-z]\w{1,4}\b", goal)] if n.casefold() != button.casefold()
    ]
    row = set(re.findall(r"\w+", beside.casefold()))

    def _is_in_row(name: str) -> bool:  # "Invoice 301" is not "Invoice 316", but OCR may misread a part of a name
        words = re.findall(r"\w+", name.casefold())
        return {w for w in words if w.isdigit()} <= row and (
            all(w.isdigit() for w in words) or any(w in row for w in words if not w.isdigit())
        )

    if not names or any(_is_in_row(n) for n in names):
        return "", False
    try:
        if len(grounding.find_text_in_image(image, button)) < 2:
            return "", False
        visible = any(grounding.find_text_in_image(image, n) for n in names)
    except Exception:
        return "", False
    # Without words beside the button, the name may stand above it.
    return ("", False) if visible and not beside and not by_text else (names[0], visible)


def _only_moved_focus(before: np.ndarray, after: np.ndarray) -> bool:
    """True if nothing but a frame changed: typing without a text cursor often just marks the button that was clicked last."""
    if before.shape != after.shape:
        return False
    boxes, is_frame = _changed_parts(before, after)
    return 0 < len(boxes) <= 4 and all(is_frame(*box) for box in boxes)


def _label_at(image: np.ndarray, x: int, y: int) -> tuple[str, str]:
    """The words at a point, and those to the left of them, which tell rows with equal buttons apart. "" where there are none."""
    texts = _texts_near(image, x, y, 24)
    label = next((text for text, left, right in texts if left - 24 <= 0 <= right + 24), "")
    beside = max((t for t in texts if t[2] < -24 and t[0] != label), key=lambda t: t[2], default=("", 0, 0))[0]
    return label, beside if label else ""


def _differs(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape != b.shape or vision.count_changed_pixels(a, b, 12) > _CHANGED_PIXELS


def _wait_for_change(
    rt: Any,
    seen: np.ndarray,
    seen_seq: int,
    roi: list[int] | None,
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
            if _differs(seen, now_img):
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
    roi: list[int] | None = None,
    max_steps: int = 12,
    max_side: int = 1288,
    thinking: bool | None = None,
    verify_done: bool = True,
    settle_timeout_ms: int = 250,
    timeout_s: float = 20.0,
    epoch: int | None = None,
    post_chat_fn: Callable[..., tuple[dict, float]] | None = None,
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
    last_sig: tuple | None = None
    repeat_count = 0
    previous_sig: tuple | None = None
    scroll_is_useless = False  # the last scroll moved nothing
    typed = False  # the last action was typing, and its effect has not been looked at
    misses = 0  # clicks in a row that did nothing
    achieved: list[str] = []  # names of all actions that had an effect
    repeat_held: set[tuple] = set()  # actions that were already held back once because they had worked before
    wrong_row: set[str] = set()  # risky clicks held back because the goal names something else
    risky_done: list[tuple[str, np.ndarray]] = []  # delete, send and similar buttons that had an effect, with the picture before
    same_in_a_row = 0  # also counts actions that had an effect
    done_rejects = 0
    idle_waits = 0
    extra_warning = ""
    advice = ""  # next step from the last look back, until an action changes the screen
    reviews = 0
    done_before: list[tuple[tuple, np.ndarray]] = []  # recent actions that changed the screen, with the picture before
    checked: tuple[np.ndarray, bool] | None = None  # last picture checked against the goal, and the answer
    unnoticed: tuple[np.ndarray, float] | None = None  # the same for _done_unnoticed, with how sure the model is
    seen_controls: tuple[np.ndarray, list[controls.Control], bool] | None = (
        None  # last picture, its real controls, and whether to ask once more
    )
    pressed_control: controls.Control | None = None  # the control that the last action clicked, until its effect has been looked at
    ocr_mode = os.environ.get("FAST_CU_GOAL_OCR", "").strip()
    need_words = False  # a click_text missed: show the model which words are readable
    previous: np.ndarray | None = None  # picture of the last decision
    last_effect = ""  # text that the last change brought or took away
    field_at: tuple[int, int] | None = None  # last click that put the focus into an input field
    clicked_at: tuple[int, int] | None = None  # place of the last click, until its effect has been looked at
    acted_place: tuple[int, int] | None = None  # the same place, for as long as this is the last action
    acted_at: float | None = None
    acted_name = ""
    opened: set[str] = set()  # files and folders that enter or f2 was pressed on
    opening: tuple[str, str] | None = None  # what the last click may have opened if that is the whole goal, and the window title before
    awaited = controls.awaited_text(goal_text)
    keys_pressed = ""  # signs of the calculator keys clicked so far
    pressed_sign = ""  # name of the last key clicked, if it is such a key
    clicked_title = ""  # window title before the last click on an entry
    just_typed = ""  # text of the last action, if it typed without enter
    react_until = 0.0  # until then the last action may still show its effect
    unanswered: np.ndarray | None = None  # picture before the last action, while that action shows no effect

    def _stopped() -> bool:
        if epoch_ctrl is not None and epoch_ctrl.is_stale(active_epoch):
            return True
        return rt.safety.check() is not None or bool(getattr(rt, "user_wants_stop", lambda: False)())

    def _name(act: dict[str, Any]) -> str:
        """The action the way the model writes it, since it copies what it reads."""
        if act["op"] == "click":
            return f"click {act.get('x')} {act.get('y')}"
        if act.get("beside"):
            return f'click on "{act.get("text", "")}" beside "{act["beside"]}"'
        if act["op"] in ("click_text", "type"):
            return f"{act['op']} {json.dumps(str(act.get('text', '')), ensure_ascii=False)}"
        return f"{act['op']} {act.get('combo')}" if act.get("combo") else act["op"]

    def _controls(picture: np.ndarray) -> list[controls.Control]:
        """The real controls on this picture, read once per picture. [] if the program does not tell them."""
        nonlocal seen_controls
        # An empty answer is asked for once more: programs may still be preparing the list.
        if seen_controls is None or not seen_controls[1] and seen_controls[2] or _differs(seen_controls[0], picture):
            again = seen_controls is None or _differs(seen_controls[0], picture)
            try:
                found = list(rt.visible_controls())
            except Exception:
                found = []
            seen_controls = (picture, found, again)
        return seen_controls[1]

    def _shown_now(control: controls.Control) -> controls.Control | None:
        """The same control as the program shows it at this moment, None if it is gone."""
        try:
            return controls.same(list(rt.visible_controls()), control)
        except Exception:
            return None

    def _title() -> str:
        try:
            return str(rt._active_window().get("caption") or "")
        except Exception:
            return ""

    def _is_renamed(old: str, new: str) -> bool:
        """True as soon as the program lists the new name and no longer the old one."""
        until = time.monotonic() + _REACT_S
        while not _stopped() and time.monotonic() < until:
            try:
                names = {c.name.casefold() for c in rt.visible_controls() if c.is_entry}
            except Exception:
                return False
            if new.casefold() in names and old.casefold() not in names:
                return True
            time.sleep(0.05)
        return False

    def _title_names_it(entry: str, before: str) -> bool:
        """True if the window title has started to name this file or folder. Titles change a moment after the picture."""
        until = time.monotonic() + _OPENS_S
        while not _stopped():
            if (now := _title()) != before and re.search(rf"(?<!\w){re.escape(entry)}(?!\w)", now, re.IGNORECASE):
                return True
            if time.monotonic() > until:
                break
            time.sleep(0.02)
        return False

    def _shows_awaited(picture: np.ndarray) -> bool:
        """True if the awaited text is on the screen: read where something changed, told by the program, or read anywhere."""

        def _found(text: str) -> bool:
            return grounding.contains_text(awaited.casefold(), text.casefold()) and grounding.numbers_present(awaited, text)

        if previous is not None and any(_found(c) for c in _text_change(previous, picture) if c.startswith(_NEW_TEXT)):
            return True
        try:
            _controls(picture)  # reads the elements of the program
            if any(_found(t) for n in rt.atspi.last_nodes if n.role in ("text", "label", "panel") for t in (n.name, n.text)):
                return True
            return any(_found(t) for t, *_ in _read_words(picture))
        except Exception:
            return False

    def _what(act: dict[str, Any], label: str = "", beside: str = "") -> str:
        """The action for the history. Without coordinates: small models click them again instead of looking for the next control."""
        if act["op"] != "click":
            return _name(act)
        return f'click on "{label}"' + (f' beside "{beside}"' if beside else "") if label else "click on a spot without text"

    def _ask(text: str, jpeg_b64: str, max_tokens: int, limit_s: float, think: bool = False, **extra: Any) -> tuple[str, float, dict]:
        """One question about a picture. All start alike, so a server with a prompt cache reads each picture only once."""
        payload: dict[str, Any] = {
            **extra,
            "model": model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": think},
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpeg_b64}"}},
                        {"type": "text", "text": text},
                    ],
                },
            ],
        }
        if os.environ.get("FAST_CU_VLM_BACKEND", "").strip().lower() == "llama":
            payload["cache_prompt"] = True
        if not think:
            payload["reasoning_effort"] = "none"
        data, ms = chat_fn(base_url, payload, timeout_s=limit_s)
        choice = data["choices"][0]
        msg = choice["message"]
        return str(msg.get("content") or msg.get("reasoning_content") or "").strip(), ms, choice

    def _p_yes(question: str, jpeg_b64: str) -> float:
        """How sure the model is of a yes: 0 to 1, or just 0 and 1 if the server tells no probabilities. Anything unclear is 0."""
        try:
            answer, _ms, choice = _ask(question, jpeg_b64, 8, min(timeout_s, 10.0), logprobs=True, top_logprobs=20)
        except Exception:
            return 0.0
        if (p := local_vlm._extract_p_yes(choice, 1.0)) is not None:
            return p
        answer = answer.lower()
        return float(re.search(r"\b(yes|ja|true)\b", answer) is not None and re.search(r"\b(no|nein|false)\b", answer) is None)

    def _done_unnoticed(picture: np.ndarray, jpeg_b64: str, enough: float = _LIKELY_DONE) -> bool:
        """Small models often go on after the goal is reached. The model is asked once per picture, and `enough` is how sure it must be.

        Nobody claimed to be done here, so the question names what is easily forgotten, and the actions help to answer it.
        """
        nonlocal unnoticed
        if not verify_done or not done_before or _stopped():
            return False
        if unnoticed is None or _differs(unnoticed[0], picture):
            done_so_far = "\n".join(f"- {h}" for h in history[-8:])
            if switches := controls.states(_controls(picture)):
                done_so_far += f"\nSwitches now: {switches}"
            question = _DONE_QUESTION.format(goal=goal_text, done=done_so_far)
            unnoticed = (picture, _p_yes(question, jpeg_b64))
        return unnoticed[1] >= enough

    def _must_flip(control: controls.Control, jpeg_b64: str) -> bool:
        """Whether the goal needs a switch changed. The model often clicks a switch that is right already, but knows it when asked."""
        name = control.name.replace('"', "'")
        state, other = ("on", "off") if control.on else ("off", "on")
        question = f'Goal: {goal_text}\nThe switch "{name}" is {state} now. To reach the goal, does it have to be turned {other}? Reply ONLY YES or NO:'
        return _p_yes(question, jpeg_b64) >= _MUST_FLIP

    def _goal_reached(picture: np.ndarray, jpeg_b64: str) -> bool:
        """Strict yes/no question about the goal; anything unclear is a no. Asked once per picture."""
        nonlocal checked
        if checked is None or _differs(checked[0], picture):
            question = (
                "Do not act now. Be strictly honest and judge ONLY from pixels visible in this screenshot. "
                f"Is this goal genuinely and visibly completed? Goal: {goal_text}\n"
                "Reply ONLY YES or NO:"
            )
            checked = (picture, _p_yes(question, jpeg_b64) >= 0.5)
        return checked[1]

    def _finished(step: int, reason: str, ms: float) -> dict[str, Any]:
        trace.append({"step": step, "op": "done", "reason": reason, "vlm_ms": ms, "verified": verify_done})
        return {
            "ok": True,
            "status": "done",
            "verified": verify_done,
            "reason": reason,
            "steps_run": step + 1,
            "trace": trace,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    def _look_back(step: int, why: str, jpeg_b64: str, tried: str = "") -> str:
        """Let the model check its work so far and name the next step, "" if it knows none. It acts without thinking first, so this is where mistakes are caught."""
        done_so_far = "\n".join(f"- {h}" for h in history[-8:]) or "(none yet)"
        try:
            raw_review, ms, _ = _ask(
                f"Goal: {goal_text}\nActions so far:\n{done_so_far}\nProblem: {why}\n"
                "Do not act now. Check the screenshot against the goal and find out what is still missing. "
                "Common causes: the goal is already reached, a dialog or banner in front must be closed first, "
                "a box must be ticked or a field filled first, or the click missed the control. "
                'Reply with ONLY this JSON object: {"seen":"what the screen shows now","done":false,"next":"the one next step, different from what failed, naming the exact control"}',
                jpeg_b64,
                512 if use_thinking else 160,
                timeout_s,
                use_thinking,
            )
        except Exception as exc:
            trace.append({"step": step, "op": "review", "why": why, "error": str(exc)})
            return ""
        claims_done, next_step = parse_review(raw_review)
        trace.append({"step": step, "op": "review", "why": why, "done": claims_done, "next": next_step, "vlm_ms": ms})
        if claims_done:
            return "the goal looks completed, reply done"
        # Neither giving up nor the action that has just failed is a new idea.
        if re.match(r"(wait|stuck)\b", next_step, re.IGNORECASE) or (tried and next_step.startswith(tried)):
            return "" if scroll_is_useless else "scroll down 5, because the control may be further down"
        # Coordinates found while thinking about a mistake are often those of the mistake.
        return re.sub(r"^click \d+ \d+\W*", "click ", next_step).strip() if re.match(r"click \d+ \d+.*[^\W\d]", next_step) else next_step

    def _action_sig(act: dict[str, Any]) -> tuple:
        op_n = act["op"]
        if op_n == "click":
            return (op_n, round(_safe_float(act.get("x"), 0.0) / 25.0), round(_safe_float(act.get("y"), 0.0) / 25.0))
        if op_n in ("key", "key_hold"):
            return (op_n, str(act.get("combo", "")).lower())
        if op_n in ("type", "click_text"):
            return (op_n, str(act.get("text", "")).lower(), str(act.get("beside", "")).lower())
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

            effect = ""
            if clicked_at is not None and previous is not None:
                effect = _click_effect(previous, work, *clicked_at)
            changed_since_check = previous is not None and not effect and _differs(previous, work)
            if awaited and previous is None and _shows_awaited(work):
                awaited = ""  # it was there before, so it proves nothing
            if awaited and changed_since_check and not keys_pressed.endswith(awaited) and _shows_awaited(work):
                return _finished(i, f'"{awaited}" is shown now', 0.0)
            if opening is not None and changed_since_check:
                (name, title), opening = opening, None
                if _title_names_it(name, title):
                    return _finished(i, f'"{name}" is open: the window title names it', 0.0)
            renaming = controls.new_name(goal_text, pressed_control.name) if pressed_control is not None else ""
            if (
                pressed_control is not None
                and pressed_control.is_entry
                and previous is not None
                and (renaming or controls.asks_to_open(goal_text, pressed_control.name))
            ):
                # The desktop opens files with a double click, so this click just selected it. Small models then keep clicking.
                now = _shown_now(pressed_control)  # read again, because an entry can be selected without a visible change
                if (
                    now is not None
                    and now.name not in opened
                    and (now.selected or changed_since_check and _is_small_change(previous, work, _SELECT_CHANGE))
                ):
                    opened.add(now.name)
                    seen_seq = int(getattr(fr, "seq", -1))
                    if not renaming and _title_names_it(now.name, clicked_title):
                        if controls.only_opens(goal_text, now.name):
                            return _finished(i, f'"{now.name}" is open: the window title names it', 0.0)
                        continue  # a single click opens it
                    later, _, _ = local_vlm._crop_roi(rt.capture.get_latest().image, eff_roi)
                    if not renaming and (_shown_now(now) is None or not _is_small_change(previous, later, _SELECT_CHANGE)) or _stopped():
                        continue  # the same, in a program that keeps its list or its title
                    key = "f2" if renaming else "enter"
                    title = _title()
                    res = rt.execute_step({"op": "key", "combo": key})
                    acted_at, acted_name, acted_place, clicked_at = time.monotonic(), f'key {key} on "{now.name}"', None, None
                    react_until = acted_at + (_REACT_S if res.get("ok") else 0.0)
                    changed = _wait_for_change(rt, work, seen_seq, eff_roi, max(0.05, float(settle_timeout_ms) / 1000.0), _stopped)
                    history.append(
                        f"{acted_name} "
                        + (
                            ("lets you type the new name" if renaming else "opens it")
                            if res.get("ok")
                            else f"FAILED: {str(res.get('error') or 'refused')[:120]}"
                        )
                    )
                    trace.append(
                        {"step": i, "action": {"op": "key", "combo": key}, "entry": now.name, "ok": bool(res.get("ok")), "changed": changed}
                    )
                    previous, pressed_control, last_sig, repeat_count = work, None, None, 0
                    unanswered = None if changed else work
                    if renaming and res.get("ok"):
                        stem, dot, ending = renaming.rpartition(".")
                        if changed and stem and now.name.casefold().endswith(dot + ending.casefold()):
                            # Only the part before the ending is marked, so typing the whole name would double the ending.
                            res = rt.execute_step({"op": "type", "text": stem, "submit": True})
                            acted_at, acted_name = time.monotonic(), f'type "{stem}" enter'
                            trace.append(
                                {
                                    "step": i,
                                    "action": {"op": "type", "text": stem, "submit": True},
                                    "entry": now.name,
                                    "ok": bool(res.get("ok")),
                                }
                            )
                            history.append(f"{acted_name} {'gives the file its new name' if res.get('ok') else 'FAILED'}")
                            if res.get("ok") and _is_renamed(now.name, renaming):
                                return _finished(i, f'"{now.name}" is called "{renaming}" now', 0.0)
                        else:
                            extra_warning = f'The name of "{now.name}" can be changed now. Type the new name, then key enter.'
                    elif res.get("ok") and controls.only_opens(goal_text, now.name):
                        opening = now.name, title
                    continue
            if ocr_mode != "0" and changed_since_check:
                changes = _text_change(previous, work)
                history.extend(changes)
                last_effect = ", ".join(changes)
            if changed_since_check:
                if typed and _only_moved_focus(previous, work):
                    history.append(f"{acted_name} did not reach an input field")
                    just_typed = ""
                    extra_warning = _NOT_TYPED
                    done_before = done_before[:-1] if done_before and done_before[-1][0] == previous_sig else done_before
                typed = False
            if pressed_control is not None and pressed_control.on is not None and changed_since_check:
                now = controls.same(_controls(work), pressed_control)
                if now is not None and now.on != pressed_control.on:
                    last_effect = f'"{now.name}" is now {"on" if now.on else "off"}'
                    history.append(last_effect)
            if (
                pressed_control is not None
                and pressed_control.is_entry
                and changed_since_check
                and _is_small_change(previous, work)
                and controls.same(_controls(work), pressed_control)
            ):
                extra_warning = extra_warning or f'"{pressed_control.name}" is only selected now. key enter opens it, key f2 renames it.'
            pressed_control = None
            if effect == "field":
                history.append(f"{acted_name} put the focus into an input field")
                advice = "the input field has the focus now, so type the text that belongs into it"
                field_at = clicked_at
                unanswered = None
                last_sig = None
                repeat_count = 0
            elif effect == "missed":
                history.append(f"{acted_name} missed: an input field lost its focus, and nothing else happened")
                extra_warning = f"{acted_name} hit nothing. {_way_out(previous, *clicked_at, goal_text)}"
                done_before = done_before[:-1] if done_before and done_before[-1][0] == previous_sig else done_before
            clicked_at = None
            previous = work

            since_s = time.monotonic() - acted_at if acted_at is not None else 0.0
            if unanswered is not None:
                if _differs(unanswered, work):
                    history.append(f"screen changed within {since_s:.1f} s after {acted_name}")
                    if last_sig is not None:
                        done_before = [*done_before, (last_sig, unanswered)][-_CIRCLE_STEPS:]
                    advice = ""
                    unanswered = None
                    last_sig = None
                    repeat_count = 0
                elif not extra_warning and time.monotonic() < react_until:
                    extra_warning = (
                        f"No visible effect of {acted_name} yet, only {since_s:.1f} s later. The program may still be reacting: "
                        "reply wait to look again. Do not repeat the action yet."
                    )
                elif time.monotonic() >= react_until and _done_unnoticed(work, enc["data_base64"]):
                    return _finished(i, _UNNOTICED, 0.0)
                elif (
                    not extra_warning
                    and field_at
                    and acted_place
                    and np.hypot(field_at[0] - acted_place[0], field_at[1] - acted_place[1]) < _FIELD_REACH
                ):
                    extra_warning = (
                        _TYPED if any(h.startswith("type ") for h in history) else "This input field already has the focus: type into it."
                    )
                elif not extra_warning and history and "FAILED" in history[-1]:
                    extra_warning = f"{history[-1]}. Do NOT repeat it — choose a different command, for example click with coordinates."
                elif not extra_warning and acted_name.startswith("type "):
                    extra_warning = _NOT_TYPED
                elif not extra_warning:
                    extra_warning = f"{acted_name} caused NO visible change within {since_s:.1f} s. Do NOT repeat it. " + (
                        _way_out(work, *acted_place, goal_text) if acted_place else "Try a click, a key or click_text, or reply stuck."
                    )

            if same_in_a_row >= 3 and not extra_warning:
                extra_warning = f"{acted_name} was done {same_in_a_row} times in a row. Do it again only if the goal needs it that often."
            # The next action would undo what is done, so look first. The picture is then already read for the decision.
            if changed_since_check and _done_unnoticed(work, enc["data_base64"], _CLEARLY_DONE):
                return _finished(i, _UNNOTICED, 0.0)

            hist_txt = "\n".join(f"- {h}" for h in history[-8:]) if history else "(none yet)"
            labels_txt = _ocr_labels_hint(work) if ocr_mode == "1" or (need_words and ocr_mode != "0") else ""
            need_words = False
            label_block = f"\nVisible OCR labels: {labels_txt}" if labels_txt else ""
            warn_block = f"\nIMPORTANT: {extra_warning}\n" if extra_warning else "\n"
            advice_block = f"Next step found by checking the screen: {advice}\n" if advice else ""
            clicked = list(dict.fromkeys(a for a in achieved if a.startswith("click")))[-5:]
            if clicked and not warn_block.strip():
                # The first ending keeps the model from doing more than was asked. In lists it makes it forget the other rows.
                rest = (
                    "Is everything the goal asks for done? Then reply done. Otherwise do only the part that is still missing, not these again."
                    if '" beside "' not in clicked[-1]
                    else "Do the part of the goal that is still missing."
                )
                warn_block = f"\nAlready done: {'; '.join(clicked)}. {rest}\n"
            switches = controls.states(_controls(work))
            switch_block = f"\nSwitches now: {switches}" if switches else ""
            user_prompt = f"Goal: {goal_text}\nStep {i + 1}/{max_n}.{label_block}\nRecent actions:\n{hist_txt}{switch_block}{warn_block}{advice_block}Next command:"
            try:
                raw, vlm_ms, _ = _ask(user_prompt, enc["data_base64"], 512 if use_thinking else 64, timeout_s, use_thinking)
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
            if (
                action is None
                and (bare := re.match(r"click\s+(.+)", raw.strip(), re.IGNORECASE))
                and controls.named(_controls(work), bare.group(1).strip())
            ):
                action = {"op": "click_text", "text": bare.group(1).strip()}  # a real control, only without quotes
            if action is None:
                trace.append({"step": i, "vlm_ms": vlm_ms, "raw": raw[:120], "error": "invalid command"})
                history.append(f"invalid reply: {raw[:60]}")
                extra_warning = "Your last reply was not a command. Reply with one command from the list and nothing else."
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
                    verified = _goal_reached(work, enc["data_base64"]) or _done_unnoticed(work, enc["data_base64"], _DONE_IF_CLAIMED)
                if not verified:
                    done_rejects += 1
                    trace.append({"step": i, "op": "done_rejected", "reason": action.get("reason", ""), "vlm_ms": vlm_ms})
                    history.append("REJECTED done: independent visual check says goal is NOT completed yet!")
                    extra_warning = "Your last 'done' was REJECTED by visual verification. The goal is NOT achieved yet — inspect the screenshot honestly and take a real different action or return 'stuck'."
                    advice = _look_back(i, "you said done, but a check of the screen says the goal is not completed", enc["data_base64"])
                    continue
                return _finished(i, str(action.get("reason", "")), vlm_ms)
            if op == "stuck" and _done_unnoticed(work, enc["data_base64"]):
                return _finished(i, _UNNOTICED, vlm_ms)
            if op == "stuck" and reviews < _MAX_REVIEWS:
                reviews += 1
                advice = _look_back(i, f"you gave up: {action.get('reason', '')}", enc["data_base64"])
                if advice or _stopped():
                    history.append("gave up, then checked the screen again")
                    continue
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
                if idle_waits:
                    misses += acted_place is not None and unanswered is not None
                    if misses >= 2 and not scroll_is_useless and not advice:
                        advice = "scroll down 5, because the control may be further down"
                    if _done_unnoticed(work, enc["data_base64"]):
                        return _finished(i, _UNNOTICED, vlm_ms)
                    extra_warning = (
                        "You waited and nothing changed, so nothing is loading. Do not wait again: do the next step of the goal."
                    )
                    if any(h.startswith("type ") for h in history[-3:]):
                        extra_warning += f" {_TYPED}"
                if idle_waits >= _MAX_IDLE_WAITS and reviews < _MAX_REVIEWS:
                    reviews += 1
                    advice = _look_back(i, "you keep waiting, but nothing changes any more", enc["data_base64"])
                    if advice or _stopped():
                        history.append("waited, and nothing changed any more")
                        idle_waits -= 1  # one more wait without a change ends it
                        continue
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
            if op == "type" and action.get("submit") and just_typed and action.get("text") == just_typed:
                action, op = {"op": "key", "combo": "enter", "instead_of": "typing the same text again"}, "key"

            sig = _action_sig(action)
            if unanswered is not None and sig == last_sig:
                # The same action again before the program had time to react would often undo the first one
                # (a second press of the launcher key closes the launcher), so give it that time first.
                left = react_until - time.monotonic()
                if left > 0 and (_wait_for_change(rt, work, seen_seq, eff_roi, left, _stopped) or _stopped()):
                    trace.append({"step": i, "action": action, "held_back": True, "vlm_ms": vlm_ms})
                    continue

            step_dict = _map_action_to_step(action, ox, oy, ww, wh)
            label = beside = ""
            control = None
            hit = None
            if op == "click":
                shown, x, y = _controls(work), step_dict["x"], step_dict["y"]
                if (control := controls.at(shown, x, y) or controls.field_beside(shown, x, y)) is not None:
                    hit, control = control, controls.meant(shown, control, goal_text)
                    if hit != control and pressed_sign and pressed_sign == control.name:
                        # The model aims at this place again, but the sign it means is pressed already.
                        pressed_sign = ""
                        trace.append({"step": i, "action": action, "held_back": True, "vlm_ms": vlm_ms})
                        extra_warning = f'"{control.name}" is pressed already. Click the next key of the goal, or reply done.'
                        continue
                    if not controls.contains(control, x, y):
                        step_dict["x"], step_dict["y"] = control.center  # just missed
                if ocr_mode != "0":
                    label, beside = _label_at(work, step_dict["x"] - ox, step_dict["y"] - oy)
                if control is not None and control.name:
                    label = control.name
            if op == "click_text" and action.get("beside"):
                beside = str(action["beside"])
                spot = _find_in_row(work, str(action.get("text", "")), beside)
                step_dict = {"op": "click", "x": ox + spot[0], "y": oy + spot[1], "button": "left", "count": 1} if spot else {}
            elif op == "click_text" and (shown := _controls(work)):
                text = str(action.get("text", ""))
                control, word = controls.named(shown, text), None
                if (control is None or not control.is_one_line) and (found := grounding.find_text_in_image(work, text)):
                    word = found[0].center[0] + ox, found[0].center[1] + oy
                    control = controls.at(shown, *word) or controls.field_beside(shown, *word)
                if control is not None:
                    # In an open list the word is the target, not the middle of the list.
                    x, y = word if word and controls.contains(control, *word) else control.center
                    step_dict = {"op": "click", "x": x, "y": y, "button": "left", "count": 1}
            what = _what(action, label, beside)

            here = [k for k, (old_sig, before) in enumerate(done_before) if sig == old_sig and not _differs(before, work)]
            if here and reviews < _MAX_REVIEWS:
                reviews += 1
                advice = _look_back(
                    i,
                    f"you are going in circles: {what} was already done on exactly this screen and led back here",
                    enc["data_base64"],
                    _name(action),
                )
                extra_warning = f"{what} on this screen led back here before. Choose another control that is visible now."
                done_before = [d for k, d in enumerate(done_before) if k not in here]  # if the model still wants it, let it
                history.append(f"{what} not repeated: it led back to this screen before")
                continue

            button = label or str(action.get("text", ""))
            risky = op in ("click", "click_text") and policy.is_risky(button)
            # A name is better than the place, which shifts by a few pixels from one time to the next.
            key = (what,) if button and beside else sig
            worked = any(sig == old_sig for old_sig, _before in done_before) or achieved.count(what) > 0 and len(key) == 1
            # It worked before. Once more may undo it or hit what has moved into its place, such as the next file.
            if worked and _done_unnoticed(work, enc["data_base64"]):
                return _finished(i, _UNNOTICED, vlm_ms)
            next_row = risky and any(
                old == button.casefold() and _is_another_row(before, button, beside, goal_text, op == "click_text" and not beside)
                for old, before in risky_done
            )
            # The page may have moved the button, so without a row its name counts, not its place.
            sent_before = (
                risky
                and not beside
                and any(old == button.casefold() and _is_same_button(before, work, button) for old, before in risky_done)
            )
            if sent_before:
                key = (button.casefold(),)
            pressed = [before for old, before in risky_done if old == button.casefold()]
            by_name_only = op == "click_text" and not beside
            # After the first press, one more such button is the one in the dialog that asks whether to go on.
            if risky and (not pressed or not by_name_only and _is_same_button(pressed[-1], work, button)):
                target, visible = _other_target(work, button, beside, goal_text, by_name_only)
                if target and (what not in wrong_row or not visible or by_name_only):
                    if what in wrong_row:
                        trace.append({"step": i, "op": "stuck", "reason": "wrong row", "vlm_ms": vlm_ms})
                        return {
                            "ok": False,
                            "status": "stuck",
                            "reason": f'{what} was not done, because the goal names "{target}" and this button may belong to something else.',
                            "steps_run": i + 1,
                            "trace": trace,
                            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                        }
                    wrong_row.add(what)
                    trace.append({"step": i, "action": action, "held_back": True, "vlm_ms": vlm_ms})
                    extra_warning = f'{what} was not done: the goal names "{target}". ' + (
                        f'Use click_text "{button}" beside "{target}".' if visible else "It is not visible here, so reply scroll down 5."
                    )
                    continue
            # One lamp was asked for unless the goal gives a number.
            needed = (
                control is not None and control.flips and bool(control.name) and verify_done and _must_flip(control, enc["data_base64"])
            )
            if needed:
                worked = False  # it got into the wrong state, so this click is no repeat
            elif control is not None and control.flips and control.name and verify_done:
                state, other = ("on", "off") if control.on else ("off", "on")
                if _goal_reached(work, enc["data_base64"]):
                    return _finished(i, _UNNOTICED, vlm_ms)
                if (held := (control.role, control.name, control.on)) in repeat_held:
                    trace.append({"step": i, "op": "stuck", "reason": "switch is right", "vlm_ms": vlm_ms})
                    return {
                        "ok": False,
                        "status": "stuck",
                        "reason": f'"{control.name}" is {state}, which looks right for this goal, so it was not turned {other}. Check the screen: the goal may be reached.',
                        "steps_run": i + 1,
                        "trace": trace,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    }
                repeat_held.add(held)
                trace.append({"step": i, "action": action, "held_back": True, "vlm_ms": vlm_ms})
                extra_warning = (
                    f'"{control.name}" is {state} already, and a click would turn it {other}. Leave it as it is. '
                    "Do the part of the goal that is still missing, or reply done."
                )
                continue
            too_often = not needed and len(key) == 1 and what in achieved and not re.search(r"\b\d{1,3}\b", re.sub(_QUOTED, "", goal_text))
            # The same text over and over helps nobody.
            too_often = too_often or op == "type" and achieved.count(what) >= 2
            if (worked or next_row or sent_before) and (key not in repeat_held or risky or too_often):
                if key in repeat_held:
                    trace.append({"step": i, "op": "stuck", "reason": "risky repeat", "vlm_ms": vlm_ms})
                    return {
                        "ok": False,
                        "status": "stuck",
                        "reason": f"{what} was about to repeat something that worked already, "
                        "and could hit something else. Check the screen: the goal may be reached. If it has to be done several times, start again for the rest.",
                        "steps_run": i + 1,
                        "trace": trace,
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    }
                repeat_held.add(key)
                trace.append({"step": i, "action": action, "held_back": True, "vlm_ms": vlm_ms})
                extra_warning = f"{what} worked already{f': {last_effect}' if last_effect else ''}. " + (
                    "Once more could hit something else. Reply done if the goal is reached."
                    if risky
                    else f'For another row use click_text "{button}" beside the name in that row. Reply done if nothing is missing.'
                    if beside
                    else "Do the part of the goal that is still missing, or reply done. Repeat it only if the goal needs it once more."
                )
                continue
            same_in_a_row = same_in_a_row + 1 if sig == previous_sig else 1
            previous_sig = sig
            clicked_title = _title() if control is not None and control.is_entry else ""
            res = rt.execute_step(step_dict) if step_dict else {"ok": False, "error": "this text was not found in that row"}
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
            acted_name = what
            pressed_control = control if res.get("ok") else None
            pressed_sign = control.name if pressed_control is not None and controls.sign(control.name) else ""
            opening = (
                (control.name, clicked_title)
                if pressed_control is not None and control.is_entry and controls.only_opens(goal_text, control.name)
                else None
            )
            if op == "type" and awaited and awaited in str(action.get("text", "")):
                awaited = ""  # typed, so seeing it proves nothing
            if pressed_control is not None and "button" in control.role:
                keys_pressed += controls.sign(control.name)
            typed = op == "type" and bool(res.get("ok"))
            just_typed = str(action.get("text", "")) if typed and not action.get("submit") else ""
            acted_place = clicked_at = (
                (step_dict["x"] - ox, step_dict["y"] - oy) if step_dict.get("op") == "click" and res.get("ok") else None
            )
            need_words = op == "click_text" and not res.get("ok")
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
            if changed:
                advice = ""
                done_before = [*done_before, (sig, work)][-_CIRCLE_STEPS:]
                achieved.append(what)
                misses = int(op == "scroll")  # looking further down, one more miss is enough to go on
                if risky:
                    risky_done.append((button.casefold(), work))
            if repeat_count >= 3 and _done_unnoticed(work, enc["data_base64"]):
                trace.append({"step": i, "action": action, "ok": bool(res.get("ok")), "changed": False, "vlm_ms": vlm_ms})
                return _finished(i, _UNNOTICED, 0.0)
            if repeat_count >= 3 and reviews < _MAX_REVIEWS:
                reviews += 1
                history.append(f"{acted_name} 3x without any effect")
                trace.append({"step": i, "action": action, "ok": bool(res.get("ok")), "changed": False, "vlm_ms": vlm_ms})
                advice = _look_back(i, f"{acted_name} was tried 3 times and changed nothing", enc["data_base64"], _name(action))
                if advice or _stopped():
                    repeat_count = 2  # the same action once more ends it
                    continue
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

            if op == "scroll":
                scroll_is_useless = not changed
            if res.get("ok") and changed:
                history.append(f"{acted_name} changed the screen")
            elif not res.get("ok"):
                history.append(f"{acted_name} FAILED: {str(res.get('error') or 'refused')[:120]}")
            trace.append(
                {
                    "step": i,
                    "action": action,
                    "ok": bool(res.get("ok")),
                    "changed": changed,
                    "vlm_ms": vlm_ms,
                }
            )

        if (fr := rt.capture.get_latest()) is not None:
            work, _, _ = local_vlm._crop_roi(fr.image, eff_roi)
            enc = local_vlm._encode_aligned_cached(work, eff_roi, max_side=max_side, align=28, quality=75)
            if _done_unnoticed(work, enc["data_base64"]):
                return _finished(max_n - 1, _UNNOTICED, 0.0)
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
    roi: list[int] | None = None,
    max_side: int = 896,
    max_tokens: int = 1024,
    thinking: bool | None = None,
    profile: str = "fast",
    timeout_s: float = 30.0,
    epoch: int | None = None,
    post_chat_fn: Callable[..., tuple[dict, float]] | None = None,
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
