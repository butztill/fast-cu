"""Remembers, in memory only, what was just done, so that a finished task can be saved and replayed without an agent.

Nothing is written before `cu_skill_save`. Typed text goes into the file only if it could be read on the screen
afterwards; anything else (a password shows as dots, or not at all) becomes a parameter to be given at replay.
"""

from __future__ import annotations

import base64
import difflib
import re
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from . import deps, grounding, landmark, look

NOTE = "recorded"  # key in a saved step: where it happened and what the place looked like
MAX_STEPS = 200
_IDLE_S = 900.0  # after this long without a step, the next one starts a new recording
CHANGED = 60  # pixels; more than a blinking text cursor
_BUTTON = (200, 48)
_BEAM = 14  # the pointer over text reaches this far above its tip
_KEPT_CHECKS = {"wait_for_text", "assert_text", "assert_window", "focus_window"}
_CLICKS = {"click", "click_text", "click_ui", "smart_click", "click_color", "click_icon", "click_vlm"}
_AT_A_POINT = {"move", "scroll", "drag_relative", "stroke", "set_fields"}
_FINDS_ITSELF = ("text", "query", "label", "icon", "key", "name", "hex", "color")
_POINT = {"x", "y", "rx", "ry", "start_x", "start_y", "anchor", "mark", "element_index", "points"}
_NOT_KEPT = {
    "require_window",
    "unguarded_reason",
    "observe_after",
    "tree_after",
    "wait_settled",
    "effect",
    "detect_dialog",
    "epoch",
    "wx",
    "wy",
}
_READ_HALF = 12
_KEEPS_FOCUS = {"ctrl+a", "ctrl+v", "home", "end", "ctrl+home", "ctrl+end", "backspace", "delete", "left", "right"}
_SCROLL_BAR = 24  # pixels; it fades in and out by itself
_ONE_LINE = 48  # pixels; a change this high after typing is the field, a higher one something that opened
_BRANCHES = ("then", "else", "do", "steps")
_PLAIN_KEY = re.compile(r"(?:shift\+)?(?:\w|kp\d)$")
_TEXTS = ("text", "query", "label", "gone")  # what a step looks for


@dataclass
class Entry:
    step: dict
    app: str = ""
    rect: dict | None = None
    spot: tuple[int, int] | None = None
    element: str = ""  # pressed through accessibility, without the pointer
    before: Any = None  # the frame when the input went out; dropped once the effect is known
    look: np.ndarray | None = None
    wide: np.ndarray | None = None
    look_at: tuple[int, int] = (0, 0)
    wide_at: tuple[int, int] = (0, 0)
    cursor: tuple[int, int] | None = None  # where the pointer is in `before`
    pointer: tuple[int, int] | None = None  # its tip, counted from `spot`, if it is in the picture
    tip: tuple[int, int] | None = None  # its tip, counted from `spot`, wherever it is
    typed: list[landmark.Box] = field(default_factory=list)  # in the window: where the screen changed when text was typed
    beside: list[tuple[np.ndarray | None, tuple[int, int]]] = field(default_factory=list)  # the wide picture for each of them
    changes: int = 0  # how many pixels changed after it
    beyond: int = 0  # and how many of them outside the button that was clicked
    pics: list[np.ndarray] = field(default_factory=list)  # what changed on the screen after typing, as JPEG
    looks_left: int = 3  # after the step
    own_looks: int = 2  # while it runs
    sent: bool = False
    warning: str = ""
    trouble: str = ""  # why it cannot be repeated
    done: bool = False  # already in its saved form


class Recorder:
    def __init__(self, rt: Any) -> None:
        self._rt = rt
        self.entries: list[Entry] = []
        self.sent = 0  # counts every input but plain pointer moves, also while not recording
        self.cut_off = False
        self._now: Entry | None = None
        self._off = 0
        self._last = 0.0

    # --- while the agent works ---

    def clear(self) -> None:
        self.entries, self.cut_off = [], False

    def __enter__(self) -> Recorder:
        """`with recorder:` runs steps without recording them."""
        self._off += 1
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._off -= 1

    @contextmanager
    def unnoticed(self) -> Iterator[None]:
        """Pointer moves in here are not part of the step that is running."""
        now, self._now = self._now, None
        try:
            yield
        finally:
            self._now = now

    def run(self, step: dict, do: Callable[[], Any]) -> Any:
        """Run a step and remember it. Steps inside a step belong to it."""
        if self._off or self._now is not None:
            return do()
        if time.monotonic() - self._last > _IDLE_S:
            self.clear()
        entry = self._now = Entry(step)
        res: Any = None
        try:
            res = do()
            return res
        finally:
            self._now = None
            self._last = time.monotonic()
            try:
                self._finish(entry, res[0] if isinstance(res, tuple) else res)
            except Exception as exc:
                entry.trouble = f"it could not be recorded ({type(exc).__name__}: {exc})"
                self.add(entry)

    def on_input(self, kind: str, **target: Any) -> None:
        """An input was allowed and goes out now."""
        self.sent += kind != "move"
        if self._now is not None:
            try:
                self._note_input(self._now, kind, **target)
            except Exception as exc:  # the action itself matters more
                self._now.sent = True
                self._now.trouble = f"it could not be recorded ({type(exc).__name__}: {exc})"

    def _note_input(
        self,
        entry: Entry,
        kind: str,
        x: int | None = None,
        y: int | None = None,
        combo: str = "",
        label: str = "",
        node: Any = None,
        **_: Any,
    ) -> None:
        frame = self._rt.capture.get_latest()
        if not entry.sent:
            entry.sent = True
            self._look_back(frame)
            entry.before = frame
            entry.cursor = self._rt.pointer_at()
            entry.app = self._rt._active_names()[0]
            entry.rect = self._rt._active_app_and_rect({})[1]
        elif kind == "key" and combo.lower() == "enter" and entry.own_looks > 0:  # what was typed may be gone afterwards
            entry.own_looks -= 1
            self._see_typed(entry, frame)
        if node is not None:
            entry.element = label
            if node.bounds and not label:
                left, top, w, h = node.bounds
                x, y = left + w // 2, top + h // 2
        if entry.spot is None and x is not None and y is not None:
            entry.spot = (int(x), int(y))
            if frame is not None and kind in ("click", "move", "drag"):
                entry.pointer = self._rt.pointer_near(*entry.spot)
                entry.look, entry.look_at = look.cut(frame.image, *entry.spot)
                entry.wide, entry.wide_at = look.cut(frame.image, *entry.spot, look.WIDE)
                entry.tip = self._rt.pointer_near(*entry.spot, look.WIDE)

    def _finish(self, entry: Entry, res: Any) -> None:
        op, ok = _op(entry.step), isinstance(res, dict) and bool(res.get("ok"))
        if not entry.sent:
            if not ok or not (op in _KEPT_CHECKS or _sets_clipboard(entry.step)):
                return
            entry.app = self._rt._active_names()[0]
            entry.rect = self._rt._active_app_and_rect({})[1]
        if not ok:
            why = str((res or {}).get("error") or "stopped") if isinstance(res, dict) or res is None else "stopped"
            entry.step = {k: v for k, v in entry.step.items() if k != "expect"}
            entry.warning = f"did not end well when recorded: {why[:160]}"
        self.add(entry)

    def add(self, entry: Entry) -> None:
        self.entries.append(entry)
        if len(self.entries) > MAX_STEPS:
            del self.entries[0]
            self.cut_off = True

    def _look_back(self, frame: Any) -> None:
        """Before the next input: what did the steps before it do?"""
        if frame is None or not self.entries:
            return
        last = self.entries[-1]
        if last.before is not None and last.rect:
            shown = last.before.image, frame.image, last.rect, (last.cursor, self._rt.pointer_at())
            last.changes = changed_pixels(*shown)
            last.beyond = changed_pixels(*shown, last.spot) if last.spot else last.changes
        for entry in self.entries[-3:]:
            entry.looks_left -= 1
            self._see_typed(entry, frame)
            if entry.looks_left <= 0 or not entry.pics and not _types_text(entry.step):
                entry.before = None

    def _see_typed(self, entry: Entry, frame: Any) -> None:
        if entry.before is None or frame is None or not entry.rect or not _types_text(entry.step):
            return
        old, new = (window_of(f.image, entry.rect) for f in (entry.before, frame))
        if (r := deps.changed_rect(old, new)) is not None:
            if not entry.pics:
                entry.typed = _typed_places(old, new)
                entry.beside = [
                    look.cut(old, (left + right) // 2, (top + bottom) // 2, look.WIDE) for left, top, right, bottom in entry.typed
                ]
            part = cv2.cvtColor(deps.crop_rect(new, r), cv2.COLOR_RGB2BGR)
            entry.pics.append(cv2.imencode(".jpg", part, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])

    # --- saving ---

    def compile(self, given: dict[str, str], drop: set[int], entries: list[Entry], check: dict | None = None) -> dict:
        """The recording as steps for a file: {"steps", "params", "check", "warnings", "unchecked"} or {"error"}."""
        numbers = [i for i in range(len(entries)) if i not in drop]  # as the agent counts them until something is saved
        entries = [entries[i] for i in numbers]
        self._look_back(self._rt.capture.get_latest())
        out: list[dict] = []
        notes: dict[str, list] = {"warnings": [], "unchecked": []}
        broken = []
        for i, e in enumerate(entries):
            if e.done:
                step = e.step
            else:
                step, why = _saved_form(e, _types_after(entries, i), _typed_before(entries, i))
                if (
                    not why and _op(step) == "type" and e.sent and not _follows_click(entries, i)
                ):  # the keyboard was already there, or went there with Tab
                    step[NOTE]["typed"] = _typing_places(e, _typed_before(entries, i))
                if why:
                    broken.append({"step": numbers[i], "do": _op(step), "why": why})
                    out.append({**step, NOTE: {}})
                    continue
                if e.sent and _op(step) in _CLICKS | {"drag_relative"} and not e.element and "look" not in step[NOTE]:
                    notes["unchecked"].append(i)
            if e.warning:
                notes["warnings"].append({"step": i, "why": e.warning})
            out.append(step)
        if broken:
            return {"error": "some steps cannot be repeated later", "problems": broken}
        try:
            steps, params, check = _without_secrets(out, entries, given, check)
        except ValueError as exc:
            return {"error": str(exc)}
        for i, step in enumerate(steps):
            if not (step.get(NOTE) or {}).get("typed", True) and "{" in str(step.get("text", "")) and params:
                notes["warnings"].append(
                    {"step": i, "why": "it is unknown which field this went to, so a replay stops here; click into the field before typing"}
                )
        if check is None and _op(steps[-1]) in _CLICKS | {"key", "type"}:
            notes["warnings"].append(
                {
                    "step": len(steps) - 1,
                    "why": "without check, a replay may report success although this last step did nothing; save again with check to be sure",
                }
            )
        if self.cut_off:
            notes["warnings"].insert(0, {"why": f"only the last {MAX_STEPS} steps were remembered; the beginning is missing"})
        return {"steps": steps, "params": params, "check": check, **notes}


# --- pictures ---


def window_of(image: np.ndarray, rect: dict) -> np.ndarray:
    return image[max(0, rect["y"]) : rect["y"] + rect["h"], max(0, rect["x"]) : rect["x"] + rect["w"]]


def changed_pixels(
    before: np.ndarray, after: np.ndarray, rect: dict, tips: Iterable[tuple[int, int] | None] = (), clicked: tuple[int, int] | None = None
) -> int:
    """How much did the program react? Every pixel counts, because the thin frame of a selected field is all that changes in a
    large window. `tips`: where the pointer was and is; it does not count,
    and neither do a scroll bar and the button at `clicked`, which lights up."""
    if before is after:
        return 0
    if before.shape != after.shape:
        return after.shape[0] * after.shape[1]
    old, new = window_of(before, rect), window_of(after, rect)
    if not old.size:
        return 0
    changed = cv2.absdiff(old, new).max(2) > 12
    for tip in tips:
        if tip is not None:
            x, y = tip[0] - max(0, rect["x"]), tip[1] - max(0, rect["y"])
            changed[max(0, y - _BEAM) : max(0, y + look.POINTER), max(0, x - 6) : max(0, x + look.POINTER)] = False
    if clicked is not None:
        x, y = clicked[0] - max(0, rect["x"]), clicked[1] - max(0, rect["y"])
        w, h = _BUTTON
        changed[max(0, y - h // 2) : max(0, y + h // 2), max(0, x - w // 2) : max(0, x + w // 2)] = False
    if not changed.any():
        return 0
    count, _, boxes, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8))
    # a scroll bar comes and goes by itself: narrow and tall
    return sum(int(area) for _, _, w, h, area in boxes[1:count] if w > _SCROLL_BAR or h <= _ONE_LINE)


def _typed_places(before: np.ndarray, after: np.ndarray) -> list[landmark.Box]:
    """Where text may have appeared: usually one field, two if the highlight of the last field went out late.
    Empty if something bigger changed as well."""
    if before.shape != after.shape:
        return []
    changed = (cv2.absdiff(before, after).max(2) > 8).astype(np.uint8)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(cv2.dilate(changed, np.ones((5, 25), np.uint8)))
    places = [(int(x) + 12, int(y) + 2, int(x + w) - 12, int(y + h) - 2) for x, y, w, h, _ in boxes[1:]]
    places = [(left, t, right, b) for left, t, right, b in places if right - left > _SCROLL_BAR or b - t <= _ONE_LINE]
    return places if len(places) <= 4 and all(b - t <= _ONE_LINE for _, t, _, b in places) else []


def pack(gray: np.ndarray) -> str:
    return base64.b64encode(cv2.imencode(".png", gray)[1].tobytes()).decode("ascii")


def _decode(data: np.ndarray) -> np.ndarray:
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("a saved picture is damaged")
    return gray


def unpack(text: str) -> np.ndarray:
    return _decode(np.frombuffer(base64.b64decode(text), np.uint8))


def read(gray: np.ndarray) -> str:
    boxes = grounding._run_tesseract_cached(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), lang="auto", min_conf=45.0, incremental=False)
    return "\n".join(grounding.extract_text_lines(boxes, min_conf=45.0))


# --- steps in the form they are saved in ---


def _op(step: dict) -> str:
    return str(step.get("op", "")).strip().lower()


def _combo(step: dict) -> str:
    return str(step.get("combo") or step.get("keys") or step.get("key") or "")


def _sets_clipboard(step: dict) -> bool:
    return _op(step) == "dbus" and str(step.get("action", "")).strip().lower() == "clipboard_set"


def brief(step: dict) -> str:
    """One line for the agent, without coordinates."""
    op, note = _op(step), step.get(NOTE) or {}
    what = (
        step.get("text")
        or _combo(step)
        or step.get("window")
        or step.get("target")
        or step.get("label")
        or step.get("values")
        or step.get("value")
        or ""
    )
    if op == "scroll":
        what = {k: step[k] for k in ("dy", "dx", "direction", "count") if k in step}
    return f"{op} {what or note.get('label') or (note.get('else') or {}).get('text') or ''}".strip()[:120]


def _portable(step: dict, rect: dict | None, inner: bool = False) -> tuple[dict, str]:
    """The step with places counted from the window. Second value: why that is impossible, or ""."""
    out = {k: v for k, v in step.items() if k not in _NOT_KEPT and (inner or k not in _POINT)}
    why = ""
    if inner:
        for k in ("wx", "wy"):
            if k in step:
                out[k] = step[k]
        if any(step.get(k) is not None for k in _POINT - {"x", "y"}):
            why = f"'{_op(step)}' inside another step uses a place that is known only now; use x,y, wx,wy or a text"
        elif step.get("x") is not None and step.get("y") is not None:
            wx, wy = (int(step["x"]) - rect["x"], int(step["y"]) - rect["y"]) if rect else (-1, -1)
            if wx < 0 or wy < 0:  # negative would count from the other edge
                why = f"'{_op(step)}' inside another step points outside the window"
            del out["x"], out["y"]
            out["wx"], out["wy"] = wx, wy
    _portable_roi(out, rect)
    if isinstance(out.get("expect"), dict):
        out["expect"] = _portable_condition(out["expect"], rect)
    for key in _BRANCHES:
        if isinstance(out.get(key), list):
            pairs = [_portable(s, rect, True) if isinstance(s, dict) else (s, "") for s in out[key]]
            out[key] = [s for s, _ in pairs]
            why = why or next((w for _, w in pairs if w), "")
    if isinstance(out.get("cases"), list):
        cases = []
        for case in out["cases"]:
            case = _portable_condition(case, rect)
            if isinstance(case.get("then"), list):
                pairs = [_portable(s, rect, True) for s in case["then"]]
                case["then"] = [s for s, _ in pairs]
                why = why or next((w for _, w in pairs if w), "")
            cases.append(case)
        out["cases"] = cases
    if isinstance(out.get("until"), dict) and out["until"].get("roi"):
        out["until"] = {k: v for k, v in out["until"].items() if k != "roi"}  # `until` knows no place inside the window
    return out, why


def _portable_roi(cond: dict, rect: dict | None) -> None:
    roi = cond.pop("roi", None)
    if roi and len(roi) == 4 and rect:
        x0, y0 = max(0, int(roi[0]) - rect["x"]), max(0, int(roi[1]) - rect["y"])
        x1, y1 = int(roi[0]) + int(roi[2]) - rect["x"], int(roi[1]) + int(roi[3]) - rect["y"]
        if x1 > x0 and y1 > y0:
            cond["wroi"] = [x0, y0, x1 - x0, y1 - y0]


def _portable_condition(cond: dict, rect: dict | None) -> dict:
    out = dict(cond)
    _portable_roi(out, rect)
    color = out.get("color")
    if isinstance(color, dict) and color.get("x") is not None and color.get("y") is not None and rect:
        out["color"] = {
            **{k: v for k, v in color.items() if k not in ("x", "y")},
            "wx": max(0, int(color["x"]) - rect["x"]),
            "wy": max(0, int(color["y"]) - rect["y"]),
        }
    return out


def _typed_before(entries: list[Entry], i: int) -> list[landmark.Box]:
    """Where typed text stood in the window when step `i` was done. It may be another one next time."""
    e = entries[i]
    return [t for o in entries[:i] if o.app == e.app for t in o.typed]


def _keeps_focus(e: Entry) -> bool:
    return not e.sent or _op(e.step) == "key" and _combo(e.step).lower() in _KEEPS_FOCUS


def _types_after(entries: list[Entry], i: int) -> bool:
    """Is the click of step `i` one into a field?"""
    following = next((n for n in entries[i + 1 :] if not _keeps_focus(n)), None)
    return (
        following is not None
        and _op(following.step) == "type"
        or any(_combo(n.step).lower() in ("ctrl+a", "ctrl+v") for n in entries[i + 1 : i + 2])
    )


def _follows_click(entries: list[Entry], i: int) -> bool:
    """Was the field of this text clicked, so that the click decides where it goes?"""
    for e in reversed(entries[:i]):
        if _op(e.step) in _CLICKS:
            return e.done or e.spot is not None or bool(e.element)
        if not _keeps_focus(e) and (_op(e.step) != "type" or re.search(r"[\t\r\n]", str(e.step.get("text", "")))):
            return False
    return False


def _typing_places(e: Entry, typed: list[landmark.Box]) -> list[dict]:
    out = []
    for (left, top, right, bottom), (wide, (x, y)) in zip(e.typed, e.beside, strict=False):
        at = ((left + right) // 2, (top + bottom) // 2)
        marks = _marks(wide, (x, y), at, typed, enclose=True) if wide is not None else []
        if not marks:
            return []
        out.append({"at": list(at), "marks": marks})
    return out


def _marks(
    wide: np.ndarray,
    spot: tuple[int, int],
    at: tuple[int, int],
    typed: list[landmark.Box],
    avoid: tuple[landmark.Box, ...] = (),
    enclose: bool = False,
) -> list[dict]:
    """The texts next to a place: `spot` in the wide picture, `at` in the window."""
    dx, dy = spot[0] - at[0], spot[1] - at[1]
    boxes = [(left + dx, top + dy, right + dx, bottom + dy) for left, top, right, bottom in typed]
    marks = landmark.choose(wide, spot, [*boxes, *avoid], enclose)
    return [{"at": m["at"], "label": m["label"], "png": pack(m["picture"]), "spot": m["spot"]} for m in marks]


def _saved_form(e: Entry, types_next: bool, typed: list[landmark.Box]) -> tuple[dict, str]:
    """The step as it goes into the file, and why it cannot be repeated, if so."""
    op = _op(e.step)
    if e.trouble:
        return e.step, e.trouble
    step, why = _portable(e.step, e.rect)
    note: dict[str, Any] = {"app": e.app, **({"changes": e.changes} if e.changes >= CHANGED else {})}
    if e.element:
        return {"op": "click_text", "text": e.element, **_kept(step, "button", "count", "expect"), NOTE: note}, ""
    if e.spot is None or op not in _CLICKS | _AT_A_POINT:
        return {**step, NOTE: note}, why
    if e.rect is None:
        return {**step, NOTE: note}, "the position of its window was unknown"
    note["at"] = [e.spot[0] - e.rect["x"], e.spot[1] - e.rect["y"]]
    if op in _CLICKS:
        if any(step.get(k) for k in _FINDS_ITSELF):
            note["else"] = {k: v for k, v in step.items() if k != "expect"}
        step = {"op": "click", **_kept(step, "button", "count", "hold_ms", "delivery", "expect")}
    elif op == "move":
        step = {"op": "move", **_kept(step, "expect")}
    elif op == "stroke":
        points = [p for p in e.step.get("points") or [] if isinstance(p, (list, tuple)) and len(p) >= 2]
        step["points"] = [[int(p[0]) - int(points[0][0]), int(p[1]) - int(points[0][1])] for p in points]
    elif op == "set_fields" and (step.get("label") or step.get("fields")):
        del note["at"]  # finds its place by itself
    if e.look is not None and (op in _CLICKS or op == "drag_relative" or op == "set_fields" and "at" in note):
        _add_look(e, note, types_next or op == "set_fields", typed)
    return {**step, NOTE: note}, why


def _kept(step: dict, *keys: str) -> dict:
    return {k: step[k] for k in keys if k in step}


def _add_look(e: Entry, note: dict, is_field: bool, typed: list[landmark.Box]) -> None:
    """What the place looked like, so that a replay finds it again."""
    assert e.look is not None
    note["look"] = {"png": pack(e.look), "spot": list(e.look_at)}
    if e.pointer is not None:
        note["look"]["pointer"] = list(e.pointer)
    if e.pointer is None or not (-70 - look.POINTER < e.pointer[0] < 76 and -12 - look.POINTER < e.pointer[1] < 16):
        label, columns, _ = grounding.read_label(e.look, e.look_at)
        if label:
            note["label"] = label
            note["look"]["word"] = list(columns)
    _tell_apart(e, note, is_field, typed)
    if note.get("same") != "field":
        note.pop("changes", None)
        if e.beyond >= CHANGED:
            note["changes"] = e.beyond


def _tell_apart(e: Entry, note: dict, is_field: bool, typed: list[landmark.Box]) -> None:
    """What distinguishes the place from others that look the same."""
    if e.wide is None or e.look is None or e.rect is None:
        return
    wide = e.wide
    around, around_at = look.cut(wide, *e.wide_at, look.AROUND)
    if around is None:
        return
    label = "word" in note["look"]
    picture, spot = look.word_of(e.look, e.look_at, note["look"]["word"]) if label else (e.look, e.look_at)
    h, w = wide.shape

    def _could_be(px: int, py: int) -> bool:  # rather one too many: the same thing is not always drawn the same
        return (
            look.is_there(wide, picture, spot, px, py)
            or look.alike(wide, picture, spot, px, py)
            and (not label or landmark.reads(wide, note["label"], px, py))
        )

    repeated = look.find(wide, picture, spot, (0, 0, w, h), _could_be)[1] == look.SEVERAL
    if label and not repeated and not is_field:
        return
    if is_field or repeated or look.is_blank(e.look):
        note["same"] = "field" if is_field else "repeated" if repeated else "empty"
        note["around"] = {"png": pack(around), "spot": list(around_at), "window": [e.rect["w"], e.rect["h"]]}
    x, y = e.wide_at
    avoid = []
    if e.tip is not None:
        px, py = x + e.tip[0], y + e.tip[1]
        avoid.append((px - 6, py - 4, px + look.POINTER, py + look.POINTER))
    if label and not is_field:  # the button itself
        left, right = (c - e.look_at[0] + x for c in note["look"]["word"])
        avoid.append((left, y - _READ_HALF, right, y + _READ_HALF))
    note["marks"] = _marks(wide, e.wide_at, tuple(note["at"]), typed, tuple(avoid))


# --- typed text ---


def _typed(step: dict) -> Iterator[tuple[dict | list, Any, str]]:
    """Every place in a step that holds typed text: (container, key, text)."""
    op = _op(step)
    if op == "type" and step.get("text"):
        yield step, "text", str(step["text"])
    elif op == "key" and _PLAIN_KEY.match(_combo(step).lower()):
        yield step, next(k for k in ("combo", "keys", "key") if step.get(k)), _combo(step)
    elif _sets_clipboard(step) and step.get("value"):
        yield step, "value", str(step["value"])
    elif op == "set_fields":
        yield from _typed_into_fields(step)
    for sub in _steps_inside(step):
        yield from _typed(sub)


def _typed_into_fields(step: dict) -> Iterator[tuple[dict | list, Any, str]]:
    values, fields = step.get("values"), step.get("fields")
    if isinstance(values, list):
        for i, v in enumerate(values):
            yield values, i, str(v)
    if isinstance(fields, list):
        for item in fields:
            if isinstance(item, dict) and item.get("value") is not None:
                yield item, "value", str(item["value"])
    elif isinstance(fields, dict):
        for k, v in fields.items():
            yield fields, k, str(v)


def _steps_inside(step: dict) -> Iterator[dict]:
    """The steps in the branches of a step."""
    branches = [step.get(key) for key in _BRANCHES]
    cases = step.get("cases")
    if isinstance(cases, list):
        branches += [case.get("then") for case in cases if isinstance(case, dict)]
    for branch in branches:
        if isinstance(branch, list):
            yield from (sub for sub in branch if isinstance(sub, dict))


def _types_text(step: dict) -> bool:
    return _op(step) != "key" and next(_typed(step), None) is not None


def _plain(text: str) -> str:
    """For comparing with OCR, which confuses these letters and loses spaces."""
    return re.sub(r"\s+", "", text.lower()).translate(str.maketrans("|i10", "lllo"))


def _is_shown(text: str, screens: list[str]) -> bool:
    want = _plain(text)
    for screen in screens:
        have = _plain(screen)
        if len(want) < 3:
            if want in (_plain(w) for w in screen.split()):
                return True
        elif want in have:
            return True
        elif len(want) >= 8:
            for start in range(max(1, len(have) - len(want) + 1)):
                m = difflib.SequenceMatcher(None, want, have[start : start + len(want)], autojunk=False)
                if m.quick_ratio() >= 0.9 and m.ratio() >= 0.9:
                    return True
    return False


def _copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _copy(v) for k, v in value.items()}
    return [_copy(v) for v in value] if isinstance(value, list) else value


def _short_runs(steps: list[dict]) -> set[int]:
    """Steps that belong to a row of single characters which may be a PIN or a password."""
    runs: list[list[tuple[int, str]]] = [[]]
    for i, step in enumerate(steps):
        texts = [t for _, _, t in _typed(step)]
        if len(texts) == 1 and (_op(step) == "key" or len(texts[0]) < 3):
            runs[-1].append((i, texts[0]))
        elif _op(step) not in _KEPT_CHECKS:
            runs.append([])
    return {i for run in runs if len(run) >= 6 or sum(t[-1].isdigit() for _, t in run) >= 4 for i, _ in run}


def _without_secrets(
    steps: list[dict], entries: list[Entry], given: dict[str, str], check: dict | None = None
) -> tuple[list[dict], dict[str, str], dict | None]:
    """Put parameters in place of typed text. Only a text that was seen on the screen stays as it is."""
    steps, check = _copy(steps), _copy(check)
    texts = _Parameters(given, repr(steps), may_contain_them=any(e.done for e in entries))
    short = _short_runs(steps)
    clicked = ""
    for i, (step, entry) in enumerate(zip(steps, entries, strict=False)):
        places = list(_typed(step))
        if places:
            screens = [read(_decode(p)) for p in entry.pics] if not entry.done else []
            hint = f"typed in step {i}" + (f", after the click on '{clicked}'" if clicked else "")
            for box, key, text in places:
                box[key] = texts.in_typed(text, screens, entry.done, i in short, hint)
        else:
            texts.in_searched(step)
            if _op(step) in _CLICKS:
                clicked = str((step.get(NOTE) or {}).get("label") or step.get("text") or "")
    texts.in_condition(check)
    if unknown := set(given) - texts.used:
        raise ValueError(f"nothing that was typed or looked for contains the value of: {', '.join(sorted(unknown))}")
    return steps, texts.params, check


class _Parameters:
    """Puts "{name}" in place of texts, and remembers in `params` what each stands for."""

    def __init__(self, given: dict[str, str], task: str, may_contain_them: bool) -> None:
        for name in given:
            if not re.fullmatch(r"[A-Za-z_]\w*", name):
                raise ValueError(f"'{name}' is not a usable parameter name (letters, digits, _)")
            if "{" + name + "}" in task and not may_contain_them:
                raise ValueError(f"the task itself contains '{{{name}}}'; choose another parameter name")
        self.params: dict[str, str] = {}
        self.used: set[str] = set()
        self._task = task
        self._names = set(given)
        self._longest_first = sorted(((n, v) for n, v in given.items() if v), key=lambda kv: -len(kv[1]))

    def _use(self, name: str, hint: str) -> str:
        self.used.add(name)
        self.params.setdefault(name, hint)
        return "{" + name + "}"

    def in_typed(self, text: str, screens: list[str], known: bool, hide_short: bool, hint: str) -> str:
        """`known`: the text was saved before, so it is no secret. `hide_short`: it may be part of a PIN."""
        parts: list[tuple[bool, str]] = [(True, text)]  # (still literal, text)
        for name, value in self._longest_first:
            split: list[tuple[bool, str]] = []
            for literal, part in parts:
                first, *others = part.split(value) if literal else [part]
                split.append((literal, first))
                for piece in others:
                    split += [(False, self._use(name, hint)), (True, piece)]
            parts = split
        return "".join(p if known or not literal else self._hide_unseen(p, screens, hide_short, hint) for literal, p in parts)

    def _hide_unseen(self, text: str, screens: list[str], hide_short: bool, hint: str) -> str:
        out = ""
        for piece in re.split(r"([\t\r\n]+)", text):
            is_long_enough = hide_short or len(piece.strip()) > 2
            out += self._new(hint) if piece.strip() and is_long_enough and not _is_shown(piece, screens) else piece
        return out

    def _new(self, hint: str) -> str:
        n = 1
        while f"text_{n}" in self.params or f"text_{n}" in self._names or f"{{text_{n}}}" in self._task:
            n += 1
        self.params[f"text_{n}"] = hint
        return f"{{text_{n}}}"

    def in_name(self, text: str) -> str:
        for name, value in self._longest_first:
            word = re.compile(rf"(?<!\w){re.escape(value)}(?!\w)", re.IGNORECASE)
            if word.search(text):
                text = word.sub(self._use(name, "looked for on the screen"), text)
        return text

    def in_condition(self, cond: Any) -> None:
        for key in _TEXTS if isinstance(cond, dict) else ():
            if isinstance(cond.get(key), str):
                cond[key] = self.in_name(cond[key])

    def in_searched(self, step: dict) -> None:
        """A click on something that a parameter names has to look for the new value, not for the old picture."""
        note = step.get(NOTE) or {}
        self.in_condition(step)
        self.in_condition(step.get("expect"))
        for mark in note.get("marks") or []:  # "Berlin [Edit]": next time it is the row of the new value
            if (text := self.in_name(mark["label"])) != mark["label"]:
                mark["label"] = text
                mark.pop("png", None)
        if _op(step) != "click":
            return
        found = {k: self.in_name(v) if k in _TEXTS else v for k, v in (note.get("else") or {}).items()}
        if not found and (text := self._in_label(str(note.get("label") or ""))):
            found = {"op": "click_text", "text": text}
        if found and found != note.get("else"):
            kept = _kept(step, "button", "count", "expect")
            step.clear()
            step.update({**found, **kept, NOTE: _kept(note, "app", "changes")})

    def _in_label(self, label: str) -> str:
        """The parameter for the longest value in what the button says, "" if it says none."""
        if self.in_name(label) == label:
            return ""
        return next((self.in_name(value) for _, value in self._longest_first if value.lower() in label.lower()), "")
