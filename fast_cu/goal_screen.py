"""What `cu_goal` reads from two pictures of the screen: what changed, what a click hit, and what stands where."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable

import cv2
import numpy as np

from . import grounding, vision
from .goal_commands import QUOTED
from .quiet import ignored

_CHANGED_PIXELS = 40  # a ticked box is about 100 pixels, a blinking text cursor up to 40
_MAX_READ_AREA = 0.4  # part of the picture that is read after a change; a whole new page takes too long and is seen anyway
_MAX_ZOOM_PIXELS = 300_000
_LINE_PAD = 250
FIELD_REACH = 40  # how far above or below a click its text cursor can be
NEW_TEXT = "new on the screen"
_SMALL_CHANGE = 0.02  # part of the picture
SELECT_CHANGE = 0.08  # selecting a file also fills an info panel or status bar
_FRAME = 6  # thickest line that marks the field with the focus
_MAXNEW_TEXT = 160


def ocr_labels_hint(image: np.ndarray, max_labels: int = 20) -> str:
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
        ignored("read the text for the model")
        return ""


def read_words(crop: np.ndarray, zoom: int = 2) -> list[tuple[str, int, int, int, int, float]]:
    """Words in a part of the picture, enlarged first if it is small: OCR often misreads interface text at its real size."""
    if crop.shape[0] * crop.shape[1] > _MAX_ZOOM_PIXELS:
        zoom = 1
    if zoom > 1:
        crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    boxes = grounding._run_tesseract_cached(crop, lang="auto", min_conf=45.0, timeout_s=1.0)
    # The model copies what it reads, so leave out borders and icons that OCR takes for letters.
    words = ((text.strip(" |[](){}<>_"), x, y, w, h, c) for text, x, y, w, h, c in boxes if re.search(r"\w\w|\d", text))
    return [(text, x // zoom, y // zoom, w // zoom, h // zoom, c) for text, x, y, w, h, c in words]


def text_change(before: np.ndarray, after: np.ndarray) -> list[str]:
    """What a change did to the text on the screen, such as `new on the screen: Cart: Lamp`. Empty if too much changed to read quickly."""
    rect = vision.changed_rect(before, after)
    h, w = after.shape[:2]
    if rect is None or before.shape != after.shape or rect.w * rect.h > _MAX_READ_AREA * w * h:
        return []
    # Whole lines: a counter that goes from 2 to 3 says nothing without the words beside it.
    part = (slice(rect.y, rect.y + rect.h), slice(max(0, rect.x - _LINE_PAD), rect.x + rect.w + _LINE_PAD))
    try:
        old, new = (grounding.extract_text_lines(read_words(image[part]), min_conf=0.0) for image in (before, after))
    except Exception:
        ignored("read the changed lines")
        return []

    def _key(line: str) -> str:  # a line that only moved is often read a little differently
        return re.sub(r"\W", "", line).casefold()

    result = []
    for what, here, there in ((NEW_TEXT, new, old), ("gone from the screen", old, new)):
        known = {_key(line) for line in there}
        if text := " / ".join(line for line in here if _key(line) not in known):
            result.append(f"{what}: {text[:_MAXNEW_TEXT]}")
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


def click_effect(before: np.ndarray, after: np.ndarray, x: int, y: int) -> str:
    """`field` if a click at x, y put the focus into an input field, `missed` if a field only lost it, "" for any other change.

    A field with the focus has a thin frame, a text cursor, or both.
    """
    if not is_small_change(before, after):
        return ""
    boxes, _is_frame = _changed_parts(before, after)
    # The program may redraw the text around the field a little differently, so other changes do not matter here.
    if any(left <= x < left + w and top <= y < top + h and _is_frame(left, top, w, h) for left, top, w, h in boxes):
        return "field"
    cursors = [box for box in boxes if box[2] <= 4 and box[3] >= 8]
    if not boxes or len(boxes) > 4 or not all(box in cursors or _is_frame(*box) for box in boxes):
        return ""
    return "field" if any(abs(top + h / 2 - y) <= FIELD_REACH for _, top, _, h in cursors) else "missed"


def texts_near(image: np.ndarray, x: int, y: int, reach: int) -> list[tuple[str, int, int]]:
    """Phrases in the lines around a point, each with its left and right end relative to the point."""
    h, w = image.shape[:2]
    x0, y0 = max(0, x - 300), max(0, y - reach)
    crop = image[y0 : min(h, y + reach), x0 : min(w, x + 300)]
    try:
        boxes = read_words(crop)
        # Enlarged, the text on buttons with a border is often missed.
        seen = [b[1:5] for b in boxes]
        boxes += [b for b in read_words(crop, zoom=1) if not any(grounding._overlaps(b[1:5], s) for s in seen)]
    except Exception:
        ignored("read the text beside the target")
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


def way_out(image: np.ndarray, x: int, y: int, goal: str) -> str:
    """What to try after a click at x, y that did nothing."""
    general = (
        'If the control has a visible label, use click_text "label". '
        "If a banner or dialog is in front, close it first. If the control is not on the screen, scroll down."
    )
    if os.environ.get("FAST_CU_GOAL_OCR", "").strip() == "0":
        return general
    here = texts_near(image, x, y, 60)
    hit = " ".join(text for text, left, right in here if left <= 0 <= right).casefold()
    hints = [text for text, left, right in sorted(here, key=lambda t: max(t[1], -t[2])) if not left <= 0 <= right][:1]
    # Words of the goal that can be read elsewhere are the best guess of all, so they come first.
    wanted = {w.casefold() for w in re.findall(r"\w+", goal) if len(w) >= 4 or w.isdigit()}
    try:
        words = [
            b[0].strip(" |[](){}<>_.,:;!?\"'") for b in grounding._run_tesseract_cached(image, lang="auto", min_conf=50.0, timeout_s=1.5)
        ]
    except Exception:
        ignored("read the label of the target")
        return general
    named = list(dict.fromkeys(w for w in words if w.casefold() in wanted and w.casefold() not in hit))[:4]
    if hints := list(dict.fromkeys([*named, *hints])):
        return f"Other text that may be meant: {', '.join(json.dumps(h, ensure_ascii=False) for h in hints)}. {general}"
    return general


def find_in_row(image: np.ndarray, text: str, beside: str) -> tuple[int, int] | None:
    """The place of a text in the row that also shows `beside`: the Add button of one of several articles."""
    rows, buttons = (grounding.find_text_in_image(image, t) or grounding.find_text_in_image(image, t, full=True) for t in (beside, text))
    places = [(abs(m.center[1] - row.center[1]), m) for row in rows[:1] for m in buttons]
    distance, match = min(places, key=lambda p: p[0], default=(0, None))
    return match.center if match is not None and distance <= max(12, match.h) else None


def is_same_button(before: np.ndarray, now: np.ndarray, button: str) -> bool:
    """True unless one more button with this name has appeared since, as in the dialog that asks whether to delete."""
    try:
        return len(grounding.find_text_in_image(now, button)) <= len(grounding.find_text_in_image(before, button))
    except Exception:
        ignored("count the button after the click")
        return True


def is_small_change(before: np.ndarray, after: np.ndarray, limit: float = _SMALL_CHANGE) -> bool:
    """True if hardly more than an entry changed, as when it is selected. A page that opened changes much more."""
    return before.shape == after.shape and vision.count_changed_pixels(before, after, 12) <= limit * before.shape[0] * before.shape[1]


def is_another_row(before: np.ndarray, button: str, beside: str, goal: str, by_text: bool) -> bool:
    """True if a button belongs to something that the goal does not name and that was on the screen before, such as the next file in a list.

    A click by text does not say which row it means, so there it is enough that there were several such buttons.
    """
    if by_text:
        try:
            return len(grounding.find_text_in_image(before, button)) > 1
        except Exception:
            ignored("look for a second button")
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
        ignored("read the words before the click")
        return True
    return bool(names & words)


def other_target(image: np.ndarray, button: str, beside: str, goal: str, by_text: bool) -> tuple[str, bool]:
    """What the goal names, if one of several equal buttons stands in the row of something else, and whether that name is visible.

    Only quoted names and file names count: other words of a goal may well be missing from the right row. ("", False) if the row is fine.
    """
    names = [n for n in [*re.findall(QUOTED, goal), *re.findall(r"\b[\w-]+\.[A-Za-z]\w{1,4}\b", goal)] if n.casefold() != button.casefold()]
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
        ignored("count the buttons with the same label")
        return "", False
    # Without words beside the button, the name may stand above it.
    return ("", False) if visible and not beside and not by_text else (names[0], visible)


def only_moved_focus(before: np.ndarray, after: np.ndarray) -> bool:
    """True if nothing but a frame changed: typing without a text cursor often just marks the button that was clicked last."""
    if before.shape != after.shape:
        return False
    boxes, is_frame = _changed_parts(before, after)
    return 0 < len(boxes) <= 4 and all(is_frame(*box) for box in boxes)


def label_at(image: np.ndarray, x: int, y: int) -> tuple[str, str]:
    """The words at a point, and those to the left of them, which tell rows with equal buttons apart. "" where there are none."""
    texts = texts_near(image, x, y, 24)
    label = next((text for text, left, right in texts if left - 24 <= 0 <= right + 24), "")
    beside = max((t for t in texts if t[2] < -24 and t[0] != label), key=lambda t: t[2], default=("", 0, 0))[0]
    return label, beside if label else ""


def differs(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape != b.shape or vision.count_changed_pixels(a, b, 12) > _CHANGED_PIXELS
