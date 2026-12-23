"""The text next to a place that says which one it is: "Name" beside an empty field, "Invoice 17" beside one of many "Edit".

An empty field or a checkbox looks like every other one, so its own picture does not tell a form from the same form
with a row more or less.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

import cv2
import numpy as np

from . import grounding, look

Box = tuple[int, int, int, int]  # left, top, right, bottom
_ROW = 12  # texts whose middle is this close belong to the same row
_BESIDE = 40  # a checkbox and its text
_ABOVE = 60
_FIELD_W = 260  # a label above starts at most this far left of a click into its field
_ZOOM = 2
_TALLEST = 28  # Tesseract also takes the frame of a field for a word


def _phrases(gray: np.ndarray) -> list[tuple[str, Box]]:
    """The texts that stand on their own, without those that the edge may have cut off."""
    big = cv2.cvtColor(cv2.resize(gray, None, fx=_ZOOM, fy=_ZOOM, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
    lines: list[list[tuple]] = []
    for b in sorted(grounding._run_tesseract_cached(big, lang="auto", min_conf=45.0, incremental=False), key=lambda b: b[1]):
        for line in lines:
            _, px, py, pw, ph, _ = line[-1]
            size = max(ph, b[4])
            if abs(py + ph / 2 - b[2] - b[4] / 2) < 0.6 * size and b[1] - px - pw < 0.9 * size:
                line.append(b)
                break
        else:
            lines.append([b])
    out = []
    for line in lines:
        box = (min(b[1] for b in line) // _ZOOM, min(b[2] for b in line) // _ZOOM,
               max(b[1] + b[3] for b in line) // _ZOOM + 1, max(b[2] + b[4] for b in line) // _ZOOM + 1)
        text = " ".join(b[0] for b in line)
        if sum(ch.isalnum() for ch in text) > 1 and box[3] - box[1] <= _TALLEST and box[0] > 2 and box[2] < gray.shape[1] - 2:
            out.append((text, box))
    return out


def _borders(gray: np.ndarray, start: int, end: int, y: int) -> int:
    """How many upright lines (the sides of fields) stand between two columns."""
    rows = gray[max(0, y - 6):y + 7, max(0, start):max(0, end)].astype(np.int16)
    if min(rows.shape) < 2:
        return 0
    edges = np.flatnonzero((np.abs(np.diff(rows, axis=1)) > 5).mean(0) > 0.9)
    return int((np.diff(edges) > 5).sum()) + 1 if edges.size else 0  # a line has two edges


def _rank(gray: np.ndarray, spot: look.Spot, box: Box) -> tuple[int, int]:
    """What names the place best comes first: its text on the right (checkbox), on the left, above."""
    (x, y), (left, top, right, bottom) = spot, box
    if abs((top + bottom) // 2 - y) <= _ROW:
        if 0 <= left - x <= _BESIDE:
            return 0, left - x
        if right <= x:  # one border between them is the field's own; none: it is written in the field; two: another field
            return {0: 3, 1: 1}.get(_borders(gray, right + 2, x, y), 4), x - right
        return (3, 0) if left <= x else (4, left - x)
    if 0 <= y - bottom <= _ABOVE and x - _FIELD_W <= left <= x + 20:
        return 2, y - bottom
    return 5, abs(y - (top + bottom) // 2) + max(0, left - x, x - right)


def choose(gray: np.ndarray, spot: look.Spot, avoid: Iterable[Box] = ()) -> list[dict]:
    """The texts that have to stand at the same distance from `spot` again. `avoid`: what was typed, the pointer, the button itself."""
    phrases = _phrases(gray)
    usable = [p for p in phrases if not any(p[1][0] < b[2] and b[0] < p[1][2] and p[1][1] < b[3] and b[1] < p[1][3] for b in avoid)]
    usable.sort(key=lambda p: _rank(gray, spot, p[1]))
    texts = [t.casefold() for t, _ in phrases]
    marks: list[dict] = []
    for text, (left, top, right, bottom) in usable:
        single = texts.count(text.casefold()) == 1
        if marks and not single:  # the best one stands there more than once; this one has to tell them apart
            continue
        x, y = (left + right) // 2, (top + bottom) // 2
        picture, at = look.cut(gray, x, y)
        label, columns, _ = grounding.read_label(picture, at)
        if sum(ch.isalnum() for ch in label) < 2:
            continue
        word, word_at = look.word_of(picture, at, columns)
        marks.append({"at": [x - spot[0], y - spot[1]], "label": label, "picture": word, "spot": list(word_at)})
        if single:
            break
    return marks


def reads(image: np.ndarray, label: str, x: int, y: int) -> bool:
    picture, at = look.cut(image, x, y)
    return picture is not None and grounding.read_label(picture, at)[0].casefold() == label.casefold()


def is_there(image: np.ndarray, picture: Optional[np.ndarray], spot: look.Spot, label: str, x: int, y: int, pointer: Optional[look.Spot] = None) -> bool:
    if picture is not None and look.is_there(image, picture, spot, x, y, (None, pointer)):
        return not re.search(r"\d", label) or reads(image, label, x, y)  # one digit is hardly any ink
    return reads(image, label, x, y)


def find_text(image: np.ndarray, label: str, area: Box) -> tuple[Optional[look.Spot], str]:
    left, top, right, bottom = area
    hits = [m for m in grounding.find_text_in_image(image, label, min_score=1.0, roi=[left, top, right - left, bottom - top]) if m.text.casefold() == label.casefold()]
    if len(hits) > 1:
        return None, look.SEVERAL
    return (hits[0].center, "") if hits else (None, f"'{label}', which stood next to it, is not in the window")
