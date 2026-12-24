"""Recognising a place on the screen again by the picture around it.

Correlation finds candidates, but cannot decide: two blue buttons that say "Allow" and "Deny" correlate at 0.97.
What decides is the "ink", the thin strokes of text, icons and frames: every bit of it has to be in both pictures.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

SIZE = (180, 36)  # as _READ_W and _READ_H in runtime.py
AROUND = (400, 140)
WIDE = (800, 240)  # where landmark.py looks for a text next to the place
SEVERAL = "several places look like it"
POINTER = 26  # the pointer is part of the picture; this much right and below its tip is ignored
_FIELD_H = 44  # the middle of AROUND, left out: what an input field contains may differ
_INK = 20.0  # difference to the surroundings, in grey values
# These four were chosen with drawn buttons and rows, also scaled down by 1.25 as on a desktop with display scaling:
# other words were told apart in 39 of 40 cases (the reading in runtime_replay.py catches the rest).
_BLUR = 1.0
_TOLERANCE = 0.55  # of the usual strength of the strokes
_SHIFT = 2  # pixels
_CELL = 13  # pixels; about one letter
_STRAY = 3  # so many pixels per cell may differ
_CANDIDATE = 0.75
_MAX_CANDIDATES = 6

Spot = tuple[int, int]


def cut(image: np.ndarray, x: int, y: int, size: Spot = SIZE) -> tuple[np.ndarray | None, Spot]:
    """The picture around a point in grey, and where the point lies in it (the edge of the screen may cut it off)."""
    h, w = image.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return None, (0, 0)
    left, top = max(0, x - size[0] // 2), max(0, y - size[1] // 2)
    return _gray(image[top : min(h, y - size[1] // 2 + size[1]), left : min(w, x - size[0] // 2 + size[0])]), (x - left, y - top)


def _gray(part: np.ndarray) -> np.ndarray:
    return part if part.ndim == 2 else cv2.cvtColor(np.ascontiguousarray(part), cv2.COLOR_RGB2GRAY)


def _strokes(gray: np.ndarray) -> np.ndarray:
    """What stands out from its surroundings, dark or light. A changed background (hover, pressed) drops out."""
    fine = cv2.GaussianBlur(gray, (0, 0), _BLUR).astype(np.float32)
    return fine - cv2.GaussianBlur(gray, (0, 0), 4).astype(np.float32)


def _hide(keep: np.ndarray, tip: Spot | None) -> None:
    if tip is not None:
        x, y = tip
        keep[max(0, y - 4) : max(0, y + POINTER), max(0, x - 6) : max(0, x + POINTER)] = False


def is_there(
    image: np.ndarray, look: np.ndarray, spot: Spot, x: int, y: int, pointers: tuple[Spot | None, ...] = (), field: bool = False
) -> bool:
    """Does the place (x, y) look like `look`? `pointers` are pointer tips, counted from (x, y), then and now.
    With `field`, only most of what surrounds the middle has to be there."""
    h, w = look.shape
    left, top, m = x - spot[0], y - spot[1], _SHIFT
    if left < 0 or top < 0 or left + w > image.shape[1] or top + h > image.shape[0]:
        return False
    keep = np.ones((h, w), bool)
    for tip in pointers:
        _hide(keep, (tip[0] + spot[0], tip[1] + spot[1]) if tip is not None else None)
    if field:
        keep[max(0, spot[1] - _FIELD_H // 2) : spot[1] + _FIELD_H // 2] = False
    keep[:m], keep[h - m :], keep[:, :m], keep[:, w - m :] = False, False, False, False
    if not keep.any():
        return False
    here = _gray(image[top : top + h, left : left + w])
    then, now = _strokes(look), _strokes(here)
    if max(float(np.abs(then[keep]).max()), float(np.abs(now[keep]).max())) < _INK:  # an empty area: only the brightness is left
        return abs(float(look[keep].mean()) - float(here[keep].mean())) < 12.0

    def _off(dx: float, dy: float) -> np.ndarray:
        moved = (
            cv2.warpAffine(now, np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32), (w, h))
            if dx % 1 or dy % 1
            else np.roll(now, (int(dy), int(dx)), (0, 1))
        )
        return np.abs(then - moved)

    def _best(shifts: list[tuple[float, float]]) -> tuple[float, float]:
        return min(shifts, key=lambda s: float(_off(*s)[keep].sum()))

    dx, dy = _best([(i, j) for i in range(-m, m + 1) for j in range(-m, m + 1)])
    if float(_off(dx, dy)[keep].max()) > _INK / 2:  # with display scaling, a moved window lies between two pixels
        dx, dy = _best([(dx + i / 4, dy + j / 4) for i in range(-3, 4) for j in range(-3, 4)])
    off = _off(dx, dy)
    ink = np.abs(then)[keep]
    ink = ink[ink > _INK]
    wrong = (off > max(_INK * 0.7, _TOLERANCE * float(np.median(ink)) if ink.size else 0.0)) & keep
    if field:
        return float(wrong.sum()) < 0.15 * max(1, ink.size)
    return (
        float(cv2.boxFilter(wrong.astype(np.float32), -1, (_CELL, _CELL), normalize=False, borderType=cv2.BORDER_CONSTANT).max()) <= _STRAY
    )


def is_blank(gray: np.ndarray) -> bool:
    return float(np.abs(_strokes(gray)).max()) < _INK


def alike(image: np.ndarray, look: np.ndarray, spot: Spot, x: int, y: int, score: float = 0.85) -> bool:
    """The same shapes at first sight; what is written there may differ."""
    m = _SHIFT
    left, top = x - spot[0] - m, y - spot[1] - m
    if left < 0 or top < 0 or float(look.std()) < 1.0:
        return False
    here = image[top : top + look.shape[0] + 2 * m, left : left + look.shape[1] + 2 * m]
    if here.shape[0] < look.shape[0] or here.shape[1] < look.shape[1]:
        return False
    return cv2.minMaxLoc(cv2.matchTemplate(_gray(here), look, cv2.TM_CCOEFF_NORMED))[1] >= score


def middle(look: np.ndarray, spot: Spot) -> tuple[np.ndarray, Spot]:
    """The checkbox or icon itself, without the text beside it."""
    left, top = max(0, spot[0] - 14), max(0, spot[1] - 14)
    return look[top : spot[1] + 14, left : spot[0] + 14], (spot[0] - left, spot[1] - top)


def word_of(look: np.ndarray, spot: Spot, columns: Spot) -> tuple[np.ndarray, Spot]:
    """Only the text of a button and a little air around it, to find the button next to other neighbours."""
    left, right = max(0, columns[0] - 7), min(look.shape[1], columns[1] + 7)
    top, bottom = max(0, spot[1] - 12), min(look.shape[0], spot[1] + 12)
    return look[top:bottom, left:right], (spot[0] - left, spot[1] - top)


def same_state(image: np.ndarray, look: np.ndarray, spot: Spot, x: int, y: int) -> bool:
    """An empty checkbox is not a ticked one: the inside of the box is as bright as before."""
    if not (4 <= x < image.shape[1] - 4 and 4 <= y < image.shape[0] - 4):
        return False
    then, now = look[max(0, spot[1] - 4) : spot[1] + 5, max(0, spot[0] - 4) : spot[0] + 5], _gray(image[y - 4 : y + 5, x - 4 : x + 5])
    return abs(float(then.mean()) - float(now.mean())) < 12.0


def blank_near(image: np.ndarray, area: tuple[int, int, int, int], x: int, y: int, taken: Callable[[int, int], bool]) -> Spot | None:
    """The nearest place inside `area` where the pointer covers nothing."""
    left, top = max(0, area[0]), max(0, area[1])
    part = image[top : max(top, area[3]), left : max(left, area[2])]
    size = POINTER + 14
    if part.shape[0] < size or part.shape[1] < size:
        return None
    ink = cv2.boxFilter(
        (np.abs(_strokes(_gray(part))) > _INK / 4).astype(np.float32), -1, (size, size), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    half = size // 2
    ys, xs = np.nonzero(ink[half:-half:8, half:-half:8] < 0.5)
    spots = [(left + int(cx) * 8 + half - POINTER // 2, top + int(cy) * 8 + half - POINTER // 2) for cy, cx in zip(ys, xs, strict=True)]
    spots.sort(key=lambda s: (s[0] - x) ** 2 + (s[1] - y) ** 2)
    return next((s for s in spots if not taken(*s)), None)


def find(
    image: np.ndarray, look: np.ndarray, spot: Spot, area: tuple[int, int, int, int], sure: Callable[[int, int], bool] | None = None
) -> tuple[Spot | None, str]:
    """Where `look` is now inside `area` (left, top, right, bottom): the point, or None and the reason.
    `sure` decides about a candidate; without it, `is_there` does."""
    left, top = max(0, area[0]), max(0, area[1])
    part = image[top : max(top, area[3]), left : max(left, area[2])]
    h, w = look.shape
    if is_blank(look):
        return None, "it looks different, and there is nothing distinctive to look for"
    if part.shape[0] < h or part.shape[1] < w:
        return None, "the window is too small"
    scores = cv2.matchTemplate(_gray(part), look, cv2.TM_CCOEFF_NORMED)
    scores[~np.isfinite(scores)] = 0.0
    hits: list[Spot] = []
    for _ in range(_MAX_CANDIDATES):
        _, best, _, (bx, by) = cv2.minMaxLoc(scores)
        if best < _CANDIDATE:
            break
        at = (left + bx + spot[0], top + by + spot[1])
        if sure(*at) if sure else is_there(image, look, spot, *at):
            hits.append(at)
            if len(hits) > 1:
                return None, SEVERAL
        scores[max(0, by - h // 2) : by + h // 2 + 1, max(0, bx - w // 4) : bx + w // 4 + 1] = 0.0
    return (hits[0], "") if hits else (None, "it looks different now and is nowhere else in the window")
