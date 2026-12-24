"""Finds the place of a recorded click again: by its picture, by the texts beside it, or by its own text."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from . import grounding, landmark, look
from .recorder import unpack

if TYPE_CHECKING:
    from .runtime_replay import ReplayMixin

_ELSE_AFTER_S = 1.5  # then look for the text instead of the picture
_ELSE_AGAIN_S = 1.0

_Point = tuple[int, int]
_Found = tuple[_Point | None, str]  # the place, or why there is none


def unpacked(marks: list[dict]) -> list[dict]:
    return [{**m, **({"picture": unpack(m["png"])} if "png" in m else {})} for m in marks]


class PlaceSearch:
    """Looks for one recorded place until it is there and stands still. `point` or `other` holds the result."""

    def __init__(self, rt: ReplayMixin, note: dict, step: dict) -> None:
        self._rt = rt
        self._note = note
        self._step = step
        self.point: _Point | None = None
        self.other: dict | None = None  # the result of the step that looked for its text instead of the picture

        self._picture, self._spot = unpack(note["look"]["png"]), tuple(note["look"]["spot"])
        self._pointer = tuple(note["look"]["pointer"]) if "pointer" in note["look"] else None
        self._columns = note["look"].get("word")  # where in the picture the label stands
        self._label = str(note.get("label") or "")
        self._marks = unpacked(note.get("marks") or [])
        self._same = note.get("same")  # why its own picture does not say which place it is, if it does not
        if "around" in note:  # always there if `same` is set
            self._around, self._around_at = unpack(note["around"]["png"]), tuple(note["around"]["spot"])

        self._else_at = time.monotonic() + _ELSE_AFTER_S
        self._moved_to: _Point | None = None
        self._is_uncovered = self._is_cleared = False

    def missing(self) -> str:
        """Look once. "" if the search is over, else why the place is not there."""
        frame, rect = self._rt.capture.get_latest(), self._rt._active_app_and_rect({})[1]
        if frame is None or rect is None:
            return "no picture of the window"
        image = frame.image
        x, y = rect["x"] + self._note["at"][0], rect["y"] + self._note["at"][1]
        if not self._is_uncovered:
            self._is_uncovered = True
            if self._uncover(image, rect, x, y):
                return "the pointer is in the way"
        if self._fits(image, rect, x, y):
            self.point = (x, y)
            return ""
        late = time.monotonic() >= self._else_at
        found, why = self._elsewhere(image, rect, late or self._moved_to is not None)
        if found is not None:
            before, self._moved_to = self._moved_to, found
            if before and max(abs(found[0] - before[0]), abs(found[1] - before[1])) <= 1:  # twice: it is not moving any more
                self.point = found
                return ""
            time.sleep(0.12)
            return "the place is still moving"
        self._moved_to = None
        if not self._is_cleared:  # perhaps the pointer lies on it at its new place
            self._is_cleared = True
            self._rt._move_aside([(x, y)], image, _edges(rect))
            return "the pointer may be in the way"
        if late:
            self._else_at = time.monotonic() + _ELSE_AGAIN_S
            if self._took_the_other_way():
                return ""
        what = f"'{self._label}'" if self._label and self._same != "field" else "the place to click"
        return f"{what}: {why or 'something else is written there now'}"

    def _uncover(self, image: np.ndarray, rect: dict, x: int, y: int) -> bool:
        """Move the pointer away if it would hide what is written there. False if it is not in the way."""
        beside = [(x + m["at"][0], y + m["at"][1]) for m in self._marks if self._same]
        tip = self._rt.pointer_near(x, y, look.WIDE)
        on_it = self._pointer is None and self._rt.pointer_near(x, y) is not None
        if not on_it and not (tip is not None and any(hides(x + tip[0] - px, y + tip[1] - py) for px, py in beside)):
            return False
        self._rt._move_aside([(x, y), *beside], image, _edges(rect))
        return True

    def _took_the_other_way(self) -> bool:
        """Run the step that looks for its text, if one was recorded. The text alone would take the first of several."""
        if "else" not in self._note or self._same == "repeated":
            return False
        sent = self._rt.recorder.sent
        expect = {"expect": self._step["expect"]} if "expect" in self._step else {}
        res = self._rt.execute_step({**self._note["else"], **expect})
        if res.get("ok") or self._rt.recorder.sent > sent or res.get("cancelled") or res.get("paused"):
            self.other = res
            return True
        self._rt._batch_guard_checked = False
        return False

    # --- is it this place? ---

    def _is_it(self, image: np.ndarray, x: int, y: int) -> bool:
        sure = look.is_there(image, self._picture, self._spot, x, y, (self._pointer, self._rt.pointer_near(x, y)))
        if not self._label:  # drawn a little differently (another monitor), the text beside it has to confirm it
            return sure or self._same is None and bool(self._marks) and self._is_similar(image, x, y) and self._marks_fit(image, x, y)
        if not (sure or look.alike(image, self._picture, self._spot, x, y)):
            return False
        now = grounding.read_label(*look.cut(image, x, y))[0]
        if sure:  # one digit is hardly any ink; everything else was compared better than reading could
            return not now or re.findall(r"\d+", now) == re.findall(r"\d+", self._label)
        return now == self._label and sum(ch.isalnum() for ch in now) > 1

    def _is_similar(self, image: np.ndarray, x: int, y: int) -> bool:
        middle, at = look.middle(self._picture, self._spot)
        return (
            look.alike(image, self._picture, self._spot, x, y, 0.7)
            and look.alike(image, middle, at, x, y, 0.65)
            and look.same_state(image, self._picture, self._spot, x, y)
        )

    def _marks_fit(self, image: np.ndarray, x: int, y: int) -> bool:
        return self._rt._marks_there(image, self._marks, x, y)

    def _fits(self, image: np.ndarray, rect: dict, x: int, y: int) -> bool:
        if self._same is None:
            return self._is_it(image, x, y)
        if not (rect["x"] <= x < rect["x"] + rect["w"] and rect["y"] <= y < rect["y"] + rect["h"]):
            return False
        is_field = self._same == "field"
        if not (self._is_it(image, x, y) or (self._is_same_field if is_field else self._is_unlabeled)(image, x, y)):
            return False
        if self._marks:
            return self._marks_fit(image, x, y)
        if look.is_blank(self._around) and [rect["w"], rect["h"]] != self._note["around"]["window"]:
            return False
        return look.is_there(image, self._around, self._around_at, x, y, field=is_field)

    def _is_same_field(self, image: np.ndarray, x: int, y: int) -> bool:
        """What is written in it may differ."""
        return look.is_there(image, self._around, self._around_at, x, y, field=True) or look.alike(image, self._picture, self._spot, x, y)

    def _is_unlabeled(self, image: np.ndarray, x: int, y: int) -> bool:
        return not self._label and self._is_similar(image, x, y)

    # --- where else could it be? ---

    def _elsewhere(self, image: np.ndarray, rect: dict, by_reading: bool) -> _Found:
        window = _edges(rect)
        if self._same is None:
            found, why = self._by_its_look(image, window)
            if found is not None or self._label or not self._marks:
                return found, why
        if not self._marks:
            return None, "it looks like other places, and no text next to it tells them apart"
        mark = self._marks[-1]
        found, why = look.find(image, mark["picture"], tuple(mark["spot"]), window) if "picture" in mark else (None, "")
        if found is None and by_reading and why != look.SEVERAL:
            found, why = landmark.find_text(image, mark["label"], window)
        if found is None:
            return None, f"next to it stood '{mark['label']}': {why or 'not found'}"
        at = (found[0] - mark["at"][0], found[1] - mark["at"][1])
        return (at, "") if self._fits(image, rect, *at) else (None, f"next to '{mark['label']}' it looks different now")

    def _by_its_look(self, image: np.ndarray, window: tuple[int, int, int, int]) -> _Found:
        reach = look.SIZE[0]  # menus reach out of their window
        near = (window[0] - reach, window[1] - reach, window[2] + reach, window[3] + reach)
        found, why = look.find(image, self._picture, self._spot, near, self._on(image, self._is_it))
        if found is not None or self._columns is None or len(self._label) < 2:
            return found, why
        word, at = look.word_of(self._picture, self._spot, self._columns)

        def _is_the_word(image: np.ndarray, x: int, y: int) -> bool:
            is_alike = look.alike(image, word, at, x, y)
            return look.is_there(image, word, at, x, y) or is_alike and landmark.reads(image, self._label, x, y)

        return look.find(image, word, at, window, self._on(image, _is_the_word))

    @staticmethod
    def _on(image: np.ndarray, check: Callable[[np.ndarray, int, int], bool]) -> Callable[[int, int], bool]:
        return lambda x, y: check(image, x, y)


def hides(dx: int, dy: int) -> bool:
    """Would a pointer with its tip at (dx, dy) from a text cover part of it?"""
    half_w, half_h = look.SIZE[0] // 2, look.SIZE[1] // 2
    return -half_w - look.POINTER < dx < half_w + 6 and -half_h - look.POINTER < dy < half_h + 6


def _edges(rect: dict[str, Any]) -> tuple[int, int, int, int]:
    return rect["x"], rect["y"], rect["x"] + rect["w"], rect["y"] + rect["h"]
