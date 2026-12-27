"""Point and ask: the user points at something with the mouse, presses a shortcut and writes "what is this?".

The server that the note will go to notes the place at once, because the user moves on while writing. What is there is
looked up as soon as no call is running, and goes to the agent together with the note.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from . import controls, deps, grounding, look
from .capture import CachedFrame
from .quiet import ignored
from .vision import crop_rect, encode_jpeg_base64, roi_edges

if TYPE_CHECKING:
    from .runtime import FastCuRuntime

_PICTURE = (640, 400)  # around the place
_KEPT = 3  # places, for notes that are not read yet
_SAME_PRESS_S = 1.0  # bar and server look for the shortcut separately; a double press can give them different times
_LOCK_WAIT_S = 3.0
_MAX_TITLE = 80


@dataclass
class _Place:
    asked: float
    spot: tuple[int, int]  # on the desktop
    window: dict
    frame: CachedFrame | None
    about: dict[str, Any] | None = None  # None until it is looked up
    picture: dict | None = None


class Pointing:
    def __init__(self, rt: FastCuRuntime) -> None:
        self._rt = rt
        self._places: list[_Place] = []
        self._seen: float | None = None  # the last press this server knows of

    def notice(self) -> None:
        """Called all the time: note where the pointer is if the user has just pressed the shortcut."""
        safety = self._rt.safety
        asked = safety.point_requested_at()
        if self._seen is None or asked <= self._seen:
            self._seen = asked
            return
        self._seen = asked
        if safety.read_status().get("pid") != safety.agent_pid:
            return  # the note will go to another agent
        try:
            spot = self._rt.uinput.cursor()
            if spot is None:
                return
            place = _Place(asked, spot, next(iter(self._rt._windows_at(spot)), {}), self._rt.capture.get_latest())
        except Exception:
            ignored("note where the user points")
            return
        self._places = [*self._places[1 - _KEPT :], place]
        threading.Thread(target=self._look_up_early, args=(place,), name="fast-cu-point", daemon=True).start()

    def _look_up_early(self, place: _Place) -> None:
        """So that the bar can say what it is while the user writes. A running call ends soon, because the user has a note."""
        if self._rt.call_lock.acquire(timeout=_LOCK_WAIT_S):
            try:
                self._look_up(place)
            finally:
                self._rt.call_lock.release()

    def about(self, asked: float) -> tuple[dict, dict | None]:
        """What the user pointed at when they pressed the shortcut at this time, and a picture. The caller holds call_lock."""
        place = min(self._places, key=lambda p: abs(p.asked - asked), default=None)
        if place is None or abs(place.asked - asked) > _SAME_PRESS_S:
            return {"error": "the place is not known; ask the user what they mean"}, None
        self._look_up(place)
        return place.about or {}, place.picture

    def _look_up(self, place: _Place) -> None:
        if place.about is not None:
            return
        win = place.window
        about: dict[str, Any] = {}
        if win:
            about["window"] = {"app_id": str(win.get("app_id") or ""), "title": str(win.get("caption") or "")[:_MAX_TITLE]}
        place.about = about
        try:
            if deps.is_fast_cu_window(win):
                about["error"] = "the user pointed at the fast-cu bar itself; ask them what they mean"
            else:
                self._describe(place, about)
        except Exception:
            ignored("look up what the user points at")
        place.frame = None  # it is big
        self._rt.safety.write_pointed(place.asked, _name(about))

    def _describe(self, place: _Place, about: dict[str, Any]) -> None:
        rt = self._rt
        if place.frame is None and rt._maybe_autostart_stream():
            place.frame = rt.capture.get_latest()
        if place.frame is None:
            about["note"] = "there is no picture of the screen yet: call cu_start_stream, then cu_observe"
            return
        rt._sync_screen_size()
        image = place.frame.image
        x, y = (int(v) for v in rt.uinput.to_capture(*place.spot))
        if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
            about["note"] = "it lies on a monitor that is not captured"
            return
        about.update(x=x, y=y)
        place.picture = _picture(image, x, y)
        if place.window and (hit := controls.at(rt.visible_controls(place.window), x, y)):
            about["control"] = {"role": hit.role, "name": hit.name, **({} if hit.on is None else {"on": hit.on})}
        words, _, around = grounding.read_label(*look.cut(image, x, y))
        if text := words or around:
            about["text"] = text


def _picture(image: np.ndarray, x: int, y: int) -> dict:
    """The surroundings, with a ring around the place."""
    left, top, right, bottom = roi_edges(image.shape[1], image.shape[0], [x - _PICTURE[0] // 2, y - _PICTURE[1] // 2, *_PICTURE])
    part = crop_rect(image, deps.Rect(left, top, right - left, bottom - top)).copy()
    for colour, width in (((255, 255, 255), 6), ((230, 0, 120), 3)):  # visible on every background
        cv2.circle(part, (x - left, y - top), 36, colour, width, cv2.LINE_AA)
    return encode_jpeg_base64(part, quality=80)


def _name(about: dict[str, Any]) -> str:
    """A few words for the bar."""
    window = about.get("window", {})
    return str(about.get("control", {}).get("name") or about.get("text") or window.get("title") or window.get("app_id") or "")


def with_places(rt: FastCuRuntime, notes: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """(the notes for the agent, what they point at, the pictures of it)"""
    messages: list[dict] = []
    places: list[dict] = []
    pictures: list[dict] = []
    for note in notes:
        message = {k: v for k, v in note.items() if k != "point"}
        if note.get("point"):
            about, picture = rt.pointing.about(float(note["point"]))
            message["pointed_at"] = len(places)
            places.append(about)
            if picture is not None:
                pictures.append(picture)
        messages.append(message)
    return messages, places, pictures
