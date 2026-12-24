"""The gate that every input passes: what the user's rules refuse, and what the user is asked first."""

from __future__ import annotations

import os
import re
import time
from dataclasses import replace
from typing import Any

import numpy as np

from . import deps, grounding, look
from .batch_helpers import window_hit
from .policy import MODIFIERS, Denied, is_browser, is_enter, key_names
from .quiet import ignored
from .recorder import read
from .runtime_base import RuntimeBase
from .safety import GHOST_CURSOR_PX

_SEARCH_LABEL = r"\W*(?:\w\s)?(?:search|such(?:e|en|begriff)|durchsuchen)\b"
_FOCUS_SEARCH = [key_names(c) for c in ("ctrl+l", "alt+d", "ctrl+t", "ctrl+k", "ctrl+f")]
_EDIT_KEYS = [key_names(c) for c in ("ctrl+a", "ctrl+v", "backspace", "delete", "home", "end")]
_SEARCH_FIELD_TTL_S = 30.0
_LOWER = 14  # pixels; the tip is then below a line of text and still inside its button
_READ_W, _READ_H = look.SIZE  # around the pointer, to recognise the button under it


class GateMixin(RuntimeBase):
    """Raises Denied before anything is sent."""

    def _refuse(self, win: dict, where: str = "") -> None:
        """Raise Denied if the agent may not touch this window, or the window whose dialog or menu it is."""
        if deps.is_fast_cu_window(win):
            raise Denied(f"{where}the fast-cu bar and its settings belong to the user; ask them if they are in the way")
        why = self.policy.blocked(str(win.get("app_id") or ""), str(win.get("desktop") or ""))
        for parent in win.get("parents") or []:
            if why or not any(parent.values()):
                break
            why = replace(self.policy, allow_apps=[]).blocked(parent["app_id"], parent["desktop"])
        if why:
            raise Denied(where + why)

    def _windows_at(self, spot: tuple[float, float]) -> list[dict]:
        """The window that a click at this logical position lands in. Empty: the desktop, or KWin does not answer."""
        if (table := deps.window_table_kwin()) is not None:
            wins = sorted((w for w in table[0] if w["shown"]), key=lambda w: w["stack"], reverse=True)
        else:  # the stacking order is unknown: take every window there
            wins = [w for w in deps.list_windows_kwin() if not w.get("minimized")]
        hits = [
            w
            for w in wins
            if w["x"] <= spot[0] < w["x"] + w["w"]
            and w["y"] <= spot[1] < w["y"] + w["h"]
            # the ghost cursor lets clicks through
            and not ((w["w"], w["h"]) == (GHOST_CURSOR_PX, GHOST_CURSOR_PX) and deps.is_fast_cu_window(w))
        ]
        return hits[:1] if table is not None else hits

    def _refuse_raising(self, query: str) -> None:
        """Bringing a never-touch window to the front is touching it. `query` is as for require_window."""
        table = deps.window_table_kwin()
        want = query.lower().removeprefix("title:").strip()
        hits = [w for w in (table[0] if table else []) if w.get("target") and want in f"{w['app_id']} {w['caption']}".lower()]
        reasons = [self.policy.blocked(w["app_id"], str(w.get("desktop") or "")) for w in hits]
        if hits and all(reasons):
            raise Denied(reasons[0])

    def _read_at(self, x: int, y: int) -> str:
        """The text under a point of the captured picture; icon-only buttons stay unrecognised."""
        cached = self.capture.get_latest()
        if cached is None or not (0 <= x < cached.image.shape[1] and 0 <= y < cached.image.shape[0]):
            return ""
        text = str(grounding.ocr_read_text(cached.image, roi=[x - _READ_W // 2, y - _READ_H // 2, _READ_W, _READ_H]).get("text", ""))
        return text if text.strip() else grounding.read_label(*look.cut(cached.image, x, y))[2]

    def _remember_place(self, kind: str, x: int | None, y: int | None, dx: int, dy: int) -> None:
        """Keep how a place looks before the pointer covers what is written there."""
        cached, tip = self.capture.get_latest(), self.pointer_at()
        if kind == "move" and x is None and tip is not None:
            x, y = tip[0] + int(dx), tip[1] + int(dy)
        if kind not in ("move", "click") or x is None or y is None or cached is None:
            return
        x, y = int(x), int(y)
        if self.pointer_near(x, y) is not None or self._still_remembered(x, y):
            return
        try:
            picture, at = look.cut(cached.image, x, y)
        except Exception:  # only an extra look; the action is judged by the picture of the moment anyway
            ignored("cut out the picture under the pointer")
            return
        if picture is not None:
            self._under_pointer = (x, y, picture, at)

    def _still_remembered(self, x: int, y: int) -> bool:
        """Is this about the remembered place, and does it look as before, apart from the pointer?"""
        cached = self.capture.get_latest()
        if self._under_pointer is None or cached is None:
            return False
        px, py, picture, at = self._under_pointer
        if abs(px - x) > _READ_W // 4 or abs(py - y) > _READ_H // 2:
            return False
        return look.is_there(cached.image, picture, at, px, py, (None, self.pointer_near(px, py))) or look.alike(
            cached.image, picture, at, px, py, 0.7
        )

    def _read_under_pointer(self, x: int, y: int) -> str:
        """The text that the pointer hides at (x, y), from the picture before it came."""
        if self._under_pointer is None:
            return ""
        _, _, picture, at = self._under_pointer
        return f"{read(picture)}\n{grounding.read_label(picture, at)[2]}"

    def _read_uncovered(self, x: int, y: int) -> str:
        """Nobody saw what the pointer hides, for example because the user put it there. Lower it a little, which leaves
        it on the same button or menu entry, read, and put it back."""
        tip, cached = self.pointer_at(), self.capture.get_latest()
        if tip is None or cached is None or self.uinput._held_rel_btns or self.pointer_near(x, y) is None or tip[1] >= y + _LOWER:
            return ""
        down = min(y + _LOWER, cached.image.shape[0] - 1)
        with self.recorder.unnoticed():
            self.uinput.move_to(tip[0], down)
            try:
                deadline = time.monotonic() + 0.25
                while self.capture.get_latest() is cached and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.05)  # the button may light up
                picture, at = look.cut((self.capture.get_latest() or cached).image, x, y)
                text = f"{self._read_at(x, y)}\n{grounding.read_label(picture, at)[2]}"
                if picture is not None:
                    self._under_pointer = (x, y, picture, at)
            finally:
                self.uinput.move_to(*tip)
        return text

    def _gate(self, kind: str, *args: Any, **target: Any) -> None:
        """Every input passes here; raises Denied."""
        self._check_input(kind, *args, **target)
        if kind == "key" or self.uinput._held_ui_keys:
            self.safety.mark_agent_key()
        self.recorder.on_input(kind, *args, **target)

    def _check_input(
        self,
        kind: str,
        x: int | None = None,
        y: int | None = None,
        dx: int = 0,
        dy: int = 0,
        combo: str = "",
        button: str = "left",
        label: str = "",
        node: Any = None,
        nested: bool = False,
    ) -> None:
        """Raises Denied. Rules come from the user's policy and settings, never from tool arguments.

        x/y/dx/dy as in input_ctrl._gated; `node` is an accessibility element that is pressed without the pointer.
        """
        self.policy.refresh()
        win = self._active_window()
        self._refuse(win)
        if deps.confirm_pending_elsewhere():
            raise Denied("a confirmation dialog of another fast-cu instance is open")
        spot = None
        if node is not None:
            win = self._refuse_owner(node, win)
        elif kind in ("click", "drag", "scroll"):
            spot = self.uinput._to_logical(x, y) if x is not None and y is not None else self.uinput.cursor()
            if spot is not None:
                landed = self._refuse_at(spot, dx, dy)
                self._refuse_other_window(landed, win)
                win = landed or win
        app, desktop = str(win.get("app_id") or ""), str(win.get("desktop") or "")
        self._remember_place(kind, x, y, dx, dy)
        if nested or self._approved or not self.policy.asks(app, desktop):
            return
        risk = None
        if kind == "key":
            held = {n for n in MODIFIERS if getattr(self.uinput._ecodes, n, None) in self.uinput._held_ui_keys}
            risk = self.policy.key_risk(combo, app, held, desktop) or (self._enter_risk(app) if is_enter(combo) else None)
            self._track_focus_key(combo, app)
        elif button == "left" and (kind == "click" or kind == "drag" and abs(dx) <= _READ_W // 2 and abs(dy) <= _READ_H // 2):
            # a drag this short may start and end on the same button, which is a click
            if not label and spot is not None:
                place = tuple(int(v) for v in ((x, y) if x is not None and y is not None else self.uinput.to_capture(*spot)))
                label = self._read_at(*place)
                risk = self.policy.text_risk(label)
                if not risk and self._still_remembered(*place):
                    risk = self.policy.text_risk(self._read_under_pointer(*place))
                elif not risk:
                    risk = self.policy.text_risk(self._read_uncovered(*place))
            else:
                risk = self.policy.text_risk(label)
        if kind == "click":
            is_search = button == "left" and is_browser(app) and re.match(_SEARCH_LABEL, label, re.IGNORECASE)
            self._search_field = (app, time.monotonic()) if is_search else None
        if risk and spot is None:
            self._confirm(risk, app)
        elif risk and spot is not None:
            self._confirm_at(risk, app, spot, x, y, dx, dy)

    def _refuse_owner(self, node: Any, active: dict) -> dict:
        """Check all windows of the program that the element belongs to. Returns the first."""
        pid, name = self.atspi.owner(node)
        table = deps.window_table_kwin()
        theirs = [w for w in (table[0] if table else deps.list_windows_kwin()) if pid and w.get("pid") == pid and w.get("target", True)]
        theirs = theirs or [{**({"app_id": name} if name else active), "pid": pid}]
        for w in theirs:
            self._refuse(w)
        return theirs[0]

    def _confirm_at(self, risk: str, app: str, spot: tuple[int, int], x: int | None, y: int | None, dx: int, dy: int) -> None:
        """Ask the user, then make sure that the yes still fits: the same place, and it looks the same."""
        px, py = (x, y) if x is not None and y is not None else self.uinput.to_capture(*spot)
        at = int(px), int(py)
        asked_about = self._picture_of(*at)
        self._confirm(risk, app)
        self._still_there(spot, dx, dy, app)
        self._still_looks(at, asked_about)
        if x is None and (tip := self.pointer_at()) is not None and max(abs(tip[0] - at[0]), abs(tip[1] - at[1])) > 2:
            with self.recorder.unnoticed():  # the user's hand took it to the question
                self.uinput.move_to(*at)

    def _refuse_at(self, spot: tuple[float, float], dx: int = 0, dy: int = 0) -> dict | None:
        """Refuse a pointer action that starts, or drops something, where the agent may not go. Returns the window at the start, if known."""
        first = None
        stacked = deps.window_table_kwin() is not None
        ui = self.uinput
        for end in [spot, (spot[0] + dx * ui._logical_w / ui._capture_w, spot[1] + dy * ui._logical_h / ui._capture_h)][
            : 2 if dx or dy else 1
        ]:
            for w in self._windows_at(end):
                self._refuse(w, "" if w.get("active") else "nothing was sent, another window lies at that position: ")
                first = first or (w if stacked and end is spot else None)
        return first

    def _refuse_other_window(self, landed: dict | None, active: dict) -> None:
        """With require_window, the pointer may not act in another app's window that lies beside or over the required one.
        Menus count as the window that opened them, and panels, the desktop and dialogs of the active window stay open."""
        want = self._batch_require_window or self._call_require_window
        if not want or not landed or not landed.get("target") or landed.get("active") or window_hit(want, landed):
            return
        app = str(landed.get("app_id") or "")
        if app and app != active.get("app_id") and not any(p["app_id"] == active.get("app_id") for p in landed.get("parents") or []):
            raise Denied(
                f"nothing was sent: a window of '{app}' lies at that position, not '{want}'. Pass the window you mean as require_window"
            )

    def _still_there(self, spot: tuple[float, float], dx: int, dy: int, app: str) -> None:
        """After the user said yes: the same app must still lie there. The dialog itself needs a moment to go."""
        deadline = time.monotonic() + 1.0
        while (now := self._refuse_at(spot, dx, dy)) is not None and str(now.get("app_id") or "") != app:
            if time.monotonic() > deadline:
                raise Denied(f"another window lies there now ({now.get('app_id')}); nothing was sent")
            time.sleep(0.02)

    def _picture_of(self, x: int, y: int) -> tuple[np.ndarray, tuple[int, int], tuple[int, int] | None] | None:
        """(picture, where the point lies in it, the pointer's tip counted from the point)"""
        cached = self.capture.get_latest()
        if cached is None:
            return None
        picture, at = look.cut(cached.image, x, y)
        return None if picture is None else (picture, at, self.pointer_near(x, y))

    def _still_looks(self, place: tuple[int, int], asked_about: tuple | None) -> None:
        """A question takes the focus, which closes an open menu; the click would hit what lies behind it."""
        if asked_about is None:
            return
        picture, at, tip = asked_about
        deadline = time.monotonic() + 1.0
        while (cached := self.capture.get_latest()) is not None:
            if look.is_there(cached.image, picture, at, *place, (tip, self.pointer_near(*place))) or look.alike(
                cached.image, picture, at, *place, 0.7
            ):
                return
            if time.monotonic() > deadline:
                raise Denied(
                    "the user said yes, but the place looks different now (a menu closes when the question opens); nothing was sent. "
                    "Do not repeat it the same way: use a button or a key for it, or ask the user to do this step"
                )
            time.sleep(0.02)

    def _track_focus_key(self, combo: str, app: str) -> None:
        keys = key_names(combo)
        if keys in _FOCUS_SEARCH and is_browser(app):
            self._search_field = (app, time.monotonic())
        elif keys not in _EDIT_KEYS:
            self._search_field = None

    def _enter_risk(self, app: str) -> str | None:
        """Enter in a browser: opening an address or searching is fine, otherwise judge what the page offers."""
        if not is_browser(app):
            return None
        field = self._search_field
        if field and field[0] == app and time.monotonic() - field[1] < _SEARCH_FIELD_TTL_S:
            return None
        aw = deps.active_window_kwin() or {}
        if isinstance(aw.get("window"), dict):
            aw = aw["window"]
        phrases: list[str] = []
        if (cached := self.capture.get_latest()) is not None:
            image = cached.image
            _, r = self._active_app_and_rect({})
            if r:
                x, y = max(0, r["x"]), max(0, r["y"])
                image = image[y : max(y, r["y"] + r["h"]), x : max(x, r["x"] + r["w"])]
            if image.size:
                phrases = grounding.read_phrases(np.ascontiguousarray(image))
        return self.policy.page_risk(phrases, str(aw.get("caption") or ""))

    @staticmethod
    def _window_identity() -> tuple | None:
        """The exact active window: several windows share an app_id (three terminals), so app_id alone is not enough."""
        w = next((w for w in deps.list_windows_kwin() if w.get("active")), None) or deps.active_window_kwin()
        if isinstance(w, dict) and isinstance(w.get("window"), dict):
            w = w["window"]
        return tuple(w.get(k) for k in ("app_id", "pid", "caption", "x", "y", "w", "h")) if w else None

    @staticmethod
    def _same_window(a: tuple | None, b: tuple | None) -> bool:
        if not a or not b:
            return a == b
        # shortcut: geometry may jitter by a pixel under fractional scaling; a KWin window id would be exact
        return a[:3] == b[:3] and all(abs((p or 0) - (q or 0)) <= 4 for p, q in zip(a[3:], b[3:], strict=True))

    def _confirm(self, action: str, app: str) -> None:
        before = self._window_identity()
        asked_in = self.epoch.current_epoch
        self.uinput.release_all()
        busy, self._busy = self._busy, False  # the user moving the mouse to the dialog is not a takeover
        self.safety.write_status("confirm", action, busy=False)
        try:
            deps.CONFIRM_LOCK.parent.mkdir(parents=True, exist_ok=True)
            deps.CONFIRM_LOCK.write_text(str(os.getpid()))
            allowed = deps.ask_user(f"The agent wants to {action} in '{app or 'unknown window'}'.", self.policy.confirm_timeout_s)
        finally:
            deps.CONFIRM_LOCK.unlink(missing_ok=True)
            self._busy = busy
            self.safety.write_status("confirm", action, busy=busy)
        if not allowed:
            raise Denied(f"the user did not allow to {action} (denied, timed out, or zenity is missing). Do not retry; ask the user.")
        after = self._window_identity()
        if before and before[2] and not self._same_window(before, after):
            deps.focus_window_kwin(str(before[2]), force=True)  # by caption: raising by app_id could pick a sibling window
            after = self._window_identity()
        if not self._same_window(before, after):
            raise Denied(f"the '{app}' window that was asked about is no longer the active one; nothing was sent")
        if self.safety.check() is not None:
            raise Denied("paused while waiting for confirmation")
        if self.epoch.is_stale(asked_in):
            raise Denied("cancelled while waiting for confirmation")
