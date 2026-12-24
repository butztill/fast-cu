"""FastCuRuntime: shared state, the input gate and the confirmation. Everything else lives in the runtime_* mixins."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__, controls, deps, grounding, kwin_bridge, look, settings
from .accessibility import share_controls
from .atspi_tree import AtSpiCache
from .batch_helpers import window_hit
from .capture import PipeWireFrameCache
from .eis_input import EisPointer
from .fast_start import EpochController, PrefetchManager
from .icons import IconStore
from .input_ctrl import UInputController
from .policy import MODIFIERS, Denied, Policy, is_browser, is_enter, key_names
from .recorder import Recorder, read
from .runtime_batch import BatchMixin
from .runtime_click import ClickMixin
from .runtime_observe import ObserveMixin
from .runtime_replay import ReplayMixin
from .runtime_steps import StepMixin
from .runtime_text import TextMixin
from .runtime_tools import ToolMixin
from .safety import GHOST_CURSOR_PX, SafetyGuard
from .servo import CausalCorrelator
from .skills import SkillStore
from .ui_map import UiMapStore
from .watch import Watchers

_SEARCH_LABEL = r"\W*(?:\w\s)?(?:search|such(?:e|en|begriff)|durchsuchen)\b"
_FOCUS_SEARCH = [key_names(c) for c in ("ctrl+l", "alt+d", "ctrl+t", "ctrl+k", "ctrl+f")]
_EDIT_KEYS = [key_names(c) for c in ("ctrl+a", "ctrl+v", "backspace", "delete", "home", "end")]
_SEARCH_FIELD_TTL_S = 30.0
_LOWER = 14  # pixels; the tip is then below a line of text and still inside its button
_READ_W, _READ_H = look.SIZE  # around the pointer, to recognise the button under it
_CONTROLS_MAX_S = 0.4  # programs that answer slowly are read only in part
_USER_WAIT_S = 20.0  # then the call returns, because MCP clients give up on calls that take too long


class FastCuRuntime(ObserveMixin, ClickMixin, TextMixin, StepMixin, ToolMixin, BatchMixin, ReplayMixin):
    """Shared runtime state across MCP tool calls."""

    def __init__(self) -> None:
        try:
            target_fps = int(os.environ.get("FAST_CU_FPS", "144"))
        except ValueError:
            target_fps = 144
        self.capture = PipeWireFrameCache(target_fps=target_fps)
        self._controls_shared = False
        self.atspi = AtSpiCache(self._element_bounds)
        self.uinput = UInputController()
        self.uinput.set_cursor_provider(deps.cursor_pos_kwin, deps.wait_cursor_pos_update)
        self.uinput._get_cursor_seq = kwin_bridge.cursor_seq
        self.eis = EisPointer()
        self.uinput.set_eis_backend(self.eis)
        self.policy = Policy.load()
        self.uinput.gate = self._gate
        self._approved = False
        self._under_pointer: tuple[int, int, np.ndarray, tuple[int, int]] | None = (
            None  # where the pointer went, and how it looked there before
        )
        self._search_field: tuple[str, float] | None = None  # browser app_id, when its address/search field got focus
        self.call_lock = threading.Lock()  # one source of input at a time: a tool call or a watcher
        self.watchers = Watchers(self, lambda: deps.active_window_kwin())
        self.skills = SkillStore()
        self.recorder = Recorder(self)
        self.icons = IconStore()
        self.ui_map = UiMapStore()
        self.safety = SafetyGuard()
        self.safety.agent_pid = os.getpid()
        self.epoch = EpochController(self.safety.is_paused)
        self.prefetch = PrefetchManager(self.epoch)
        self._active_epoch: int | None = None
        self.correlator = CausalCorrelator()
        self._busy = False
        self._call_running = False  # a tool call that a note may stop
        self.delivered_notes: list[dict] = []
        self.last_note: dict | None = None  # as sent to the agent
        self.note_read_after = 0.0  # no input before this moment, see rpc._not_now
        self._last_sent_frame: np.ndarray | None = None
        self._last_obs_meta: dict[str, Any] = {"offset": (0, 0), "scale": 1.0}
        self._anchors: dict[str, tuple[int, int]] = {}
        self._in_batch_clip: bool = False
        self._batch_saved_clip: Any = None
        self._last_marks: dict[int, dict] = {}
        self._prev_tree_nodes: list = []
        self._batch_require_window = ""
        self._call_require_window = ""

    def user_wants_stop(self) -> bool:
        """The user wrote a note, or is writing one: the running call has to end now."""
        if not (self._busy or self._call_running):
            return False
        return self.safety.notes_waiting() or (self._busy and self.safety.holding())

    def stop_for_user(self, reason: str) -> None:
        self.epoch.cancel(reason)
        self.prefetch.clear()
        try:
            self.uinput.release_all()
        except Exception:
            pass

    def wait_for_user(self) -> str:
        """Block while the user is busy. Returns "" when they are done, otherwise what they are still doing."""
        stopped = self._cancel_check(self.epoch.current_epoch)
        deadline = time.monotonic() + _USER_WAIT_S
        shown = 0.0
        while why := self.safety.user_busy():
            if self.safety.notes_waiting() or stopped() or time.monotonic() >= deadline:
                return why
            if time.monotonic() - shown > 1.0:  # the overlay shows recent states only
                self.safety.write_status("waiting", why)
                shown = time.monotonic()
            time.sleep(0.05)
        return ""

    def _resolve_point(self, args: dict) -> tuple[int, int] | None:
        """Resolve anchor+dx/dy, absolute x/y, or zero-math crop-relative rx/ry."""
        anchor_name = args.get("anchor")
        if anchor_name and anchor_name in self._anchors:
            ax, ay = self._anchors[anchor_name]
            return (ax + int(args.get("dx", 0)), ay + int(args.get("dy", 0)))
        if args.get("x") is not None and args.get("y") is not None:
            return (int(args["x"]), int(args["y"]))
        if args.get("rx") is not None and args.get("ry") is not None:
            ox, oy = self._last_obs_meta.get("offset", (0, 0))
            sc = float(self._last_obs_meta.get("scale", 1.0) or 1.0)
            ax = int(round(ox + float(args["rx"]) / sc))
            ay = int(round(oy + float(args["ry"]) / sc))
            return (ax, ay)
        return None

    def _emit_cursor_event(self, x: int, y: int, kind: str = "move") -> None:
        """Write lightweight ghost-cursor state for overlay.py (never fails, ~0.05 ms)."""
        try:
            p = Path.home() / ".cache" / "fast-cu" / "cursor_state.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(
                json.dumps({"x": int(x), "y": int(y), "kind": str(kind), "ts": time.time()}),
                encoding="utf-8",
            )
            os.replace(tmp, p)
        except Exception:
            pass

    def _active_window(self) -> dict:
        aw = deps.active_window_kwin() or {}
        if isinstance(aw.get("window"), dict):
            aw = aw["window"]
        return aw

    def _active_names(self) -> tuple[str, str]:
        aw = self._active_window()
        return str(aw.get("app_id") or ""), str(aw.get("desktop") or "")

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
                while (now := self.capture.get_latest()) is cached and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.05)  # the button may light up
                now = self.capture.get_latest() or now
                picture, at = look.cut(now.image, x, y)
                text = f"{self._read_at(x, y)}\n{grounding.read_label(picture, at)[2]}"
                self._under_pointer = (x, y, picture, at)
            finally:
                self.uinput.move_to(*tip)
        return text

    def pointer_at(self) -> tuple[int, int] | None:
        """The pointer's tip in the picture of the screen."""
        spot = self.uinput.cursor()
        if spot is None:
            return None
        x, y = self.uinput.to_capture(*spot)
        return int(x), int(y)

    def pointer_near(self, x: int, y: int, size: tuple[int, int] = look.SIZE) -> tuple[int, int] | None:
        """The pointer's tip, counted from (x, y), if it is in the picture that `look.cut` takes there."""
        tip = self.pointer_at()
        if tip is None:
            return None
        dx, dy = tip[0] - x, tip[1] - y
        w, h = size
        return (dx, dy) if -w // 2 - look.POINTER < dx < w // 2 + 6 and -h // 2 - look.POINTER < dy < h // 2 + 6 else None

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
            pid, name = self.atspi.owner(node)
            table = deps.window_table_kwin()
            theirs = [w for w in (table[0] if table else deps.list_windows_kwin()) if pid and w.get("pid") == pid and w.get("target", True)]
            theirs = theirs or [{**({"app_id": name} if name else win), "pid": pid}]
            for w in theirs:
                self._refuse(w)
            win = theirs[0]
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
        if risk:
            if spot is None:
                self._confirm(risk, app)
                return
            at = tuple(int(v) for v in ((x, y) if x is not None and y is not None else self.uinput.to_capture(*spot)))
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

    def _active_app_and_rect(self, step: dict) -> tuple[str, dict | None]:
        aw = deps.active_window_kwin() or {}
        if isinstance(aw.get("window"), dict):
            aw = aw["window"]
        app_id = str(step.get("app_id") or aw.get("app_id") or "global")
        win_rect: dict | None = None
        if aw.get("w") and aw.get("h"):
            self._sync_screen_size()  # without the monitor layout the rect lands on other windows
            cached = self.capture.get_latest()
            if cached is not None and cached.width > 0 and cached.height > 0:
                try:
                    wrect = deps.window_rect_in_capture(
                        aw,
                        cached.width,
                        cached.height,
                        (self.uinput._offset_x, self.uinput._offset_y),
                        (self.uinput._logical_w, self.uinput._logical_h),
                    )
                    if wrect and len(wrect) == 4 and int(wrect[2]) > 0 and int(wrect[3]) > 0:
                        win_rect = {"x": int(wrect[0]), "y": int(wrect[1]), "w": int(wrect[2]), "h": int(wrect[3])}
                except Exception:
                    win_rect = None
            if win_rect is None:
                win_rect = {"x": int(aw["x"]), "y": int(aw["y"]), "w": int(aw["w"]), "h": int(aw["h"])}
        return app_id, win_rect

    def _sync_screen_size(self) -> None:
        f = self.capture.get_latest()
        if f is None:
            return
        if self.uinput._layout_detected and self.uinput._capture_w == f.width and self.uinput._capture_h == f.height:
            return
        if not self.uinput.detect_kde_layout(f.width, f.height, self.capture.stream_position):
            self.uinput.set_screen_size(f.width, f.height)

    def _element_bounds(self, pid: int, title: str, box: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
        """An element's place in the captured picture. `box` counts from the surface its window is drawn on.
        None if it is not clear which window that is."""
        wins = [
            w for w in (deps.window_table_kwin() or ([], 0.0))[0] if pid and w.get("pid") == pid and w.get("target") and w.get("surface")
        ]
        if len(wins) > 1:
            title = " ".join(title.split())  # KWin also shortens repeated spaces
            wins = [w for w in wins if title and " ".join(str(w.get("caption") or "").split()).startswith(title)]
        if len(wins) != 1:
            return None
        self._sync_screen_size()
        left, top = wins[0]["surface"][0] + box[0], wins[0]["surface"][1] + box[1]
        (x0, y0), (x1, y1) = self.uinput.to_capture(left, top), self.uinput.to_capture(left + box[2], top + box[3])
        return x0, y0, x1 - x0, y1 - y0

    def visible_controls(self) -> list[controls.Control]:
        """The visible buttons, boxes and fields of the active window, [] if its program does not tell them."""
        if settings.load().controls and not self._controls_shared:
            self._controls_shared = True  # once is enough, also if it fails
            try:
                share_controls(True)  # it does not outlive a logout
            except Exception:
                pass
        win = self._active_window()
        app = str(win.get("app_id") or "")
        if not app or not self.atspi.available:
            return []
        return controls.from_nodes(
            self.atspi.snapshot(app_filter=app, pid=int(win.get("pid") or 0), max_nodes=1500, max_s=_CONTROLS_MAX_S, visible_only=True)
        )

    def _cancel_check(self, epoch: int | None = None):
        """Return a fast cancel predicate True on PAUSE or stale/cancelled epoch."""
        eff_epoch = self._active_epoch if epoch is None else epoch
        return self.epoch.cancel_checker(eff_epoch)

    def _check_active_epoch(self, kind: str = "step", detail: str = "") -> dict | None:
        """Return an abort dict if the currently bound epoch was superseded/cancelled."""
        eff = self._active_epoch
        if eff is None:
            return None
        if self.epoch.is_stale(eff):
            return self.epoch.abort_dict(eff, kind=kind, detail=detail)
        return None

    def status(self) -> dict:
        return {
            "version": __version__,
            "paused": self.safety.is_paused(),
            "pause_file": str(self.safety.pause_file),
            "background_routes": ["atspi", "dbus"],
            "policy": {
                "file": self.policy.path or "defaults",
                "error": self.policy.broken() or "",
                "confirm": self.policy.confirm,
                "apps_set_by_user": self.policy.apps,
            },
            "pipewire": self.capture.status(),
            "uinput": self.uinput.status(),
            "eis": self.eis.status(),
            "atspi_available": self.atspi.available,
            "atspi_error": self.atspi.error or "",
            "tesseract_available": deps.tesseract_available(),
            "saved_skills": len(self.skills.list_skills()),
            "saved_icons": len(self.icons.list_icons()),
            "saved_ui_entries": sum(len(v) for v in self.ui_map._data.values()),
            "local_vlm": deps.vlm_status(),
            "app_latencies_ema_ms": self.correlator.snapshot(),
            "fast_start": self.epoch.snapshot(),
        }
