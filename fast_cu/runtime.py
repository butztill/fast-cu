"""FastCuRuntime: shared state, the input gate and the confirmation. Everything else lives in the runtime_* mixins."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import __version__, deps, grounding, kwin_bridge
from .atspi_tree import AtSpiCache
from .capture import PipeWireFrameCache
from .eis_input import EisPointer
from .fast_start import EpochController, PrefetchManager
from .icons import IconStore
from .input_ctrl import UInputController
from .policy import MODIFIERS, Denied, Policy, is_browser, is_enter, key_names
from .runtime_batch import BatchMixin
from .runtime_click import ClickMixin
from .runtime_observe import ObserveMixin
from .runtime_steps import StepMixin
from .runtime_text import TextMixin
from .runtime_tools import ToolMixin
from .safety import SafetyGuard
from .servo import CausalCorrelator
from .skills import SkillStore
from .ui_map import UiMapStore
from .watch import Watchers

_SEARCH_LABEL = r"\W*(?:\w\s)?(?:search|such(?:e|en|begriff)|durchsuchen)\b"
_FOCUS_SEARCH = [key_names(c) for c in ("ctrl+l", "alt+d", "ctrl+t", "ctrl+k", "ctrl+f")]
_EDIT_KEYS = [key_names(c) for c in ("ctrl+a", "ctrl+v", "backspace", "delete", "home", "end")]
_SEARCH_FIELD_TTL_S = 30.0
_USER_WAIT_S = 20.0  # then the call returns, because MCP clients give up on calls that take too long


class FastCuRuntime(ObserveMixin, ClickMixin, TextMixin, StepMixin, ToolMixin, BatchMixin):
    """Shared runtime state across MCP tool calls."""

    def __init__(self) -> None:
        try:
            target_fps = int(os.environ.get("FAST_CU_FPS", "144"))
        except ValueError:
            target_fps = 144
        self.capture = PipeWireFrameCache(target_fps=target_fps)
        self.atspi = AtSpiCache()
        self.uinput = UInputController()
        self.uinput.set_cursor_provider(deps.cursor_pos_kwin, deps.wait_cursor_pos_update)
        self.uinput._get_cursor_seq = kwin_bridge.cursor_seq
        self.eis = EisPointer()
        self.uinput.set_eis_backend(self.eis)
        self.policy = Policy.load()
        self.uinput.gate = self._gate
        self._approved = False
        self._search_field: Optional[tuple[str, float]] = None  # browser app_id, when its address/search field got focus
        self.call_lock = threading.Lock()  # one source of input at a time: a tool call or a watcher
        self.watchers = Watchers(self, lambda: deps.active_window_kwin())
        self.skills = SkillStore()
        self.icons = IconStore()
        self.ui_map = UiMapStore()
        self.safety = SafetyGuard()
        self.safety.agent_pid = os.getpid()
        self.epoch = EpochController(self.safety.is_paused)
        self.prefetch = PrefetchManager(self.epoch)
        self._active_epoch: Optional[int] = None
        self.correlator = CausalCorrelator()
        self._busy = False
        self._call_running = False  # a tool call that a note may stop
        self.delivered_notes: list[dict] = []
        self.last_note: Optional[dict] = None  # as sent to the agent
        self.note_read_after = 0.0  # no input before this moment, see rpc._not_now
        self._last_sent_frame: Optional[np.ndarray] = None
        self._last_obs_meta: dict[str, Any] = {"offset": (0, 0), "scale": 1.0}
        self._anchors: dict[str, tuple[int, int]] = {}
        self._in_batch_clip: bool = False
        self._batch_saved_clip: Optional[str] = None
        self._last_marks: dict[int, dict] = {}
        self._prev_tree_nodes: list = []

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

    def _resolve_point(self, args: dict) -> Optional[tuple[int, int]]:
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

    def _active_app_id(self) -> str:
        aw = deps.active_window_kwin() or {}
        if isinstance(aw.get("window"), dict):
            aw = aw["window"]
        return str(aw.get("app_id") or "")

    def _gate(self, kind: str, **target: Any) -> None:
        """Every input passes here; raises Denied."""
        self._check_input(kind, **target)
        self.safety.mark_agent_input(key=kind == "key" or bool(self.uinput._held_ui_keys))

    def _check_input(self, kind: str, x: Optional[int] = None, y: Optional[int] = None, combo: str = "", button: str = "left", label: str = "") -> None:
        """Raises Denied. Settings come from the user's policy file, never from tool arguments."""
        app = self._active_app_id()
        if why := self.policy.blocked(app):
            raise Denied(why)
        if deps.confirm_pending_elsewhere():
            raise Denied("a confirmation dialog of another fast-cu instance is open")
        if not self.policy.confirm or self._approved:
            return
        risk = None
        if kind == "key":
            held = {n for n in MODIFIERS if getattr(self.uinput._ecodes, n, None) in self.uinput._held_ui_keys}
            risk = self.policy.key_risk(combo, app, held) or (self._enter_risk(app) if is_enter(combo) else None)
            self._track_focus_key(combo, app)
        elif kind == "click" and button == "left":
            if not label and x is not None and y is not None and (cached := self.capture.get_latest()) is not None:
                # read what is under the pointer ourselves; icon-only buttons stay unrecognised
                label = str(grounding.ocr_read_text(cached.image, roi=[int(x) - 90, int(y) - 18, 180, 36]).get("text", ""))
            risk = self.policy.text_risk(label)
        if kind == "click":
            is_search = button == "left" and is_browser(app) and re.match(_SEARCH_LABEL, label, re.IGNORECASE)
            self._search_field = (app, time.monotonic()) if is_search else None
        if risk:
            self._confirm(risk, app)

    def _track_focus_key(self, combo: str, app: str) -> None:
        keys = key_names(combo)
        if keys in _FOCUS_SEARCH and is_browser(app):
            self._search_field = (app, time.monotonic())
        elif keys not in _EDIT_KEYS:
            self._search_field = None

    def _enter_risk(self, app: str) -> Optional[str]:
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
                image = image[y:max(y, r["y"] + r["h"]), x:max(x, r["x"] + r["w"])]
            if image.size:
                phrases = grounding.read_phrases(np.ascontiguousarray(image))
        return self.policy.page_risk(phrases, str(aw.get("caption") or ""))

    @staticmethod
    def _window_identity() -> Optional[tuple]:
        """The exact active window: several windows share an app_id (three terminals), so app_id alone is not enough."""
        w = next((w for w in deps.list_windows_kwin() if w.get("active")), None) or deps.active_window_kwin()
        if isinstance(w, dict) and isinstance(w.get("window"), dict):
            w = w["window"]
        return tuple(w.get(k) for k in ("app_id", "pid", "caption", "x", "y", "w", "h")) if w else None

    @staticmethod
    def _same_window(a: Optional[tuple], b: Optional[tuple]) -> bool:
        if not a or not b:
            return a == b
        # shortcut: geometry may jitter by a pixel under fractional scaling; a KWin window id would be exact
        return a[:3] == b[:3] and all(abs((p or 0) - (q or 0)) <= 4 for p, q in zip(a[3:], b[3:]))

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

    def _active_app_and_rect(self, step: dict) -> tuple[str, Optional[dict]]:
        aw = deps.active_window_kwin() or {}
        if isinstance(aw.get("window"), dict):
            aw = aw["window"]
        app_id = str(step.get("app_id") or aw.get("app_id") or "global")
        win_rect: Optional[dict] = None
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
        if (
            self.uinput._layout_detected
            and self.uinput._capture_w == f.width
            and self.uinput._capture_h == f.height
        ):
            return
        if not self.uinput.detect_kde_layout(f.width, f.height):
            self.uinput.set_screen_size(f.width, f.height)

    def _cancel_check(self, epoch: Optional[int] = None):
        """Return a fast cancel predicate True on PAUSE or stale/cancelled epoch."""
        eff_epoch = self._active_epoch if epoch is None else epoch
        return self.epoch.cancel_checker(eff_epoch)

    def _check_active_epoch(self, kind: str = "step", detail: str = "") -> Optional[dict]:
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
            "policy": {"file": self.policy.path or "defaults", "error": self.policy.error, "confirm": self.policy.confirm},
            "pipewire": self.capture.status(),
            "uinput": self.uinput.status(),
            "eis": self.eis.status(),
            "atspi_available": self.atspi.available,
            "tesseract_available": deps.tesseract_available(),
            "saved_skills": len(self.skills.list_skills()),
            "saved_icons": len(self.icons.list_icons()),
            "saved_ui_entries": sum(len(v) for v in self.ui_map._data.values()),
            "local_vlm": deps.vlm_status(),
            "app_latencies_ema_ms": self.correlator.snapshot(),
            "fast_start": self.epoch.snapshot(),
        }
