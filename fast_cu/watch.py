"""Watchers: "when this shows up, run these steps", checked locally between tool calls (no model in the loop).

Conditions are the ones `expect` and `wait_any` use. A watcher with steps only acts while its window is
already active and runs them as a normal guarded cu_batch (policy, confirmation, cancel all apply). A watcher
without steps only reports, so it also watches in the background, as long as nothing covers what it reads.
Watchers end after max_fires, ttl_s, a failed run, cu_cancel, cu_pause or when the user stops them.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import deps
from .batch_helpers import window_hit
from .capture import CachedFrame
from .vision import same_pixels

CONDITION_KEYS = ("text", "gone", "vlm", "changed", "color", "window")
_MAX_WATCHERS = 8
_MAX_EVENTS = 20
_LAYOUT_SETTLE_S = 0.4  # window animations; also, KWin's reports and the picture arrive separately
_STILL_S = 0.2  # after that, wait until the picture stood still this long (a virtual desktop slides in for longer)
_STILL_MAX_S = 3.0  # but no longer than this, for windows that never stand still
_PATIENT_GAP_S = 0.15  # rules that may run for hours look at most this often, also while a call waits for them
_CHANGED_GAP_S = 1.0  # a rule on `changed` that fires repeatedly reports at most this often


@dataclass
class _Watcher:
    window: str
    when: dict
    then: list | None
    until: float
    left: float  # how often it may still fire
    base: CachedFrame | None  # what `changed` compares with
    patient: bool  # runs for long, so it looks less often
    added: float = field(default_factory=time.time)
    armed: bool = True  # False while the same occurrence is still there
    seen: np.ndarray | None = None  # pixels of the last check
    win_id: Any = None  # the window it stays with
    rect: list[int] | None = None
    next: float = 0.0  # no check before
    seq: int = -1
    disturbed: float = 0.0  # when its window was last hidden or inactive
    settled: float = 0.0
    still: tuple[float, float, np.ndarray] | None = None  # (disturbed at, unchanged since, pixels)
    state: str = "starting"


class Watchers:
    def __init__(self, rt: Any, active_window: Any) -> None:
        self._rt = rt
        self._active_window = active_window
        self._items: dict[str, _Watcher] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.events: list[dict] = []
        self._dropped = 0

    def add(self, args: dict) -> dict:
        name = str(args.get("name") or "").strip()
        window = args.get("require_window")
        when, then = args.get("when"), args.get("then") or []
        if not name:
            return {"ok": False, "error": "name is required"}
        if not isinstance(window, str) or not window.strip():
            return {"ok": False, "error": "require_window (a window name) is required; watchers cannot run unguarded"}
        if not isinstance(when, dict) or not any(when.get(k) for k in CONDITION_KEYS):
            return {"ok": False, "error": f"when needs one of {', '.join(CONDITION_KEYS)}"}
        if not isinstance(then, list) or len(then) > 10 or not all(isinstance(s, dict) for s in then):
            return {"ok": False, "error": "then must be a list of at most 10 steps"}
        if name not in self._items and len(self._items) >= _MAX_WATCHERS:
            return {"ok": False, "error": f"at most {_MAX_WATCHERS} watchers"}
        frame = self._rt.capture.get_latest()
        if frame is None:
            return {"ok": False, "error": "no PipeWire frame cached; call cu_start_stream first"}
        ttl = float(args.get("ttl_s", 60))
        ttl = max(1.0, ttl) if ttl > 0 else math.inf
        fires: float = int(args.get("max_fires", 1))
        if then:
            fires = max(1, min(10, fires))
        elif fires <= 0:
            fires = math.inf
        now = time.monotonic()
        self._items[name] = _Watcher(window.strip(), when, then, until=now + ttl, left=fires, base=frame, patient=ttl > 600)
        self._publish()
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="fast-cu-watch", daemon=True)
            self._thread.start()
        return {"ok": True, "watching": name, "ttl_s": _finite(ttl), "max_fires": _finite(fires), "background": not then}

    def remove(self, name: str = "", acting_only: bool = False) -> dict:
        removed = [n for n, w in list(self._items.items()) if (not name or n == name) and (w.then or not acting_only)]
        for n in removed:
            self._items.pop(n, None)
        self._publish()
        return {"ok": bool(removed) or not name, "removed": removed}

    def list(self) -> list[dict]:
        now = time.monotonic()
        return [
            {
                "name": n,
                "require_window": w.window,
                "fires_left": _finite(w.left),
                "ttl_s": _finite(round(w.until - now) if w.until < math.inf else math.inf),
                "state": w.state,
            }
            for n, w in list(self._items.items())
        ]

    def pop_events(self) -> Sequence[dict]:
        out, self.events = self.events, []
        dropped, self._dropped = self._dropped, 0
        now = time.monotonic()
        lost = [{"dropped_older_events": dropped}] if dropped else []
        return lost + [{**{k: v for k, v in e.items() if k != "at"}, "ago_s": round(now - e["at"], 1)} for e in out]

    def wait(self, timeout_s: float, cancelled: Any) -> dict:
        """Block until a watcher reports something, so any MCP client can react without polling or server push.

        The waiting call holds call_lock, which keeps the watcher thread out, so the watchers are checked from here.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            if self.events:
                return {"ok": True, "events": self.pop_events(), "watchers": self.list()}
            if self._rt.safety.notes_waiting():  # goes out with this result
                return {"ok": True, "events": [], "watchers": self.list()}
            if cancelled():
                return {"ok": False, "cancelled": True, "error": "wait cancelled or paused"}
            if not self._items:
                return {"ok": False, "error": "nothing to wait for; add a watcher first"}
            frame = self._rt.capture.get_latest()
            if time.monotonic() >= deadline:
                out = {"ok": True, "events": [], "timed_out": True, "watchers": self.list()}
                if frame is None:
                    out["warning"] = f"no live screen, watchers see nothing: {self._rt.capture.last_error or 'stream not running'}"
                return out
            self.tick()
            if not self.events:
                left = max(0.01, deadline - time.monotonic())
                time.sleep(min(0.05, left))  # bounds the CPU cost on a screen that never stops changing
                self._rt.capture.wait_for_next(frame.seq if frame else 0, timeout_s=min(0.1, left))

    def stop(self) -> None:
        self._stop.set()
        self._items.clear()
        self._publish()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.wait(0.15):
            # never run next to a tool call: input from two places would interleave
            if self._items and self._rt.call_lock.acquire(blocking=False):
                try:
                    self.tick()
                finally:
                    self._rt.call_lock.release()

    def _publish(self) -> None:
        self._rt.safety.write_rules(list(self._items))

    def _event(self, name: str, **event: Any) -> None:
        if len(self.events) >= _MAX_EVENTS:
            self._dropped += 1
        self.events = [*self.events[-(_MAX_EVENTS - 1) :], {"watcher": name, "at": time.monotonic(), **event}]

    def tick(self) -> None:
        if (stopped := self._rt.safety.rules_stopped_at()) > 0:
            for name in [n for n, w in list(self._items.items()) if w.added < stopped]:
                self._end(name, ok=False, stopped_by_user=True)
        for name, w in list(self._items.items()):
            try:
                self._check(name, w)
            except BaseException as exc:  # a broken watcher must not end the thread (Denied is a BaseException)
                self._end(name, ok=False, error=str(exc))

    def _end(self, name: str, **event: Any) -> None:
        self._items.pop(name, None)
        self._publish()
        self._event(name, **event)

    def _find_window(self, w: _Watcher, table: Sequence[dict]) -> dict | None:
        """The window a background watcher looks at. It stays with one window: two may match, and their order changes."""
        hits = [t for t in table if t.get("target", True) and window_hit(w.window, t)]
        win = next((t for t in hits if t["id"] == w.win_id), None)
        if win is None and hits:
            win = max(hits, key=lambda t: (bool(t["active"]), bool(t["shown"]), t["stack"]))
            w.win_id, w.seen, w.base = win["id"], None, None
        return win

    def _background_view(self, w: _Watcher, table: Sequence[dict], frame: Any) -> tuple[dict | None, str]:
        """The condition placed on its window, or (None, why it cannot be read now)."""
        rt = self._rt
        win = self._find_window(w, table)
        if win is None:
            return None, "window not open"
        if not win["shown"]:
            return None, "window minimized or on another desktop"
        rt._sync_screen_size()
        ui = rt.uinput

        def rect_of(t: dict) -> list[int] | None:
            return deps.window_rect_in_capture(t, frame.width, frame.height, (ui._offset_x, ui._offset_y), (ui._logical_w, ui._logical_h))

        rect = rect_of(win)
        if rect is None:
            return None, "window outside the captured screen"
        if rect != w.rect:  # moved or resized: the old picture is no comparison for `changed`
            w.rect, w.seen, w.base = rect, None, None
        when = _place(w.when, rect)
        if not win["active"]:
            x, y, width, height = when["roi"]
            for other in table:
                if (
                    other["shown"]
                    and other["stack"] > win["stack"]
                    and not other.get("panel")
                    and (o := rect_of(other))
                    and (min(x + width, o[0] + o[2]) - max(x, o[0]) > 2 and min(y + height, o[1] + o[3]) - max(y, o[1]) > 2)
                    and not deps.is_fast_cu_window(other)
                ):
                    return None, f"covered by {other['app_id'] or 'another window'}"
        return when, "watching" if win["active"] else "watching in the background"

    @staticmethod
    def _settled(w: _Watcher, since: float, now: Any, started: float) -> bool:
        """False while the picture may still be animating after the window came into view or moved at `since`."""
        if w.settled < since and started - since < _STILL_MAX_S:
            still = w.still
            if still is None or still[0] != since or not same_pixels(still[2], now):
                w.still = (since, started, now)
                return False
            if started - still[1] < _STILL_S:
                return False
        w.settled, w.still = max(w.settled, since), None
        return True

    def _check(self, name: str, w: _Watcher) -> None:
        started = time.monotonic()
        if started > w.until:
            return self._end(name, ok=True, expired=True)
        if (frame := self._frame_for(w, started)) is None:
            return
        layout = None if w.then else deps.window_table_kwin()
        if layout is not None and started - layout[1] < _LAYOUT_SETTLE_S:
            return
        when = self._condition_now(w, layout, frame)
        if when is None:
            w.disturbed = started
            return
        if w.base is not None and (w.base.width, w.base.height) != (frame.width, frame.height):
            w.base = None
        since = max(w.disturbed, layout[1] if layout is not None else 0.0)
        if not self._has_news(w, when, frame, since, started):
            return
        met = self._rt._expect_met(when, w.base, frame)[0]
        if w.patient:  # may run for hours: spend at most a quarter of the time reading
            w.next = max(w.next, time.monotonic() + 3.0 * (time.monotonic() - started))
        if not met:
            w.armed = True
        elif w.armed and self._is_certain(w, layout, started):  # else it is still the same occurrence
            self._fire(name, w, when, frame)

    def _frame_for(self, w: _Watcher, now: float) -> CachedFrame | None:
        """The picture to look at, None if this is no moment to look."""
        if self._rt.safety.is_paused():
            w.state = "paused"
            return None
        if now < w.next:
            return None
        if w.then and self._rt.safety.user_busy():
            w.state = "waiting for the user"
            return None
        frame = self._rt.capture.get_latest()
        if frame is None:
            w.state = "no live screen"
            self._rt._maybe_autostart_stream()  # the stream ended; retried at most every 15 s
        return frame

    def _condition_now(self, w: _Watcher, layout: tuple[Sequence[dict], float] | None, frame: CachedFrame) -> dict | None:
        """The condition placed on its window as it is now, None if it cannot be read there."""
        if layout is not None:
            when, w.state = self._background_view(w, layout[0], frame)
            return when
        if not window_hit(w.window, self._active_window()):
            w.state = "waiting for its window to be active"
            return None
        w.state = "watching"
        return self._rt._in_window(w.when)

    def _has_news(self, w: _Watcher, when: dict, frame: CachedFrame, since: float, now: float) -> bool:
        """Whether there is something to read that was not there at the last check."""
        seen = w.seen if when.get("window") is None else None  # the title can change without the picture
        if w.settled >= since and frame.seq == w.seq and seen is not None:
            return False  # no new picture since the last check
        pixels = frame.native_crop(when.get("roi"))  # converting to RGB costs more than comparing
        if not self._settled(w, since, pixels, now):
            return False
        if w.base is None:
            w.base = frame
        w.seq = frame.seq
        if w.patient:
            w.next = now + _PATIENT_GAP_S
        if seen is not None and same_pixels(seen, pixels):
            return False
        w.seen = pixels
        return True

    @staticmethod
    def _is_certain(w: _Watcher, layout: tuple[Sequence[dict], float] | None, now: float) -> bool:
        """False if something else may be in the picture: a window that just slid in front, or the lock screen."""
        if layout is not None and w.state != "watching":
            time.sleep(0.15)  # it may be in the picture before KWin tells us
            again = deps.window_table_kwin()
            if again is None or again[1] != layout[1]:
                w.seen = None
                return False
        if deps.screen_locked():
            w.state, w.seen, w.disturbed = "screen locked", None, now
            return False
        return True

    def _fire(self, name: str, w: _Watcher, when: dict, frame: CachedFrame) -> None:
        w.left -= 1
        res = self._react(name, w) if w.then else {"ok": True}
        w.base = frame
        w.armed = bool(when.get("changed"))  # every change is a new occurrence; anything else has to go away first
        if w.armed:
            w.next = time.monotonic() + _CHANGED_GAP_S
        self._event(name, fired=True, ok=bool(res.get("ok")), **({"error": res["error"]} if res.get("error") else {}))
        if w.left <= 0 or not res.get("ok"):
            self._items.pop(name, None)
            self._publish()

    def _react(self, name: str, w: _Watcher) -> dict:
        rt = self._rt
        busy, rt._busy = rt._busy, True  # so moving the physical mouse still takes over
        rt.safety.write_status("watch", name, busy=True)
        try:
            with rt.recorder:  # a reaction, not part of the task at hand
                return rt.handle_tool("cu_batch", {"steps": w.then, "require_window": w.window, "wait_settled": False})[0]
        finally:
            rt._busy = busy
            rt.safety.write_status("watch", name, busy=busy)


def _finite(v: float) -> float | None:
    return None if v == math.inf else v  # JSON has no infinity; null means "no limit"


def _place(when: dict, rect: list[int]) -> dict:
    """Window-relative parts of a condition (wroi, color wx/wy) as capture pixels; without a roi, the whole window."""
    x, y, width, height = rect
    out = {k: v for k, v in when.items() if k != "wroi"}
    if when.get("wroi") is not None:
        rx, ry, rw, rh = (int(v) for v in when["wroi"])
        out["roi"] = [x + (rx if rx >= 0 else width + rx), y + (ry if ry >= 0 else height + ry), rw, rh]
    elif not out.get("roi"):
        out["roi"] = list(rect)
    col = when.get("color")
    if isinstance(col, dict) and col.get("wx") is not None and col.get("wy") is not None:
        cx, cy = int(col["wx"]), int(col["wy"])
        out["color"] = {
            **{k: v for k, v in col.items() if k not in ("wx", "wy")},
            "x": x + (cx if cx >= 0 else width + cx),
            "y": y + (cy if cy >= 0 else height + cy),
        }
    return out
