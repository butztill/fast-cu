"""Watchers: "when this shows up, run these steps", checked locally between tool calls (no model in the loop).

Conditions are the ones `expect` and `wait_any` use. A watcher only acts while its window is already
active, runs its steps as a normal guarded cu_batch (policy, confirmation, cancel all apply) and ends
after max_fires, ttl_s, a failed run, cu_cancel or cu_pause.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from .batch_helpers import window_hit
from .vision import compute_frame_diff_ratio

CONDITION_KEYS = ("text", "gone", "vlm", "changed", "color", "window")
_MAX_WATCHERS = 8


class Watchers:
    def __init__(self, rt: Any, active_window: Any) -> None:
        self._rt = rt
        self._active_window = active_window
        self._items: dict[str, dict] = {}
        self._stop = threading.Event()
        self._thread = None
        self.events: list[dict] = []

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
        ttl = max(1.0, min(600.0, float(args.get("ttl_s", 60))))
        fires = max(1, min(10, int(args.get("max_fires", 1))))
        self._items[name] = {
            "window": window.strip(), "when": when, "then": then, "until": time.monotonic() + ttl,
            "left": fires, "armed": True, "base": frame, "seen": None,
        }
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="fast-cu-watch", daemon=True)
            self._thread.start()
        return {"ok": True, "watching": name, "ttl_s": ttl, "max_fires": fires}

    def remove(self, name: str = "") -> dict:
        removed = [n for n in list(self._items) if not name or n == name]
        for n in removed:
            self._items.pop(n, None)
        return {"ok": bool(removed) or not name, "removed": removed}

    def list(self) -> list[dict]:
        now = time.monotonic()
        return [{"name": n, "require_window": w["window"], "fires_left": w["left"], "ttl_s": round(w["until"] - now)}
                for n, w in list(self._items.items())]

    def pop_events(self) -> list[dict]:
        out, self.events = self.events, []
        return out

    def stop(self) -> None:
        self._stop.set()
        self._items.clear()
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

    def tick(self) -> None:
        for name, w in list(self._items.items()):
            try:
                self._check(name, w)
            except BaseException as exc:  # a broken watcher must not end the thread (Denied is a BaseException)
                self._end(name, ok=False, error=str(exc))

    def _end(self, name: str, **event: Any) -> None:
        self._items.pop(name, None)
        self.events = [*self.events[-19:], {"watcher": name, **event}]

    def _check(self, name: str, w: dict) -> None:
        rt = self._rt
        if time.monotonic() > w["until"]:
            return self._end(name, ok=True, expired=True)
        if rt.safety.is_paused() or not window_hit(w["window"], self._active_window()):
            return
        frame = rt.capture.get_latest()
        if frame is None:
            return
        when = rt._in_window(w["when"])
        roi = when.get("roi")
        seen, now = w["seen"], frame.image
        if roi and len(roi) == 4:
            x, y, width, height = (max(0, int(v)) for v in roi)
            now = now[y : y + height, x : x + width]
        if seen is not None and seen.shape == now.shape and compute_frame_diff_ratio(seen, now) == 0.0:
            return  # same pixels: nothing new to read
        w["seen"] = now
        if not rt._expect_met(when, w["base"], frame)[0]:
            w["armed"] = True
            return
        if not w["armed"]:
            return  # still the same occurrence
        w["armed"], w["base"] = False, frame
        w["left"] -= 1
        res: dict = {"ok": True}
        if w["then"]:
            busy, rt._busy = rt._busy, True  # so moving the physical mouse still takes over
            rt.safety.write_status("watch", name, busy=True)
            try:
                res = rt.handle_tool("cu_batch", {"steps": w["then"], "require_window": w["window"], "wait_settled": False})[0]
            finally:
                rt._busy = busy
                rt.safety.write_status("watch", name, busy=busy)
        event = {"watcher": name, "fired": True, "ok": bool(res.get("ok"))}
        if res.get("error"):
            event["error"] = res["error"]
        self.events = [*self.events[-19:], event]
        if w["left"] <= 0 or not res.get("ok"):
            self._items.pop(name, None)
