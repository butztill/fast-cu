"""Notices that the user takes over: mouse movement, clicks and key presses on physical devices.

Runs outside the MCP server's Python process so even a blocking OCR/VLM/PipeWire call cannot delay the
SIGUSR1 that stops the running action and releases keys and buttons. The server then waits until the user
is quiet again. Only that a key was pressed matters here; which one is never looked at.
"""

from __future__ import annotations

import argparse
import os
import selectors
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .quiet import ignored, quietly, setup_logging
from .safety import DEFAULT_TAKEOVER_COUNTS, PAUSE_FILE, STATUS_FILE, SafetyGuard

_SCAN_EVERY_S = 2.0


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _is_user_device(caps: dict, ecodes: Any) -> bool:
    """Mice, keyboards and touchpads; not power buttons, lid switches and the like."""
    rel, keys = caps.get(ecodes.EV_REL, []), caps.get(ecodes.EV_KEY, [])
    return (ecodes.REL_X in rel and ecodes.REL_Y in rel) or any(k in keys for k in (ecodes.KEY_A, ecodes.BTN_LEFT, ecodes.BTN_TOUCH))


class _Devices:
    """The user's mice and keyboards, also those that are plugged in later."""

    def __init__(self, evdev: Any) -> None:
        self._evdev = evdev
        self._selector = selectors.DefaultSelector()
        self._open: dict[str, Any] = {}
        self._scanned_at = 0.0
        self.scan()

    def __len__(self) -> int:
        return len(self._open)

    def scan(self) -> None:
        self._scanned_at = time.monotonic()
        for path in sorted(self._evdev.list_devices()):
            if path not in self._open:
                with quietly(f"open {path}"):
                    self._add(path, self._evdev.InputDevice(path))

    def _add(self, path: str, dev: Any) -> None:
        is_virtual = (dev.name or "").startswith("fast-cu-virtual-") or not dev.phys and os.environ.get("FAST_CU_MONITOR_ALL") != "1"
        if is_virtual or not _is_user_device(dev.capabilities(), self._evdev.ecodes):
            dev.close()
            return
        self._selector.register(dev, selectors.EVENT_READ, data=path)
        self._open[path] = dev

    def _drop(self, path: str) -> None:
        dev = self._open.pop(path)
        with quietly(f"stop watching {path}"):
            self._selector.unregister(dev)
        with quietly(f"close {path}"):
            dev.close()

    def wait(self, timeout_s: float) -> list[list[Any]]:
        """The next events, one list for each device that has some."""
        if time.monotonic() - self._scanned_at >= _SCAN_EVERY_S:
            self.scan()
        if not self._open:
            time.sleep(timeout_s)
            return []
        found = []
        for key, _mask in self._selector.select(timeout=timeout_s):
            try:
                found.append(list(self._open[key.data].read()))
            except BlockingIOError:
                continue
            except OSError:  # unplugged
                self._drop(key.data)
        return found

    def close(self) -> None:
        for path in list(self._open):
            self._drop(path)
        self._selector.close()


class _Takeover:
    """Decides from the events whether the user takes over while the agent acts, and whether they are still at it."""

    def __init__(self, guard: SafetyGuard, parent_pid: int, threshold: int, window_s: float, tell: Callable[[], None]) -> None:
        self._guard = guard
        self._parent_pid = parent_pid
        self._threshold = threshold
        self._window_s = window_s
        self._tell = tell
        self._moved = 0.0  # counts of the mouse since `_since`
        self._since = self._asked_at = -1.0
        self._agent_acts = self._user_acts = False

    def look(self) -> None:
        """Before the events of one moment."""
        now = time.monotonic()
        if now - self._since > self._window_s:
            self._since, self._moved = now, 0.0
        if now - self._asked_at >= 0.02:
            self._asked_at = now
            self._agent_acts = not self._guard.is_paused() and self._guard.acting(self._parent_pid)
            self._user_acts = not self._agent_acts and self._guard.user_active()

    def on_input(self, moved: int, pressed: bool) -> None:
        self._moved += moved
        if self._agent_acts and (pressed or self._moved >= self._threshold):
            self._guard.mark_user_active()
            self._agent_acts, self._user_acts, self._moved = False, True, 0.0
            self._tell()
        elif self._user_acts and (pressed or self._moved >= self._threshold / 10):  # still at it
            self._guard.mark_user_active()
            self._moved = 0.0


def run_watchdog(
    parent_pid: int,
    threshold_px: int = DEFAULT_TAKEOVER_COUNTS,
    window_s: float = 0.15,
    pause_file: Path = PAUSE_FILE,
    status_file: Path = STATUS_FILE,
    on_takeover: Callable[[], None] | None = None,
) -> int:
    """Watch until `parent_pid` ends. `on_takeover` replaces the signal when this runs inside the server."""
    try:
        import evdev
    except Exception:
        ignored("load evdev, so mouse and keyboard are not watched")
        return 0

    def _signal() -> None:
        with quietly("signal the server", OSError):
            os.kill(parent_pid, signal.SIGUSR1)

    codes = evdev.ecodes
    devices = _Devices(evdev)
    if not len(devices):
        devices.close()
        return 0
    guard = SafetyGuard(pause_file=pause_file, status_file=status_file)
    takeover = _Takeover(guard, parent_pid, threshold_px, window_s, on_takeover or _signal)
    try:
        while _pid_alive(parent_pid):
            batches = devices.wait(0.25)
            if batches:
                takeover.look()
            for event in (e for batch in batches for e in batch):
                if event.type == codes.EV_KEY and event.value == 1:
                    takeover.on_input(0, pressed=True)
                elif event.type == codes.EV_REL and event.code in (codes.REL_X, codes.REL_Y):
                    takeover.on_input(abs(event.value), pressed=False)
    except (OSError, ValueError):
        ignored("go on watching mouse and keyboard")
    finally:
        devices.close()
    return 0


def main() -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="fast-cu standalone safety watchdog")
    parser.add_argument("--pid", type=int, required=True, help="Parent MCP server PID")
    parser.add_argument("--threshold", type=int, default=DEFAULT_TAKEOVER_COUNTS)
    args = parser.parse_args()
    return run_watchdog(parent_pid=args.pid, threshold_px=args.threshold)


if __name__ == "__main__":
    sys.exit(main())
