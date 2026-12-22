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
from pathlib import Path
from typing import Callable, Optional

from .safety import DEFAULT_TAKEOVER_COUNTS, PAUSE_FILE, STATUS_FILE, SafetyGuard


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _is_user_device(caps: dict, ecodes: object) -> bool:
    """Mice, keyboards and touchpads; not power buttons, lid switches and the like."""
    rel, keys = caps.get(ecodes.EV_REL, []), caps.get(ecodes.EV_KEY, [])
    return (ecodes.REL_X in rel and ecodes.REL_Y in rel) or any(k in keys for k in (ecodes.KEY_A, ecodes.BTN_LEFT, ecodes.BTN_TOUCH))


def run_watchdog(
    parent_pid: int,
    threshold_px: int = DEFAULT_TAKEOVER_COUNTS,
    window_s: float = 0.15,
    pause_file: Path = PAUSE_FILE,
    status_file: Path = STATUS_FILE,
    on_takeover: Optional[Callable[[], None]] = None,
) -> int:
    """Watch until `parent_pid` ends. `on_takeover` replaces the signal when this runs inside the server."""
    try:
        import evdev
        from evdev import ecodes
    except Exception:
        return 0

    guard = SafetyGuard(pause_file=pause_file, status_file=status_file)
    sel = selectors.DefaultSelector()
    devices: dict[str, object] = {}

    def _scan_devices() -> None:
        for path in sorted(evdev.list_devices()):
            if path in devices:
                continue
            try:
                dev = evdev.InputDevice(path)
                if (dev.name and dev.name.startswith("fast-cu-virtual-")) or (
                    not dev.phys and os.environ.get("FAST_CU_MONITOR_ALL") != "1"
                ):
                    dev.close()
                    continue
                if _is_user_device(dev.capabilities(), ecodes):
                    sel.register(dev, selectors.EVENT_READ, data=(path, dev))
                    devices[path] = dev
                else:
                    dev.close()
            except Exception:
                continue

    _scan_devices()
    if not devices:
        sel.close()
        return 0

    win_start = time.monotonic()
    last_scan_ts = win_start
    accum = 0.0
    last_check_ts = 0.0
    busy = waiting = False
    try:
        while _pid_alive(parent_pid):
            now = time.monotonic()
            if now - last_scan_ts >= 2.0:
                last_scan_ts = now
                _scan_devices()
            if not sel.get_map():
                time.sleep(0.25)
                continue
            try:
                events = sel.select(timeout=0.25)
            except (OSError, ValueError):
                break
            if not events:
                continue
            now = time.monotonic()
            if now - win_start > window_s:
                win_start = now
                accum = 0.0
            if now - last_check_ts >= 0.02:
                last_check_ts = now
                status = guard.read_status()
                busy = not guard.is_paused() and bool(status.get("busy")) and status.get("pid") in (None, parent_pid)
                waiting = not busy and guard.user_active()
            for key, _mask in events:
                dev_path, dev = key.data
                try:
                    for ev in dev.read():
                        pressed = ev.type == ecodes.EV_KEY and ev.value == 1
                        if ev.type == ecodes.EV_REL and ev.code in (ecodes.REL_X, ecodes.REL_Y):
                            accum += abs(ev.value)
                        elif not pressed:
                            continue
                        if busy and (pressed or accum >= threshold_px):
                            guard.mark_user_active()
                            busy, waiting, accum = False, True, 0.0
                            if on_takeover is not None:
                                on_takeover()
                            else:
                                try:
                                    os.kill(parent_pid, signal.SIGUSR1)
                                except OSError:
                                    pass
                        elif waiting and (pressed or accum >= threshold_px / 10):  # still at it
                            guard.mark_user_active()
                            accum = 0.0
                except BlockingIOError:
                    continue
                except OSError:
                    try:
                        sel.unregister(dev)
                    except Exception:
                        pass
                    devices.pop(dev_path, None)
                    try:
                        dev.close()
                    except Exception:
                        pass
                except Exception:
                    continue
    finally:
        sel.close()
        for d in list(devices.values()):
            try:
                d.close()
            except Exception:
                pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="fast-cu standalone safety watchdog")
    parser.add_argument("--pid", type=int, required=True, help="Parent MCP server PID")
    parser.add_argument("--threshold", type=int, default=DEFAULT_TAKEOVER_COUNTS)
    args = parser.parse_args()
    return run_watchdog(parent_pid=args.pid, threshold_px=args.threshold)


if __name__ == "__main__":
    sys.exit(main())
