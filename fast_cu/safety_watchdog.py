"""Standalone GIL-free physical-takeover safety watchdog process for fast-cu (v1.1).

Runs outside the MCP server's Python process so even a blocking OCR/VLM/PipeWire
call cannot delay emergency PAUSE + SIGUSR1 key/button release.
"""

from __future__ import annotations

import argparse
import os
import selectors
import signal
import sys
import time
from pathlib import Path

from .safety import DEFAULT_TAKEOVER_COUNTS, PAUSE_FILE, STATUS_FILE, SafetyGuard


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def run_watchdog(
    parent_pid: int,
    threshold_px: int = DEFAULT_TAKEOVER_COUNTS,
    window_s: float = 0.15,
    pause_file: Path = PAUSE_FILE,
    status_file: Path = STATUS_FILE,
) -> int:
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
                caps = dev.capabilities()
                rel_caps = caps.get(ecodes.EV_REL, [])
                if ecodes.REL_X in rel_caps and ecodes.REL_Y in rel_caps:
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
    cached_paused = False
    cached_busy = False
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
                cached_paused = guard.is_paused()
                cached_busy = (not cached_paused) and bool(guard.read_status().get("busy"))
            for key, _mask in events:
                dev_path, dev = key.data
                try:
                    for ev in dev.read():
                        if ev.type == ecodes.EV_REL and ev.code in (ecodes.REL_X, ecodes.REL_Y):
                            if cached_busy and not cached_paused:
                                accum += abs(ev.value)
                                if accum >= threshold_px:
                                    guard.pause("auto-paused: watchdog mouse takeover")
                                    cached_paused = True
                                    cached_busy = False
                                    try:
                                        os.kill(parent_pid, signal.SIGUSR1)
                                    except OSError:
                                        pass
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
