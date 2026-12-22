"""User safety & emergency intervention controls for fast-cu.

Checks a lightweight flag file (~/.cache/fast-cu/PAUSE) before every mutating
action and between every step of batches and skills, so the user can always
freeze automation immediately without losing control of their desktop.
"""

from __future__ import annotations

import json
import os
import selectors
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .capture import CACHE_DIR

PAUSE_FILE = CACHE_DIR / "PAUSE"
STATUS_FILE = CACHE_DIR / "STATUS.json"
DEFAULT_TAKEOVER_COUNTS = int(os.environ.get("FAST_CU_TAKEOVER_COUNTS", "220"))


class SafetyGuard:
    """Instant pause/resume kill-switch backed by a local flag file + optional user-takeover monitor."""

    def __init__(self, pause_file: Optional[Path] = None, status_file: Optional[Path] = None) -> None:
        self._pause_file = pause_file or PAUSE_FILE
        self._status_file = status_file or STATUS_FILE
        self._monitor_stop = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        self._monitored_devices: list[str] = []

    def start_takeover_monitor(
        self,
        is_busy: Callable[[], bool],
        threshold_px: int = DEFAULT_TAKEOVER_COUNTS,
        window_s: float = 0.15,
        on_pause: Optional[Callable[[], None]] = None,
    ) -> list[str]:
        """Watch readable physical mice via evdev and auto-pause if the user takes over mid-action."""
        if self._monitor_thread is not None and self._monitor_thread.is_alive():
            return self._monitored_devices
        try:
            import evdev
            from evdev import ecodes
        except Exception:
            return []

        devices = []
        for path in sorted(evdev.list_devices()):
            try:
                dev = evdev.InputDevice(path)
                # virtual mice (uinput: ours, remote tools, KDE) have no phys path; physical ones do. FAST_CU_MONITOR_ALL=1 watches all.
                if (dev.name and dev.name.startswith("fast-cu-virtual-")) or (not dev.phys and os.environ.get("FAST_CU_MONITOR_ALL") != "1"):
                    dev.close()
                    continue
                caps = dev.capabilities()
                rel_caps = caps.get(ecodes.EV_REL, [])
                if ecodes.REL_X in rel_caps and ecodes.REL_Y in rel_caps:
                    devices.append(dev)
                else:
                    dev.close()
            except Exception:
                continue

        if not devices:
            return []

        self._monitored_devices = [d.name for d in devices]
        self._monitor_stop.clear()

        def _watch() -> None:
            win_start = time.monotonic()
            accum = 0.0
            sel = selectors.DefaultSelector()
            for dev in devices:
                try:
                    sel.register(dev, selectors.EVENT_READ, data=dev)
                except Exception:
                    try:
                        dev.close()
                    except Exception:
                        pass
            try:
                while not self._monitor_stop.is_set() and sel.get_map():
                    try:
                        events = sel.select(timeout=0.25)
                    except (OSError, ValueError):
                        break
                    now = time.monotonic()
                    if now - win_start > window_s:
                        win_start = now
                        accum = 0.0
                    for key, _mask in events:
                        dev = key.data
                        try:
                            for ev in dev.read():
                                if ev.type == ecodes.EV_REL and ev.code in (ecodes.REL_X, ecodes.REL_Y):
                                    if is_busy() and not self.is_paused():
                                        accum += abs(ev.value)
                                        if accum >= threshold_px:
                                            self.pause("auto-paused: user mouse takeover")
                                            if callable(on_pause):
                                                try:
                                                    on_pause()
                                                except Exception:
                                                    pass
                                            accum = 0.0
                        except BlockingIOError:
                            continue
                        except OSError:
                            try:
                                sel.unregister(dev)
                            except Exception:
                                pass
                            try:
                                dev.close()
                            except Exception:
                                pass
                        except Exception:
                            continue
            finally:
                sel.close()
                for d in devices:
                    try:
                        d.close()
                    except Exception:
                        pass

        self._monitor_thread = threading.Thread(target=_watch, name="fast-cu-takeover", daemon=True)
        self._monitor_thread.start()
        return self._monitored_devices

    def stop_takeover_monitor(self) -> None:
        self._monitor_stop.set()

    @property
    def pause_file(self) -> Path:
        return self._pause_file

    @property
    def status_file(self) -> Path:
        return self._status_file

    def is_paused(self) -> bool:
        return self._pause_file.exists()

    def write_status(self, action: str, detail: str = "", busy: bool = False) -> None:
        """Atomically write current activity for the desktop overlay pill."""
        try:
            self._status_file.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "paused": self.is_paused(),
                "action": action,
                "detail": detail[:60],
                "busy": bool(busy),
                "ts": round(time.time(), 2),
            }
            tmp = self._status_file.with_name(
                f"{self._status_file.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._status_file)
        except Exception:
            pass

    def read_status(self) -> dict:
        if not self._status_file.exists():
            return {"paused": self.is_paused(), "action": "idle", "detail": "", "busy": False, "ts": 0}
        try:
            data = json.loads(self._status_file.read_text(encoding="utf-8"))
            data["paused"] = self.is_paused()
            return data
        except Exception:
            return {"paused": self.is_paused(), "action": "idle", "detail": "", "busy": False, "ts": 0}

    # Running rules (cu_watch): each server lists its own, so the overlay can show them and stop them all.

    def _rules_file(self, suffix: str) -> Path:
        return self._status_file.with_name(f"{self._status_file.stem}-rules-{suffix}")

    def write_rules(self, names: list[str]) -> None:
        try:
            f = self._rules_file(f"{os.getpid()}.json")
            if names:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
            else:
                f.unlink(missing_ok=True)
        except OSError:
            pass

    def running_rules(self) -> list[str]:
        """Rules of every live fast-cu server."""
        names: list[str] = []
        for f in self._status_file.parent.glob(f"{self._status_file.stem}-rules-*.json"):
            try:
                os.kill(int(f.stem.rsplit("-", 1)[-1]), 0)
                names += [str(n) for n in json.loads(f.read_text(encoding="utf-8"))]
            except (ProcessLookupError, ValueError):
                f.unlink(missing_ok=True)  # left behind by a killed server, or damaged
            except OSError:
                continue
        return names

    def stop_rules(self) -> None:
        self._rules_file("stop").touch()

    def rules_stopped_at(self) -> float:
        try:
            return self._rules_file("stop").stat().st_mtime
        except OSError:
            return 0.0

    def pause(self, reason: str = "paused by user") -> dict:
        self._pause_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._pause_file.with_name(f"{self._pause_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(reason.strip() + "\n", encoding="utf-8")
        tmp.replace(self._pause_file)
        self.write_status("paused", reason, busy=False)
        return {"ok": True, "paused": True, "pause_file": str(self._pause_file), "reason": reason}

    def resume(self) -> dict:
        self._pause_file.unlink(missing_ok=True)
        self.write_status("idle", "", busy=False)
        return {"ok": True, "paused": False, "pause_file": str(self._pause_file)}

    def check(self) -> Optional[dict]:
        """Return an abort dict if paused, else None."""
        if self.is_paused():
            try:
                reason = self._pause_file.read_text(encoding="utf-8").strip() or "paused by user"
            except Exception:
                reason = "paused by user"
            return {
                "ok": False,
                "paused": True,
                "error": f"fast-cu aborted: {reason}",
                "pause_file": str(self._pause_file),
            }
        return None
