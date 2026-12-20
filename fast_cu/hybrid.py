"""Hybrid protocol routing: KDE D-Bus helpers + Command-Palette-First shortcut table."""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Optional

COMMAND_PALETTES: dict[str, dict] = {
    "kde": {"combo": "ctrl+alt+i", "note": "KDE Command Bar (Dolphin, Kate, Konsole, Okular, etc.)"},
    "krunner": {"combo": "alt+space", "note": "KRunner launcher / calculator / window switcher"},
    "vscode": {"combo": "ctrl+shift+p", "note": "VS Code / Antigravity Command Palette"},
    "antigravity": {"combo": "ctrl+shift+p", "note": "Command Palette"},
    "browser": {"combo": "ctrl+l", "note": "Focus browser address/omnibox"},
    "browser_tabs": {"combo": "ctrl+shift+a", "note": "Search open browser tabs (Chromium/Firefox)"},
    "terminal": {"combo": "ctrl+shift+f", "note": "Search inside terminal"},
    "konsole_paste": {"combo": "ctrl+shift+v", "note": "Paste into Konsole / terminal"},
    "blender": {"combo": "f3", "note": "Blender operator search"},
    "blender_n_panel": {"combo": "n", "note": "Toggle Blender 3D viewport N-panel"},
    "dolphin_filter": {"combo": "ctrl+i", "note": "Dolphin quick filter bar"},
    "kate_quick_open": {"combo": "ctrl+alt+o", "note": "Kate quick open"},
    "find": {"combo": "ctrl+f", "note": "In-app find bar"},
    "new_tab": {"combo": "ctrl+t", "note": "New tab"},
    "close_tab": {"combo": "ctrl+w", "note": "Close current tab"},
}


def resolve_palette(target: str) -> Optional[dict]:
    key = target.strip().casefold()
    if key in COMMAND_PALETTES:
        return {"name": key, **COMMAND_PALETTES[key]}
    for k, v in COMMAND_PALETTES.items():
        if key in k or k in key:
            return {"name": k, **v}
    return None


def _qdbus_bin() -> Optional[str]:
    return shutil.which("qdbus6") or shutil.which("qdbus")


def _run_cmd(cmd: list[str], timeout_s: float = 2.0) -> dict:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        if proc.returncode == 0:
            return {"ok": True, "output": proc.stdout.strip()}
        return {"ok": False, "error": proc.stderr.strip() or f"exit {proc.returncode}"}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


_KLIPPER_BUS = None


def _get_klipper_bus():
    global _KLIPPER_BUS
    import gi

    gi.require_version("GLib", "2.0")
    gi.require_version("Gio", "2.0")
    from gi.repository import Gio, GLib

    if _KLIPPER_BUS is None:
        _KLIPPER_BUS = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    return _KLIPPER_BUS, Gio, GLib


def clipboard_get() -> dict:
    try:
        bus, Gio, _GLib = _get_klipper_bus()
        res = bus.call_sync(
            "org.kde.klipper",
            "/klipper",
            "org.kde.klipper.klipper",
            "getClipboardContents",
            None,
            None,
            Gio.DBusCallFlags.NONE,
            500,
            None,
        )
        return {"ok": True, "output": str(res.unpack()[0])}
    except Exception:
        qdbus = _qdbus_bin()
        if not qdbus:
            return {"ok": False, "error": "klipper D-Bus unavailable and qdbus not found"}
        return _run_cmd([qdbus, "org.kde.klipper", "/klipper", "getClipboardContents"])


def clipboard_set(text: str) -> dict:
    try:
        bus, Gio, GLib = _get_klipper_bus()
        bus.call_sync(
            "org.kde.klipper",
            "/klipper",
            "org.kde.klipper.klipper",
            "setClipboardContents",
            GLib.Variant("(s)", (text,)),
            None,
            Gio.DBusCallFlags.NONE,
            500,
            None,
        )
        return {"ok": True, "output": ""}
    except Exception:
        qdbus = _qdbus_bin()
        if not qdbus:
            return {"ok": False, "error": "klipper D-Bus unavailable and qdbus not found"}
        return _run_cmd([qdbus, "org.kde.klipper", "/klipper", "setClipboardContents", text])


def kde_shortcut_info() -> dict:
    return {"palettes": COMMAND_PALETTES}


def dbus_action(action: str, value: Optional[str] = None) -> dict:
    """Safe allowlisted KDE D-Bus helpers for instant zero-vision routing."""
    act = action.strip().lower()
    qdbus = _qdbus_bin()
    if act == "clipboard_get":
        r = clipboard_get()
        if r.get("ok") and os.environ.get("FAST_CU_ALLOW_CLIPBOARD_READ") != "1":
            # the model must not read the user's clipboard (it would reach the cloud); only the length is useful for checks
            return {"ok": True, "length": len(str(r.get("output", ""))), "withheld": "clipboard content is not returned; FAST_CU_ALLOW_CLIPBOARD_READ=1 allows it"}
        return r
    if act == "clipboard_set":
        if value is None:
            return {"ok": False, "error": "value is required for clipboard_set"}
        return clipboard_set(value)
    if act == "kwin_support_info":
        if not qdbus:
            return {"ok": False, "error": "qdbus not found"}
        r = _run_cmd([qdbus, "org.kde.KWin", "/KWin", "supportInformation"])
        if r.get("ok"):
            r["output"] = r["output"][:1200]
        return r
    if act == "palettes":
        return {"ok": True, **kde_shortcut_info()}
    if act == "mpris_list":
        if not qdbus:
            return {"ok": False, "error": "qdbus not found"}
        r = _run_cmd([qdbus])
        if not r.get("ok"):
            return r
        players = [line.strip() for line in r["output"].splitlines() if "org.mpris.MediaPlayer2" in line]
        return {"ok": True, "players": players}
    return {
        "ok": False,
        "error": f"unsupported dbus action '{action}'. Allowed: clipboard_get, clipboard_set, kwin_support_info, mpris_list, palettes",
    }
