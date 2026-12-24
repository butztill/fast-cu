"""Self-test: what is missing on this machine? Run `fast-cu-doctor` or `python3 -m fast_cu.doctor`."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .quiet import setup_logging


def checks() -> list[tuple[bool, bool, str, str]]:
    """(ok, required, what, how to fix)."""
    out = [(sys.version_info >= (3, 11), True, "Python 3.11+", "install a newer Python")]
    for mod, pkg in (("numpy", "numpy"), ("cv2", "opencv"), ("PIL", "pillow"), ("evdev", "python-evdev"), ("gi", "PyGObject")):
        out.append((importlib.util.find_spec(mod) is not None, True, f"Python module {mod}", f"install {pkg} (gi: use the system package)"))
    out.append((shutil.which("tesseract") is not None, True, "tesseract", "install tesseract"))
    if shutil.which("tesseract"):
        r = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=10, check=False)
        langs = set((r.stdout + r.stderr).split())
        for lang in ("eng", "deu"):
            out.append((lang in langs, lang == "eng", f"tesseract language {lang}", f"install tesseract-data-{lang}"))
    out.append(
        (os.access("/dev/uinput", os.W_OK), True, "/dev/uinput writable", "add a udev rule or join the input group, then log in again")
    )
    out.append((os.environ.get("XDG_SESSION_TYPE") == "wayland", True, "Wayland session", "log into a Plasma (Wayland) session"))
    out.append((shutil.which("kscreen-doctor") is not None, True, "kscreen-doctor", "install libkscreen"))
    out.append(
        (
            shutil.which("zenity") is not None,
            False,
            "zenity (confirmation dialog)",
            "install zenity; without it risky actions are always refused",
        )
    )
    out.append(
        (
            shutil.which("wl-paste") is not None,
            False,
            "wl-clipboard (keeps a copied image)",
            "install wl-clipboard; without it typing by paste replaces a copied image",
        )
    )
    shim = Path(__file__).with_name("libfast_cu_eis.so")
    out.append((shim.exists(), False, "EIS shim", "optional, see README 'Build the Wayland EIS Shim'"))

    from . import voice

    out.append((voice.installed(), False, "speech input", "optional: python3 -m fast_cu.voice install (700 MB)"))

    from .policy import Policy

    policy = Policy.load()
    out.append((not policy.error, True, f"policy ({policy.path or 'defaults'})", policy.error))
    from . import settings

    error = settings.load().error
    out.append((not error, True, "settings (permissions per app)", error))
    return out


def main() -> None:
    setup_logging()
    failed = False
    for ok, required, what, fix in checks():
        mark = "ok  " if ok else ("FAIL" if required else "warn")
        print(f"{mark} {what}" + ("" if ok else f"  ->  {fix}"))
        failed |= required and not ok
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
