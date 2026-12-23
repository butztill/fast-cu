#!/usr/bin/env python3
"""Zero-dependency stdio JSON-RPC 2.0 MCP server for fast-cu.

Combines:
- Persistent PipeWire ScreenCast RAM frame cache (0 tokens while idle)
- Wait-until-settled watcher (keeps all KDE animations intact!)
- Dirty-rect ROI crops + Set-of-Mark overlays
- Scoped AT-SPI2 trees with compact + / - / ~ diffs
- Local OCR + AT-SPI grounding (`cu_click_text`, 0 cloud vision tokens)
- Persistent /dev/uinput absolute pointer & keyboard
- Command-Palette-First & safe KDE D-Bus hybrid routing
- Self-healing semantic skills

This file only starts the server: rpc.py speaks the protocol, runtime.py and runtime_*.py do the work.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

from . import kwin_bridge
from .rpc import handle_jsonrpc, serve  # noqa: F401  (handle_jsonrpc: public name)
from .runtime import FastCuRuntime
from .safety_watchdog import run_watchdog


def _spawn_overlay() -> Optional[subprocess.Popen]:
    """Start the clickable status overlay pill alongside the MCP server."""
    if os.environ.get("FAST_CU_NO_OVERLAY") == "1":
        return None
    if not (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        return None
    try:
        return subprocess.Popen(
            [sys.executable, "-m", "fast_cu.overlay"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=os.environ.copy(),
        )
    except Exception:
        return None


def _maybe_spawn_llama() -> Optional[subprocess.Popen]:
    """Auto-start fast-cu-llama alongside the MCP server when FAST_CU_VLM_BACKEND=llama and port is free."""
    if os.environ.get("FAST_CU_VLM_BACKEND", "").strip().lower() != "llama":
        return None
    if os.environ.get("FAST_CU_NO_AUTO_LLAMA") == "1":
        return None
    launcher = Path(__file__).resolve().parent.parent / "fast-cu-llama"
    if not launcher.exists():
        return None
    import socket
    from urllib.parse import urlparse

    url = os.environ.get("FAST_CU_VLM_URL", "http://127.0.0.1:11435/v1")
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11435
    try:
        with socket.create_connection((host, port), timeout=0.15):
            return None  # already listening
    except OSError:
        pass
    try:
        env = os.environ.copy()
        env.setdefault("FAST_CU_LLAMA_HOST", host)
        env.setdefault("FAST_CU_LLAMA_PORT", str(port))
        return subprocess.Popen(
            [str(launcher)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
    except Exception:
        return None


def _maybe_spawn_watchdog() -> Optional[subprocess.Popen]:
    """Start standalone GIL-free evdev safety watchdog process."""
    if os.environ.get("FAST_CU_NO_TAKEOVER") == "1":
        return None
    if os.environ.get("FAST_CU_NO_WATCHDOG_PROC") == "1":
        return None
    try:
        return subprocess.Popen(
            [sys.executable, "-m", "fast_cu.safety_watchdog", "--pid", str(os.getpid())],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=os.environ.copy(),
        )
    except Exception:
        return None


def _load_glib() -> None:
    """Before any thread starts: two threads that load GLib at the same time can see it half loaded."""
    try:
        from gi.repository import Gio, GLib  # noqa: F401
    except Exception:
        pass  # without it, capture and AT-SPI say what is missing


def main() -> None:
    _load_glib()
    runtime = FastCuRuntime()
    watchdog_proc = _maybe_spawn_watchdog()
    if os.environ.get("FAST_CU_NO_TAKEOVER") != "1" and watchdog_proc is None:
        threading.Thread(
            target=run_watchdog, args=(os.getpid(),), kwargs={"on_takeover": lambda: runtime.stop_for_user("the user took over")},
            name="fast-cu-takeover", daemon=True,
        ).start()
    overlay_proc = _spawn_overlay()
    llama_proc = _maybe_spawn_llama()
    def _warm() -> None:  # each first use would otherwise pay ~2 s (watcher, two uinput devices)
        kwin_bridge.window_table_kwin()  # starts the focus watcher too
        runtime.uinput._ensure_open()
        if os.environ.get("FAST_CU_INPUT", "").strip().lower() == "eis":
            runtime.eis.start(timeout_s=15.0)

    threading.Thread(target=_warm, name="fast-cu-warm", daemon=True).start()

    def _handle_sigterm(_signum, _frame) -> None:
        raise KeyboardInterrupt()

    release_event = threading.Event()
    stop_release = threading.Event()

    def _release_worker() -> None:
        while not stop_release.is_set():
            took_over = release_event.wait(timeout=0.1)
            release_event.clear()
            if took_over:
                runtime.stop_for_user("the user took over")
            elif runtime.user_wants_stop():
                runtime.stop_for_user(runtime.safety.user_busy() or "the user has a note for you")

    threading.Thread(target=_release_worker, name="fast-cu-sigusr1", daemon=True).start()

    def _handle_sigusr1(_signum, _frame) -> None:
        # Async-signal-safe: only set an Event; never acquire locks inside a signal handler.
        release_event.set()

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, _handle_sigusr1)
    except Exception:
        pass
    try:
        # own file object: a reader thread blocked inside sys.stdin can abort the interpreter at exit
        serve(runtime, open(sys.stdin.fileno(), "r", encoding="utf-8", errors="replace", closefd=False), sys.stdout)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if hasattr(signal, "SIGUSR1"):
                signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        except Exception:
            pass
        stop_release.set()
        release_event.set()
        runtime.watchers.stop()
        for proc in (watchdog_proc, overlay_proc, llama_proc):
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        runtime.capture.stop()
        runtime.eis.stop()
        runtime.uinput.close()


if __name__ == "__main__":
    main()
