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

from . import kwin_bridge
from .model_server import ModelServer
from .quiet import debugging, ignored, quietly, setup_logging
from .rpc import handle_jsonrpc, serve  # noqa: F401  (handle_jsonrpc: public name)
from .runtime import FastCuRuntime
from .safety_watchdog import run_watchdog


def _spawn(module: str, *args: str) -> subprocess.Popen | None:
    """Run another program of fast-cu. It gets no stdin and stdout, which belong to the MCP client."""
    try:
        command = [sys.executable, "-m", f"fast_cu.{module}", *args]
        # Only with FAST_CU_DEBUG, because the client keeps what they write in its log.
        stderr = None if debugging() else subprocess.DEVNULL
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr)
    except OSError:
        ignored(f"start {module}")
        return None


def _spawn_overlay() -> subprocess.Popen | None:
    """Start the clickable status overlay pill alongside the MCP server."""
    has_screen = os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")
    return _spawn("overlay") if has_screen and os.environ.get("FAST_CU_NO_OVERLAY") != "1" else None


def _maybe_spawn_watchdog() -> subprocess.Popen | None:
    """Start standalone GIL-free evdev safety watchdog process."""
    if "1" in (os.environ.get("FAST_CU_NO_TAKEOVER"), os.environ.get("FAST_CU_NO_WATCHDOG_PROC")):
        return None
    return _spawn("safety_watchdog", "--pid", str(os.getpid()))


def _load_glib() -> None:
    """Before any thread starts: two threads that load GLib at the same time can see it half loaded."""
    with quietly("load GLib"):  # without it, capture and AT-SPI say what is missing
        from gi.repository import Gio, GLib  # noqa: F401


def _warm(runtime: FastCuRuntime) -> None:
    """Each first use would otherwise pay about 2 s (focus watcher, two uinput devices)."""
    kwin_bridge.window_table_kwin()  # starts the focus watcher too
    runtime.uinput._ensure_open()
    if os.environ.get("FAST_CU_INPUT", "").strip().lower() == "eis":
        runtime.eis.start(timeout_s=15.0)


class _UserStop:
    """Stops the running call when the user takes over (SIGUSR1, from the watchdog) or has a note, and notes where the user points."""

    def __init__(self, runtime: FastCuRuntime) -> None:
        self._runtime = runtime
        self._took_over = threading.Event()
        self._ended = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._work, name="fast-cu-sigusr1", daemon=True).start()
        # Async-signal-safe: only set an Event; never acquire locks inside a signal handler.
        signal.signal(signal.SIGUSR1, lambda _signum, _frame: self._took_over.set())

    def end(self) -> None:
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        self._ended.set()
        self._took_over.set()

    def _work(self) -> None:
        while not self._ended.is_set():
            took_over = self._took_over.wait(timeout=0.1)
            self._took_over.clear()
            self._runtime.pointing.notice()
            if took_over:
                self._runtime.stop_for_user("the user took over")
            elif self._runtime.user_wants_stop():
                self._runtime.stop_for_user(self._runtime.safety.user_busy() or "the user has a note for you")


def _interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def _end(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=1.5)
    except subprocess.TimeoutExpired:
        process.kill()


def main() -> None:
    setup_logging()
    _load_glib()
    runtime = FastCuRuntime()
    user_stop = _UserStop(runtime)
    user_stop.start()  # before the watchdog, whose signal would end this process otherwise
    watchdog = _maybe_spawn_watchdog()
    if os.environ.get("FAST_CU_NO_TAKEOVER") != "1" and watchdog is None:
        threading.Thread(
            target=run_watchdog,
            args=(os.getpid(),),
            kwargs={"on_takeover": lambda: runtime.stop_for_user("the user took over")},
            name="fast-cu-takeover",
            daemon=True,
        ).start()
    overlay = _spawn_overlay()
    model = ModelServer()
    model.start()
    threading.Thread(target=_warm, args=(runtime,), name="fast-cu-warm", daemon=True).start()
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        # own file object: a reader thread blocked inside sys.stdin can abort the interpreter at exit
        with open(sys.stdin.fileno(), encoding="utf-8", errors="replace", closefd=False) as stdin:
            serve(runtime, stdin, sys.stdout)
    except KeyboardInterrupt:
        pass
    finally:
        user_stop.end()
        runtime.watchers.stop()
        _end(watchdog)
        _end(overlay)
        model.stop()
        runtime.capture.stop()
        runtime.eis.stop()
        runtime.uinput.close()


if __name__ == "__main__":
    main()
