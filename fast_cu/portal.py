"""Talks to the desktop portal, which asks the user once whether fast-cu may see the screen and send input."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .quiet import quietly

_NAME = "org.freedesktop.portal.Desktop"
_PATH = "/org/freedesktop/portal/desktop"
KEYBOARD_AND_POINTER = MONITOR_AND_WINDOW = 1 | 2
CURSOR_IN_PICTURE = 2
UNTIL_REVOKED = 2


class PortalError(Exception):
    """The portal or the user said no, or nobody answered."""


class Portal:
    """One conversation with the portal, for a thread of its own: `with Portal("ScreenCast") as portal:`.

    Answers and other events arrive only while request() or run() waits. The session it opens outlives it until close_session().
    """

    def __init__(self, interface: str, timeout_s: float | None = None) -> None:
        import gi

        gi.require_version("Gio", "2.0")
        from gi.repository import Gio, GLib

        self._gio, self._glib = Gio, GLib
        self._interface = interface
        self._deadline = None if timeout_s is None else time.monotonic() + timeout_s
        self._context = GLib.MainContext.new()
        self._loop = GLib.MainLoop(self._context)
        self._ended_by: str | None = None
        self._run_id = f"{os.getpid()}_{time.time_ns()}"
        self.session = ""

    def __enter__(self) -> Portal:
        self._context.push_thread_default()
        try:
            self.bus = self._gio.bus_get_sync(self._gio.BusType.SESSION, None)
        except Exception:
            self._context.pop_thread_default()
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        with quietly("leave the context of the portal"):
            self._context.pop_thread_default()

    def end(self, reason: str) -> None:
        """Make request() or run() return, from any thread. Also if they are called only later."""
        self._ended_by = self._ended_by or reason
        source = self._glib.idle_source_new()  # quitting a loop that does not run yet would do nothing
        source.set_callback(lambda *_a: self._loop.quit())
        source.attach(self._context)

    def run(self) -> str:
        """Handle events until end() is called. Returns its reason."""
        if self._ended_by is None:
            self._loop.run()
        return self._ended_by or ""

    # --- requests ---

    def open_session(self, name: str) -> None:
        token = self._glib.Variant("s", f"{name}_{self._run_id}")
        self.session = str(self.request("CreateSession", session_handle_token=token).get("session_handle") or "")

    def ask(self, method: str, token_file: Path, **options: tuple[str, Any]) -> None:
        """Say what the session is for. With the token of an earlier yes, the portal does not ask the user again."""
        variants = {k: self._glib.Variant(kind, value) for k, (kind, value) in options.items()}
        if token := _read_token(token_file):
            variants["restore_token"] = self._glib.Variant("s", token)
        self.request(method, ("o", self.session), **variants)

    def start(self, token_file: Path) -> dict[str, Any]:
        """Wait for the yes of the user, and remember it."""
        results = self.request("Start", ("o", self.session), ("s", ""))
        token = results.get("restore_token")
        if isinstance(token, str) and token.strip():
            with quietly("save the permission of the portal"):
                _save_token(token_file, token.strip())
        return results

    def request(self, method: str, *args: tuple[str, Any], **options: Any) -> dict[str, Any]:
        """Call a method that answers with a Response signal, and wait for that."""
        token = f"fast_cu_{method}_{self._run_id}"
        sender = self.bus.get_unique_name().lstrip(":").replace(".", "_")
        answer: list[tuple[int, dict]] = []

        def _on_response(*signal: Any) -> None:
            answer.append(signal[5].unpack())
            self._loop.quit()

        options["handle_token"] = self._glib.Variant("s", token)
        signature = f"({''.join(kind for kind, _ in args)}a{{sv}})"
        params = self._glib.Variant(signature, (*(value for _, value in args), options))
        # Listen before the call, because the answer may come before the call returns.
        path = f"{_PATH}/request/{sender}/{token}"
        subscription = self._subscribe("Request", "Response", path, _on_response)
        try:
            self._call(method, params)
            self._wait_for(answer)
        finally:
            self.bus.signal_unsubscribe(subscription)
        if not answer:
            raise PortalError(self._ended_by or f"nobody answered {self._interface} {method}")
        code, results = answer[0]
        if code != 0:
            raise PortalError(f"{self._interface} {method} rejected (code={code})")
        return results

    def _wait_for(self, answer: list) -> None:
        timer = None
        if self._deadline is not None:
            timer = self._glib.timeout_source_new(int(max(0.0, self._deadline - time.monotonic()) * 1000))
            timer.set_callback(lambda *_a: self._loop.quit())
            timer.attach(self._context)
        if not answer and self._ended_by is None:
            self._loop.run()
        if timer is not None:
            timer.destroy()

    def _call(self, method: str, params: Any) -> None:
        interface = f"org.freedesktop.portal.{self._interface}"
        try:
            self.bus.call_sync(_NAME, _PATH, interface, method, params, None, self._gio.DBusCallFlags.NONE, -1, None)
        except Exception as exc:
            raise PortalError(f"Portal {method} failed: {exc}") from exc

    def _subscribe(self, interface: str, signal: str, path: str, handler: Callable[..., None]) -> int:
        flags = self._gio.DBusSignalFlags.NONE
        return self.bus.signal_subscribe(_NAME, f"org.freedesktop.portal.{interface}", signal, path, None, flags, handler)

    # --- the session ---

    def eis_socket(self) -> int:
        """A file descriptor for sending input, which the caller has to close."""
        interface, params = f"org.freedesktop.portal.{self._interface}", self._glib.Variant("(oa{sv})", (self.session, {}))
        try:
            reply, sockets = self.bus.call_with_unix_fd_list_sync(
                _NAME, _PATH, interface, "ConnectToEIS", params, None, self._gio.DBusCallFlags.NONE, -1, None, None
            )
        except Exception as exc:
            raise PortalError(f"ConnectToEIS failed: {exc}") from exc
        return int(sockets.get(reply.unpack()[0]))

    def on_session_closed(self, handler: Callable[[], None]) -> None:
        self._subscribe("Session", "Closed", self.session, lambda *_a: handler())

    def close_session(self) -> None:
        """Otherwise the stream, or a question nobody answered, stays open behind a restart."""
        if not self.session:
            return
        interface, flags = "org.freedesktop.portal.Session", self._gio.DBusCallFlags.NONE
        with quietly("close the session, which the desktop may have closed already"):
            self.bus.call_sync(_NAME, self.session, interface, "Close", None, None, flags, 1000, None)


def _read_token(file: Path) -> str:
    with quietly(f"read {file.name}", OSError):
        return file.read_text(encoding="utf-8").strip() if file.exists() else ""
    return ""


def _save_token(file: Path, token: str) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with quietly("protect the folder of the permission", OSError):
        file.parent.chmod(0o700)
    tmp = file.with_name(f"{file.name}.{os.getpid()}.tmp")
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        f.write(token)
    os.replace(tmp, file)
