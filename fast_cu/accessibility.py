"""The session's accessibility switch: programs share their buttons and switches only while it is on."""

from __future__ import annotations

from typing import Any


def share_controls(on: bool) -> None:
    """Tell all programs of this session to share their controls, or to stop. Running KDE programs follow at once; it ends with the session.
    Raises if there is no accessibility service. A screen reader needs it, so then it stays on."""
    from gi.repository import Gio, GLib

    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)

    def _call(method: str, *args: Any, kind: str) -> Any:
        values = GLib.Variant(kind, ("org.a11y.Status", *args))
        return bus.call_sync(
            "org.a11y.Bus", "/org/a11y/bus", "org.freedesktop.DBus.Properties", method, values, None, Gio.DBusCallFlags.NONE, 3000, None
        )

    if not on and _call("Get", "ScreenReaderEnabled", kind="(ss)").unpack()[0]:
        return
    _call("Set", "IsEnabled", GLib.Variant("b", on), kind="(ssv)")
