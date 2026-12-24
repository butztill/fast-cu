"""A stand-in for xdg-desktop-portal on a private session bus. Run it as `fake_portal.py MODE LOG`.

It says yes to everything, except in the modes reject:Method, fail:Method and silent:Method.
In mode "close" it ends the session half a second after it started. LOG gets one JSON line for each call.
"""

import json
import socket
import sys
from pathlib import Path

from gi.repository import Gio, GLib

DESKTOP = "/org/freedesktop/portal/desktop"
METHODS = {"CreateSession": "a{sv}", "SelectSources": "o a{sv}", "SelectDevices": "o a{sv}", "Start": "o s a{sv}"}
SESSION = '<node><interface name="org.freedesktop.portal.Session"><method name="Close"/><signal name="Closed"/></interface></node>'
MODE, LOG = sys.argv[1], Path(sys.argv[2])
sockets = []


def interface_xml(name):
    methods = "".join(
        f'<method name="{method}">'
        + "".join(f'<arg type="{kind}" direction="in"/>' for kind in kinds.split())
        + '<arg type="o" direction="out"/></method>'
        for method, kinds in METHODS.items()
    )
    connect = '<arg type="o" direction="in"/><arg type="a{sv}" direction="in"/><arg type="h" direction="out"/>'
    return (
        f'<node><interface name="org.freedesktop.portal.{name}">{methods}<method name="ConnectToEIS">{connect}</method></interface></node>'
    )


def later(ms, action):
    GLib.timeout_add(ms, lambda: action() and False)


def results_of(bus, sender, interface, method, args, options):
    if method == "CreateSession":
        client = sender.lstrip(":").replace(".", "_")
        path = f"{DESKTOP}/session/{client}/{options['session_handle_token']}"
        bus.register_object(path, Gio.DBusNodeInfo.new_for_xml(SESSION).interfaces[0], on_call, None, None)
        return {"session_handle": GLib.Variant("s", path)}
    if method == "Start":
        if MODE == "close":
            later(500, lambda: bus.emit_signal(sender, args[0], "org.freedesktop.portal.Session", "Closed", None))
        streams = [] if MODE == "nostreams" else [(77, {"position": GLib.Variant("(ii)", (1280, 0))})]
        return {"restore_token": GLib.Variant("s", "token-1"), "streams": GLib.Variant("a(ua{sv})", streams)}
    return {}


def on_call(bus, sender, _path, interface, method, params, invocation):
    args = params.unpack() if params.n_children() else ()
    options = args[-1] if args else {}
    with LOG.open("a") as log:
        log.write(json.dumps([interface.rsplit(".", 1)[-1], method, options]) + "\n")
    if method == "Close":
        invocation.return_value(None)
    elif f"fail:{method}" == MODE:
        invocation.return_dbus_error("org.fake.Error", "not today")
    elif method == "ConnectToEIS":
        theirs, ours = socket.socketpair()
        sockets.append(ours)
        fds = Gio.UnixFDList.new()
        invocation.return_value_with_unix_fd_list(GLib.Variant("(h)", (fds.append(theirs.fileno()),)), fds)
    else:
        request = f"{DESKTOP}/request/{sender.lstrip(':').replace('.', '_')}/{options['handle_token']}"
        invocation.return_value(GLib.Variant("(o)", (request,)))
        if f"silent:{method}" == MODE:
            return
        rejected = f"reject:{method}" == MODE
        results = {} if rejected else results_of(bus, sender, interface, method, args, options)
        answer = GLib.Variant("(ua{sv})", (int(rejected), results))
        bus.emit_signal(sender, request, "org.freedesktop.portal.Request", "Response", answer)


def main():
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    for name in ("ScreenCast", "RemoteDesktop"):
        bus.register_object(DESKTOP, Gio.DBusNodeInfo.new_for_xml(interface_xml(name)).interfaces[0], on_call, None, None)
    Gio.bus_own_name_on_connection(bus, "org.freedesktop.portal.Desktop", Gio.BusNameOwnerFlags.NONE, None, None)
    GLib.MainLoop().run()


main()
