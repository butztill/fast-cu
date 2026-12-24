"""Persistent KWin 6 D-Bus focus watcher & scripting bridge for Wayland window grounding.

Zero KDE settings changed:
- Loads one tiny persistent script ("fast_cu_focus_watch") that pushes
  workspace.windowActivated events over session D-Bus to a daemon thread so
  `active_window_kwin()` is an O(1) RAM read (<0.05 ms instead of ~2.4 s).
- Falls back cleanly to one-shot active-window scripting if the watcher is unavailable.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from .quiet import ignored, quietly, setup_logging

# Per process: a shared name let every other fast-cu process (diagnostics, tests) unload the server's watcher from KWin.
_WATCH_SCRIPT_NAME = f"fast_cu_focus_watch_{os.getpid()}"
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_WIN: dict | None = None
_CURSOR_POS: tuple[int, int] | None = None
_CURSOR_SEQ = 0
_CURSOR_COND = threading.Condition(_ACTIVE_LOCK)
_ACTIVE_EVENT = threading.Event()
_WATCH_STARTED = False
_WATCH_READY = False
_WATCH_FAILED = False
_WATCH_LOCK = threading.Lock()
_SEQ = 0
_SEQ_LOCK = threading.Lock()
_BUS = None
_SINK_IFACE = None

# KWin names a menu after its program file ("python3.14"), so a menu counts as the window that opened it. Dialogs keep
# their own name (a file chooser belongs to the desktop portal), and `parents` says whose dialog it is.
_JS_APP = """
function appOf(w) {
    while (w.popupWindow && w.transientFor) w = w.transientFor;
    return w;
}
function describe(w, o) {
    var g = w.frameGeometry, app = appOf(w), parents = [];
    for (var p = w.transientFor, i = 0; p && i < 8; p = p.transientFor, i++) {
        parents.push({app_id: String(p.resourceClass || ""), desktop: String(p.desktopFileName || "")});
    }
    o.caption = String(w.caption || "");
    o.app_id = String(app.resourceClass || "");
    o.desktop = String(app.desktopFileName || "");
    o.parents = parents;
    o.pid = w.pid || 0;
    o.x = Math.round(g.x);
    o.y = Math.round(g.y);
    o.w = Math.round(g.width);
    o.h = Math.round(g.height);
    return o;
}
"""

# Runs after `var SENDER = ..., PATH = ...;` and _JS_APP.
_JS_WATCH = """
function __fastcuReport(w) {
    if (!w) {
        callDBus(SENDER, PATH, "dev.fastcu.WindowSink", "ReportActive", "null");
        return;
    }
    callDBus(SENDER, PATH, "dev.fastcu.WindowSink", "ReportActive", JSON.stringify(describe(w, {
        active: true,
        normal: !!w.normalWindow,
        minimized: !!w.minimized
    })));
}
function __fastcuCursor() {
    var p = workspace.cursorPos;
    callDBus(SENDER, PATH, "dev.fastcu.WindowSink", "ReportCursor", Math.round(p.x), Math.round(p.y));
}
function __fastcuTrack(w) {
    // Re-report when the active window moves, resizes or retitles: its geometry at activation time goes stale.
    if (!w) return;
    if (!w.__fastcuTracked) {
        w.__fastcuTracked = true;
        var again = function() { if (workspace.activeWindow === w) __fastcuReport(w); };
        if (w.frameGeometryChanged) w.frameGeometryChanged.connect(again);
        if (w.captionChanged) w.captionChanged.connect(again);
    }
}
workspace.windowActivated.connect(function(w) { __fastcuTrack(w); __fastcuReport(w); });
__fastcuTrack(workspace.activeWindow);
if (workspace.cursorPosChanged) {
    workspace.cursorPosChanged.connect(__fastcuCursor);
}
__fastcuReport(workspace.activeWindow);
__fastcuCursor();
"""

# The same, for window_table_kwin().
_JS_TABLE = """
function send(o) { callDBus(SENDER, PATH, "dev.fastcu.WindowSink", "ReportWindow", JSON.stringify(o)); }
function onCurrent(list, current) {
    // an empty list means "on all desktops" (or activities)
    if (!list || list.length === 0) return true;
    for (var i = 0; i < list.length; i++) {
        if (list[i] === current || (list[i] && current && list[i].id !== undefined && list[i].id === current.id)) return true;
    }
    return false;
}
function report(w) {
    var b = w.bufferGeometry;
    send(describe(w, {
        surface: b ? [b.x, b.y] : null,
        id: String(w.internalId),
        active: !!w.active,
        shown: !w.minimized && !w.hidden && onCurrent(w.desktops, workspace.currentDesktop) && onCurrent(w.activities, workspace.currentActivity),
        target: !!(w.normalWindow || w.dialog),
        panel: !!w.dock,
        stack: w.stackingOrder
    }));
}
var tracked = {};
function track(w) {
    if (!w || w.deleted) return;
    if (!(w.normalWindow || w.dialog || w.utility || w.popupWindow || w.appletPopup || w.notification || w.criticalNotification || w.dock)) return;
    var id = String(w.internalId);
    tracked[id] = w;
    var again = function() { if (tracked[id]) report(w); };
    ["frameGeometryChanged", "stackingOrderChanged", "minimizedChanged", "hiddenChanged", "activeChanged",
     "captionChanged", "desktopsChanged", "activitiesChanged", "transientChanged"].forEach(function(s) { if (w[s]) w[s].connect(again); });
    report(w);
}
function reportAll() { for (var id in tracked) report(tracked[id]); }
workspace.windowAdded.connect(track);
workspace.windowRemoved.connect(function(w) {
    var id = String(w.internalId);
    if (!tracked[id]) return;
    delete tracked[id];
    send({id: id, removed: true});
});
workspace.currentDesktopChanged.connect(reportAll);
if (workspace.currentActivityChanged) workspace.currentActivityChanged.connect(reportAll);
workspace.windowList().forEach(track);
send({ready: true});
"""

_SINK_XML = """
<node>
  <interface name="dev.fastcu.WindowSink">
    <method name="Report">
      <arg type="s" name="payload" direction="in"/>
    </method>
    <method name="ReportActive">
      <arg type="s" name="payload" direction="in"/>
    </method>
    <method name="ReportWindow">
      <arg type="s" name="payload" direction="in"/>
    </method>
    <method name="ReportCursor">
      <arg type="i" name="x" direction="in"/>
      <arg type="i" name="y" direction="in"/>
    </method>
  </interface>
</node>
"""


def _next_seq() -> int:
    global _SEQ
    with _SEQ_LOCK:
        _SEQ += 1
        return _SEQ


def _qdbus_bin() -> str | None:
    return shutil.which("qdbus6") or shutil.which("qdbus")


def _get_gio():
    import gi

    gi.require_version("GLib", "2.0")
    gi.require_version("Gio", "2.0")
    from gi.repository import Gio, GLib

    return Gio, GLib


def _get_bus_and_iface():
    global _BUS, _SINK_IFACE
    Gio, _GLib = _get_gio()
    if _BUS is None:
        _BUS = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    if _SINK_IFACE is None:
        node_info = Gio.DBusNodeInfo.new_for_xml(_SINK_XML)
        _SINK_IFACE = node_info.lookup_interface("dev.fastcu.WindowSink")
    return _BUS, _SINK_IFACE, Gio, _GLib


def _call_kwin(path: str, method: str, args: tuple[str, ...] = (), timeout_ms: int = 800) -> tuple:
    """`method` with its interface, such as "org.kde.kwin.Scripting.loadScript"."""
    bus, _iface, Gio, GLib = _get_bus_and_iface()
    interface, name = method.rsplit(".", 1)
    params = GLib.Variant(f"({'s' * len(args)})", args) if args else None
    return bus.call_sync("org.kde.KWin", path, interface, name, params, None, Gio.DBusCallFlags.NONE, timeout_ms, None).unpack()


def _unload_script(name: str, timeout_ms: int = 800) -> None:
    with quietly("unload a KWin script"):
        _call_kwin("/Scripting", "org.kde.kwin.Scripting.unloadScript", (name,), timeout_ms)


def _load_and_run_js(
    js_body: str,
    script_name: str,
    timeout_s: float = 1.5,
    unload_after: bool = True,
) -> tuple[str | None, str | None]:
    """Load & run a KWin 6 JS snippet. Returns (script_id, script_path) or (None, None)."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".js", delete=False, encoding="utf-8") as tmp:
        tmp.write(js_body)
        script_path = tmp.name

    script_id: str | None = None
    try:
        try:
            timeout_ms = int(timeout_s * 1000)
            script_id = str(_call_kwin("/Scripting", "org.kde.kwin.Scripting.loadScript", (script_path, script_name), timeout_ms)[0])
            _call_kwin(f"/Scripting/Script{script_id}", "org.kde.kwin.Script.run", timeout_ms=timeout_ms)
        except Exception:
            ignored("run a KWin script over D-Bus")
            if script_id is not None:
                _unload_script(script_name)  # or KWin refuses to load it again
            script_id = _run_with_qdbus(script_path, script_name, timeout_s)
        return (script_id, script_path) if script_id is not None else (None, None)
    finally:
        if unload_after and script_id:
            _unload_script(script_name)
        if unload_after or script_id is None:
            with quietly("delete the script file", OSError):
                Path(script_path).unlink(missing_ok=True)


def _run_with_qdbus(script_path: str, script_name: str, timeout_s: float) -> str | None:
    """The same with KDE's own program, for systems without PyGObject. Returns the id of the script."""
    qdbus = _qdbus_bin()
    if not qdbus:
        return None

    def call(path: str, *what: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([qdbus, "org.kde.KWin", path, *what], capture_output=True, text=True, timeout=timeout_s, check=False)

    with quietly("run a KWin script with qdbus"):
        loaded = call("/Scripting", "org.kde.kwin.Scripting.loadScript", script_path, script_name)
        if loaded.returncode == 0:
            script_id = loaded.stdout.strip()
            call(f"/Scripting/Script{script_id}", "org.kde.kwin.Script.run")
            return script_id
    return None


def _run_kwin_js(js_body: str, timeout_s: float = 1.5) -> str | None:
    """Execute a short-lived KWin 6 script directly over Gio D-Bus (zero qdbus6 forks)."""
    script_name = f"fast_cu_{os.getpid()}_{_next_seq()}"
    sid, _ = _load_and_run_js(js_body, script_name, timeout_s=timeout_s, unload_after=True)
    return sid


def _cleanup_watcher() -> None:
    if _WATCH_STARTED:
        _unload_script(_WATCH_SCRIPT_NAME)


def _ensure_focus_watcher() -> bool:
    """Start the persistent event-driven KWin 6 activeWindow watcher once."""
    global _WATCH_FAILED
    if _WATCH_READY or _WATCH_FAILED:
        return _WATCH_READY
    with _WATCH_LOCK:
        if _WATCH_READY or _WATCH_FAILED:
            return _WATCH_READY
        if _WATCH_STARTED:
            # A watcher is already starting (first report not in yet): wait for it instead of launching a second one.
            _ACTIVE_EVENT.wait(timeout=1.5)
        else:
            _WATCH_FAILED = not _start_focus_watcher()
        return _WATCH_READY


def _start_focus_watcher() -> bool:
    """False if KWin does not take the script. Otherwise its first report sets _WATCH_READY."""
    global _WATCH_STARTED
    if not os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        return False
    try:
        bus, iface_info, _Gio, GLib = _get_bus_and_iface()
    except Exception:
        ignored("reach the session bus")
        return False
    obj_path = f"/dev/fastcu/focus_{os.getpid()}_{time.time_ns()}"  # unique across hot-reloads (the counter restarts)
    bus.register_object(obj_path, iface_info, _on_watch_report, None, None)
    threading.Thread(target=GLib.MainLoop().run, name="fast-cu-kwin-watch", daemon=True).start()
    _WATCH_STARTED = True
    atexit.register(_cleanup_watcher)
    _unload_script(_WATCH_SCRIPT_NAME)  # a stale one left from a previous hot-reload
    _ACTIVE_EVENT.clear()
    if not _run_persistent(_JS_WATCH, _WATCH_SCRIPT_NAME, bus.get_unique_name(), obj_path):
        return False
    _ACTIVE_EVENT.wait(timeout=0.5)
    return True


def _run_persistent(js: str, script_name: str, sender: str, obj_path: str) -> bool:
    """Run a script that stays in KWin and reports to `obj_path`."""
    target = f"var SENDER = {json.dumps(sender)}, PATH = {json.dumps(obj_path)};\n"
    script_id, script_path = _load_and_run_js(target + _JS_APP + js, script_name, timeout_s=1.2, unload_after=False)
    if script_path:
        with quietly("delete the script file", OSError):
            Path(script_path).unlink(missing_ok=True)
    return script_id is not None


def _on_watch_report(_conn, _sender, _path, _iface, method, params, invocation) -> None:
    global _ACTIVE_WIN, _CURSOR_POS, _CURSOR_SEQ, _WATCH_READY
    if method == "ReportActive":
        window = None
        with quietly("read the report on the active window"):
            window = json.loads(params.unpack()[0] or "null")
        with _ACTIVE_LOCK:
            _ACTIVE_WIN = window
            _WATCH_READY = True
        _ACTIVE_EVENT.set()
    elif method == "ReportCursor":
        x, y = params.unpack()
        with _CURSOR_COND:
            _CURSOR_POS = (int(x), int(y))
            _CURSOR_SEQ += 1
            _CURSOR_COND.notify_all()
    invocation.return_value(None)


_TABLE_SCRIPT_NAME = f"fast_cu_window_table_{os.getpid()}"
_TABLE: dict[str, dict] = {}
_TABLE_LAYOUT_AT = 0.0  # when a window last moved, restacked, appeared or vanished
_TABLE_STATE = ""  # "", "ready" or "failed"
_TABLE_READY = threading.Event()
_LAYOUT_KEYS = ("x", "y", "w", "h", "stack", "shown", "active")


def _on_table_report(raw: str) -> None:
    global _TABLE_LAYOUT_AT
    try:
        win = json.loads(raw)
    except Exception:
        ignored("read the report on a window")
        return
    if win.get("ready"):
        _TABLE_READY.set()
        return
    wid = str(win.get("id") or "")
    with _ACTIVE_LOCK:
        old = _TABLE.pop(wid, None)
        if not win.get("removed"):
            _TABLE[wid] = win
        if old is None or win.get("removed") or any(old.get(k) != win.get(k) for k in _LAYOUT_KEYS):
            _TABLE_LAYOUT_AT = time.monotonic()


def window_table_kwin() -> tuple[list[dict], float] | None:
    """Every window that can hold or cover content, with its place in the stack, kept current by a KWin script
    started on first use. `target` marks normal windows and dialogs; the rest (popups, panels, notifications) only covers.

    Returns (windows, time of the last layout change), or None where KWin does not answer.
    """
    global _TABLE_STATE
    if not _TABLE_STATE:
        with _WATCH_LOCK:
            start = not _TABLE_STATE
            _TABLE_STATE = _TABLE_STATE or "failed"  # until proven otherwise, and so that it is tried once
        if start and _start_window_table():
            _TABLE_STATE = "ready"
    if _TABLE_STATE != "ready":
        return None
    with _ACTIVE_LOCK:
        return [dict(w) for w in _TABLE.values()], _TABLE_LAYOUT_AT


def _start_window_table() -> bool:
    if not _ensure_focus_watcher():  # its thread dispatches our D-Bus calls
        return False
    try:
        bus, iface_info, _Gio, _GLib = _get_bus_and_iface()
    except Exception:
        ignored("reach the session bus")
        return False
    sender, obj_path = bus.get_unique_name(), f"/dev/fastcu/table_{os.getpid()}_{time.time_ns()}"

    def _on_method(_conn, _sender, _path, _iface, method, params, invocation):
        if method == "ReportWindow":
            _on_table_report(params.unpack()[0])
        invocation.return_value(None)

    bus.register_object(obj_path, iface_info, _on_method, None, None)
    atexit.register(_unload_script, _TABLE_SCRIPT_NAME)
    if _run_persistent(_JS_TABLE, _TABLE_SCRIPT_NAME, sender, obj_path) and _TABLE_READY.wait(timeout=1.5):
        return True
    _unload_script(_TABLE_SCRIPT_NAME)
    return False


def is_fast_cu_window(win: dict | None) -> bool:
    """The bar, its text field and the settings window belong to the user. KWin knows them only by their process."""
    try:
        args = Path(f"/proc/{int((win or {}).get('pid') or 0)}/cmdline").read_bytes().split(b"\0")
    except (OSError, ValueError):
        return False
    return b"fast_cu.overlay" in args or b"fast_cu.settings_window" in args


def screen_locked() -> bool:
    """True while the session is locked (False if nobody answers)."""
    try:
        bus, _iface, Gio, _GLib = _get_bus_and_iface()
        res = bus.call_sync(
            "org.freedesktop.ScreenSaver",
            "/ScreenSaver",
            "org.freedesktop.ScreenSaver",
            "GetActive",
            None,
            None,
            Gio.DBusCallFlags.NONE,
            300,
            None,
        )
        return bool(res.unpack()[0])
    except Exception:
        ignored("ask whether the screen is locked")
        return False


def active_keyboard_layout() -> int:
    """Number of the keyboard layout in use, in the order of the user's list. KDE answers only if there are several."""
    bus, _iface, Gio, _GLib = _get_bus_and_iface()
    res = bus.call_sync(
        "org.kde.keyboard", "/Layouts", "org.kde.KeyboardLayouts", "getLayout", None, None, Gio.DBusCallFlags.NONE, 300, None
    )
    return int(res.unpack()[0])


def window_rect_in_capture(
    win: dict,
    capture_w: int,
    capture_h: int,
    output_offset: tuple[int, int] = (0, 0),
    output_logical_size: tuple[int, int] | None = None,
) -> list[int] | None:
    """Convert a KWin logical window rect into clamped PipeWire capture pixel ROI [x, y, w, h]."""
    if not win:
        return None
    ox, oy = output_offset
    lw, lh = output_logical_size or (capture_w, capture_h)
    sx = capture_w / max(1, lw)
    sy = capture_h / max(1, lh)
    x0 = max(0, min(capture_w - 1, int(round((win.get("x", 0) - ox) * sx))))
    y0 = max(0, min(capture_h - 1, int(round((win.get("y", 0) - oy) * sy))))
    x1 = max(x0 + 1, min(capture_w, int(round((win.get("x", 0) + win.get("w", 0) - ox) * sx))))
    y1 = max(y0 + 1, min(capture_h, int(round((win.get("y", 0) + win.get("h", 0) - oy) * sy))))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return None
    return [x0, y0, x1 - x0, y1 - y0]


def list_windows_kwin(timeout_s: float = 1.5) -> list[dict]:
    """Query KWin 6 window list via ephemeral script + D-Bus sink (fixed unload ordering)."""
    try:
        bus, iface_info, _Gio, GLib = _get_bus_and_iface()
    except Exception:
        ignored("reach the session bus")
        return []

    sender = bus.get_unique_name()
    token = f"fast_cu_win_{os.getpid()}_{_next_seq()}"
    result_box: dict = {"data": None}
    done = threading.Event()
    # With the focus watcher running, its thread owns the default GLib context and dispatches our
    # callback; a second MainLoop on that context never wakes (waited the full timeout every call).
    # So wait on an Event there, and only spin our own loop when no watcher thread exists.
    own_loop = None if _ensure_focus_watcher() else GLib.MainLoop()
    obj_path = f"/dev/fastcu/{token}"

    def _on_method(_conn, _sender, _path, _iface, method, params, invocation):
        if method == "Report":
            result_box["data"] = params.unpack()[0]
        invocation.return_value(None)
        done.set()
        if own_loop is not None:
            own_loop.quit()

    reg_id = bus.register_object(obj_path, iface_info, _on_method, None, None)

    js = (
        _JS_APP
        + f"""
var out = [];
var wins = workspace.windowList();
for (var i = 0; i < wins.length; i++) {{
    var w = wins[i];
    if (!w.normalWindow) continue;
    out.push(describe(w, {{active: !!w.active, minimized: !!w.minimized}}));
}}
callDBus("{sender}", "{obj_path}", "dev.fastcu.WindowSink", "Report", JSON.stringify(out));
"""
    )

    timer_id = None
    if own_loop is not None:

        def _timeout_cb():
            own_loop.quit()
            return False

        timer_id = GLib.timeout_add(int(timeout_s * 1000), _timeout_cb)
    script_name = f"fast_cu_list_{os.getpid()}_{_next_seq()}"
    script_path: str | None = None
    try:
        sid, script_path = _load_and_run_js(js, script_name, timeout_s=timeout_s, unload_after=False)
        if sid is not None:
            if own_loop is not None:
                own_loop.run()
            else:
                done.wait(timeout_s)
    finally:
        if timer_id is not None:
            GLib.source_remove(timer_id)
        bus.unregister_object(reg_id)
        _unload_script(script_name)
        if script_path:
            try:
                Path(script_path).unlink(missing_ok=True)
            except Exception:
                ignored("delete the script file")

    raw = result_box["data"]
    if not raw:
        return []
    try:
        return json.loads(raw)
    except Exception:
        ignored("read the list of windows")
        return []


def main() -> None:
    """Print the open windows as JSON. The settings window asks this way: a watcher thread would share GTK's main loop."""
    setup_logging()
    print(json.dumps(list_windows_kwin()))


def active_window_kwin() -> dict | None:
    """Return the active window in O(1) (<0.05 ms) via persistent KWin 6 windowActivated watcher."""
    if _ensure_focus_watcher():
        with _ACTIVE_LOCK:
            return dict(_ACTIVE_WIN) if _ACTIVE_WIN is not None else None
    wins = list_windows_kwin(timeout_s=0.8)
    for w in wins:
        if w.get("active"):
            return w
    return None


def cursor_pos_kwin() -> tuple[int, int] | None:
    """Return live logical desktop cursorPos (x, y) in O(1) (<0.05 ms) via KWin 6 watcher."""
    if _ensure_focus_watcher():
        with _ACTIVE_LOCK:
            return _CURSOR_POS
    return None


def cursor_seq() -> int:
    """Return the monotonic cursorPosChanged sequence counter in O(1)."""
    with _ACTIVE_LOCK:
        return _CURSOR_SEQ


def wait_cursor_pos_update(timeout_s: float = 0.03, after_seq: int | None = None) -> tuple[int, int] | None:
    """Wait briefly for the next cursorPosChanged signal after `after_seq` and return the latest (x, y).

    Passing `after_seq` captured BEFORE `uinput.syn()` eliminates the lost-wakeup 25ms stall race.
    """
    if not _ensure_focus_watcher():
        return None
    deadline = time.monotonic() + max(0.001, timeout_s)
    with _CURSOR_COND:
        target = _CURSOR_SEQ if after_seq is None else int(after_seq)
        while target >= _CURSOR_SEQ:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            _CURSOR_COND.wait(timeout=rem)
        return _CURSOR_POS


def focus_window_kwin(query: str, timeout_s: float = 1.5, class_only: bool = False, force: bool = False) -> dict:
    """Activate a window matching app_id or caption via KWin 6 scripting."""
    q_cmp = query.strip().casefold()
    if not q_cmp:
        return {"ok": False, "error": "focus_window query must not be empty"}
    watcher_ok = _ensure_focus_watcher()
    if watcher_ok:
        if not force:
            cur = active_window_kwin()
            if cur:
                hay = f"{cur.get('app_id', '')} {cur.get('caption', '')}".casefold()
                if q_cmp in (str(cur.get("app_id", "")).casefold() if class_only else hay):
                    return {"ok": True, "window": cur}
        _ACTIVE_EVENT.clear()
    q_js = json.dumps(q_cmp)
    js = f"""
var q = {q_js};
var wins = workspace.windowList();
for (var i = 0; i < wins.length; i++) {{
    var w = wins[i];
    if (!w.normalWindow) continue;
    var cap = String(w.caption || "").toLowerCase();
    var cls = String(w.resourceClass || "").toLowerCase();
    if (cls === q || cls.indexOf(q) !== -1 || ({str(not class_only).lower()} && cap.indexOf(q) !== -1)) {{
        w.minimized = false;
        workspace.activeWindow = w;
        break;
    }}
}}
"""
    sid = _run_kwin_js(js, timeout_s=timeout_s)
    if sid is None:
        return {"ok": False, "error": "KWin scripting call failed"}
    if watcher_ok:
        _ACTIVE_EVENT.wait(timeout=0.35)
        win = active_window_kwin()
        if win:
            hay = f"{win.get('app_id', '')} {win.get('caption', '')}".casefold()
            if query.strip().casefold() in (str(win.get("app_id", "")).casefold() if class_only else hay):
                return {"ok": True, "window": win}
    win = None
    for _ in range(4):
        time.sleep(0.08)
        found = [
            w for w in list_windows_kwin() if q_cmp in f"{w.get('app_id', '')} {'' if class_only else w.get('caption', '')}".casefold()
        ]
        if active := next((w for w in found if w.get("active")), None):
            return {"ok": True, "window": active}
        win = next(iter(found), None)
        if win is None:
            return {"ok": False, "window": None, "error": f"no window matches '{query}'"}
    return {"ok": False, "window": win, "error": f"'{query}' was asked to come to the front, but another window stays active"}


if __name__ == "__main__":
    main()
