#!/usr/bin/env python3
"""True Wayland OVERLAY status pill for fast-cu (GTK3 + GtkLayerShell).

Fixes all three Wayland/KWin normal-window limitations:
1. Anchored cleanly at the top of the screen (never stuck in the center).
2. Stays permanently above every window via zwlr_layer_shell_v1 (Layer.OVERLAY)
   with KeyboardMode.NONE (never steals focus).
3. Smoothly draggable on Wayland by updating layer-shell TOP/LEFT margins
   (position is saved to ~/.cache/fast-cu/overlay_pos.json).
"""

from __future__ import annotations

import fcntl
import json
import sys
import time
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("GtkLayerShell", "0.1")
from gi.repository import Gdk, GLib, Gtk, GtkLayerShell

from . import quick_commands
from .capture import CACHE_DIR
from .quiet import ignored, setup_logging
from .safety import GHOST_CURSOR_PX, SafetyGuard
from .voice import VoiceInput
from .voice import installed as voice_installed

POS_FILE = CACHE_DIR / "overlay_pos.json"
NOTE_IDLE_S = 20.0  # an untouched empty note field closes by itself after this long, or it would hold the agent forever
NOTE_IDLE_TEXT_S = 60.0  # with text in it; the text is kept
VOICE_READ_S = 0.6  # recognised text cannot be sent sooner, so a second press cannot send what nobody has seen

POINT_AFTER_S = 3.0  # after a click on "Zeigen", to move the mouse to the thing
AGENT_AT_WORK_S = 15.0  # after its last sign of life, the agent is taken to be in the middle of a task
PROGRAMS_S = 30.0  # the list of installed programs is read again after this long

CSS = b"""
window {
    background-color: transparent;
}
#pill {
    background-color: rgba(24, 24, 30, 0.90);
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-radius: 18px;
    padding: 5px 10px 5px 12px;
}
#dot {
    font-size: 13px;
}
#dot.idle { color: #4cd964; }
#dot.busy { color: #5ea1ff; }
#dot.paused { color: #ff5555; }
#label {
    color: #f2f4f8;
    font-weight: 600;
    font-size: 12px;
}
#toggle-btn {
    background: rgba(255, 255, 255, 0.14);
    color: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 11px;
    padding: 2px 10px;
    font-weight: 600;
    font-size: 11px;
}
#toggle-btn:hover {
    background: rgba(255, 255, 255, 0.26);
}
#note-entry {
    background: rgba(255, 255, 255, 0.92);
    color: #18181e;
    border-radius: 11px;
    padding: 2px 10px;
    font-size: 12px;
}
#note-entry.recording {
    background: #ffd9d9;
    color: #8a0000;
}
#close-btn, #settings-btn {
    background: transparent;
    box-shadow: none;
    color: rgba(255, 255, 255, 0.65);
    border: none;
    padding: 0 3px;
    font-size: 14px;
    font-weight: bold;
}
#close-btn:hover {
    color: #ff6b6b;
}
#settings-btn:hover {
    color: #ffffff;
}
"""


def _load_pos() -> tuple[int, int] | None:
    try:
        if POS_FILE.exists():
            data = json.loads(POS_FILE.read_text(encoding="utf-8"))
            return max(0, int(data["left"])), max(0, int(data["top"]))
    except Exception:
        ignored("read the place of the bar")
    return None


def _save_pos(left: int, top: int) -> None:
    try:
        POS_FILE.parent.mkdir(parents=True, exist_ok=True)
        POS_FILE.write_text(json.dumps({"left": int(left), "top": int(top)}), encoding="utf-8")
    except Exception:
        ignored("save the place of the bar")


class FastCuLayerOverlay(Gtk.Window):
    """Floating Layer.OVERLAY pill with live status, drag via margins, and pause button."""

    def __init__(self) -> None:
        super().__init__(type=Gtk.WindowType.TOPLEVEL)
        self._guard = SafetyGuard()
        self._use_layer = GtkLayerShell.is_supported()
        self._dragging = False
        self._drag_start_root = (0.0, 0.0)
        self._drag_start_margin = (0, 0)
        self._margin_left = 0
        self._margin_top = 14

        self.set_title("fast-cu")
        self.set_decorated(False)
        self.set_resizable(False)
        self.set_accept_focus(False)
        self.set_focus_on_map(False)
        self.set_skip_taskbar_hint(True)
        self.set_skip_pager_hint(True)

        screen = self.get_screen()
        visual = screen.get_rgba_visual()
        if visual is not None:
            self.set_visual(visual)
        self.set_app_paintable(True)

        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(screen, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        # Build pill content inside EventBox for smooth dragging
        self._event_box = Gtk.EventBox()
        self._event_box.set_visible_window(False)
        self._event_box.add_events(Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.BUTTON_RELEASE_MASK | Gdk.EventMask.POINTER_MOTION_MASK)
        self._event_box.connect("button-press-event", self._on_press)
        self._event_box.connect("motion-notify-event", self._on_motion)
        self._event_box.connect("button-release-event", self._on_release)

        pill = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        pill.set_name("pill")

        self._dot = Gtk.Label(label="●")
        self._dot.set_name("dot")
        self._dot.get_style_context().add_class("idle")
        pill.pack_start(self._dot, False, False, 0)

        self._label = Gtk.Label(label="fast-cu · bereit")
        self._label.set_name("label")
        pill.pack_start(self._label, False, False, 0)

        self._toggle_btn = Gtk.Button(label="Pause")
        self._toggle_btn.set_name("toggle-btn")
        self._toggle_btn.set_can_focus(False)
        self._toggle_btn.connect("clicked", self._on_toggle)
        pill.pack_start(self._toggle_btn, False, False, 0)

        self._rules_btn = Gtk.Button(label="")
        self._rules_btn.set_name("toggle-btn")
        self._rules_btn.set_can_focus(False)
        self._rules_btn.set_no_show_all(True)  # only visible while rules run
        self._rules_btn.connect("clicked", self._on_stop_rules)
        self._rules_ts = 0.0
        pill.pack_start(self._rules_btn, False, False, 0)

        self._note_entry = Gtk.Entry()
        self._note_entry.set_name("note-entry")
        self._note_entry.set_width_chars(34)
        self._note_entry.set_placeholder_text("Nachricht an den Agenten")
        self._note_entry.connect("activate", self._on_note_send)
        self._note_entry.connect("changed", self._on_note_changed)
        self._note_entry.connect("key-press-event", self._on_note_key)
        self._note_open = False
        self._note_last_key = 0.0
        self._note_asked = self._guard.note_requested_at()
        self._note_sent: Path | None = None
        self._note_msg = ("", 0.0)  # what the label says about the last note, and until when
        self._note_win = self._build_note_window(visual)

        self._note_btn = Gtk.Button(label="Nachricht")
        self._note_btn.set_name("toggle-btn")
        self._note_btn.set_can_focus(False)
        self._note_btn.connect("clicked", lambda _w: self._cancel_note() if self._note_open else self._open_note())
        pill.pack_start(self._note_btn, False, False, 0)

        self._point = 0.0  # when the user asked to point at something that the open note is about
        self._point_asked = self._guard.point_requested_at()
        self._point_due = 0.0  # when "Zeigen" takes the place under the pointer
        self._point_btn = Gtk.Button(label="Zeigen")
        self._point_btn.set_name("toggle-btn")
        self._point_btn.set_can_focus(False)
        self._point_btn.set_tooltip_text("Zeig mit der Maus auf etwas und frag den Agenten danach")
        self._point_btn.connect("clicked", self._on_point)
        pill.pack_start(self._point_btn, False, False, 0)
        self._command: quick_commands.Command | None = None  # what Enter runs without the agent
        self._agent_at_work = False  # when the note field was opened
        self._programs: list[quick_commands.Program] = []
        self._programs_at = 0.0

        self._voice = VoiceInput()
        self._voice_asked = self._guard.voice_requested_at()
        self._voice_text_at = 0.0  # when recognised text came into the field; 0: the field holds none
        self._voice_btn = Gtk.Button(label="Sprechen")
        self._voice_btn.set_name("toggle-btn")
        self._voice_btn.set_can_focus(False)
        self._voice_btn.set_no_show_all(True)  # only visible when speech input is installed
        self._voice_btn.connect("clicked", lambda _w: self._on_voice())
        pill.pack_start(self._voice_btn, False, False, 0)

        settings_btn = Gtk.Button.new_from_icon_name("open-menu-symbolic", Gtk.IconSize.MENU)
        settings_btn.set_name("settings-btn")
        settings_btn.set_can_focus(False)
        settings_btn.set_tooltip_text("Einstellungen")
        settings_btn.connect("clicked", self._on_settings)
        pill.pack_start(settings_btn, False, False, 0)

        close_btn = Gtk.Button(label="×")
        close_btn.set_name("close-btn")
        close_btn.set_can_focus(False)
        close_btn.connect("clicked", lambda _w: Gtk.main_quit())
        pill.pack_start(close_btn, False, False, 0)

        self._event_box.add(pill)
        self.add(self._event_box)

        if self._use_layer:
            GtkLayerShell.init_for_window(self)
            GtkLayerShell.set_namespace(self, "fast-cu-overlay")
            GtkLayerShell.set_layer(self, GtkLayerShell.Layer.OVERLAY)
            GtkLayerShell.set_keyboard_mode(self, GtkLayerShell.KeyboardMode.NONE)
            GtkLayerShell.set_exclusive_zone(self, 0)
            GtkLayerShell.set_anchor(self, GtkLayerShell.Edge.TOP, True)
            GtkLayerShell.set_anchor(self, GtkLayerShell.Edge.LEFT, True)

            saved = _load_pos()
            if saved is not None:
                self._margin_left, self._margin_top = saved
            else:
                display = Gdk.Display.get_default()
                mon = display.get_primary_monitor() if display else None
                geo = mon.get_geometry() if mon else None
                if geo is None and display and display.get_n_monitors() > 0:
                    geo = display.get_monitor(0).get_geometry()
                if geo is not None:
                    self._margin_left = max(12, geo.width // 2 - 120)
                    self._margin_top = 14
                else:
                    self._margin_left, self._margin_top = 24, 14

            GtkLayerShell.set_margin(self, GtkLayerShell.Edge.LEFT, self._margin_left)
            GtkLayerShell.set_margin(self, GtkLayerShell.Edge.TOP, self._margin_top)
        else:
            self.set_keep_above(True)

        self.connect("destroy", Gtk.main_quit)
        GLib.timeout_add(120, self._refresh)
        self._refresh()

    def _on_toggle(self, _btn) -> None:
        if self._guard.is_paused():
            self._guard.resume()
        else:
            self._guard.pause("paused via overlay")
        self._refresh()

    def _on_stop_rules(self, _btn) -> None:
        self._guard.stop_rules()
        self._rules_btn.hide()
        self._rules_ts = time.monotonic()  # give the servers a moment to drop them

    def _on_settings(self, _btn) -> None:
        # a process of its own: an ordinary window with its own name, and nothing in it can stop the bar
        GLib.spawn_async([sys.executable, "-m", "fast_cu.settings_window"], flags=GLib.SpawnFlags.SEARCH_PATH)

    def _build_note_window(self, visual) -> Gtk.Window:
        """The text field has its own surface: KWin gives it the keyboard when it appears, and the window
        that was active before gets it back when it goes. The pill itself never takes the focus."""
        win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        win.set_title("fast-cu")
        win.set_decorated(False)
        win.set_resizable(False)
        win.set_app_paintable(True)
        if visual is not None:
            win.set_visual(visual)
        box = Gtk.Box()
        box.set_name("pill")
        box.pack_start(self._note_entry, True, True, 0)
        win.add(box)
        box.show_all()
        if self._use_layer:
            GtkLayerShell.init_for_window(win)
            GtkLayerShell.set_namespace(win, "fast-cu-note")
            GtkLayerShell.set_layer(win, GtkLayerShell.Layer.OVERLAY)
            GtkLayerShell.set_keyboard_mode(win, GtkLayerShell.KeyboardMode.EXCLUSIVE)
            GtkLayerShell.set_exclusive_zone(win, 0)
            GtkLayerShell.set_anchor(win, GtkLayerShell.Edge.TOP, True)
            GtkLayerShell.set_anchor(win, GtkLayerShell.Edge.LEFT, True)
        return win

    def _open_note(self) -> None:
        """Show the text field. The agent holds still while it is open, or its keys would end up in it."""
        st = self._guard.read_status()
        self._agent_at_work = bool(st.get("busy")) or time.time() - float(st.get("ts") or 0) < AGENT_AT_WORK_S
        self._guard.hold()
        self._note_open = True
        self._note_last_key = time.monotonic()
        self._note_msg = ("", 0.0)
        self._note_btn.set_label("Abbrechen")
        if self._use_layer:
            GtkLayerShell.set_margin(self._note_win, GtkLayerShell.Edge.LEFT, self._margin_left)
            GtkLayerShell.set_margin(self._note_win, GtkLayerShell.Edge.TOP, self._margin_top + self.get_allocated_height() + 4)
        self._note_win.present()
        self._note_entry.grab_focus()

    def _close_note(self) -> None:
        self._note_open = False
        if not self._note_entry.get_text():
            self._point = 0.0
        self._voice.cancel()
        self._show_voice_state()
        self._note_win.hide()
        self._note_btn.set_label("Nachricht")
        self._guard.hold(False)

    def _cancel_note(self) -> None:
        self._clear_note()
        self._close_note()

    def _clear_note(self) -> None:
        self._note_entry.set_text("")
        self._voice_text_at = 0.0
        self._point = 0.0

    def _on_note_send(self, _entry) -> None:
        if self._voice.state != "idle":
            return self._voice.finish()
        if time.monotonic() - self._voice_text_at < VOICE_READ_S:
            return
        if not self._note_entry.get_text().strip():
            return self._close_note()
        if self._command is not None:
            return self._run_command(self._command)
        self._send_note()

    def _send_note(self) -> None:
        sent = self._guard.send_note(self._note_entry.get_text(), spoken=self._voice_text_at > 0, point=self._point)
        if sent is None:  # keep the text, it can be sent once an agent is there
            self._note_msg = ("kein Agent verbunden", time.monotonic() + 4.0)
            return
        self._note_sent = sent
        self._clear_note()
        self._close_note()

    def _on_note_changed(self, _entry) -> None:
        self._note_last_key = time.monotonic()
        self._find_command()

    def _find_command(self) -> None:
        """What the text asks for, if fast-cu can do it itself. A note about a place is always for the agent."""
        self._command = None
        if not self._point:
            try:
                self._command = quick_commands.understand(
                    self._note_entry.get_text(), quick_commands.user_folders, self._installed_programs
                )
            except Exception:
                ignored("look for a command in the note")

    def _installed_programs(self) -> list[quick_commands.Program]:
        if not self._programs or time.monotonic() - self._programs_at > PROGRAMS_S:
            self._programs, self._programs_at = quick_commands.installed_programs(), time.monotonic()
        return self._programs

    def _run_command(self, command: quick_commands.Command) -> None:
        # while the field still has the keyboard, so that the new window may come to the front
        context = self.get_display().get_app_launch_context()
        context.set_timestamp(Gtk.get_current_event_time())
        self._cancel_note()
        self._note_msg = (f"öffne {command.name}", time.monotonic() + 3.0)

        def failed() -> None:
            self._note_msg = (f"{command.name} ließ sich nicht öffnen", time.monotonic() + 5.0)

        quick_commands.run(command, context, failed)

    def _on_note_key(self, _entry, event) -> bool:
        if event.keyval == Gdk.KEY_Escape:
            self._cancel_note()
            return True
        if event.keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter) and event.state & Gdk.ModifierType.CONTROL_MASK:
            if self._voice.state == "idle" and self._note_entry.get_text().strip():  # for the agent, also if it is a command
                self._send_note()
            return True
        return False

    def _on_point(self, _btn) -> None:
        self._point_due = 0.0 if self._point_due else time.monotonic() + POINT_AFTER_S

    def _refresh_point(self) -> None:
        if self._point_due and time.monotonic() >= self._point_due:
            self._point_due = 0.0
            self._guard.request_point()
        self._point_btn.set_label(f"Zeig hin … {int(self._point_due - time.monotonic()) + 1}" if self._point_due else "Zeigen")
        asked = self._guard.point_requested_at()
        if asked > self._point_asked:
            self._point = self._point_asked = asked
            self._find_command()
            if not self._note_open:
                self._open_note()

    def _note_hint(self) -> str:
        """What will happen with the open note."""
        if self._point:
            name = self._guard.pointed(self._point)
            return "Frage zur gezeigten Stelle" if not name else f"zeigt auf: {name[:40]}"
        return f"Enter öffnet {self._command.name} · Strg+Enter: an den Agenten" if self._command else ""

    def _on_voice(self, shortcut_at: float | None = None) -> None:
        """The button or the shortcut: speak, then done speaking, then send."""
        if self._voice.state != "idle":
            self._voice.finish()
        elif self._note_open and self._voice_text_at:
            self._on_note_send(self._note_entry)
        elif not voice_installed():
            self._note_msg = ("Sprache ist nicht installiert", time.monotonic() + 4.0)
        elif shortcut_at and self._guard.maybe_agent(shortcut_at):  # the agent must not switch on the microphone
            self._guard.hold()  # it stands still for a moment, so the next press is certainly the user's
            self._note_msg = ("Agent war am Zug, bitte nochmal", time.monotonic() + 3.0)
        elif not self._voice.start():
            self._note_msg = ("Mikrofon nicht verfügbar", time.monotonic() + 4.0)
        else:
            if not self._note_open:
                self._open_note()
            self._show_voice_state()

    def stop_voice(self) -> None:
        self._voice.close()

    def _show_voice_state(self) -> None:
        state = self._voice.state
        self._note_entry.set_editable(state == "idle")
        ctx = self._note_entry.get_style_context()
        (ctx.add_class if state == "recording" else ctx.remove_class)("recording")

    def _refresh_voice(self) -> None:
        asked = self._guard.voice_requested_at()
        if asked > self._voice_asked:
            self._voice_asked = asked
            self._on_voice(asked)
        if (result := self._voice.poll()) is not None:
            kind, text = result
            if kind == "text":
                before = self._note_entry.get_text().rstrip()
                self._voice_text_at = time.monotonic()
                self._note_entry.set_text(f"{before} {text}".lstrip())
                self._note_entry.set_position(-1)
                if self._command is not None and not before and not self._agent_at_work:
                    self._run_command(self._command)  # harmless, and nobody else can be meant
                elif self._command is None:
                    self._note_msg = ("prüfen, Enter sendet", time.monotonic() + 4.0)
            else:
                self._note_msg = (text, time.monotonic() + 4.0)
        if self._voice.state != "idle":
            self._note_last_key = time.monotonic()
        self._show_voice_state()
        self._voice_btn.set_visible(voice_installed())
        self._voice_btn.set_label(
            "Fertig" if self._voice.state != "idle" else "Senden" if self._note_open and self._voice_text_at else "Sprechen"
        )

    def _refresh_note(self) -> None:
        asked = self._guard.note_requested_at()
        if asked > self._note_asked:
            self._note_asked = asked
            if not self._note_open:
                self._open_note()
        if self._note_open:
            limit = NOTE_IDLE_TEXT_S if self._note_entry.get_text() else NOTE_IDLE_S
            if time.monotonic() - self._note_last_key > limit:
                self._close_note()
            else:
                self._guard.hold()
        if self._note_sent is not None and not self._note_sent.exists():
            self._note_sent = None
            self._note_msg = ("Nachricht gelesen", time.monotonic() + 3.0)

    def _refresh_rules(self) -> None:
        if time.monotonic() - self._rules_ts < 1.0:
            return
        self._rules_ts = time.monotonic()
        names = self._guard.running_rules()
        self._rules_btn.set_label("1 Regel stoppen" if len(names) == 1 else f"{len(names)} Regeln stoppen")
        self._rules_btn.set_tooltip_text("\n".join(names))
        self._rules_btn.set_visible(bool(names))

    def _on_press(self, _widget, event) -> bool:
        if event.button == 1 and self._use_layer:
            self._dragging = True
            self._drag_start_root = (event.x_root, event.y_root)
            self._drag_start_margin = (self._margin_left, self._margin_top)
            return True
        return False

    def _on_motion(self, _widget, event) -> bool:
        if self._dragging and self._use_layer:
            dx = int(round(event.x_root - self._drag_start_root[0]))
            dy = int(round(event.y_root - self._drag_start_root[1]))
            self._margin_left = max(0, self._drag_start_margin[0] + dx)
            self._margin_top = max(0, self._drag_start_margin[1] + dy)
            GtkLayerShell.set_margin(self, GtkLayerShell.Edge.LEFT, self._margin_left)
            GtkLayerShell.set_margin(self, GtkLayerShell.Edge.TOP, self._margin_top)
            return True
        return False

    def _on_release(self, _widget, _event) -> bool:
        if self._dragging:
            self._dragging = False
            _save_pos(self._margin_left, self._margin_top)
            return True
        return False

    def _refresh(self) -> bool:
        self._refresh_rules()
        self._refresh_point()
        self._refresh_voice()
        self._refresh_note()
        st = self._guard.read_status()
        paused = bool(st.get("paused"))
        busy = bool(st.get("busy"))
        action = str(st.get("action") or "idle")
        ts = float(st.get("ts") or 0)
        recent = (time.time() - ts) < 1.8

        ctx = self._dot.get_style_context()
        for cls in ("idle", "busy", "paused"):
            ctx.remove_class(cls)

        if paused:
            ctx.add_class("paused")
            self._label.set_text("fast-cu · PAUSIERT")
            self._toggle_btn.set_label("Weiter")
        elif action == "waiting" and recent:
            ctx.add_class("idle")
            self._label.set_text("fast-cu · wartet auf dich")
            self._toggle_btn.set_label("Pause")
        elif busy or (recent and action not in {"idle", "paused"}):
            ctx.add_class("busy")
            self._label.set_text(f"fast-cu · {action}")
            self._toggle_btn.set_label("Pause")
        else:
            ctx.add_class("idle")
            self._label.set_text("fast-cu · bereit")
            self._toggle_btn.set_label("Pause")
        if self._voice.state == "recording":
            for cls in ("idle", "busy"):
                ctx.remove_class(cls)
            ctx.add_class("paused")
            self._label.set_text(f"MIKROFON AN · {self._voice.seconds()} s")
        elif self._voice.state == "recognizing":
            self._label.set_text("fast-cu · erkenne Sprache …")
        elif time.monotonic() < self._note_msg[1]:
            self._label.set_text(f"fast-cu · {self._note_msg[0]}")
        elif self._note_open and (hint := self._note_hint()):
            self._label.set_text(hint)
        elif self._note_sent is not None:
            self._label.set_text(f"{self._label.get_text()} · Nachricht noch ungelesen")
        return True


def _read_cursor_event() -> dict | None:
    try:
        p = CACHE_DIR / "cursor_state.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        ignored("read the state of the cursor")
    return None


class FastCuGhostCursor(Gtk.Window):
    """Click-through Layer.OVERLAY virtual AI pointer + click ripple (follows cursor_state.json)."""

    def __init__(self, size: int = GHOST_CURSOR_PX) -> None:
        super().__init__(type=Gtk.WindowType.TOPLEVEL)
        self._size = int(size)
        self._half = self._size // 2
        self._last_ts = 0.0
        self._kind = "move"
        self._alpha = 0.0
        self._ripple = 0.0
        self.set_decorated(False)
        self.set_app_paintable(True)
        self.set_accept_focus(False)
        self.set_focus_on_map(False)
        self.set_default_size(self._size, self._size)

        screen = self.get_screen()
        visual = screen.get_rgba_visual() if screen else None
        if visual is not None:
            self.set_visual(visual)

        self._use_layer = False
        try:
            GtkLayerShell.init_for_window(self)
            GtkLayerShell.set_namespace(self, "fast-cu-cursor")
            GtkLayerShell.set_layer(self, GtkLayerShell.Layer.OVERLAY)
            GtkLayerShell.set_keyboard_mode(self, GtkLayerShell.KeyboardMode.NONE)
            GtkLayerShell.set_exclusive_zone(self, -1)
            GtkLayerShell.set_anchor(self, GtkLayerShell.Edge.TOP, True)
            GtkLayerShell.set_anchor(self, GtkLayerShell.Edge.LEFT, True)
            self._use_layer = True
        except Exception:
            ignored("put the ghost cursor above the windows")

        area = Gtk.DrawingArea()
        area.set_size_request(self._size, self._size)
        area.connect("draw", self._on_draw)
        self.add(area)
        self._area = area

        self.connect("realize", self._make_click_through)
        GLib.timeout_add(33, self._tick)

    def _make_click_through(self, _w) -> None:
        try:
            import cairo

            empty = cairo.Region()
            self.input_shape_combine_region(empty)
        except Exception:
            ignored("let clicks through the ghost cursor")

    def _on_draw(self, _widget, cr) -> bool:
        import cairo

        cr.set_operator(cairo.OPERATOR_SOURCE)
        cr.set_source_rgba(0, 0, 0, 0)
        cr.paint()
        if self._alpha <= 0.02:
            return False
        cr.set_operator(cairo.OPERATOR_OVER)
        cx, cy = float(self._half), float(self._half)

        # Expanding ripple ring on click
        if self._kind == "click" and self._ripple < 1.0:
            r = 8.0 + 26.0 * self._ripple
            ra = (1.0 - self._ripple) * 0.85 * self._alpha
            cr.set_source_rgba(0.0, 0.90, 1.0, ra)
            cr.set_line_width(3.0)
            cr.arc(cx, cy, r, 0, 6.2831853)
            cr.stroke()

        # Glowing cyan AI pointer arrow + dot
        cr.set_source_rgba(0.0, 0.88, 1.0, 0.92 * self._alpha)
        cr.move_to(cx, cy)
        cr.line_to(cx + 16.0, cy + 12.0)
        cr.line_to(cx + 7.5, cy + 13.5)
        cr.line_to(cx + 4.5, cy + 21.0)
        cr.close_path()
        cr.fill_preserve()
        cr.set_source_rgba(0.05, 0.08, 0.14, 0.95 * self._alpha)
        cr.set_line_width(1.6)
        cr.stroke()
        return False

    def _tick(self) -> bool:
        ev = _read_cursor_event()
        now = time.time()
        if ev:
            ts = float(ev.get("ts") or 0.0)
            age = now - ts
            if age < 0.9:
                if ts > self._last_ts:
                    self._last_ts = ts
                    self._kind = str(ev.get("kind") or "move")
                    self._ripple = 0.0
                    if self._use_layer:
                        GtkLayerShell.set_margin(self, GtkLayerShell.Edge.LEFT, max(0, int(ev["x"]) - self._half))
                        GtkLayerShell.set_margin(self, GtkLayerShell.Edge.TOP, max(0, int(ev["y"]) - self._half))
                self._alpha = max(0.0, 1.0 - max(0.0, age - 0.35) / 0.55)
                if self._kind == "click":
                    self._ripple = min(1.0, age / 0.38)
            else:
                was_vis = self._alpha > 0.0
                self._alpha = 0.0
                if not was_vis:
                    return True
        else:
            if self._alpha <= 0.0:
                return True
            self._alpha = 0.0
        self._area.queue_draw()
        return True


def main() -> None:
    import os

    setup_logging()
    # Every server starts an overlay. Only one may answer the shortcuts, or two would record; the others wait their turn.
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    only_one = open(CACHE_DIR / "overlay.lock", "w")  # noqa: SIM115  (locked until the program ends)
    fcntl.flock(only_one, fcntl.LOCK_EX)
    win = FastCuLayerOverlay()
    win.show_all()
    if os.environ.get("FAST_CU_GHOST_CURSOR", "").strip() in ("1", "true", "yes"):
        ghost = FastCuGhostCursor()
        ghost.show_all()
    Gtk.main()
    win.stop_voice()


if __name__ == "__main__":
    main()
