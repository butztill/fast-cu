#!/usr/bin/env python3
"""The settings window behind the button in the fast-cu bar: a permission per app, and how long the agent waits.

Every change is saved at once and applies from the agent's next input on. While this window has the keyboard, the
agent holds still; input into it is refused at any time (runtime._refuse).
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from dataclasses import replace

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, Gio, GLib, Gtk, Pango

from . import settings
from .accessibility import share_controls
from .policy import Policy
from .quiet import setup_logging
from .safety import SafetyGuard

APP_ID = "dev.fastcu.Settings"
IDLE_CLOSE_S = 120.0  # everything is saved already, and a forgotten window would hold the agent
_LABELS = {settings.NEVER: "Nie anfassen", settings.ASK: "Immer nachfragen", settings.FREE: "Frei"}
_STANDARD_MEANS = {settings.NEVER: "nie anfassen", settings.ASK: "nachfragen", settings.FREE: "frei", "": "bei Riskantem fragen"}
_HELP = (
    (
        "Standard",
        "Fragt vor Klicks auf Löschen, Senden, Bezahlen und Ähnliches, vor Strg+Enter und Umschalt+Entf. In Terminals, Mail und Chat vor jedem Enter, im Browser vor Enter auf heiklen Seiten.",
    ),
    ("Immer nachfragen", "Wie Standard, und zusätzlich vor jedem Enter."),
    ("Frei", "Keine Rückfrage mehr in dieser App, auch nicht vor Löschen, Senden oder Bezahlen."),
    ("Nie anfassen", "Kein Klick und kein Tastendruck. Auf Bildschirmfotos kann der Agent das Fenster weiterhin sehen."),
)
CSS = b"""
.help, .detail { font-size: 90%; opacity: 0.75; }
.warn { color: #c0392b; font-size: 90%; }
"""


def _label(text: str, *classes: str, wrap: bool = False) -> Gtk.Label:
    out = Gtk.Label(label=text, xalign=0.0)
    if wrap:
        out.set_line_wrap(True)
        out.set_max_width_chars(60)
    else:
        out.set_ellipsize(Pango.EllipsizeMode.END)
    for c in classes:
        out.get_style_context().add_class(c)
    return out


def _installed() -> dict[str, tuple[str, Gio.Icon | None]]:
    """Name and icon of every app in the menu, by desktop file name (lower case)."""
    out = {}
    for info in Gio.AppInfo.get_all():
        if info.should_show() and (app := (info.get_id() or "").removesuffix(".desktop").lower()):
            out[app] = (info.get_display_name() or app, info.get_icon())
    return out


class SettingsWindow(Gtk.ApplicationWindow):
    def __init__(self, app: Gtk.Application) -> None:
        super().__init__(application=app, title="fast-cu: Einstellungen")
        self.set_default_size(560, 640)
        self.set_icon_name("preferences-system")
        self._guard = SafetyGuard()
        self._policy = Policy.load()
        self._settings = settings.load()
        self._installed = _installed()
        self._open: dict[str, str] = {}  # app_id of the open windows -> desktop file name
        self._rows: dict[str, Gtk.ListBoxRow] = {}
        self._last_input = time.monotonic()
        self._same_width = Gtk.SizeGroup(mode=Gtk.SizeGroupMode.HORIZONTAL)

        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(self.get_screen(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, margin=16)
        self.add(page)

        self._problem = Gtk.Box(spacing=10)
        self._problem_text = _label("", "warn", wrap=True)
        self._problem.pack_start(self._problem_text, True, True, 0)
        self._reset_btn = Gtk.Button(label="Zurücksetzen", valign=Gtk.Align.CENTER)
        self._reset_btn.connect("clicked", self._on_reset)
        self._problem.pack_start(self._reset_btn, False, False, 0)
        self._problem.show_all()
        self._problem.set_no_show_all(True)
        page.pack_start(self._problem, False, False, 0)

        wait = Gtk.Box(spacing=10)
        text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        text.pack_start(_label("Wartezeit in Sekunden"), False, False, 0)
        text.pack_start(_label("So lange wartet der Agent, nachdem du die Maus benutzt hast.", "detail"), False, False, 0)
        wait.pack_start(text, True, True, 0)
        self._quiet = Gtk.SpinButton.new_with_range(*settings.QUIET_RANGE, 1.0)
        self._quiet.set_valign(Gtk.Align.CENTER)
        self._quiet.set_value(self._settings.quiet_s)
        self._quiet.connect("value-changed", self._on_quiet)
        wait.pack_start(self._quiet, False, False, 0)
        page.pack_start(wait, False, False, 0)

        read = Gtk.Box(spacing=10)
        text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        text.pack_start(_label("Knöpfe und Schalter der Programme lesen"), False, False, 0)
        text.pack_start(
            _label("Der Agent trifft besser. Schaltet dafür die Barrierefreiheit für alle Programme ein.", "detail", wrap=True),
            False,
            False,
            0,
        )
        read.pack_start(text, True, True, 0)
        self._controls = Gtk.Switch(valign=Gtk.Align.CENTER, active=self._settings.controls)
        self._controls.connect("notify::active", self._on_controls)
        read.pack_start(self._controls, False, False, 0)
        page.pack_start(read, False, False, 0)
        page.pack_start(Gtk.Separator(), False, False, 4)

        text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        text.pack_start(_label("Was der Agent in jeder App darf"), False, False, 0)
        text.pack_start(_label("Hier stehen die geöffneten Apps. Die Suche findet auch die anderen.", "detail"), False, False, 0)
        page.pack_start(text, False, False, 0)
        self._search = Gtk.SearchEntry(placeholder_text="App suchen")
        self._search.connect("search-changed", lambda _w: self._list.invalidate_filter())
        page.pack_start(self._search, False, False, 0)
        self._list: Gtk.ListBox = Gtk.ListBox(selection_mode=Gtk.SelectionMode.NONE)
        self._list.set_filter_func(self._visible_row)
        self._list.set_sort_func(self._order)
        self._list.set_placeholder(self._placeholder())
        scroll = Gtk.ScrolledWindow(shadow_type=Gtk.ShadowType.IN)
        scroll.add(self._list)
        page.pack_start(scroll, True, True, 0)

        grid = Gtk.Grid(column_spacing=12, row_spacing=4)
        for i, (name, meaning) in enumerate(_HELP):
            head = _label(name, "help")
            head.set_valign(Gtk.Align.START)
            grid.attach(head, 0, i, 1, 1)
            grid.attach(_label(meaning, "help", wrap=True), 1, i, 1, 1)
        page.pack_start(grid, False, False, 0)

        self._fill()
        self._show_problem()
        self._search.grab_focus()
        self.add_events(Gdk.EventMask.POINTER_MOTION_MASK)
        self.connect("event", self._on_event)
        self.connect("destroy", lambda _w: self._guard.hold(False, "settings"))
        GLib.timeout_add(500, self._tick)
        threading.Thread(target=self._ask_open_windows, daemon=True).start()

    # The list: apps with a rule and open apps first; the search also finds everything that is installed.

    @staticmethod
    def _placeholder() -> Gtk.Label:
        out = Gtk.Label(label="Nichts gefunden", margin=20)
        out.show()
        return out

    def _known(self, app: str) -> tuple[str, Gio.Icon | None]:
        return self._installed.get(app) or self._installed.get(self._open.get(app, "")) or (app, None)

    def _fill(self) -> None:
        shown_by = {desktop for desktop in self._open.values() if desktop}
        rules = self._settings.apps
        opened = {app for app, desktop in self._open.items() if app in rules or desktop not in rules}
        for app in {*rules, *opened, *(a for a in self._installed if a not in shown_by)}:
            if app not in self._rows:
                self._rows[app] = self._build_row(app)
                self._list.add(self._rows[app])
        for app in [a for a in self._rows if a in shown_by and a not in opened and a not in rules]:
            self._list.remove(self._rows.pop(app))  # stands there under the name of its window now
        self._list.show_all()
        self._list.invalidate_sort()
        self._list.invalidate_filter()

    def _build_row(self, app: str) -> Gtk.ListBoxRow:
        name, icon = self._known(app)
        row = Gtk.ListBoxRow(activatable=False)
        row.app, row.name = app, name
        box = Gtk.Box(spacing=10, margin=8)
        image = (
            Gtk.Image.new_from_gicon(icon, Gtk.IconSize.LARGE_TOOLBAR)
            if icon
            else Gtk.Image.new_from_icon_name("application-x-executable", Gtk.IconSize.LARGE_TOOLBAR)
        )
        image.set_pixel_size(24)  # some themes only have larger ones
        box.pack_start(image, False, False, 0)
        text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, valign=Gtk.Align.CENTER)
        text.pack_start(_label(name), False, False, 0)
        if name.lower() != app:
            text.pack_start(_label(app, "detail"), False, False, 0)
        row.warning = _label("Keine Rückfragen mehr, auch nicht vor Löschen, Senden, Bezahlen", "warn", wrap=True)
        row.warning.set_no_show_all(True)
        text.pack_start(row.warning, False, False, 0)
        box.pack_start(text, True, True, 0)
        row.choice = Gtk.ComboBoxText(valign=Gtk.Align.CENTER)
        self._same_width.add_widget(row.choice)
        row.choice.append("standard", f"Standard ({_STANDARD_MEANS[self._policy.standard(app)]})")
        for level in (settings.ASK, settings.FREE, settings.NEVER):
            row.choice.append(level, _LABELS[level])
        row.choice.set_active_id(self._settings.apps.get(app) or "standard")
        row.warning.set_visible(self._settings.apps.get(app) == settings.FREE)
        row.choice.connect("changed", self._on_choice, row)
        row.choice.connect("scroll-event", lambda w, _e: w.stop_emission_by_name("scroll-event"))  # scroll the list, not the rule
        box.pack_start(row.choice, False, False, 0)
        row.add(box)
        return row

    def _visible_row(self, row: Gtk.ListBoxRow) -> bool:
        if want := self._search.get_text().strip().lower():
            return want in row.name.lower() or want in row.app
        return row.app in self._settings.apps or row.app in self._open or self._policy.standard(row.app) == settings.NEVER

    def _order(self, a: Gtk.ListBoxRow, b: Gtk.ListBoxRow) -> int:
        ka, kb = ((r.app not in self._settings.apps, r.app not in self._open, r.name.lower()) for r in (a, b))
        return (ka > kb) - (ka < kb)

    def _ask_open_windows(self) -> None:
        try:
            out = subprocess.run(
                [sys.executable, "-m", "fast_cu.kwin_bridge"], capture_output=True, text=True, timeout=10, check=True
            ).stdout
            windows = json.loads(out)
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        GLib.idle_add(self._add_open, windows)

    def _add_open(self, windows: list[dict]) -> bool:
        for w in windows:
            app = str(w.get("app_id") or "").lower()
            if app and w.get("caption") and app != APP_ID.lower():  # the bar has no caption
                self._open[app] = str(w.get("desktop") or "").lower()
        self._fill()
        return False

    # Changes

    def _save(self, **changes) -> None:
        self._settings = replace(self._settings, error="", **changes)
        try:
            settings.save(self._settings)
        except OSError as exc:
            self._settings.error = str(exc)
        self._show_problem()

    def _on_choice(self, combo: Gtk.ComboBoxText, row: Gtk.ListBoxRow) -> None:
        apps = {k: v for k, v in self._settings.apps.items() if k != row.app}
        if (level := combo.get_active_id()) in settings.LEVELS:
            apps[row.app] = level
        row.warning.set_visible(level == settings.FREE)
        self._save(apps=apps)

    def _on_quiet(self, spin: Gtk.SpinButton) -> None:
        self._save(quiet_s=spin.get_value())

    def _on_controls(self, switch: Gtk.Switch, _param: object) -> None:
        self._save(controls=switch.get_active())
        try:
            share_controls(switch.get_active())
        except GLib.Error as exc:
            print(f"fast-cu: accessibility could not be switched: {exc}", file=sys.stderr)

    def _on_reset(self, _btn: Gtk.Button) -> None:
        self._save(apps={}, quiet_s=settings.QUIET_S)
        self._quiet.set_value(settings.QUIET_S)
        for row in self._rows.values():
            row.choice.set_active_id("standard")

    def _show_problem(self) -> None:
        """A broken file refuses all input, so say it and offer the way out. Until then nothing here can be changed."""
        if self._policy.error:
            text = f"Der Agent darf gerade nichts: Die Datei policy.toml ist fehlerhaft. {self._policy.error}"
        elif self._settings.error:
            text = "Der Agent darf gerade nichts: Die Einstellungen wurden außerhalb dieses Fensters geändert. Zurücksetzen löscht alle Regeln hier."
        else:
            text = ""
        self._problem_text.set_text(text)
        self._problem.set_visible(bool(text))
        self._reset_btn.set_visible(bool(self._settings.error))
        self._list.set_sensitive(not self._settings.error)
        self._quiet.set_sensitive(not self._settings.error)
        self._controls.set_sensitive(not self._settings.error)

    # The agent holds still while the user is in here.

    def _on_event(self, _widget: Gtk.Widget, event: Gdk.Event) -> bool:
        if event.type in (Gdk.EventType.MOTION_NOTIFY, Gdk.EventType.KEY_PRESS, Gdk.EventType.BUTTON_PRESS, Gdk.EventType.ENTER_NOTIFY):
            self._last_input = time.monotonic()
        if event.type == Gdk.EventType.KEY_PRESS and event.keyval == Gdk.KEY_Escape and not self._search.get_text():
            self.close()
            return True
        return False

    def _tick(self) -> bool:
        if time.monotonic() - self._last_input > IDLE_CLOSE_S:
            self.close()
            return False
        self._guard.hold(self.is_active(), "settings")
        return True


def main() -> None:
    setup_logging()
    GLib.set_prgname(APP_ID)  # the window's app_id on Wayland
    app = Gtk.Application(application_id=APP_ID)
    # a second start only raises the window that is already open
    app.connect("activate", lambda a: (a.get_active_window() or SettingsWindow(a)).show_all() or a.get_active_window().present())
    app.run([])


if __name__ == "__main__":
    main()
