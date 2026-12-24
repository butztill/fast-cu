"""Scoped AT-SPI2 reader, element cache, native actions, and compact tree diffs."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from . import controls
from .grounding import contains_text, numbers_present
from .vision import Mark

INTERACTIVE_ROLES = {
    "push button",
    "button",  # the newer name of the same role
    "toggle button",
    "check box",
    "radio button",
    "menu item",
    "check menu item",
    "radio menu item",
    "menu",
    "combo box",
    "text",
    "entry",
    "password text",
    "link",
    "page tab",
    "list item",
    "tree item",
    "slider",
    "spin button",
    "icon",
    "heading",
    "dialog",
    "frame",
    "window",
}

_TOPLEVEL_ROLES = {"frame", "window", "dialog"}


def _toolkit(app: Any) -> tuple[int, str]:
    """Process id and toolkit of an application: "qt", "gtk3", "gtk4", "gecko" (Firefox) or whatever it says."""
    try:
        name, version = str(app.get_toolkit_name() or "").lower(), str(app.get_toolkit_version() or "")
        return int(app.get_process_id()), f"gtk{version[:1]}" if name == "gtk" else name
    except Exception:
        return 0, ""


@dataclass
class TreeNode:
    """Compact representation of an AT-SPI2 accessible node."""

    key: str
    index: int
    role: str
    name: str
    text: str = ""
    states: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    bounds: Optional[tuple[int, int, int, int]] = None  # x, y, w, h
    raw_obj: Any = field(default=None, repr=False, compare=False)

    def sig(self) -> tuple:
        return (self.role, self.name, self.text, tuple(sorted(self.states)), self.bounds)

    def to_compact(self, detail: str = "minimal") -> dict:
        d: dict[str, Any] = {"i": self.index, "r": self.role}
        if self.name:
            d["n"] = self.name[:80]
        if self.text and self.text != self.name:
            d["t"] = self.text[:80]
        if self.states:
            interesting = [
                s
                for s in self.states
                if s in {"focused", "checked", "expanded", "selected", "pressed", "busy", "editable", "enabled"}
            ]
            if interesting:
                d["s"] = interesting
        if detail != "minimal":
            if self.actions:
                d["a"] = self.actions
            if self.bounds:
                d["b"] = list(self.bounds)
        return d


def compute_tree_diff(prev_nodes: list[TreeNode], curr_nodes: list[TreeNode]) -> dict:
    """Compute compact + / - / ~ diff between two AT-SPI node lists.

    Avoids resending hundreds of unchanged UI nodes on every turn.
    """
    prev_map = {n.key: n for n in prev_nodes}
    curr_map = {n.key: n for n in curr_nodes}

    added: list[dict] = []
    changed: list[dict] = []
    removed: list[str] = []

    for key, node in curr_map.items():
        if key not in prev_map:
            added.append(node.to_compact("minimal"))
        elif prev_map[key].sig() != node.sig():
            changed.append(node.to_compact("minimal"))

    for key, node in prev_map.items():
        if key not in curr_map:
            removed.append(f"{node.role}:{node.name[:40]}")

    return {
        "added": added,
        "changed": changed,
        "removed": removed[:50],
        "unchanged_count": max(0, len(curr_map) - len(added) - len(changed)),
        "total": len(curr_map),
    }


def nodes_to_marks(nodes: list[TreeNode], max_marks: int = 40) -> list[Mark]:
    """Convert interactive AT-SPI nodes with valid bounds to Set-of-Mark badges."""
    marks: list[Mark] = []
    for n in nodes:
        if not n.bounds:
            continue
        x, y, w, h = n.bounds
        if w < 6 or h < 6 or x < -200 or y < -200:
            continue
        if n.role not in INTERACTIVE_ROLES and not n.actions:
            continue
        marks.append(Mark(id=len(marks) + 1, x=x, y=y, w=w, h=h, label=n.name, role=n.role))
        if len(marks) >= max_marks:
            break
    return marks


def _reachable_bus(gio: Any) -> str:
    """Address of the accessibility bus after a test connection; raises if it cannot be reached."""
    address = os.environ.get("AT_SPI_BUS_ADDRESS")
    if not address:
        session = gio.bus_get_sync(gio.BusType.SESSION, None)
        reply = session.call_sync(
            "org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus", "GetAddress", None, None, gio.DBusCallFlags.NONE, 3000, None
        )
        address = str(reply.unpack()[0])
    flags = gio.DBusConnectionFlags.AUTHENTICATION_CLIENT | gio.DBusConnectionFlags.MESSAGE_BUS_CONNECTION
    gio.DBusConnection.new_for_address_sync(address, flags, None, None).close_sync(None)
    return address


class AtSpiCache:
    """Reads and caches scoped AT-SPI2 trees with diff & semantic action support."""

    def __init__(self, place: Optional[Callable[[int, str, tuple[int, int, int, int]], Optional[tuple[int, int, int, int]]]] = None) -> None:
        self._place = place  # (process id, window title, box in the window) -> box in the captured picture
        self._last_nodes: list[TreeNode] = []
        self._last_by_index: dict[int, TreeNode] = {}
        self._last_snapshot_id = 0
        self._atspi = None
        self._init_lock = threading.Lock()
        self._init_error: Optional[str] = None
        self._retry_at = 0.0

    def _ensure_atspi(self):
        """The Atspi library, connected; None if there is none. libatspi ends the whole process when its first
        connection fails, so the bus is tried before, and the library gets exactly the address that worked."""
        with self._init_lock:
            if self._atspi is not None or time.monotonic() < self._retry_at:
                return self._atspi
            try:
                import gi

                gi.require_version("Atspi", "2.0")
                from gi.repository import Atspi, Gio

                before = os.environ.get("AT_SPI_BUS_ADDRESS")
                os.environ["AT_SPI_BUS_ADDRESS"] = _reachable_bus(Gio)
                try:
                    Atspi.init()
                finally:
                    if before is None:
                        del os.environ["AT_SPI_BUS_ADDRESS"]  # programs started later must ask for themselves
                    else:
                        os.environ["AT_SPI_BUS_ADDRESS"] = before
                self._atspi, self._init_error = Atspi, None
            except Exception as exc:
                self._init_error = str(exc)
                self._retry_at = time.monotonic() + 10.0  # the service may come back
            return self._atspi

    @property
    def error(self) -> Optional[str]:
        return self._init_error

    @property
    def available(self) -> bool:
        return self._ensure_atspi() is not None

    @property
    def snapshot_id(self) -> int:
        return self._last_snapshot_id

    @property
    def last_nodes(self) -> list[TreeNode]:
        return self._last_nodes

    def get_by_index(self, index: int) -> Optional[TreeNode]:
        return self._last_by_index.get(index)

    def find_semantic(
        self,
        text: Optional[str] = None,
        role: Optional[str] = None,
        nodes: Optional[list[TreeNode]] = None,
    ) -> list[TreeNode]:
        """Find matching nodes by role/name/text substring (case-insensitive)."""
        pool = nodes if nodes is not None else self._last_nodes
        t = text.casefold().strip() if text else ""
        r = role.casefold().strip() if role else ""
        key = controls.sign(t)
        exact: list[TreeNode] = []
        keys: list[TreeNode] = []  # of a calculator, which calls 8 "Eight"
        partial: list[TreeNode] = []
        for n in pool:
            if r and r not in n.role.casefold():
                continue
            hay_name = n.name.casefold()
            hay_text = n.text.casefold()
            if not t:
                partial.append(n)
            elif t == hay_name or t == hay_text:
                exact.append(n)
            elif key and controls.is_key(n.role.casefold(), n.name, key):
                keys.append(n)
            elif any(contains_text(t, hay) and numbers_present(t, hay) for hay in (hay_name, hay_text)):
                partial.append(n)
        return exact + keys + partial

    def is_any_busy(self) -> bool:
        for n in self._last_nodes:
            if "busy" not in n.states:
                continue
            obj = n.raw_obj
            if obj is not None:
                try:
                    st = obj.get_state_set()
                    if st is not None:
                        import gi

                        gi.require_version("Atspi", "2.0")
                        from gi.repository import Atspi

                        if st.contains(Atspi.StateType.BUSY):
                            return True
                        continue
                except Exception:
                    continue
            return True
        return False

    @staticmethod
    def owner(node: TreeNode) -> tuple[int, str]:
        """Process id and name of the application an element belongs to, as far as it tells."""
        pid, name = 0, ""
        try:
            pid = int(node.raw_obj.get_process_id())
        except Exception:
            pass
        try:
            name = str(node.raw_obj.get_application().get_name() or "")
        except Exception:
            pass
        return pid, name

    def invoke_action(self, node: TreeNode, preferred: tuple[str, ...] = ("click", "press", "toggle", "activate"), only_preferred: bool = False) -> dict:
        """Invoke a native AT-SPI action on a cached node.

        `only_preferred` leaves out others, such as "SetFocus" or "Increase", which do not do what a click does.
        """
        obj = node.raw_obj
        if obj is None:
            return {"ok": False, "error": "node has no live AT-SPI handle"}
        try:
            action_iface = obj.get_action_iface()
            if action_iface is None:
                return {"ok": False, "error": "element exposes no AT-SPI Action interface"}
            count = action_iface.get_n_actions()
            names = [(i, (action_iface.get_action_name(i) or "").lower()) for i in range(count)]
            for target in preferred:
                for idx, name in names:
                    if name == target:
                        ok = bool(action_iface.do_action(idx))
                        return {"ok": ok, "action": name, "method": "atspi"}
            if names and not only_preferred:
                idx, name = names[0]
                ok = bool(action_iface.do_action(idx))
                return {"ok": ok, "action": name, "method": "atspi"}
            return {"ok": False, "error": "element has no AT-SPI action that clicks it" if names else "element has 0 AT-SPI actions"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def snapshot(
        self,
        app_filter: Optional[str] = None,
        interactive_only: bool = True,
        max_nodes: int = 400,
        max_depth: int = 20,
        pid: int = 0,
        max_s: float = 0.0,
        visible_only: bool = False,
    ) -> list[TreeNode]:
        """Traverse AT-SPI2 tree (scoped to app_filter if given) and update cache.

        `pid` picks one process: it may call itself something else than its window does, and several may have the same name.
        Only if none has this id (as in a sandbox) does the name decide. After `max_s` seconds the rest is left out.
        `visible_only` reads just what is showing in the active window, so that big programs do not reach `max_nodes`.
        """
        Atspi = self._ensure_atspi()
        if Atspi is None:
            return []

        desktop = Atspi.get_desktop(0)
        if desktop is None:
            return []

        nodes: list[TreeNode] = []
        filt = app_filter.casefold().strip() if app_filter else ""
        wanted_pid = pid
        until = time.monotonic() + max_s if max_s else float("inf")

        def _bounds(obj, role: str, states: list[str], pid: int, toolkit: str, title: str) -> Optional[tuple[int, int, int, int]]:
            """On Wayland a program does not know where its window is, so SCREEN coordinates are wrong for every window
            away from 0,0. The position in the window is right, except where a toolkit counts from somewhere else:
            GTK 4 leaves out the shadow, and GTK 3 counts menu entries from the menu. Those are left to OCR."""
            if self._place is None or toolkit not in ("qt", "gtk3", "gecko") or (toolkit != "qt" and "menu item" in role):
                return None
            if "showing" not in states:  # e.g. the entries of a closed menu, which keep some old position
                return None
            ext = obj.get_component_iface().get_extents(Atspi.CoordType.WINDOW)
            if ext.width <= 0 or ext.height <= 0 or toolkit == "gtk3" and (ext.x, ext.y) == (0, 0) and role not in _TOPLEVEL_ROLES:
                return None
            return self._place(pid, title, (int(ext.x), int(ext.y), int(ext.width), int(ext.height)))

        def _windows_behind(app, count: int) -> set[int]:
            """The windows of a program that are not the active one; empty if it does not tell. Open menus are no windows."""
            others, active = set(), False
            for i in range(count):
                try:
                    child = app.get_child_at_index(i)
                    if (child.get_role_name() or "").strip().lower() not in _TOPLEVEL_ROLES:
                        continue
                    if child.get_state_set().contains(Atspi.StateType.ACTIVE):
                        active = True
                    else:
                        others.add(i)
                except Exception:
                    continue
            return others if active else set()

        def _visit(obj, path: str, depth: int, pid: int, toolkit: str, title: str = "") -> None:
            if obj is None or len(nodes) >= max_nodes or depth > max_depth or time.monotonic() > until:
                return
            try:
                role = (obj.get_role_name() or "").strip().lower()
                name = (obj.get_name() or "").strip()
            except Exception:
                return

            states: list[str] = []
            tells_states = False
            try:
                st = obj.get_state_set()
                for st_enum, st_label in [
                    (Atspi.StateType.FOCUSED, "focused"),
                    (Atspi.StateType.CHECKED, "checked"),
                    (Atspi.StateType.EXPANDED, "expanded"),
                    (Atspi.StateType.SELECTED, "selected"),
                    (Atspi.StateType.PRESSED, "pressed"),
                    (Atspi.StateType.BUSY, "busy"),
                    (Atspi.StateType.EDITABLE, "editable"),
                    (Atspi.StateType.ENABLED, "enabled"),
                    (Atspi.StateType.SHOWING, "showing"),
                ]:
                    if st.contains(st_enum):
                        states.append(st_label)
                tells_states = True
            except Exception:
                pass

            if visible_only and depth > 0 and tells_states and "showing" not in states:
                return  # such as closed menus and hidden pages

            actions: list[str] = []
            try:
                ai = obj.get_action_iface()
                if ai is not None:
                    for i in range(min(ai.get_n_actions(), 8)):
                        an = ai.get_action_name(i)
                        if an:
                            actions.append(an.lower())
            except Exception:
                pass

            text_val = ""
            try:
                ti = obj.get_text_iface()
                if ti is not None:
                    nchars = min(ti.get_character_count(), 120)
                    if nchars > 0:
                        text_val = (ti.get_text(0, nchars) or "").strip()
            except Exception:
                pass

            if not title and role in _TOPLEVEL_ROLES:
                title = name
            bounds: Optional[tuple[int, int, int, int]] = None
            try:
                bounds = _bounds(obj, role, states, pid, toolkit, title)
            except Exception:
                pass

            include = (not interactive_only) or (role in INTERACTIVE_ROLES) or bool(actions) or ("editable" in states)
            if include and (name or text_val or actions or "editable" in states or role in {"frame", "dialog", "window"}):
                key = f"{path}:{role}:{name[:40]}"
                node = TreeNode(
                    key=key,
                    index=len(nodes),
                    role=role,
                    name=name,
                    text=text_val,
                    states=states,
                    actions=actions,
                    bounds=bounds,
                    raw_obj=obj,
                )
                nodes.append(node)

            try:
                child_count = obj.get_child_count()
            except Exception:
                child_count = 0
            behind = _windows_behind(obj, child_count) if visible_only and depth == 0 else ()
            for i in range(min(child_count, 80)):
                if i in behind:
                    continue
                if len(nodes) >= max_nodes:
                    break
                try:
                    child = obj.get_child_at_index(i)
                except Exception:
                    continue
                _visit(child, f"{path}.{i}", depth + 1, pid, toolkit, title)

        try:
            app_count = desktop.get_child_count()
        except Exception:
            app_count = 0

        apps = []
        for idx in range(app_count):
            try:
                app = desktop.get_child_at_index(idx)
                app_name = (app.get_name() or "").strip()
            except Exception:
                continue
            apps.append((idx, app, app_name, _toolkit(app)))
        same_process = [a for a in apps if wanted_pid and a[3][0] == wanted_pid]
        for idx, app, _name, owner in same_process or [a for a in apps if filt in a[2].casefold()]:
            _visit(app, f"{idx}", 0, *owner)

        self._last_nodes = nodes
        self._last_by_index = {n.index: n for n in nodes}
        self._last_snapshot_id += 1
        return nodes
