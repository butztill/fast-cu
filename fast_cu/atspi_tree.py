"""Scoped AT-SPI2 reader, element cache, native actions, and compact tree diffs."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import controls
from .grounding import contains_text, numbers_present
from .quiet import ignored, quietly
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
_STATES = ("focused", "checked", "expanded", "selected", "pressed", "busy", "editable", "enabled", "showing")
_MAX_CHILDREN = 80  # of one element, for example the rows of a long list
_MAX_ACTIONS = 8
_MAX_TEXT = 120

_Box = tuple[int, int, int, int]
_PlaceFn = Callable[[int, str, _Box], _Box | None]


def _toolkit(app: Any) -> tuple[int, str]:
    """Process id and toolkit of an application: "qt", "gtk3", "gtk4", "gecko" (Firefox) or whatever it says."""
    with quietly("read the toolkit of a program"):
        name, version = str(app.get_toolkit_name() or "").lower(), str(app.get_toolkit_version() or "")
        return int(app.get_process_id()), f"gtk{version[:1]}" if name == "gtk" else name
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
    bounds: tuple[int, int, int, int] | None = None  # x, y, w, h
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
                s for s in self.states if s in {"focused", "checked", "expanded", "selected", "pressed", "busy", "editable", "enabled"}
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

    def __init__(self, place: _PlaceFn | None = None) -> None:
        self._place = place  # (process id, window title, box in the window) -> box in the captured picture
        self._last_nodes: list[TreeNode] = []
        self._last_by_index: dict[int, TreeNode] = {}
        self._last_snapshot_id = 0
        self._atspi = None
        self._init_lock = threading.Lock()
        self._init_error: str | None = None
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
    def error(self) -> str | None:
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

    def get_by_index(self, index: int) -> TreeNode | None:
        return self._last_by_index.get(index)

    def find_semantic(
        self,
        text: str | None = None,
        role: str | None = None,
        nodes: list[TreeNode] | None = None,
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
            elif t in (hay_name, hay_text):
                exact.append(n)
            elif key and controls.is_key(n.role.casefold(), n.name, key):
                keys.append(n)
            elif any(contains_text(t, hay) and numbers_present(t, hay) for hay in (hay_name, hay_text)):
                partial.append(n)
        return exact + keys + partial

    def is_any_busy(self) -> bool:
        """Whether an element of the last snapshot is still busy. One that cannot be asked any more is gone, so it is not."""
        return any("busy" in n.states and (n.raw_obj is None or self._is_busy(n.raw_obj)) for n in self._last_nodes)

    def _is_busy(self, obj: Any) -> bool:
        with quietly("ask whether an element is busy"):
            atspi, states = self._ensure_atspi(), obj.get_state_set()
            return atspi is None or states is None or bool(states.contains(atspi.StateType.BUSY))
        return False

    @staticmethod
    def owner(node: TreeNode) -> tuple[int, str]:
        """Process id and name of the application an element belongs to, as far as it tells."""
        pid, name = 0, ""
        with quietly("read the process of an element"):
            pid = int(node.raw_obj.get_process_id())
        with quietly("read the program of an element"):
            name = str(node.raw_obj.get_application().get_name() or "")
        return pid, name

    def invoke_action(
        self, node: TreeNode, preferred: tuple[str, ...] = ("click", "press", "toggle", "activate"), only_preferred: bool = False
    ) -> dict:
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
        app_filter: str | None = None,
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
        Without it the active window still comes first, so that a dialog is not left out for a big window behind it.
        """
        atspi = self._ensure_atspi()
        desktop = atspi.get_desktop(0) if atspi is not None else None
        if desktop is None:
            return []
        until = time.monotonic() + max_s if max_s else float("inf")
        walk = _Walk(atspi, self._place, interactive_only, visible_only, max_nodes, max_depth, until)
        apps = [(i, app, _toolkit(app)) for i, app in _children(desktop)]
        wanted = [a for a in apps if pid and a[2][0] == pid]
        if not wanted:
            name = app_filter.casefold().strip() if app_filter else ""
            wanted = [a for a in apps if name in _name_of(a[1]).casefold()]
        for i, app, owner in wanted:
            walk.visit(app, f"{i}", 0, *owner)
        self._last_nodes = walk.nodes
        self._last_by_index = {n.index: n for n in walk.nodes}
        self._last_snapshot_id += 1
        return walk.nodes


def _children(obj: Any, limit: int | None = None) -> list[tuple[int, Any]]:
    """The elements inside another one, with their position. Those that cannot be read are left out."""
    found = []
    with quietly("count the elements"):
        for i in range(obj.get_child_count() if limit is None else min(obj.get_child_count(), limit)):
            with quietly("read an element"):
                if (child := obj.get_child_at_index(i)) is not None:
                    found.append((i, child))
    return found


def _name_of(obj: Any) -> str:
    with quietly("read the name of a program"):
        return (obj.get_name() or "").strip()
    return ""


class _Walk:
    """One pass through the elements of a program."""

    def __init__(
        self,
        atspi: Any,
        place: _PlaceFn | None,
        interactive_only: bool,
        visible_only: bool,
        max_nodes: int,
        max_depth: int,
        until: float,
    ) -> None:
        self.nodes: list[TreeNode] = []
        self._atspi = atspi
        self._place = place
        self._interactive_only = interactive_only
        self._visible_only = visible_only
        self._max_nodes = max_nodes
        self._max_depth = max_depth
        self._until = until
        self._states = {name: getattr(atspi.StateType, name.upper()) for name in _STATES}

    def visit(self, obj: Any, path: str, depth: int, pid: int, toolkit: str, title: str = "") -> None:
        if len(self.nodes) >= self._max_nodes or depth > self._max_depth or time.monotonic() > self._until:
            return
        try:
            role = (obj.get_role_name() or "").strip().lower()
            name = (obj.get_name() or "").strip()
        except Exception:
            return ignored("read an element")
        states = self._states_of(obj)
        if self._visible_only and depth > 0 and states is not None and "showing" not in states:
            return  # such as closed menus and hidden pages
        states = states or []
        if not title and role in _TOPLEVEL_ROLES:
            title = name
        actions, text = self._actions_of(obj), self._text_of(obj)
        is_wanted = not self._interactive_only or role in INTERACTIVE_ROLES or bool(actions) or "editable" in states
        if is_wanted and (name or text or actions or "editable" in states or role in _TOPLEVEL_ROLES):
            self.nodes.append(
                TreeNode(
                    key=f"{path}:{role}:{name[:40]}",
                    index=len(self.nodes),
                    role=role,
                    name=name,
                    text=text,
                    states=states,
                    actions=actions,
                    bounds=self._bounds_of(obj, role, states, pid, toolkit, title),
                    raw_obj=obj,
                )
            )
        children = _children(obj, _MAX_CHILDREN)
        if depth == 0:
            active = self._in_front(children)
            children = [c for c in children if c[0] in active] + [c for c in children if c[0] not in active and not self._visible_only]
        for i, child in children:
            self.visit(child, f"{path}.{i}", depth + 1, pid, toolkit, title)

    def _in_front(self, children: list[tuple[int, Any]]) -> set[int]:
        """The active window of a program and all that is no window, such as open menus. Everything if none is active."""
        behind, has_active = set(), False
        for i, child in children:
            with quietly("see which window is active"):
                if (child.get_role_name() or "").strip().lower() in _TOPLEVEL_ROLES:
                    if child.get_state_set().contains(self._atspi.StateType.ACTIVE):
                        has_active = True
                    else:
                        behind.add(i)
        return {i for i, _ in children if not has_active or i not in behind}

    def _states_of(self, obj: Any) -> list[str] | None:
        """None if the element does not tell."""
        with quietly("read the states of an element"):
            states = obj.get_state_set()
            return [name for name, state in self._states.items() if states.contains(state)]
        return None

    @staticmethod
    def _actions_of(obj: Any) -> list[str]:
        with quietly("read the actions of an element"):
            if (iface := obj.get_action_iface()) is not None:
                names = [iface.get_action_name(i) for i in range(min(iface.get_n_actions(), _MAX_ACTIONS))]
                return [n.lower() for n in names if n]
        return []

    @staticmethod
    def _text_of(obj: Any) -> str:
        with quietly("read the text of an element"):
            if (iface := obj.get_text_iface()) is not None and (count := min(iface.get_character_count(), _MAX_TEXT)) > 0:
                return (iface.get_text(0, count) or "").strip()
        return ""

    def _bounds_of(self, obj: Any, role: str, states: list[str], pid: int, toolkit: str, title: str) -> tuple[int, int, int, int] | None:
        """On Wayland a program does not know where its window is, so SCREEN coordinates are wrong for every window
        away from 0,0. The position in the window is right, except where a toolkit counts from somewhere else:
        GTK 4 leaves out the shadow, and GTK 3 counts menu entries from the menu. Those are left to OCR."""
        if self._place is None or toolkit not in ("qt", "gtk3", "gecko") or (toolkit != "qt" and "menu item" in role):
            return None
        if "showing" not in states:  # e.g. the entries of a closed menu, which keep some old position
            return None
        with quietly("read the place of an element"):
            ext = obj.get_component_iface().get_extents(self._atspi.CoordType.WINDOW)
            box = int(ext.x), int(ext.y), int(ext.width), int(ext.height)
            is_unknown = toolkit == "gtk3" and box[:2] == (0, 0) and role not in _TOPLEVEL_ROLES
            if min(box[2:]) > 0 and not is_unknown:
                return self._place(pid, title, box)
        return None
