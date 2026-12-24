"""Real buttons, boxes and fields of the active program, for cu_goal: exact names, places and on/off states instead of guesses from pixels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

_SWITCHES = {"check box", "toggle button", "switch", "check menu item", "radio button", "radio menu item"}
_FIELDS = {"entry", "text", "password text", "spin button", "combo box"}
_CLICKABLE = _SWITCHES | _FIELDS | {"push button", "button", "push button menu", "menu item", "menu", "link", "page tab", "list item", "tree item", "slider"}
_NEAR = 16  # small models miss by about this many pixels
_CLEARER = 8  # the next control must be this much farther away
_NEXT_ROW = 60
_ONE_LINE = 60  # higher controls hold several things, such as an open list
_LABEL_REACH = 150  # from the middle of a label to its field
_MAX_LISTED = 12


@dataclass(frozen=True)
class Control:
    role: str
    name: str
    box: tuple[int, int, int, int]  # x, y, w, h in the captured picture
    on: Optional[bool] = None  # None if it has no on/off state

    @property
    def is_field(self) -> bool:
        return self.role in _FIELDS

    @property
    def flips(self) -> bool:
        """True if a second click undoes the first. A second click on a radio button changes nothing."""
        return self.on is not None and not self.role.startswith("radio")

    @property
    def is_entry(self) -> bool:
        """True for files and the like, where one click often just selects."""
        return self.role in ("list item", "tree item")

    @property
    def is_one_line(self) -> bool:
        return self.box[3] <= _ONE_LINE

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.box
        return x + w // 2, y + h // 2


def from_nodes(nodes: Iterable) -> list[Control]:
    """The controls among accessibility elements that are visible and whose place is known."""
    found: dict[Control, None] = {}  # some programs tell the same control twice
    for n in nodes:
        editable = "editable" in n.states
        if n.bounds is None or "showing" not in n.states or not (n.role in _CLICKABLE or editable) or n.role == "text" and not editable:
            continue
        on = bool({"checked", "pressed"} & set(n.states)) if n.role in _SWITCHES else None
        found[Control(n.role, " ".join(n.name.split())[:60], tuple(n.bounds), on)] = None
    return list(found)


def _distance(c: Control, x: int, y: int) -> float:
    left, top, w, h = c.box
    dx, dy = max(left - x, 0, x - left - w), max(top - y, 0, y - top - h)
    return (dx * dx + dy * dy) ** 0.5


def at(controls: list[Control], x: int, y: int) -> Optional[Control]:
    """The control at a point, or the only one close to it. The smallest one wins, because a list entry can hold a button."""
    if inside := [c for c in controls if _distance(c, x, y) == 0]:
        return min(inside, key=lambda c: c.box[2] * c.box[3])
    near = sorted((_distance(c, x, y), i) for i, c in enumerate(controls))[:2]
    if not near or near[0][0] > _NEAR or len(near) > 1 and near[1][0] - near[0][0] < _CLEARER:
        return None
    return controls[near[0][1]]


def named(controls: list[Control], name: str) -> Optional[Control]:
    """The control with this name, None if there is none or more than one."""
    wanted = " ".join(name.split()).casefold()
    found = [c for c in controls if wanted and c.name.casefold() == wanted]
    return found[0] if len(found) == 1 else None


def field_beside(controls: list[Control], x: int, y: int) -> Optional[Control]:
    """The input field right of a point in the same line: what a click on its label "City" is meant for."""
    line = [c for c in controls if c.box[1] <= y <= c.box[1] + c.box[3] and c.box[0] + c.box[2] > x]
    first = min(line, key=lambda c: c.box[0], default=None)
    return first if first is not None and first.is_field and 0 < first.box[0] - x <= _LABEL_REACH else None


def contains(control: Control, x: int, y: int) -> bool:
    return _distance(control, x, y) == 0


def meant(controls: list[Control], hit: Control, goal: str) -> Control:
    """The switch the goal names, if the click hit the one next to it: small models sometimes aim one row too low."""
    if not hit.flips:
        return hit
    text = goal.casefold()
    named_ones = [c for c in controls if c.flips and len(c.name) >= 3 and c.name.casefold() in text]
    if len(named_ones) != 1 or hit.name.casefold() in text and hit.name:
        return hit
    (x, y), (gx, gy) = hit.center, named_ones[0].center
    return named_ones[0] if abs(x - gx) + abs(y - gy) <= _NEXT_ROW else hit


def same(controls: list[Control], wanted: Control) -> Optional[Control]:
    """The same control in a later reading; it may have moved, but then its name must be unique."""
    alike = [c for c in controls if (c.role, c.name) == (wanted.role, wanted.name)]
    here = [c for c in alike if c.box == wanted.box]
    return here[0] if here else alike[0] if len(alike) == 1 else None


def states(controls: list[Control]) -> str:
    """`On: "Wi-Fi". Off: "Bluetooth".` for the model, "" without switches or with too many to be of help."""
    known = [c for c in controls if c.on is not None and c.name]
    if not known or len(known) > _MAX_LISTED:
        return ""
    parts = []
    for word, value in (("On", True), ("Off", False)):
        if names := [f'"{c.name}"' for c in known if c.on is value]:
            parts.append(f"{word}: {', '.join(names)}.")
    return " ".join(parts)
